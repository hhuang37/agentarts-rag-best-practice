"""Offline unit tests for generalized OpenAI-compatible LLM client and `<think>` stripping."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from agentarts_rag.ingest.models import Chunk, RetrievedChunk
from agentarts_rag.llm.client import (
    ALLOWED_LLM_MODELS,
    ALLOWED_REASONING_EFFORTS,
    CITATION_TEXT_MAX_CHARS,
    DeterministicMockLLMClient,
    OpenAICompatibleLLMClient,
    _build_citations,
    _ReasoningAwareChatOpenAI,
    build_chunk_snippet,
    clean_chunk_text,
    extract_message_content,
    extract_reasoning_chars,
    normalize_llm_model,
    normalize_reasoning_effort,
    resolve_response_language,
    strip_thinking_content,
    truncate_chunk_text,
)
from agentarts_rag.memory.base import ALEX_PREFERENCE_STATEMENT, MemoryRecord


class _FakeCompletions:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._responses.pop(0)


class _FakeOpenAI:
    def __init__(self, responses: list[Any]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


def _sample_context() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="lora_2021_p05_c01",
                doc_id="lora_2021",
                paper_short="LoRA",
                title="LoRA",
                arxiv_id="2106.09685",
                page=5,
                section="4.2 APPLYING LORA TO TRANSFORMER",
                chunk_index=1,
                text="LoRA merges BA into W0 so there is zero extra inference latency.",
            ),
            score=0.95,
            rank=1,
            retriever_name="local_hybrid",
        )
    ]


def test_strip_thinking_content_and_reasoning_field() -> None:
    raw = (
        "<think>\nLet me analyze the retrieved evidence step by step...\n</think>\n"
        '{"status": "sufficient"}'
    )
    assert strip_thinking_content(raw) == '{"status": "sufficient"}'

    msg = SimpleNamespace(
        content="<THINK>internal reasoning</THINK>\n最终答案 [LoRA, p.5]。",
        reasoning_content="hidden chain of thought that must not leak",
    )
    assert extract_message_content(msg) == "最终答案 [LoRA, p.5]。"


def test_openai_compatible_client_strips_think_for_grade_and_generate() -> None:
    grade_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        "<think>Checking whether LoRA paper explains zero latency.</think>\n"
                        '```json\n{"status": "sufficient", '
                        '"reason": "Evidence directly explains W0 + BA merge."}\n```'
                    ),
                    reasoning_content="step-by-step thought",
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30, total_tokens=150),
    )
    gen_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        "<think>Drafting concise grounded answer with citation.</think>\n"
                        "推理阶段可将低秩矩阵 BA 合并回原权重 W0，"
                        "因此几乎不增加额外延迟 [LoRA, p.5]。"
                    ),
                    reasoning_content="extra reasoning_content",
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=45, total_tokens=245),
    )

    fake_openai = _FakeOpenAI([grade_resp, gen_resp])
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1",
        api_key="dummy-minimax-key",
        model="MiniMax-M3.1-Flash",
        client=fake_openai,
    )

    contexts = _sample_context()
    grade = client.grade_evidence("为什么 LoRA 推理几乎无额外延迟？", contexts)
    assert grade.status == "sufficient"
    assert "W0 + BA" in grade.reason
    assert "<think>" not in grade.reason
    assert grade.model_name == "MiniMax-M3.1-Flash"
    assert grade.token_usage == {
        "prompt_tokens": 120,
        "completion_tokens": 30,
        "total_tokens": 150,
    }
    # Temperature must stay within (0, 1] for MiniMax compatibility
    assert 0.0 < fake_openai.chat.completions.calls[0]["temperature"] <= 1.0

    generated = client.generate_answer("为什么 LoRA 推理几乎无额外延迟？", contexts, [])
    assert "<think>" not in generated.answer
    assert "extra reasoning_content" not in generated.answer
    assert "[LoRA, p.5]" in generated.answer
    assert generated.model_name == "MiniMax-M3.1-Flash"
    assert generated.token_usage["total_tokens"] == 245


class _FakeChatModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[list[Any], dict[str, Any]]] = []

    def invoke(self, messages: list[Any], **kwargs: Any) -> AIMessage:
        self.calls.append((list(messages), dict(kwargs)))
        return self._responses.pop(0)


def test_openai_compatible_client_defaults_to_chat_openai() -> None:
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1/",
        api_key="dummy-minimax-key",
        model="MiniMax-M2.7",
        temperature=0.0,
        timeout=30.0,
    )
    assert isinstance(client._client, ChatOpenAI)
    assert client.base_url == "https://api.minimaxi.com/v1"
    assert client.temperature == 0.01
    assert client._client.model_name == "MiniMax-M2.7"
    assert client._client.temperature == 0.01


def test_openai_compatible_client_langchain_invoke_usage_and_think_stripping() -> None:
    grade_msg = AIMessage(
        content=(
            "<think>Verify LoRA zero latency claim.</think>\n"
            '{"status": "sufficient", "reason": "Direct W0 + BA merge evidence."}'
        ),
        additional_kwargs={"reasoning_content": "hidden reasoning must not leak"},
        usage_metadata={"input_tokens": 110, "output_tokens": 25, "total_tokens": 135},
    )
    # Second response tests fallback to response_metadata["token_usage"] when usage_metadata is None
    gen_msg = AIMessage(
        content=(
            "<think>Draft concise answer.</think>\n"
            "LoRA 将低秩矩阵 BA 合并入预训练权重 W0，推理阶段无额外延迟 [LoRA, p.5]。"
        ),
        additional_kwargs={"reasoning_content": "internal thought fallback"},
        response_metadata={
            "token_usage": {
                "prompt_tokens": 210,
                "completion_tokens": 40,
                "total_tokens": 250,
            }
        },
    )

    fake_chat = _FakeChatModel([grade_msg, gen_msg])
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1",
        api_key="dummy-minimax-key",
        model="MiniMax-M2.7",
        temperature=0.1,
        client=fake_chat,
    )
    contexts = _sample_context()

    grade = client.grade_evidence("为什么 LoRA 推理几乎无额外延迟？", contexts)
    assert grade.status == "sufficient"
    assert "W0 + BA" in grade.reason
    assert "<think>" not in grade.reason
    assert "hidden reasoning" not in grade.reason
    assert grade.token_usage == {
        "prompt_tokens": 110,
        "completion_tokens": 25,
        "total_tokens": 135,
    }
    grade_messages, grade_kwargs = fake_chat.calls[0]
    assert isinstance(grade_messages[0], SystemMessage)
    assert isinstance(grade_messages[1], HumanMessage)
    assert grade_kwargs.get("temperature") == 0.01

    generated = client.generate_answer("为什么 LoRA 推理几乎无额外延迟？", contexts, [])
    assert "<think>" not in generated.answer
    assert "internal thought fallback" not in generated.answer
    assert "[LoRA, p.5]" in generated.answer
    assert generated.token_usage == {
        "prompt_tokens": 210,
        "completion_tokens": 40,
        "total_tokens": 250,
    }
    gen_messages, gen_kwargs = fake_chat.calls[1]
    assert isinstance(gen_messages[0], SystemMessage)
    assert isinstance(gen_messages[1], HumanMessage)
    assert gen_kwargs == {}


def test_grade_evidence_prompt_calibrates_sufficient_and_insufficient_boundaries() -> None:
    grade_msg = AIMessage(content='{"status": "sufficient", "reason": "ok"}')
    fake_chat = _FakeChatModel([grade_msg])
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1",
        api_key="dummy-minimax-key",
        model="MiniMax-M2.7",
        client=fake_chat,
    )

    grade = client.grade_evidence("RAG 和 LoRA 分别解决什么问题？", _sample_context())
    assert grade.status == "sufficient"
    system_prompt = fake_chat.calls[0][0][0].content

    # Sufficient rule: on-topic core mechanism / all named papers covered MUST pass,
    # even when drawbacks or engineering details are not exhaustively enumerated.
    assert "core mechanism(s) the query asks about" in system_prompt
    assert (
        "every paper explicitly named in the query has at least one substantive excerpt hit"
        in system_prompt
    )
    assert "MUST return `sufficient`" in system_prompt
    assert "do not exhaustively list every implementation drawback" in system_prompt
    assert "engineering detail, or comparison dimension" in system_prompt
    assert (
        "Partial coverage of those details is NOT a reason to return `insufficient`"
        in system_prompt
    )
    assert "invent any other rejection criteria" in system_prompt

    # Insufficient rule: ONLY the three calibrated boundary cases.
    assert "`insufficient` (ONLY for these three cases)" in system_prompt
    assert "out-of-corpus facts" in system_prompt
    assert "DeepSeek" in system_prompt and "GPT-5" in system_prompt and "GraphRAG" in system_prompt
    assert "2026 pricing" in system_prompt
    assert "SLA/QPS/cloud-service quotas" in system_prompt
    assert "specific metric numbers completely absent from the excerpts" in system_prompt
    assert "completely missing from the retrieved excerpts (0 snippets)" in system_prompt
    assert "completely unrelated to the query topic" in system_prompt


def test_generate_answer_prompt_forces_grounding_citations_and_uncovered_disclosure() -> None:
    gen_msg = AIMessage(content="LoRA 通过低秩矩阵合并保持推理延迟不变 [LoRA, p.5]。")
    fake_chat = _FakeChatModel([gen_msg])
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1",
        api_key="dummy-minimax-key",
        model="MiniMax-M2.7",
        client=fake_chat,
    )

    generated = client.generate_answer("RAG 和 LoRA 落地时各有什么优缺点？", _sample_context(), [])
    assert "[LoRA, p.5]" in generated.answer
    system_prompt = fake_chat.calls[0][0][0].content

    # Grounding and citation constraints.
    assert "严格依据给定的检索片段回答" in system_prompt
    assert "严禁编造论文中不存在的数据、数字或结论" in system_prompt
    assert "摘录中没有的数字或库外事实绝对不能猜测或补全" in system_prompt
    assert "[paper_short, p.X]" in system_prompt
    assert "[paper_short, KB]" in system_prompt
    assert "严禁编造页码" in system_prompt
    assert "多论文对比题中每篇被问到的论文都要有带引用的摘录依据" in system_prompt

    # Uncovered sub-detail disclosure instead of fabrication.
    assert "在摘录中未直接展开" in system_prompt
    assert "「当前论文摘录未直接展开该细节」" in system_prompt
    assert "绝不编造数字或库外事实" in system_prompt
    assert "同时仍基于已有摘录完成能回答的部分" in system_prompt


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


@pytest.mark.parametrize(
    "query,lang,expected",
    [
        ("How does Self-Attention work?", None, "en"),
        ("RAG 和 LoRA 有什么区别？", None, "zh"),
        ("RAG 和 LoRA 有什么区别？", "en", "en"),
        ("How does Self-Attention work?", "zh", "zh"),
        ("How does Self-Attention work?", "  EN ", "en"),
        ("RAG 和 LoRA 有什么区别？", "ZH", "zh"),
        ("How does Self-Attention work?", "fr", "en"),
        ("RAG 和 LoRA 有什么区别？", "", "zh"),
        ("", None, "en"),
    ],
)
def test_resolve_response_language_priority_and_auto_detection(
    query: str,
    lang: str | None,
    expected: str,
) -> None:
    assert resolve_response_language(query, lang) == expected


def test_english_generate_answer_uses_pure_english_prompt_and_translates_memories() -> None:
    gen_msg = AIMessage(content="**One-line conclusion:** LoRA merges BA into W0 [LoRA, p.5].")
    fake_chat = _FakeChatModel([gen_msg])
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1",
        api_key="dummy-minimax-key",
        model="MiniMax-M2.7",
        client=fake_chat,
    )
    memory = MemoryRecord(
        actor_id="researcher_alex",
        session_id="alex_session_a",
        strategy_type="user_preference",
        content=ALEX_PREFERENCE_STATEMENT,
    )

    generated = client.generate_answer(
        "How does LoRA keep inference latency unchanged compared to full fine-tuning?",
        _sample_context(),
        [memory],
    )
    assert generated.used_memory_preference is True
    messages = fake_chat.calls[0][0]
    system_prompt = messages[0].content
    user_prompt = messages[1].content

    # Auto-detected English: both prompts are pure English (zero CJK) even with Chinese memory.
    assert _CJK_RE.search(system_prompt) is None
    assert _CJK_RE.search(user_prompt) is None
    assert "Respond strictly in natural, professional English" in system_prompt
    assert "ZERO Chinese characters" in system_prompt
    assert "Crucial memory translation rule" in system_prompt
    assert "One-line conclusion" in system_prompt
    assert "NEVER copy or echo any Chinese words from the memory records" in system_prompt
    assert "standard, neutral professional English answer" in system_prompt
    assert "The retrieved paper excerpts do not directly cover this detail." in system_prompt
    assert "[paper_short, p.X]" in system_prompt and "[paper_short, KB]" in system_prompt
    # User prompt carries translated structural guidance, not the raw Chinese preference text.
    assert "Formatting preference" in user_prompt
    assert "One-line conclusion" in user_prompt
    assert ALEX_PREFERENCE_STATEMENT not in user_prompt
    assert "Recalled long-term user memories:" in user_prompt


def test_english_generate_answer_without_memories_uses_neutral_english_block() -> None:
    fake_chat = _FakeChatModel([AIMessage(content="Neutral English answer [LoRA, p.5].")])
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1",
        api_key="dummy-minimax-key",
        model="MiniMax-M2.7",
        client=fake_chat,
    )
    client.generate_answer(
        "Why does LoRA add no inference latency?",
        _sample_context(),
        [],
        response_lang="en",
    )
    user_prompt = fake_chat.calls[0][0][1].content
    assert _CJK_RE.search(user_prompt) is None
    assert "standard, neutral professional English answer" in user_prompt
    assert "persona template" in user_prompt


def test_grade_evidence_language_instruction_follows_response_lang() -> None:
    grade_en = AIMessage(
        content='{"status": "sufficient", "reason": "Excerpts directly cover the mechanism."}'
    )
    grade_override = AIMessage(
        content='{"status": "sufficient", "reason": "摘录直接覆盖了核心机制。"}'
    )
    fake_chat = _FakeChatModel([grade_en, grade_override])
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1",
        api_key="dummy-minimax-key",
        model="MiniMax-M2.7",
        client=fake_chat,
    )

    # English query auto-detects English reason requirement.
    client.grade_evidence("Why does LoRA add no inference latency?", _sample_context())
    en_system = fake_chat.calls[0][0][0].content
    assert "Write the `reason` field value in concise, professional English" in en_system
    assert "zero Chinese characters" in en_system

    # Explicit zh override on an English query requests Chinese reason.
    client.grade_evidence(
        "Why does LoRA add no inference latency?",
        _sample_context(),
        response_lang="zh",
    )
    zh_system = fake_chat.calls[1][0][0].content
    assert "请用简洁中文填写 `reason` 字段的值" in zh_system
    # Core v0.1.2 calibrated gates remain intact.
    assert "MUST return `sufficient`" in zh_system
    assert "`insufficient` (ONLY for these three cases)" in zh_system


def test_chinese_generate_answer_prompt_unchanged_with_default_and_explicit_zh() -> None:
    fake_chat = _FakeChatModel([AIMessage(content="中文答案 [LoRA, p.5]。")])
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1",
        api_key="dummy-minimax-key",
        model="MiniMax-M2.7",
        client=fake_chat,
    )
    client.generate_answer(
        "为什么 LoRA 推理阶段几乎没有额外延迟？",
        _sample_context(),
        [],
        response_lang="zh",
    )
    system_prompt = fake_chat.calls[0][0][0].content
    user_prompt = fake_chat.calls[0][0][1].content
    assert "你是基于 4 篇经典 AI 论文" in system_prompt
    assert "无（保持标准专业中文回答，不要套用任何特定用户模板）" in user_prompt


def test_normalize_llm_model_and_reasoning_effort_allowlists() -> None:
    assert ALLOWED_LLM_MODELS == ("MiniMax-M3.1-Flash", "MiniMax-M4")
    assert ALLOWED_REASONING_EFFORTS == ("low", "medium", "high")

    assert normalize_llm_model(None) is None
    assert normalize_llm_model("") is None
    assert normalize_llm_model("   ") is None
    assert normalize_llm_model("MiniMax-M3.1-Flash") == "MiniMax-M3.1-Flash"
    assert normalize_llm_model("  minimax-m4  ") == "MiniMax-M4"

    for bad_model in ("MiniMax-M2.7", "gpt-5", "claude", 123, True):
        with pytest.raises(ValueError, match="Unsupported llm_model"):
            normalize_llm_model(bad_model)

    assert normalize_reasoning_effort(None) is None
    assert normalize_reasoning_effort("") is None
    assert normalize_reasoning_effort("  ") is None
    assert normalize_reasoning_effort("LOW") == "low"
    assert normalize_reasoning_effort(" Medium ") == "medium"
    assert normalize_reasoning_effort("high") == "high"

    for bad_effort in ("none", "disabled", "off", "max", 0, False):
        with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
            normalize_reasoning_effort(bad_effort)


def test_extract_reasoning_chars_and_reasoning_aware_chat_openai() -> None:
    # 1. Separate reasoning_content in additional_kwargs
    msg_kw = AIMessage(
        content="Clean answer.",
        additional_kwargs={"reasoning_content": "step1 -> step2"},
    )
    assert extract_reasoning_chars(msg_kw) == len("step1 -> step2")

    # 2. Inline <think>...</think> fallback when reasoning_content is absent
    msg_think = AIMessage(content="<think>internal reasoning text</think>\nFinal answer.")
    assert extract_reasoning_chars(msg_think) == len("internal reasoning text")
    assert extract_message_content(msg_think) == "Final answer."

    # 3. Empty when neither is present
    assert extract_reasoning_chars(AIMessage(content="Plain text.")) == 0

    # 4. _ReasoningAwareChatOpenAI preserves reasoning_content from raw completion response
    chat = _ReasoningAwareChatOpenAI(
        model="MiniMax-M4",
        api_key="dummy-key",
        base_url="https://api.minimaxi.com/v1",
        temperature=0.01,
        extra_body={"reasoning_split": True},
        reasoning_effort="high",
    )
    raw_dict_response = {
        "id": "chatcmpl-test",
        "model": "MiniMax-M4",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "Grounded answer [LoRA, p.5].",
                    "reasoning_content": "Deep reasoning trace about W0 + BA merge.",
                },
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
    }
    chat_result = chat._create_chat_result(raw_dict_response)
    ai_msg = chat_result.generations[0].message
    assert ai_msg.additional_kwargs["reasoning_content"] == (
        "Deep reasoning trace about W0 + BA merge."
    )
    assert extract_reasoning_chars(ai_msg) == len("Deep reasoning trace about W0 + BA merge.")
    assert extract_message_content(ai_msg) == "Grounded answer [LoRA, p.5]."


def test_openai_client_caches_chat_models_with_reasoning_split_and_overrides() -> None:
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1",
        api_key="dummy-minimax-key",
        model="MiniMax-M3.1-Flash",
        temperature=0.1,
    )
    assert isinstance(client._client, _ReasoningAwareChatOpenAI)
    assert client._client.extra_body == {"reasoning_split": True}

    flash_low = client._get_chat_model(
        model="MiniMax-M3.1-Flash",
        temperature=0.01,
        reasoning_effort="low",
    )
    m4_high = client._get_chat_model(
        model="MiniMax-M4",
        temperature=0.1,
        reasoning_effort="high",
    )
    assert flash_low is client._get_chat_model(
        model="MiniMax-M3.1-Flash",
        temperature=0.01,
        reasoning_effort="low",
    )
    assert flash_low is not m4_high
    assert flash_low.model_name == "MiniMax-M3.1-Flash"
    assert flash_low.reasoning_effort == "low"
    assert flash_low.extra_body == {"reasoning_split": True}
    assert m4_high.model_name == "MiniMax-M4"
    assert m4_high.reasoning_effort == "high"
    assert m4_high.extra_body == {"reasoning_split": True}


def test_openai_client_passes_model_and_reasoning_effort_to_grade_and_generate() -> None:
    grade_msg = AIMessage(
        content='{"status": "sufficient", "reason": "Covered."}',
        additional_kwargs={"reasoning_content": "grade thinking " * 8},
    )
    gen_msg = AIMessage(
        content="LoRA merges BA into W0 [LoRA, p.5].",
        additional_kwargs={"reasoning_content": "generate thinking " * 20},
    )
    fake_chat = _FakeChatModel([grade_msg, gen_msg])
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1",
        api_key="dummy-minimax-key",
        model="MiniMax-M3.1-Flash",
        temperature=0.1,
        client=fake_chat,
    )
    contexts = _sample_context()

    grade = client.grade_evidence(
        "How does LoRA work?",
        contexts,
        model_name="MiniMax-M4",
        reasoning_effort="high",
    )
    assert grade.model_name == "MiniMax-M4"
    assert grade.reasoning_effort == "high"
    assert grade.reasoning_chars == len(("grade thinking " * 8).strip())
    assert fake_chat.calls[0][1]["model"] == "MiniMax-M4"
    assert fake_chat.calls[0][1]["reasoning_effort"] == "high"
    assert fake_chat.calls[0][1]["extra_body"] == {"reasoning_split": True}

    generated = client.generate_answer(
        "How does LoRA work?",
        contexts,
        [],
        model_name="MiniMax-M4",
        reasoning_effort="high",
    )
    assert generated.model_name == "MiniMax-M4"
    assert generated.reasoning_effort == "high"
    assert generated.reasoning_chars == len(("generate thinking " * 20).strip())
    assert fake_chat.calls[1][1]["model"] == "MiniMax-M4"
    assert fake_chat.calls[1][1]["reasoning_effort"] == "high"
    assert fake_chat.calls[1][1]["extra_body"] == {"reasoning_split": True}


def test_deterministic_mock_llm_client_echoes_model_effort_and_scales_reasoning_chars() -> None:
    client = DeterministicMockLLMClient()
    contexts = _sample_context()

    g_low = client.grade_evidence(
        "How does LoRA work?",
        contexts,
        model_name="MiniMax-M3.1-Flash",
        reasoning_effort="low",
    )
    a_low = client.generate_answer(
        "How does LoRA work?",
        contexts,
        [],
        model_name="MiniMax-M3.1-Flash",
        reasoning_effort="low",
    )
    g_high = client.grade_evidence(
        "How does LoRA work?",
        contexts,
        model_name="MiniMax-M4",
        reasoning_effort="high",
    )
    a_high = client.generate_answer(
        "How does LoRA work?",
        contexts,
        [],
        model_name="MiniMax-M4",
        reasoning_effort="high",
    )
    assert g_low.model_name == "MiniMax-M3.1-Flash"
    assert g_low.reasoning_effort == "low"
    assert a_low.model_name == "MiniMax-M3.1-Flash"
    assert a_low.reasoning_effort == "low"
    assert g_high.model_name == "MiniMax-M4"
    assert g_high.reasoning_effort == "high"
    assert a_high.model_name == "MiniMax-M4"
    assert a_high.reasoning_effort == "high"
    assert g_high.reasoning_chars > g_low.reasoning_chars > 0
    assert a_high.reasoning_chars > a_low.reasoning_chars > 0


def test_clean_truncate_and_snippet_helpers_handle_ligatures_and_boundaries() -> None:
    raw = "Ef\ufb01cient   in\ufb02uence\n\nacross   multiple   lines.\tSecond sentence here."
    cleaned = clean_chunk_text(raw)
    assert cleaned == "Efficient influence across multiple lines. Second sentence here."

    # Long text truncation: respects max_len=1200, cuts on boundary, appends ellipsis
    sentence = (
        "Self-attention connects all positions with constant sequential operations "
        "and enables full parallelization across sequence positions. "
    )
    long_text = clean_chunk_text(sentence * 15)
    assert len(long_text) > CITATION_TEXT_MAX_CHARS
    truncated = truncate_chunk_text(long_text)
    assert len(truncated) <= CITATION_TEXT_MAX_CHARS
    assert truncated.endswith("…")
    assert not truncated[:-1].endswith(" ")

    # Snippet chooses a natural sentence boundary around 220-260 chars
    snippet = build_chunk_snippet(long_text)
    assert 170 <= len(snippet) <= 260
    assert snippet.endswith(".") or snippet.endswith("…")

    # Single very long sentence falls back cleanly to word boundary + ellipsis
    long_single_sentence = " ".join(["attention"] * 50)
    fallback_snippet = build_chunk_snippet(long_single_sentence)
    assert 220 <= len(fallback_snippet) <= 260
    assert fallback_snippet.endswith("…")
    assert fallback_snippet.endswith("attention…")


def test_build_citations_enriches_evidence_fields_and_preserves_backward_compat() -> None:
    long_body = (
        "Ef\ufb01cient multi-head attention allows the model to jointly attend to information "
        "from different representation subspaces at different positions.\n"
        + ("The Transformer relies entirely on self-attention without recurrence. " * 25)
    )
    kb_item = RetrievedChunk(
        chunk=Chunk(
            chunk_id="transformer_2017_kb_01",
            doc_id="transformer_2017",
            paper_short="Attention Is All You Need",
            title="Attention Is All You Need",
            arxiv_id="1706.03762",
            page=1,
            section="<E(1)",
            chunk_index=1,
            text=long_body,
            source_type="agentarts_kb",
            citation_label="[Attention Is All You Need, KB]",
        ),
        score=0.92,
        rank=1,
        retriever_name="agentarts_kb",
        metadata={
            "document_name": "transformer_2017.pdf",
            "has_explicit_page": False,
        },
    )
    duplicate_kb_item = kb_item.model_copy(deep=True)
    local_item = RetrievedChunk(
        chunk=Chunk(
            chunk_id="lora_2021_p05_c01",
            doc_id="lora_2021",
            paper_short="LoRA",
            title="",
            arxiv_id="",
            page=5,
            section="4 Why Self-Attention(1)",
            chunk_index=1,
            text="LoRA reduces \ufb02oating-point overhead by merging BA into W0.",
            source_type="pdf_text",
        ),
        score=0.71,
        rerank_score=0.88,
        rank=2,
        retriever_name="local_hybrid",
        metadata={},
    )

    citations = _build_citations([kb_item, duplicate_kb_item, local_item])
    assert len(citations) == 2

    first = citations[0]
    # Existing 7 fields preserved
    assert first["chunk_id"] == "transformer_2017_kb_01"
    assert first["doc_id"] == "transformer_2017"
    assert first["paper_short"] == "Attention Is All You Need"
    assert first["page"] == 1
    assert first["section"] == ""  # dirty <E(1) filtered
    assert first["citation"] == "[Attention Is All You Need, KB #1]"
    assert first["score"] == 0.92
    # Chunk.citation itself stays untouched for non-answer contexts
    assert kb_item.chunk.citation == "[Attention Is All You Need, KB]"
    assert local_item.chunk.citation == "[LoRA, p.5]"
    # New 9 fields verified
    assert "Efficient" in first["text"]
    assert "\ufb01" not in first["text"]
    assert len(first["text"]) <= CITATION_TEXT_MAX_CHARS
    assert first["text"].endswith("…")
    assert first["char_count"] == len(clean_chunk_text(long_body))
    assert first["char_count"] > CITATION_TEXT_MAX_CHARS
    assert 170 <= len(first["snippet"]) <= 260
    assert first["document_name"] == "transformer_2017.pdf"
    assert first["title"] == "Attention Is All You Need"
    assert first["arxiv_id"] == "1706.03762"
    assert first["rank"] == 1
    assert first["source_type"] == "agentarts_kb"
    assert first["has_explicit_page"] is False
    assert first["used_in_answer"] is False
    assert first["mention_count"] == 0

    second = citations[1]
    assert second["chunk_id"] == "lora_2021_p05_c01"
    assert second["citation"] == "[LoRA, p. 5 #2]"
    assert second["section"] == "4 Why Self-Attention"  # trailing (1) stripped
    assert second["score"] == 0.88  # rerank_score takes precedence
    assert second["text"] == "LoRA reduces floating-point overhead by merging BA into W0."
    assert second["snippet"] == second["text"]
    assert second["char_count"] == len(second["text"])
    assert second["document_name"] == "lora_2021.pdf"  # fallback from doc_id
    assert second["title"] == "LoRA"  # fallback from paper_short
    assert second["arxiv_id"] == ""
    assert second["rank"] == 2
    assert second["source_type"] == "local_hybrid"
    assert second["has_explicit_page"] is True  # inferred from [LoRA, p.5] & page>=1
    assert second["used_in_answer"] is False
    assert second["mention_count"] == 0


def _kb_chunk(
    *,
    chunk_id: str,
    doc_id: str,
    paper_short: str,
    rank: int,
    text: str,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            paper_short=paper_short,
            title=paper_short,
            arxiv_id="2106.09685" if doc_id == "lora_2021" else "2005.11401",
            page=1,
            section="4 Method",
            chunk_index=rank,
            text=text,
            source_type="agentarts_kb",
            citation_label=f"[{paper_short}, KB]",
        ),
        score=round(1.0 - rank * 0.05, 3),
        rank=rank,
        retriever_name="agentarts_kb",
        metadata={"document_name": f"{doc_id}.pdf", "has_explicit_page": False},
    )


def test_build_citations_tracks_unique_indexed_mentions_for_same_paper_chunks() -> None:
    contexts = [
        _kb_chunk(chunk_id="rag_kb_1", doc_id="rag_2020", paper_short="RAG", rank=1, text="RAG."),
        _kb_chunk(chunk_id="lora_kb_2", doc_id="lora_2021", paper_short="LoRA", rank=2, text="A."),
        _kb_chunk(chunk_id="lora_kb_3", doc_id="lora_2021", paper_short="LoRA", rank=3, text="B."),
        _kb_chunk(chunk_id="lora_kb_4", doc_id="lora_2021", paper_short="LoRA", rank=4, text="C."),
    ]
    answer = (
        "RAG adds a non-parametric index [RAG, KB #1]. "
        "LoRA freezes base weights [LoRA, KB #2] and injects low-rank matrices [lora, kb#2] "
        "with zero latency [LoRA, #4]. "
        "Notice this mismatched cross-paper tag [RAG, KB #3] must not credit LoRA #3."
    )
    citations = _build_citations(contexts, answer_text=answer)
    assert [c["citation"] for c in citations] == [
        "[RAG, KB #1]",
        "[LoRA, KB #2]",
        "[LoRA, KB #3]",
        "[LoRA, KB #4]",
    ]
    assert [(c["used_in_answer"], c["mention_count"]) for c in citations] == [
        (True, 1),
        (True, 2),
        (False, 0),
        (True, 1),
    ]

    # Bare [#3] and multi-rank bracket [LoRA, KB #2, #4] also count cleanly
    answer_variants = "Merged [LoRA, KB #2, #4] and verified [#3]."
    citations_v = _build_citations(contexts, answer_text=answer_variants)
    assert [(c["used_in_answer"], c["mention_count"]) for c in citations_v] == [
        (False, 0),
        (True, 1),
        (True, 1),
        (True, 1),
    ]


def test_build_citations_legacy_bare_fallback_for_kb_and_pdf_pages() -> None:
    # 1. Cloud KB legacy bare [LoRA, KB] credits ONLY the highest-ranked LoRA chunk
    kb_contexts = [
        _kb_chunk(chunk_id="rag_kb_1", doc_id="rag_2020", paper_short="RAG", rank=1, text="RAG."),
        _kb_chunk(chunk_id="lora_kb_2", doc_id="lora_2021", paper_short="LoRA", rank=2, text="A."),
        _kb_chunk(chunk_id="lora_kb_3", doc_id="lora_2021", paper_short="LoRA", rank=3, text="B."),
    ]
    legacy_kb_answer = (
        "RAG uses dense retrieval [RAG, KB #1]. "
        "LoRA freezes weights [LoRA, KB] and merges BA into W0 [LoRA, KB]."
    )
    kb_cits = _build_citations(kb_contexts, answer_text=legacy_kb_answer)
    assert [(c["used_in_answer"], c["mention_count"]) for c in kb_cits] == [
        (True, 1),
        (True, 2),
        (False, 0),
    ]

    # 2. Local PDF legacy bare [LoRA, p.5] credits ONLY the matching page chunk
    pdf_contexts = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="lora_p02_c01",
                doc_id="lora_2021",
                paper_short="LoRA",
                title="LoRA",
                arxiv_id="2106.09685",
                page=2,
                section="1 Introduction",
                chunk_index=1,
                text="LoRA intro.",
            ),
            score=0.9,
            rank=1,
            retriever_name="local_hybrid",
        ),
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="lora_p05_c01",
                doc_id="lora_2021",
                paper_short="LoRA",
                title="LoRA",
                arxiv_id="2106.09685",
                page=5,
                section="4 Method",
                chunk_index=1,
                text="LoRA merge.",
            ),
            score=0.85,
            rank=2,
            retriever_name="local_hybrid",
        ),
    ]
    pdf_cits = _build_citations(pdf_contexts, answer_text="Zero latency [LoRA, p.5].")
    assert [c["citation"] for c in pdf_cits] == ["[LoRA, p. 2 #1]", "[LoRA, p. 5 #2]"]
    assert [(c["used_in_answer"], c["mention_count"]) for c in pdf_cits] == [
        (False, 0),
        (True, 1),
    ]


def test_prompts_and_mock_client_use_unique_indexed_citations() -> None:
    contexts = [
        _kb_chunk(
            chunk_id="rag_kb_1",
            doc_id="rag_2020",
            paper_short="RAG",
            rank=1,
            text="RAG combines parametric and non-parametric memory for knowledge updates.",
        ),
        _kb_chunk(
            chunk_id="lora_kb_2",
            doc_id="lora_2021",
            paper_short="LoRA",
            rank=2,
            text="LoRA freezes pretrained weights and adds trainable low-rank matrices.",
        ),
        _kb_chunk(
            chunk_id="lora_kb_3",
            doc_id="lora_2021",
            paper_short="LoRA",
            rank=3,
            text="LoRA merges BA into W0 so deployed inference adds zero extra latency.",
        ),
    ]
    fake_chat = _FakeChatModel(
        [
            AIMessage(content="RAG 热更新知识 [RAG, KB #1]，LoRA 推理零延迟 [LoRA, KB #3]。"),
            AIMessage(content="RAG updates knowledge [RAG, KB #1]; LoRA merges BA [LoRA, KB #3]."),
        ]
    )
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1",
        api_key="dummy-key",
        model="MiniMax-M3.1-Flash",
        client=fake_chat,
    )

    gen_zh = client.generate_answer("对比 RAG 和 LoRA", contexts, [], response_lang="zh")
    zh_sys, zh_user = fake_chat.calls[0][0][0].content, fake_chat.calls[0][0][1].content
    assert "[paper_short, KB #N]" in zh_sys
    assert "[paper_short, p. X #N]" in zh_sys
    assert "[RAG, KB #1]" in zh_user
    assert "[LoRA, KB #2]" in zh_user
    assert "[LoRA, KB #3]" in zh_user
    assert [(c["citation"], c["used_in_answer"], c["mention_count"]) for c in gen_zh.citations] == [
        ("[RAG, KB #1]", True, 1),
        ("[LoRA, KB #2]", False, 0),
        ("[LoRA, KB #3]", True, 1),
    ]

    gen_en = client.generate_answer("Compare RAG and LoRA", contexts, [], response_lang="en")
    en_sys, en_user = fake_chat.calls[1][0][0].content, fake_chat.calls[1][0][1].content
    assert "[paper_short, KB #N]" in en_sys
    assert "[paper_short, p. X #N]" in en_sys
    assert "[LoRA, KB #3]" in en_user
    assert [(c["used_in_answer"], c["mention_count"]) for c in gen_en.citations] == [
        (True, 1),
        (False, 0),
        (True, 1),
    ]

    # Offline DeterministicMockLLMClient also emits #N tags and marks used_in_answer=True
    mock_client = DeterministicMockLLMClient()
    mock_gen = mock_client.generate_answer("对比 RAG 和 LoRA", contexts, [])
    assert "[RAG, KB #1]" in mock_gen.answer
    assert "[LoRA, KB #2]" in mock_gen.answer
    assert all(c["used_in_answer"] is True and c["mention_count"] >= 1 for c in mock_gen.citations)


def test_english_user_preference_works_for_both_english_and_chinese_answers() -> None:
    """English JSON `user_preference` activates Alex formatting for both EN and ZH queries."""
    english_pref_json = (
        '{"context": "Standing preference for technical answers.", '
        '"preference": "Prefers all technical answers to start with a one-line conclusion, '
        "followed by at most 3 concise bullet points; each bullet point must cite the paper "
        'short name and page number (e.g., [RAG, p.2]) and explicitly highlight engineering '
        'costs and limitations.", "categories": ["communication", "response formatting"]}'
    )
    en_pref_memory = MemoryRecord(
        actor_id="researcher_alex",
        session_id="alex_pref_en_v1",
        strategy_type="user_preference",
        content=english_pref_json,
    )

    fake_chat = _FakeChatModel(
        [
            AIMessage(content="**One-line conclusion:** LoRA merges BA [LoRA, p. 5 #1]."),
            AIMessage(content="一句话结论：LoRA 合并低秩矩阵零延迟 [LoRA, p. 5 #1]。"),
        ]
    )
    client = OpenAICompatibleLLMClient(
        base_url="https://api.minimaxi.com/v1",
        api_key="dummy-minimax-key",
        model="MiniMax-M3.1-Flash",
        client=fake_chat,
    )

    # 1. English question + English user_preference
    gen_en = client.generate_answer(
        "How does LoRA keep inference latency unchanged?",
        _sample_context(),
        [en_pref_memory],
        response_lang="en",
    )
    assert gen_en.used_memory_preference is True
    en_user_prompt = fake_chat.calls[0][0][1].content
    assert _CJK_RE.search(en_user_prompt) is None
    assert "Formatting preference" in en_user_prompt
    assert "**One-line conclusion:**" in en_user_prompt
    assert "**Limitations:**" not in en_user_prompt
    assert "do not append a separate Limitations section" in en_user_prompt

    # 2. Chinese question + English user_preference
    gen_zh = client.generate_answer(
        "为什么 LoRA 推理阶段几乎没有额外延迟？",
        _sample_context(),
        [en_pref_memory],
        response_lang="zh",
    )
    assert gen_zh.used_memory_preference is True
    zh_sys_prompt = fake_chat.calls[1][0][0].content
    zh_user_prompt = fake_chat.calls[1][0][1].content
    assert "即使偏好记录以英文存储" in zh_sys_prompt
    assert "最终回答必须完全使用自然、专业的中文输出" in zh_sys_prompt
    assert "one-line conclusion" in zh_user_prompt
    assert "[格式执行要求]" in zh_user_prompt
    assert "一句话结论：" in zh_user_prompt

    # 3. DeterministicMockLLMClient also recognizes English user_preference in both languages
    mock_client = DeterministicMockLLMClient()
    mock_en = mock_client.generate_answer(
        "Why does LoRA add zero inference latency?",
        _sample_context(),
        [en_pref_memory],
        response_lang="en",
    )
    mock_zh = mock_client.generate_answer(
        "为什么 LoRA 推理零延迟？",
        _sample_context(),
        [en_pref_memory],
        response_lang="zh",
    )
    assert mock_en.used_memory_preference is True
    assert "One-line conclusion" in mock_en.answer
    assert mock_zh.used_memory_preference is True
    assert "一句话结论" in mock_zh.answer
