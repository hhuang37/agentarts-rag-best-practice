"""Offline integration tests for the 7-node LangGraph RAG workflow."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from agentarts_rag.eval.metrics import (
    check_alex_preference_format,
    check_citation_format,
    check_refusal,
)
from agentarts_rag.graph.workflow import RagWorkflow
from agentarts_rag.ingest.models import Chunk, RetrievedChunk
from agentarts_rag.llm.client import DeterministicMockLLMClient
from agentarts_rag.memory.base import ALEX_PREFERENCE_STATEMENT, InMemoryMockMemoryClient
from agentarts_rag.observability.tracing import TraceRecorder
from agentarts_rag.retrieval.embedder import DeterministicLocalEmbedder
from agentarts_rag.retrieval.local_hybrid import LocalHybridRetriever
from agentarts_rag.retrieval.reranker import LocalLexicalReranker


def _build_test_workflow(trace_dir: Path) -> tuple[RagWorkflow, LocalHybridRetriever]:
    chunks = [
        Chunk(
            chunk_id="transformer_2017_p06_c01",
            doc_id="transformer_2017",
            paper_short="Attention Is All You Need",
            title="Attention Is All You Need",
            arxiv_id="1706.03762",
            page=6,
            section="4 Why Self-Attention",
            chunk_index=1,
            text=(
                "Self-attention reduces sequential operations to O(1) and maximum "
                "path length to O(1) compared to recurrent RNN O(n)."
            ),
        ),
        Chunk(
            chunk_id="rag_2020_p01_c02",
            doc_id="rag_2020",
            paper_short="RAG",
            title="RAG",
            arxiv_id="2005.11401",
            page=1,
            section="1 Introduction",
            chunk_index=2,
            text=(
                "Hybrid models combine parametric memory with non-parametric "
                "retrieval memories so knowledge can be directly revised, "
                "expanded, and inspected."
            ),
        ),
        Chunk(
            chunk_id="lora_2021_p05_c01",
            doc_id="lora_2021",
            paper_short="LoRA",
            title="LoRA",
            arxiv_id="2106.09685",
            page=5,
            section="4.2 APPLYING LORA TO TRANSFORMER",
            chunk_index=1,
            text=(
                "LoRA freezes pretrained weights and reduces VRAM usage by up to "
                "2/3 while introducing zero inference latency when merged."
            ),
        ),
        Chunk(
            chunk_id="lora_2021_p10_c02",
            doc_id="lora_2021",
            paper_short="LoRA",
            title="LoRA",
            arxiv_id="2106.09685",
            page=10,
            section="7.2 WHAT IS THE OPTIMAL RANK r FOR LORA?",
            chunk_index=2,
            text=(
                "Table 6 shows a rank r = 1 or 4 suffices for adapting Wq and Wv, "
                "suggesting a very small intrinsic rank."
            ),
        ),
    ]
    retriever = LocalHybridRetriever(embedder=DeterministicLocalEmbedder(dimension=128))
    retriever.index(chunks)

    workflow = RagWorkflow(
        retriever=retriever,
        reranker=LocalLexicalReranker(),
        memory_client=InMemoryMockMemoryClient(),
        llm_client=DeterministicMockLLMClient(),
        trace_recorder=TraceRecorder(trace_dir=trace_dir),
        coarse_top_k=4,
        final_top_n=3,
    )
    return workflow, retriever


def test_langgraph_workflow_memory_isolation_citations_refusal_and_tracing(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    workflow, retriever = _build_test_workflow(trace_dir)
    try:
        # 1. Act 1: Alex sets preference in Session A
        res1 = workflow.invoke(
            f"{ALEX_PREFERENCE_STATEMENT}\nTransformer 自注意力机制相比 RNN 的优势是什么？",
            actor_id="researcher_alex",
            session_id="alex_session_a",
            thread_id="thread_alex_a",
            enable_rerank=True,
        )
        assert res1["evidence_status"] == "sufficient"
        assert check_citation_format(res1["answer"]) is True
        assert len(res1["citations"]) >= 1
        assert [s["name"] for s in res1["trace"]["spans"]] == [
            "recall_memory",
            "retrieve",
            "rerank",
            "grade_evidence",
            "generate_with_citations",
            "save_memory",
        ]

        # 2. Act 2: Alex opens brand-new Session B -> recalls preference across sessions
        res2 = workflow.invoke(
            "对比 RAG 和 LoRA 在企业私有知识场景的优缺点？",
            actor_id="researcher_alex",
            session_id="alex_session_b",
            thread_id="thread_alex_b",
            enable_rerank=True,
        )
        assert res2["evidence_status"] == "sufficient"
        assert len(res2["recalled_memories"]) >= 1
        assert check_alex_preference_format(res2["answer"]) is True

        # 3. Act 3: Sam asks the exact same question -> strictly isolated (no Alex memory)
        res3 = workflow.invoke(
            "对比 RAG 和 LoRA 在企业私有知识场景的优缺点？",
            actor_id="researcher_sam",
            session_id="sam_session_1",
            thread_id="thread_sam_1",
            enable_rerank=True,
        )
        assert res3["evidence_status"] == "sufficient"
        assert res3["recalled_memories"] == []
        assert check_citation_format(res3["answer"]) is True
        assert check_alex_preference_format(res3["answer"]) is False

        # 4. Act 4: Out-of-corpus query triggers safe_refuse branch
        res4 = workflow.invoke(
            "DeepSeek-R1 和 GPT-5 在 2026 年的推理单价与企业微调报价是多少？",
            actor_id="researcher_alex",
            session_id="alex_session_b",
            thread_id="thread_alex_b",
            enable_rerank=True,
        )
        assert res4["evidence_status"] == "insufficient"
        assert check_refusal(res4["evidence_status"], res4["answer"]) is True
        assert res4["citations"] == []
        assert [s["name"] for s in res4["trace"]["spans"]] == [
            "recall_memory",
            "retrieve",
            "rerank",
            "grade_evidence",
            "safe_refuse",
            "save_memory",
        ]

        # 5. Verify trace JSON persistence and OpenInference rerank attributes
        trace_file = trace_dir / f"trace_{res2['trace_id']}.json"
        assert trace_file.is_file()
        persisted = json.loads(trace_file.read_text(encoding="utf-8"))
        rerank_span = next(s for s in persisted["spans"] if s["name"] == "rerank")
        assert "reranker.input_chunk_ids" in rerank_span["attributes"]
        assert "reranker.output_chunk_ids" in rerank_span["attributes"]
    finally:
        retriever.close()


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_QUESTION = (
    "How does Self-Attention solve the long-range dependency problem compared to "
    "recurrent RNNs?"
)
_EN_REFUSAL_QUESTION = (
    "What are the 2026 commercial pricing plans for DeepSeek-R1 and GPT-5?"
)


def test_bilingual_workflow_english_auto_detect_memory_translation_and_safe_refuse(
    tmp_path: Path,
) -> None:
    trace_dir = tmp_path / "traces_bilingual"
    workflow, retriever = _build_test_workflow(trace_dir)
    try:
        # Seed Alex's Chinese-stored formatting preference into the in-memory memory client.
        workflow.memory_client.add_messages(
            actor_id="researcher_alex",
            session_id="alex_seed",
            messages=[{"role": "user", "content": ALEX_PREFERENCE_STATEMENT}],
        )

        # 1. Pure English query, no explicit lang -> auto English, English Alex structure, zero CJK.
        res_en = workflow.invoke(
            _EN_QUESTION,
            actor_id="researcher_alex",
            session_id="alex_en_session",
            thread_id="thread_alex_en",
            enable_rerank=True,
            skip_save_memory=True,
        )
        assert res_en["response_lang"] == "en"
        assert res_en["evidence_status"] == "sufficient"
        assert len(res_en["recalled_memories"]) >= 1
        assert _CJK_RE.search(res_en["answer"]) is None
        assert "One-line conclusion" in res_en["answer"]
        assert len(res_en["citations"]) >= 1

        # 2. English out-of-corpus query -> English safe_refuse with zero CJK.
        res_refuse = workflow.invoke(
            _EN_REFUSAL_QUESTION,
            actor_id="researcher_sam_clean",
            session_id="sam_clean_session",
            thread_id="thread_sam_clean",
            enable_rerank=True,
            skip_save_memory=True,
        )
        assert res_refuse["response_lang"] == "en"
        assert res_refuse["evidence_status"] == "insufficient"
        assert res_refuse["citations"] == []
        assert _CJK_RE.search(res_refuse["answer"]) is None
        assert "Safe Refusal" in res_refuse["answer"]
        assert "Unable to answer based on the current knowledge base" in res_refuse["answer"]
        assert "Attention Is All You Need" in res_refuse["answer"]
        assert "ReAct" in res_refuse["answer"]

        # 3. Chinese query with no explicit lang -> keeps Chinese response.
        res_zh = workflow.invoke(
            "对比 RAG 和 LoRA 在企业私有知识场景的优缺点？",
            actor_id="researcher_alex",
            session_id="alex_zh_session",
            thread_id="thread_alex_zh",
            enable_rerank=True,
            skip_save_memory=True,
        )
        assert res_zh["response_lang"] == "zh"
        assert res_zh["evidence_status"] == "sufficient"
        assert _CJK_RE.search(res_zh["answer"]) is not None
        assert check_alex_preference_format(res_zh["answer"]) is True

        # 4. Explicit lang override is honored over auto-detection.
        res_override = workflow.invoke(
            _EN_REFUSAL_QUESTION,
            actor_id="researcher_sam_clean",
            session_id="sam_override_session",
            thread_id="thread_sam_override",
            enable_rerank=True,
            skip_save_memory=True,
            lang="zh",
        )
        assert res_override["response_lang"] == "zh"
        assert res_override["evidence_status"] == "insufficient"
        assert "安全拒答" in res_override["answer"]
    finally:
        retriever.close()


class _CoverageRetriever:
    """Returns ReAct only for the full query; targeted per-paper queries return RAG/LoRA."""

    def __init__(self) -> None:
        self.queries: list[str] = []
        self._react = RetrievedChunk(
            chunk=Chunk(
                chunk_id="react_2022_p02_c01",
                doc_id="react_2022",
                paper_short="ReAct",
                title="ReAct",
                arxiv_id="2210.03629",
                page=2,
                section="2 ReAct",
                chunk_index=1,
                text="ReAct interleaves reasoning traces and actions with observations.",
            ),
            score=0.9,
            rank=1,
        )
        self._rag = RetrievedChunk(
            chunk=Chunk(
                chunk_id="rag_2020_p01_c01",
                doc_id="rag_2020",
                paper_short="RAG",
                title="RAG",
                arxiv_id="2005.11401",
                page=1,
                section="1 Introduction",
                chunk_index=1,
                text=(
                    "RAG combines parametric memory with non-parametric dense index "
                    "retrieval for proprietary knowledge."
                ),
            ),
            score=0.88,
            rank=1,
        )
        self._lora = RetrievedChunk(
            chunk=Chunk(
                chunk_id="lora_2021_p05_c01",
                doc_id="lora_2021",
                paper_short="LoRA",
                title="LoRA",
                arxiv_id="2106.09685",
                page=5,
                section="4 Method",
                chunk_index=1,
                text=(
                    "LoRA freezes pretrained weights and injects low-rank matrices, "
                    "reducing training and storage costs with zero inference latency."
                ),
            ),
            score=0.87,
            rank=1,
        )

    def index(self, chunks: object) -> None:
        _ = chunks

    def retrieve(
        self,
        query: str,
        top_k: int = 12,
        filters: dict[str, object] | None = None,
    ) -> list[RetrievedChunk]:
        _ = filters
        self.queries.append(query)
        if "Retrieval-Augmented Generation" in query:
            return [self._rag][:top_k]
        if "Low-Rank Adaptation" in query:
            return [self._lora][:top_k]
        return [self._react][:top_k]


def test_retrieve_node_supplements_missing_named_papers_for_english_comparison(
    tmp_path: Path,
) -> None:
    retriever = _CoverageRetriever()
    workflow = RagWorkflow(
        retriever=retriever,
        reranker=None,
        memory_client=InMemoryMockMemoryClient(),
        llm_client=DeterministicMockLLMClient(),
        trace_recorder=TraceRecorder(trace_dir=tmp_path / "traces_cov"),
        coarse_top_k=4,
        final_top_n=2,
    )
    res = workflow.invoke(
        "Compare RAG and LoRA for enterprise proprietary knowledge in production?",
        actor_id="researcher_sam_clean",
        session_id="cov_session",
        thread_id="cov_thread",
        enable_rerank=True,
        skip_save_memory=True,
    )
    assert res["response_lang"] == "en"
    assert res["evidence_status"] == "sufficient"
    assert res["selected_chunk_ids"] == ["rag_2020_p01_c01", "lora_2021_p05_c01"]
    assert len(retriever.queries) == 3
    assert "Retrieval-Augmented Generation" in retriever.queries[1]
    assert "Low-Rank Adaptation" in retriever.queries[2]


def test_workflow_propagates_llm_model_reasoning_effort_and_spans(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces_llm_controls"
    workflow, retriever = _build_test_workflow(trace_dir)
    try:
        res_flash = workflow.invoke(
            _EN_QUESTION,
            actor_id="researcher_sam_clean",
            session_id="s_flash_low",
            thread_id="t_flash_low",
            skip_save_memory=True,
            llm_model="MiniMax-M3.1-Flash",
            reasoning_effort="low",
        )
        res_m4 = workflow.invoke(
            _EN_QUESTION,
            actor_id="researcher_sam_clean",
            session_id="s_m4_high",
            thread_id="t_m4_high",
            skip_save_memory=True,
            llm_model="MiniMax-M4",
            reasoning_effort="high",
        )
        assert res_flash["llm_model"] == "MiniMax-M3.1-Flash"
        assert res_flash["reasoning_effort"] == "low"
        assert res_m4["llm_model"] == "MiniMax-M4"
        assert res_m4["reasoning_effort"] == "high"
        assert res_m4["reasoning_chars"] > res_flash["reasoning_chars"] > 0

        # Both LLM spans record model_name, reasoning_effort, and reasoning_chars
        m4_spans = {s["name"]: s["attributes"] for s in res_m4["trace"]["spans"]}
        grade_attrs = m4_spans["grade_evidence"]
        gen_attrs = m4_spans["generate_with_citations"]
        assert grade_attrs["llm.model_name"] == "MiniMax-M4"
        assert grade_attrs["llm.reasoning_effort"] == "high"
        assert grade_attrs["llm.reasoning_chars"] > 0
        assert gen_attrs["llm.model_name"] == "MiniMax-M4"
        assert gen_attrs["llm.reasoning_effort"] == "high"
        assert gen_attrs["llm.reasoning_chars"] > 0
        assert res_m4["reasoning_chars"] == (
            grade_attrs["llm.reasoning_chars"] + gen_attrs["llm.reasoning_chars"]
        )

        # Safe refusal path accumulates grade_evidence reasoning_chars only
        res_refuse = workflow.invoke(
            _EN_REFUSAL_QUESTION,
            actor_id="researcher_sam_clean",
            session_id="s_refuse_m4",
            thread_id="t_refuse_m4",
            skip_save_memory=True,
            llm_model="MiniMax-M4",
            reasoning_effort="high",
        )
        assert res_refuse["evidence_status"] == "insufficient"
        assert res_refuse["llm_model"] == "MiniMax-M4"
        assert res_refuse["reasoning_effort"] == "high"
        assert 0 < res_refuse["reasoning_chars"] < res_m4["reasoning_chars"]

        # Invalid overrides raise ValueError
        with pytest.raises(ValueError, match="Unsupported llm_model"):
            workflow.invoke(
                _EN_QUESTION,
                llm_model="MiniMax-M2.7",
                skip_save_memory=True,
            )
        with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
            workflow.invoke(
                _EN_QUESTION,
                reasoning_effort="none",
                skip_save_memory=True,
            )
    finally:
        retriever.close()


def test_safe_refuse_skips_save_memory_even_when_skip_flag_is_false(tmp_path: Path) -> None:
    """Insufficient-evidence refusals must NOT pollute long-term memory."""
    workflow, retriever = _build_test_workflow(tmp_path / "traces_refuse_skip")
    try:
        res = workflow.invoke(
            "按这 4 篇论文的实验数据，DeepSeek-R1 和 GPT-5 在 2026 年的推理单价是多少？",
            actor_id="researcher_alex",
            session_id="alex_refusal_session",
            thread_id="thread_refusal_skip",
            skip_save_memory=False,
        )
        assert res["evidence_status"] == "insufficient"
        assert workflow.memory_client.list_memories("researcher_alex") == []
        save_span = next(s for s in res["trace"]["spans"] if s["name"] == "save_memory")
        assert save_span["attributes"]["memory.saved_count"] == 0
        assert save_span["attributes"]["memory.skipped"] is True
        assert save_span["attributes"]["memory.skip_reason"] == "insufficient_evidence"
    finally:
        retriever.close()


def test_recall_memory_uses_bilingual_intent_query_for_english_user_preference(
    tmp_path: Path,
) -> None:
    """Both EN and ZH questions should directly hit English `user_preference` without fallback."""
    from agentarts_rag.memory.base import MemoryRecord

    class _SpyMemoryClient:
        def __init__(self) -> None:
            self.search_calls: list[dict[str, object]] = []
            self.add_calls: list[dict[str, object]] = []

        def add_messages(self, **kwargs: object) -> list[MemoryRecord]:
            self.add_calls.append(dict(kwargs))
            return []

        def search_memories(
            self,
            *,
            actor_id: str,
            query: str,
            session_id: str | None = None,
            strategy_type: str | None = None,
            top_k: int = 5,
        ) -> list[MemoryRecord]:
            self.search_calls.append(
                {
                    "actor_id": actor_id,
                    "query": query,
                    "session_id": session_id,
                    "strategy_type": strategy_type,
                    "top_k": top_k,
                }
            )
            if strategy_type == "user_preference":
                return [
                    MemoryRecord(
                        memory_id="pref_en_1",
                        actor_id=actor_id,
                        session_id="alex_pref_en_v1",
                        strategy_type="user_preference",
                        content=(
                            '{"preference": "Prefers all technical answers to start with a '
                            "one-line conclusion, followed by at most 3 concise bullet points; "
                            'cite paper short name and page number, highlight engineering costs '
                            'and limitations."}'
                        ),
                    )
                ]
            return []

    spy_memory = _SpyMemoryClient()
    workflow, retriever = _build_test_workflow(tmp_path / "traces_bilingual_recall")
    workflow.memory_client = spy_memory
    workflow._graph = workflow._compile_graph()
    try:
        res_zh = workflow.invoke(
            "对比 RAG 和 LoRA 在企业私有知识场景的优缺点？",
            actor_id="researcher_alex",
            session_id="alex_zh_cross",
            thread_id="thread_zh_cross",
            skip_save_memory=True,
        )
        assert res_zh["response_lang"] == "zh"
        assert res_zh["evidence_status"] == "sufficient"
        assert check_alex_preference_format(res_zh["answer"]) is True
        # Exactly 2 searches: user_preference (bilingual intent) + semantic (query); NO fallback!
        assert len(spy_memory.search_calls) == 2
        assert spy_memory.search_calls[0]["strategy_type"] == "user_preference"
        pref_query = str(spy_memory.search_calls[0]["query"]).lower()
        assert "one-line conclusion" in pref_query
        assert "一句话结论" in pref_query
        assert spy_memory.search_calls[1]["strategy_type"] == "semantic"
        recall_span = next(s for s in res_zh["trace"]["spans"] if s["name"] == "recall_memory")
        assert recall_span["attributes"]["memory.used_preference_fallback"] is False
        gen_span = next(
            s for s in res_zh["trace"]["spans"] if s["name"] == "generate_with_citations"
        )
        assert gen_span["attributes"]["llm.used_memory_preference"] is True
    finally:
        retriever.close()
