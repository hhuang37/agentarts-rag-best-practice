"""Unit and LangGraph integration tests for bilingual CN-to-EN retrieval query rewrite."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentarts_rag.config import Settings
from agentarts_rag.graph.workflow import RagWorkflow
from agentarts_rag.ingest.models import Chunk, RetrievedChunk
from agentarts_rag.llm.client import DeterministicMockLLMClient, EvidenceGrade, GeneratedAnswer
from agentarts_rag.memory.base import InMemoryMockMemoryClient, MemoryRecord
from agentarts_rag.observability.tracing import build_trace_recorder
from agentarts_rag.retrieval.query_rewrite import (
    QueryRewriteResult,
    rewrite_query_for_retrieval,
)

ACT1_QUERY = "Attention 机制是怎么解决循环网络长距离依赖问题的？"
ACT2_QUERY = (
    "企业想让大模型掌握自己的私有知识，从论文角度看 RAG 和 LoRA "
    "分别解决什么问题？落地时各有什么优缺点？"
)
ACT3_QUERY = ACT2_QUERY
ACT4_QUERY = (
    "按这 4 篇论文的实验数据，DeepSeek-R1 和 GPT-5 在 2026 年的"
    "推理单价与企业微调报价分别是多少？"
)
ACT5_QUERY = (
    "按我的偏好，用「一句话结论 + 3 条要点」总结 RAG、LoRA 和 ReAct "
    "在企业私有知识智能体里的分工。"
)


class _SpyRetriever:
    """Test double capturing the exact query passed to `retrieve()`."""

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.received_queries: list[str] = []

    def index(self, chunks: Sequence[Chunk]) -> None:
        _ = chunks

    def retrieve(
        self,
        query: str,
        top_k: int = 12,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        _ = filters
        self.received_queries.append(query)
        return self._chunks[:top_k]


class _SpyLLMClient(DeterministicMockLLMClient):
    """Records exact queries seen by `grade_evidence()` and `generate_answer()`."""

    def __init__(self) -> None:
        super().__init__()
        self.graded_queries: list[str] = []
        self.generated_queries: list[str] = []

    def grade_evidence(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
    ) -> EvidenceGrade:
        self.graded_queries.append(query)
        return super().grade_evidence(query, contexts)

    def generate_answer(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
        memories: Sequence[MemoryRecord],
    ) -> GeneratedAnswer:
        self.generated_queries.append(query)
        return super().generate_answer(query, contexts, memories)


class _SpyMemoryClient(InMemoryMockMemoryClient):
    """Records queries searched and user messages saved to verify no rewrite leakage."""

    def __init__(self) -> None:
        super().__init__()
        self.searched_queries: list[str] = []
        self.saved_user_messages: list[str] = []

    def search_memories(
        self,
        *,
        actor_id: str,
        query: str,
        session_id: str | None = None,
        strategy_type: str | None = None,
        top_k: int = 5,
    ) -> list[MemoryRecord]:
        self.searched_queries.append(query)
        return super().search_memories(
            actor_id=actor_id,
            query=query,
            session_id=session_id,
            strategy_type=strategy_type,
            top_k=top_k,
        )

    def add_messages(
        self,
        *,
        actor_id: str,
        session_id: str,
        messages: Sequence[dict[str, str]],
        metadata: dict[str, Any] | None = None,
    ) -> list[MemoryRecord]:
        for msg in messages:
            if msg.get("role") == "user":
                self.saved_user_messages.append(msg.get("content", ""))
        return super().add_messages(
            actor_id=actor_id,
            session_id=session_id,
            messages=messages,
            metadata=metadata,
        )


def _sample_attention_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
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
                "path length between long-range dependencies to O(1) compared to recurrent RNN."
            ),
        ),
        score=0.95,
        rank=1,
        retriever_name="spy",
    )


def test_act1_query_expands_recurrent_and_long_range_path_length_terms() -> None:
    res = rewrite_query_for_retrieval(ACT1_QUERY)
    assert isinstance(res, QueryRewriteResult)
    assert res.original_query == ACT1_QUERY
    assert res.rewritten is True
    assert res.rewritten_query.startswith("自注意力机制是怎么解决循环网络长距离依赖问题的？")
    for expected in (
        "recurrent",
        "RNN",
        "long-range dependencies",
        "path length",
        "O(1)",
    ):
        assert expected in res.added_terms
        assert expected in res.rewritten_query


def test_self_attention_architecture_query_expands_sdpa_and_multi_head() -> None:
    query = "Transformer 中的自注意力机制和多头注意力是如何计算的？"
    res = rewrite_query_for_retrieval(query)
    assert res.rewritten is True
    for expected in ("Self-Attention", "scaled dot-product", "multi-head"):
        assert expected in res.added_terms
        assert expected in res.rewritten_query


def test_act2_and_act3_queries_expand_without_duplicating_present_terms() -> None:
    for query in (ACT2_QUERY, ACT3_QUERY):
        res = rewrite_query_for_retrieval(query)
        assert res.rewritten is True
        assert res.original_query == query
        # RAG and LoRA are already present in the Chinese query -> must NOT be duplicated
        assert "RAG" not in res.added_terms
        assert "LoRA" not in res.added_terms
        for expected in (
            "non-parametric memory",
            "dense vector index",
            "low-rank adaptation",
            "merge weights",
            "no additional inference latency",
        ):
            assert expected in res.added_terms


def test_act5_query_expands_rag_lora_and_react_without_duplicates() -> None:
    res = rewrite_query_for_retrieval(ACT5_QUERY)
    assert res.rewritten is True
    for already_present in ("RAG", "LoRA", "ReAct"):
        assert already_present not in res.added_terms
    for expected in (
        "non-parametric memory",
        "dense vector index",
        "low-rank adaptation",
        "merge weights",
        "no additional inference latency",
        "Thought",
        "Action",
        "Observation",
        "hallucination",
        "grounding",
    ):
        assert expected in res.added_terms


@pytest.mark.parametrize(
    "query",
    [
        ACT4_QUERY,
        "DeepSeek-R1 / GPT-5 2026 pricing",
        "DeepSeek-R1 在 2026 年的微调报价和 SLA 赔付比例是多少？",
        (
            "论文里的实验数据显示，微软 GraphRAG 在 HotpotQA 上的 F1 分数"
            "比传统向量检索高了多少个百分点？"
        ),
        "我们公司内部部署的华为云 AgentArts 记忆库默认最大并发 QPS 和 SLA 赔付比例是多少？",
        "请问企业版 API 的单价和配额费用怎么计费？",
    ],
)
def test_out_of_corpus_commercial_queries_are_never_polluted(query: str) -> None:
    res = rewrite_query_for_retrieval(query)
    assert res.rewritten is False
    assert res.rewritten_query == query
    assert res.added_terms == ()


@pytest.mark.parametrize(
    "query",
    [
        "How does Self-Attention solve long-range dependencies compared to RNN?",
        "Compare RAG non-parametric memory and LoRA low-rank adaptation.",
        "What is the Thought-Action-Observation loop in ReAct?",
        "",
        "   ",
    ],
)
def test_pure_english_and_empty_queries_pass_through(query: str) -> None:
    res = rewrite_query_for_retrieval(query)
    assert res.rewritten is False
    assert res.rewritten_query == query
    assert res.added_terms == ()


def test_react_cycle_does_not_trigger_rnn_and_rag_hallucination_does_not_trigger_react() -> None:
    react_res = rewrite_query_for_retrieval("ReAct 的思考—行动—观察循环如何降低大模型幻觉？")
    assert react_res.rewritten is True
    assert "Thought" in react_res.added_terms
    assert "hallucination" in react_res.added_terms
    assert "recurrent" not in react_res.added_terms
    assert "RNN" not in react_res.added_terms

    rag_res = rewrite_query_for_retrieval("RAG 如何把参数记忆与非参数知识索引结合起来减少幻觉？")
    assert rag_res.rewritten is True
    assert "non-parametric memory" in rag_res.added_terms
    assert "hallucination" in rag_res.added_terms
    assert "ReAct" not in rag_res.added_terms
    assert "Thought" not in rag_res.added_terms


def test_already_present_terms_are_skipped_case_insensitively() -> None:
    query = "ReAct 的 Thought-Action-Observation 交替机制如何减少 hallucination？"
    res = rewrite_query_for_retrieval(query)
    assert res.rewritten is True
    assert res.added_terms == ("grounding",)


def test_toggle_disabled_returns_original_query() -> None:
    res = rewrite_query_for_retrieval(ACT1_QUERY, enabled=False)
    assert res.rewritten is False
    assert res.rewritten_query == ACT1_QUERY
    assert res.added_terms == ()


def test_query_rewrite_is_sub_millisecond_deterministic() -> None:
    t0 = time.perf_counter()
    for _ in range(100):
        res = rewrite_query_for_retrieval(ACT1_QUERY)
        assert res.rewritten is True
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0


def test_settings_enable_query_rewrite_default_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ENABLE_QUERY_REWRITE", raising=False)
    monkeypatch.delenv("FINAL_TOP_N", raising=False)
    default_cfg = Settings(_env_file=None)
    assert default_cfg.enable_query_rewrite is True
    assert default_cfg.final_top_n == 4

    monkeypatch.setenv("ENABLE_QUERY_REWRITE", "false")
    disabled_cfg = Settings(_env_file=None)
    assert disabled_cfg.enable_query_rewrite is False


def test_retrieve_node_rewrites_query_records_otel_attrs_and_preserves_original_query() -> None:
    exporter = InMemorySpanExporter()
    settings = Settings(_env_file=None, otel_service_name="agentarts-rag-rewrite-test")
    recorder = build_trace_recorder(settings, span_exporter=exporter)

    spy_retriever = _SpyRetriever([_sample_attention_chunk()])
    spy_llm = _SpyLLMClient()
    spy_memory = _SpyMemoryClient()

    workflow = RagWorkflow(
        retriever=spy_retriever,
        memory_client=spy_memory,
        llm_client=spy_llm,
        trace_recorder=recorder,
        coarse_top_k=4,
        final_top_n=4,
        enable_query_rewrite=True,
    )

    try:
        res_act1 = workflow.invoke(
            ACT1_QUERY,
            actor_id="researcher_alex",
            session_id="alex_rewrite_1",
            thread_id="thread_rewrite_1",
            enable_rerank=False,
        )
        res_act4 = workflow.invoke(
            ACT4_QUERY,
            actor_id="researcher_alex",
            session_id="alex_rewrite_4",
            thread_id="thread_rewrite_4",
            enable_rerank=False,
            skip_save_memory=True,
        )
    finally:
        recorder.shutdown()

    # 1. Retriever received rewritten query for Act 1, untouched query for Act 4
    assert len(spy_retriever.received_queries) == 2
    assert "long-range dependencies" in spy_retriever.received_queries[0]
    assert "path length" in spy_retriever.received_queries[0]
    assert "recurrent" in spy_retriever.received_queries[0]
    assert spy_retriever.received_queries[1] == ACT4_QUERY

    # 2. LLM grading, LLM generation, and Memory ALL kept the original unmodified query
    assert spy_llm.graded_queries == [ACT1_QUERY, ACT4_QUERY]
    assert spy_llm.generated_queries == [ACT1_QUERY]
    assert spy_memory.saved_user_messages == [ACT1_QUERY]
    assert ACT1_QUERY in spy_memory.searched_queries
    assert all("path length" not in q for q in spy_memory.searched_queries)

    # 3. Act 1 succeeded and Act 4 stayed strictly refused
    assert res_act1["evidence_status"] == "sufficient"
    assert res_act4["evidence_status"] == "insufficient"

    # 4. OTel spans carry exact retrieval rewrite attributes
    spans = exporter.get_finished_spans()
    act1_retrieve_span = next(
        s
        for s in spans
        if s.name == "retrieve" and f"{s.context.trace_id:032x}" == res_act1["trace_id"]
    )
    assert act1_retrieve_span.attributes["retrieval.original_query"] == ACT1_QUERY
    assert act1_retrieve_span.attributes["retrieval.rewritten_query"] == (
        spy_retriever.received_queries[0]
    )
    assert act1_retrieve_span.attributes["retrieval.query_rewritten"] is True
    added_terms_attr = list(act1_retrieve_span.attributes["retrieval.added_terms"])
    assert "path length" in added_terms_attr
    assert "recurrent" in added_terms_attr

    act4_retrieve_span = next(
        s
        for s in spans
        if s.name == "retrieve" and f"{s.context.trace_id:032x}" == res_act4["trace_id"]
    )
    assert act4_retrieve_span.attributes["retrieval.original_query"] == ACT4_QUERY
    assert act4_retrieve_span.attributes["retrieval.rewritten_query"] == ACT4_QUERY
    assert act4_retrieve_span.attributes["retrieval.query_rewritten"] is False
    assert list(act4_retrieve_span.attributes["retrieval.added_terms"]) == []


def test_retrieve_node_respects_enable_query_rewrite_false() -> None:
    exporter = InMemorySpanExporter()
    settings = Settings(_env_file=None, otel_service_name="agentarts-rag-rewrite-off-test")
    recorder = build_trace_recorder(settings, span_exporter=exporter)

    spy_retriever = _SpyRetriever([_sample_attention_chunk()])
    workflow = RagWorkflow(
        retriever=spy_retriever,
        memory_client=InMemoryMockMemoryClient(),
        llm_client=DeterministicMockLLMClient(),
        trace_recorder=recorder,
        coarse_top_k=4,
        final_top_n=4,
        enable_query_rewrite=False,
    )

    try:
        res = workflow.invoke(
            ACT1_QUERY,
            actor_id="researcher_alex",
            session_id="alex_rewrite_off",
            thread_id="thread_rewrite_off",
            enable_rerank=False,
            skip_save_memory=True,
        )
    finally:
        recorder.shutdown()

    assert spy_retriever.received_queries == [ACT1_QUERY]
    spans = exporter.get_finished_spans()
    retrieve_span = next(
        s
        for s in spans
        if s.name == "retrieve" and f"{s.context.trace_id:032x}" == res["trace_id"]
    )
    assert retrieve_span.attributes["retrieval.original_query"] == ACT1_QUERY
    assert retrieve_span.attributes["retrieval.rewritten_query"] == ACT1_QUERY
    assert retrieve_span.attributes["retrieval.query_rewritten"] is False
    assert list(retrieve_span.attributes["retrieval.added_terms"]) == []
