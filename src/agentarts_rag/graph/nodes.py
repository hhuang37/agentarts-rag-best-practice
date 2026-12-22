"""Seven explicit LangGraph node implementations with OpenInference + OTel trace recording."""

from __future__ import annotations

import inspect
import logging
import time
from collections.abc import Callable
from typing import Any

from agentarts_rag.graph.state import RagAgentState
from agentarts_rag.ingest.models import CORE_PAPERS, PAPER_BY_DOC_ID, RetrievedChunk
from agentarts_rag.llm.client import BaseLLMClient, resolve_response_language
from agentarts_rag.memory.base import BaseMemoryClient, MemoryRecord
from agentarts_rag.observability.tracing import TraceRecorder, build_retrieval_attributes
from agentarts_rag.retrieval.base import BaseReranker, BaseRetriever, NoOpReranker
from agentarts_rag.retrieval.query_rewrite import (
    QueryRewriteResult,
    rewrite_query_for_retrieval,
)
from agentarts_rag.retrieval.tokenizer import detect_mentioned_papers

logger = logging.getLogger(__name__)

NodeFn = Callable[[RagAgentState], dict[str, Any]]

_PREFERENCE_INTENT_QUERY = (
    "user answer format preference output style one-line conclusion "
    "bullet points citations engineering cost limitations "
    "用户回答格式偏好 输出风格 一句话结论 要点 工程成本 局限"
)
_FALLBACK_PREFERENCE_KEYWORDS: tuple[str, ...] = (
    "偏好",
    "一句话结论",
    "不超过3条要点",
    "≤3",
    "输出格式",
    "回答格式",
    "要求：",
    "one-line conclusion",
    "at most 3",
    "bullet point",
    "engineering cost",
    "limitation",
    "preference",
)


def _accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    """Return True when `fn` accepts the optional keyword argument `kwarg_name`."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in signature.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _accepts_response_lang(fn: Any) -> bool:
    """Return True when an LLM client method accepts the optional `response_lang` kwarg."""
    return _accepts_kwarg(fn, "response_lang")


def _serialize_candidates(items: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [item.model_dump() for item in items]


def _deserialize_candidates(raw_items: list[dict[str, Any]]) -> list[RetrievedChunk]:
    return [RetrievedChunk.model_validate(item) for item in raw_items]


def _deserialize_memories(raw_items: list[dict[str, Any]]) -> list[MemoryRecord]:
    return [MemoryRecord.model_validate(item) for item in raw_items]


def _common_state_attrs(state: RagAgentState, *, span_kind: str) -> dict[str, Any]:
    return {
        "openinference.span.kind": span_kind,
        "actor_id": state.get("actor_id", "default"),
        "session_id": state.get("session_id", ""),
        "enable_rerank": bool(state.get("enable_rerank", True)),
    }


def _apply_token_usage_attrs(attrs: dict[str, Any], token_usage: dict[str, int]) -> None:
    if "prompt_tokens" in token_usage:
        attrs["llm.token_count.prompt"] = token_usage["prompt_tokens"]
    if "completion_tokens" in token_usage:
        attrs["llm.token_count.completion"] = token_usage["completion_tokens"]
    if "total_tokens" in token_usage:
        attrs["llm.token_count.total"] = token_usage["total_tokens"]


def build_graph_nodes(
    *,
    retriever: BaseRetriever,
    reranker: BaseReranker,
    memory_client: BaseMemoryClient,
    llm_client: BaseLLMClient,
    trace_recorder: TraceRecorder,
    coarse_top_k: int = 12,
    final_top_n: int = 4,
    enable_query_rewrite: bool = True,
) -> dict[str, NodeFn]:
    """Instantiate the 7 explicit LangGraph node callables bound to injected components."""
    noop_reranker = NoOpReranker()

    def recall_memory(state: RagAgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        actor_id = state.get("actor_id", "default")
        query = state["query"]
        trace_id = state.get("trace_id", "")

        with trace_recorder.node_span(
            trace_id,
            "recall_memory",
            initial_attributes=_common_state_attrs(state, span_kind="RETRIEVER"),
        ) as attrs:
            # Intentionally leave session_id=None for cross-session long-term memory recall.
            # Use a bilingual preference-intent query so both EN and ZH questions reliably hit
            # `user_preference` records regardless of the technical query wording or language.
            used_preference_fallback = False
            pref_memories = memory_client.search_memories(
                actor_id=actor_id,
                query=_PREFERENCE_INTENT_QUERY,
                session_id=None,
                strategy_type="user_preference",
                top_k=3,
            )
            if not pref_memories:
                # Some AgentArts Memory spaces store user preferences inside semantic/summary
                # records rather than a dedicated `user_preference` strategy; run a targeted
                # preference-intent probe so formatting rules are not crowded out by topic Q&As.
                used_preference_fallback = True
                fallback_prefs = memory_client.search_memories(
                    actor_id=actor_id,
                    query=_PREFERENCE_INTENT_QUERY,
                    session_id=None,
                    strategy_type="semantic",
                    top_k=2,
                )
                pref_memories = [
                    rec
                    for rec in fallback_prefs
                    if any(
                        kw in rec.content or kw in rec.content.lower()
                        for kw in _FALLBACK_PREFERENCE_KEYWORDS
                    )
                ]
            semantic_memories = memory_client.search_memories(
                actor_id=actor_id,
                query=query,
                session_id=None,
                strategy_type="semantic",
                top_k=3,
            )

            merged: list[MemoryRecord] = []
            seen_ids: set[str] = set()
            for rec in [*pref_memories, *semantic_memories]:
                if rec.memory_id not in seen_ids:
                    seen_ids.add(rec.memory_id)
                    merged.append(rec)

            recalled_dicts = [rec.model_dump() for rec in merged]
            attrs["memory.recalled_count"] = len(recalled_dicts)
            attrs["memory.strategies"] = sorted({rec.strategy_type for rec in merged})
            attrs["memory.used_preference_fallback"] = used_preference_fallback

        timings = dict(state.get("node_timings", {}))
        timings["recall_memory"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "recalled_memories": recalled_dicts,
            "node_timings": timings,
        }

    def retrieve(state: RagAgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["query"]
        precomputed = state.get("coarse_candidates")
        trace_id = state.get("trace_id", "")

        with trace_recorder.node_span(
            trace_id,
            "retrieve",
            initial_attributes=_common_state_attrs(state, span_kind="RETRIEVER"),
        ) as attrs:
            if precomputed:
                candidates = _deserialize_candidates(precomputed)
                reused = True
                rewrite_result = QueryRewriteResult(
                    original_query=query,
                    rewritten_query=query,
                    rewritten=False,
                    added_terms=(),
                )
            else:
                rewrite_result = rewrite_query_for_retrieval(
                    query,
                    enabled=enable_query_rewrite,
                )
                filters: dict[str, Any] = {}
                if state.get("session_id"):
                    filters["session_id"] = state["session_id"]
                if trace_id:
                    filters["trace_id"] = trace_id
                candidates = retriever.retrieve(
                    rewrite_result.rewritten_query,
                    top_k=coarse_top_k,
                    filters=filters or None,
                )
                reused = False

                # Coverage safeguard for multi-paper comparison queries: when the coarse
                # retrieval misses a paper explicitly named in the query (observed with long
                # English natural-language queries on cloud KB), run a targeted per-paper
                # retrieval and place one representative per named paper up front so the
                # downstream top-N cutoff cannot drop an asked-for paper.
                mentioned = detect_mentioned_papers(query)
                if mentioned:
                    present = {item.chunk.doc_id for item in candidates}
                    missing = [doc_id for doc_id in mentioned if doc_id not in present]
                    supplemental_by_doc: dict[str, RetrievedChunk] = {}
                    targeted_docs = mentioned if missing else []
                    for doc_id in targeted_docs:
                        paper = PAPER_BY_DOC_ID.get(doc_id)
                        if paper is None:
                            continue
                        try:
                            extra = retriever.retrieve(
                                f"{paper.title} {paper.paper_short}",
                                top_k=max(4, min(coarse_top_k, 8)),
                                filters=filters or None,
                            )
                        except Exception:  # noqa: BLE001 - supplemental retrieval is best-effort
                            continue
                        match = next(
                            (item for item in extra if item.chunk.doc_id == doc_id),
                            None,
                        )
                        if match is not None:
                            supplemental_by_doc[doc_id] = match
                    if supplemental_by_doc:
                        balanced: list[RetrievedChunk] = []
                        seen_chunk_ids: set[str] = set()
                        for doc_id in mentioned:
                            representative = supplemental_by_doc.get(doc_id)
                            if representative is None:
                                representative = next(
                                    (
                                        item
                                        for item in candidates
                                        if item.chunk.doc_id == doc_id
                                    ),
                                    None,
                                )
                            if (
                                representative is not None
                                and representative.chunk.chunk_id not in seen_chunk_ids
                            ):
                                balanced.append(representative)
                                seen_chunk_ids.add(representative.chunk.chunk_id)
                        for item in candidates:
                            if item.chunk.chunk_id not in seen_chunk_ids:
                                balanced.append(item)
                                seen_chunk_ids.add(item.chunk.chunk_id)
                        candidates = balanced

            attrs.update(build_retrieval_attributes(candidates, prefix="retrieval.documents"))
            attrs["retrieval.coarse_top_k"] = coarse_top_k
            attrs["retrieval.reused_candidates"] = reused
            attrs["retrieval.retriever_class"] = type(retriever).__name__
            attrs["retrieval.original_query"] = rewrite_result.original_query
            attrs["retrieval.rewritten_query"] = rewrite_result.rewritten_query
            attrs["retrieval.query_rewritten"] = rewrite_result.rewritten
            attrs["retrieval.added_terms"] = list(rewrite_result.added_terms)

        timings = dict(state.get("node_timings", {}))
        timings["retrieve"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "coarse_candidates": _serialize_candidates(candidates),
            "node_timings": timings,
        }

    def rerank(state: RagAgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["query"]
        enable_rerank = bool(state.get("enable_rerank", True))
        coarse = _deserialize_candidates(state.get("coarse_candidates", []))
        trace_id = state.get("trace_id", "")

        with trace_recorder.node_span(
            trace_id,
            "rerank",
            initial_attributes=_common_state_attrs(state, span_kind="RERANKER"),
        ) as attrs:
            active_reranker = reranker if enable_rerank else noop_reranker
            selected = active_reranker.rerank(query, coarse, top_n=final_top_n)

            attrs.update(build_retrieval_attributes(selected, prefix="rerank.documents"))
            attrs["reranker.class"] = type(active_reranker).__name__
            attrs["reranker.input_chunk_ids"] = [item.chunk.chunk_id for item in coarse]
            attrs["reranker.output_chunk_ids"] = [item.chunk.chunk_id for item in selected]

        timings = dict(state.get("node_timings", {}))
        timings["rerank"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "selected_contexts": _serialize_candidates(selected),
            "node_timings": timings,
        }

    def grade_evidence(state: RagAgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["query"]
        selected = _deserialize_candidates(state.get("selected_contexts", []))
        trace_id = state.get("trace_id", "")
        response_lang = resolve_response_language(query, state.get("response_lang"))
        requested_model = state.get("llm_model") or None
        requested_effort = state.get("reasoning_effort") or None

        with trace_recorder.node_span(
            trace_id,
            "grade_evidence",
            initial_attributes=_common_state_attrs(state, span_kind="LLM"),
        ) as attrs:
            llm_kwargs: dict[str, Any] = {}
            default_client_model = getattr(llm_client, "model", None)
            if _accepts_kwarg(llm_client.grade_evidence, "response_lang"):
                llm_kwargs["response_lang"] = response_lang
            if (
                requested_model
                and requested_model != default_client_model
                and _accepts_kwarg(llm_client.grade_evidence, "model_name")
            ):
                llm_kwargs["model_name"] = requested_model
            if requested_effort and _accepts_kwarg(
                llm_client.grade_evidence, "reasoning_effort"
            ):
                llm_kwargs["reasoning_effort"] = requested_effort
            grade = llm_client.grade_evidence(query, selected, **llm_kwargs)
            model_name = grade.model_name or requested_model or str(
                getattr(llm_client, "model", type(llm_client).__name__)
            )
            effort_used = getattr(grade, "reasoning_effort", "") or (requested_effort or "")
            grade_reasoning_chars = max(0, int(getattr(grade, "reasoning_chars", 0) or 0))
            attrs["llm.model_name"] = model_name
            attrs["llm.reasoning_effort"] = effort_used
            attrs["llm.reasoning_chars"] = grade_reasoning_chars
            _apply_token_usage_attrs(attrs, grade.token_usage)
            attrs["evidence.status"] = grade.status
            attrs["evidence.reason"] = grade.reason
            attrs["evidence.confidence"] = grade.confidence
            attrs["evidence.context_count"] = len(selected)

        timings = dict(state.get("node_timings", {}))
        timings["grade_evidence"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "evidence_status": grade.status,
            "evidence_reason": grade.reason,
            "llm_model": model_name,
            "reasoning_effort": effort_used,
            "reasoning_chars": grade_reasoning_chars,
            "node_timings": timings,
        }

    def generate_with_citations(state: RagAgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["query"]
        selected = _deserialize_candidates(state.get("selected_contexts", []))
        memories = _deserialize_memories(state.get("recalled_memories", []))
        trace_id = state.get("trace_id", "")
        response_lang = resolve_response_language(query, state.get("response_lang"))
        requested_model = state.get("llm_model") or None
        requested_effort = state.get("reasoning_effort") or None

        with trace_recorder.node_span(
            trace_id,
            "generate_with_citations",
            initial_attributes=_common_state_attrs(state, span_kind="LLM"),
        ) as attrs:
            llm_kwargs: dict[str, Any] = {}
            default_client_model = getattr(llm_client, "model", None)
            if _accepts_kwarg(llm_client.generate_answer, "response_lang"):
                llm_kwargs["response_lang"] = response_lang
            if (
                requested_model
                and requested_model != default_client_model
                and _accepts_kwarg(llm_client.generate_answer, "model_name")
            ):
                llm_kwargs["model_name"] = requested_model
            if requested_effort and _accepts_kwarg(
                llm_client.generate_answer, "reasoning_effort"
            ):
                llm_kwargs["reasoning_effort"] = requested_effort
            generated = llm_client.generate_answer(query, selected, memories, **llm_kwargs)
            model_name = generated.model_name or requested_model or str(
                getattr(llm_client, "model", type(llm_client).__name__)
            )
            effort_used = getattr(generated, "reasoning_effort", "") or (requested_effort or "")
            gen_reasoning_chars = max(0, int(getattr(generated, "reasoning_chars", 0) or 0))
            attrs["llm.model_name"] = model_name
            attrs["llm.reasoning_effort"] = effort_used
            attrs["llm.reasoning_chars"] = gen_reasoning_chars
            _apply_token_usage_attrs(attrs, generated.token_usage)
            attrs["llm.class"] = type(llm_client).__name__
            attrs["llm.citation_count"] = len(generated.citations)
            attrs["llm.used_memory_preference"] = generated.used_memory_preference

        timings = dict(state.get("node_timings", {}))
        timings["generate_with_citations"] = round((time.perf_counter() - t0) * 1000.0, 3)
        prior_reasoning_chars = max(0, int(state.get("reasoning_chars", 0) or 0))
        return {
            "answer": generated.answer,
            "citations": generated.citations,
            "llm_model": model_name,
            "reasoning_effort": effort_used,
            "reasoning_chars": prior_reasoning_chars + gen_reasoning_chars,
            "node_timings": timings,
        }

    def safe_refuse(state: RagAgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        response_lang = resolve_response_language(
            state.get("query", ""),
            state.get("response_lang") or state.get("lang"),
        )
        trace_id = state.get("trace_id", "")

        with trace_recorder.node_span(
            trace_id,
            "safe_refuse",
            initial_attributes=_common_state_attrs(state, span_kind="GUARDRAIL"),
        ) as attrs:
            if response_lang == "en":
                reason = state.get("evidence_reason") or (
                    "The retrieved paper excerpts are insufficient to support a rigorous answer."
                )
                covered_papers = ", ".join(paper.paper_short for paper in CORE_PAPERS)
                refusal_answer = (
                    "Unable to answer based on the current knowledge base "
                    f"(Safe Refusal): {reason}\n"
                    "The current knowledge base only covers 4 public classic AI papers: "
                    f"{covered_papers}. To prevent fabricated facts or numbers, the system "
                    "refuses to generate unsupported conclusions; for commercial pricing, "
                    "external paper metrics, or cloud quotas/SLAs, please refer to the "
                    "official documentation."
                )
            else:
                reason = state.get("evidence_reason") or "当前检索到的论文片段不足以支撑严谨作答。"
                covered_papers = "、".join(f"《{paper.paper_short}》" for paper in CORE_PAPERS)
                refusal_answer = (
                    f"无法基于当前知识库回答该问题（安全拒答）：{reason}\n"
                    f"当前知识库仅覆盖 4 篇公开 AI 经典论文：{covered_papers}。"
                    "为避免编造事实或虚假数字，系统拒绝生成无依据的结论；"
                    "如需商业报价、外部论文指标或云服务配额/SLA，请查阅对应官方文档。"
                )
            attrs["refusal.triggered"] = True
            attrs["refusal.reason"] = reason

        timings = dict(state.get("node_timings", {}))
        timings["safe_refuse"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "answer": refusal_answer,
            "evidence_reason": reason,
            "citations": [],
            "node_timings": timings,
        }

    def save_memory(state: RagAgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        skip = bool(state.get("skip_save_memory", False))
        evidence_insufficient = state.get("evidence_status") == "insufficient"
        actor_id = state.get("actor_id", "default")
        session_id = state.get("session_id", "default")
        trace_id = state.get("trace_id", "")
        saved_count = 0

        if skip:
            skip_reason = "skip_save_memory"
        elif evidence_insufficient:
            skip_reason = "insufficient_evidence"
        elif not actor_id or actor_id == "default":
            skip_reason = "default_actor"
        else:
            skip_reason = ""
        should_skip = bool(skip_reason)

        with trace_recorder.node_span(
            trace_id,
            "save_memory",
            initial_attributes=_common_state_attrs(state, span_kind="CHAIN"),
        ) as attrs:
            if not should_skip:
                saved = memory_client.add_messages(
                    actor_id=actor_id,
                    session_id=session_id,
                    messages=[
                        {"role": "user", "content": state["query"]},
                        {"role": "assistant", "content": state.get("answer", "")},
                    ],
                    metadata={"trace_id": trace_id},
                )
                saved_count = len(saved)
            elif evidence_insufficient:
                logger.info(
                    "Skipping save_memory for actor_id=%s session_id=%s "
                    "(evidence_status=insufficient; safe refusal not persisted).",
                    actor_id,
                    session_id,
                )

            attrs["memory.saved_count"] = saved_count
            attrs["memory.skipped"] = should_skip
            if skip_reason:
                attrs["memory.skip_reason"] = skip_reason

        timings = dict(state.get("node_timings", {}))
        timings["save_memory"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "node_timings": timings,
        }

    return {
        "recall_memory": recall_memory,
        "retrieve": retrieve,
        "rerank": rerank,
        "grade_evidence": grade_evidence,
        "generate_with_citations": generate_with_citations,
        "safe_refuse": safe_refuse,
        "save_memory": save_memory,
    }
