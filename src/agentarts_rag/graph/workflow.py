"""Explicit LangGraph StateGraph assembly with MemorySaver checkpointing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agentarts_rag.graph.nodes import build_graph_nodes
from agentarts_rag.graph.state import RagAgentState
from agentarts_rag.ingest.models import RetrievedChunk
from agentarts_rag.llm.client import (
    BaseLLMClient,
    DeterministicMockLLMClient,
    normalize_llm_model,
    normalize_reasoning_effort,
    resolve_response_language,
)
from agentarts_rag.memory.base import BaseMemoryClient, InMemoryMockMemoryClient
from agentarts_rag.observability.tracing import TraceRecorder
from agentarts_rag.retrieval.base import BaseReranker, BaseRetriever, NoOpReranker


def _route_after_grading(
    state: RagAgentState,
) -> Literal["generate_with_citations", "safe_refuse"]:
    if state.get("evidence_status") == "sufficient":
        return "generate_with_citations"
    return "safe_refuse"


class RagWorkflow:
    """Compiled LangGraph RAG workflow decoupled from retrieval storage and cloud SDKs."""

    def __init__(
        self,
        *,
        retriever: BaseRetriever,
        reranker: BaseReranker | None = None,
        memory_client: BaseMemoryClient | None = None,
        llm_client: BaseLLMClient | None = None,
        trace_recorder: TraceRecorder | None = None,
        coarse_top_k: int = 12,
        final_top_n: int = 4,
        enable_query_rewrite: bool = True,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker or NoOpReranker()
        self.memory_client = memory_client or InMemoryMockMemoryClient()
        self.llm_client = llm_client or DeterministicMockLLMClient()
        self.trace_recorder = trace_recorder or TraceRecorder()
        self.coarse_top_k = coarse_top_k
        self.final_top_n = final_top_n
        self.enable_query_rewrite = enable_query_rewrite

        self.checkpointer = MemorySaver()
        self._graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        nodes = build_graph_nodes(
            retriever=self.retriever,
            reranker=self.reranker,
            memory_client=self.memory_client,
            llm_client=self.llm_client,
            trace_recorder=self.trace_recorder,
            coarse_top_k=self.coarse_top_k,
            final_top_n=self.final_top_n,
            enable_query_rewrite=self.enable_query_rewrite,
        )

        builder = StateGraph(RagAgentState)
        for name, fn in nodes.items():
            builder.add_node(name, fn)

        builder.add_edge(START, "recall_memory")
        builder.add_edge("recall_memory", "retrieve")
        builder.add_edge("retrieve", "rerank")
        builder.add_edge("rerank", "grade_evidence")
        builder.add_conditional_edges(
            "grade_evidence",
            _route_after_grading,
            {
                "generate_with_citations": "generate_with_citations",
                "safe_refuse": "safe_refuse",
            },
        )
        builder.add_edge("generate_with_citations", "save_memory")
        builder.add_edge("safe_refuse", "save_memory")
        builder.add_edge("save_memory", END)

        return builder.compile(checkpointer=self.checkpointer)

    def invoke(
        self,
        query: str,
        *,
        actor_id: str = "default",
        session_id: str = "default",
        thread_id: str = "default",
        enable_rerank: bool = True,
        precomputed_coarse_candidates: Sequence[RetrievedChunk] | None = None,
        skip_save_memory: bool = False,
        lang: str | None = None,
        llm_model: str | None = None,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        """Run the full explicit LangGraph workflow and return enriched execution results."""
        resolved_lang = resolve_response_language(query, lang)
        normalized_model = normalize_llm_model(llm_model)
        normalized_effort = normalize_reasoning_effort(reasoning_effort)
        trace_id = self.trace_recorder.start_trace(
            actor_id=actor_id,
            session_id=session_id,
            thread_id=thread_id,
            query=query,
            enable_rerank=enable_rerank,
        )

        initial_state: RagAgentState = {
            "query": query,
            "actor_id": actor_id,
            "session_id": session_id,
            "thread_id": thread_id,
            "enable_rerank": enable_rerank,
            "skip_save_memory": skip_save_memory,
            "lang": lang or resolved_lang,
            "response_lang": resolved_lang,
            "llm_model": normalized_model or "",
            "reasoning_effort": normalized_effort or "",
            "reasoning_chars": 0,
            "recalled_memories": [],
            "coarse_candidates": (
                [item.model_dump() for item in precomputed_coarse_candidates]
                if precomputed_coarse_candidates is not None
                else []
            ),
            "selected_contexts": [],
            "evidence_reason": "",
            "citations": [],
            "trace_id": trace_id,
            "node_timings": {},
        }

        final_state: dict[str, Any] = {}
        try:
            final_state = self._graph.invoke(
                initial_state,
                config={"configurable": {"thread_id": thread_id}},
            )
        finally:
            extra_trace_attrs: dict[str, Any] | None = None
            if final_state:
                extra_trace_attrs = {
                    "evidence.status": str(final_state.get("evidence_status", "")),
                    "llm.model_name": str(
                        final_state.get("llm_model")
                        or normalized_model
                        or getattr(self.llm_client, "model", "")
                    ),
                    "llm.reasoning_effort": str(
                        final_state.get("reasoning_effort") or normalized_effort or ""
                    ),
                    "llm.reasoning_chars": int(final_state.get("reasoning_chars") or 0),
                }
            trace_record = self.trace_recorder.finish_trace(
                trace_id,
                output=str(final_state.get("answer", "")) if final_state else None,
                extra_attributes=extra_trace_attrs,
            )

        coarse_ids = [
            item["chunk"]["chunk_id"] for item in final_state.get("coarse_candidates", [])
        ]
        selected_ids = [
            item["chunk"]["chunk_id"] for item in final_state.get("selected_contexts", [])
        ]
        effective_model = str(
            final_state.get("llm_model")
            or normalized_model
            or getattr(self.llm_client, "model", "")
        )
        effective_effort = str(final_state.get("reasoning_effort") or normalized_effort or "")
        effective_reasoning_chars = max(0, int(final_state.get("reasoning_chars") or 0))

        return {
            **final_state,
            "llm_model": effective_model,
            "reasoning_effort": effective_effort,
            "reasoning_chars": effective_reasoning_chars,
            "coarse_chunk_ids": coarse_ids,
            "selected_chunk_ids": selected_ids,
            "trace": trace_record.model_dump() if trace_record is not None else None,
        }
