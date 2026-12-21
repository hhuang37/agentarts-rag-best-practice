"""Explicit LangGraph state definition for the AgentArts RAG workflow."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class RagAgentState(TypedDict, total=False):
    """Typed state flowing through all 7 explicit LangGraph nodes."""

    query: str
    actor_id: str
    session_id: str
    thread_id: str
    enable_rerank: bool
    skip_save_memory: bool
    lang: str
    response_lang: str
    llm_model: str
    reasoning_effort: str
    reasoning_chars: int

    recalled_memories: list[dict[str, Any]]
    coarse_candidates: list[dict[str, Any]]
    selected_contexts: list[dict[str, Any]]

    evidence_status: Literal["sufficient", "insufficient"]
    evidence_reason: str

    answer: str
    citations: list[dict[str, Any]]

    trace_id: str
    node_timings: dict[str, float]
