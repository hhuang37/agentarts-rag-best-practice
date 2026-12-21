"""Unified retriever and reranker contracts for Phase 1+ backends."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from agentarts_rag.ingest.models import Chunk, RetrievedChunk


@runtime_checkable
class BaseRetriever(Protocol):
    """Storage-agnostic retriever contract implemented by local hybrid, Qdrant, or Weaviate."""

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Index a collection of chunks for subsequent retrieval."""
        ...

    def retrieve(
        self,
        query: str,
        top_k: int = 12,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Return up to `top_k` candidate chunks matching `query` and optional metadata filters."""
        ...


@runtime_checkable
class BaseReranker(Protocol):
    """Optional second-stage reranker contract supporting A/B toggle experiments."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_n: int = 4,
    ) -> list[RetrievedChunk]:
        """Rerank coarse candidates and return up to `top_n` chunks."""
        ...


class NoOpReranker:
    """Baseline reranker that preserves coarse-retrieval ordering and truncates to `top_n`."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_n: int = 4,
    ) -> list[RetrievedChunk]:
        _ = query
        if top_n <= 0:
            return []
        return [
            item.model_copy(update={"rank": idx})
            for idx, item in enumerate(candidates[:top_n], start=1)
        ]
