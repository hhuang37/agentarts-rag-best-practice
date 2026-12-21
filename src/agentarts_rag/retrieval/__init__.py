"""Retrieval contracts, dual backends (Local Hybrid & AgentArts KB), and rerankers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agentarts_rag.retrieval.agentarts_kb import (
    AgentArtsKBRetriever,
    normalize_session_id,
    parse_agentarts_segments,
)
from agentarts_rag.retrieval.base import BaseReranker, BaseRetriever, NoOpReranker
from agentarts_rag.retrieval.embedder import (
    BaseEmbedder,
    DeterministicLocalEmbedder,
    OpenAICompatibleEmbedder,
)
from agentarts_rag.retrieval.factory import build_embedder, build_reranker, build_retriever
from agentarts_rag.retrieval.query_rewrite import (
    QueryRewriteResult,
    rewrite_query_for_retrieval,
)
from agentarts_rag.retrieval.reranker import LocalLexicalReranker, MaaSReranker

if TYPE_CHECKING:
    from agentarts_rag.retrieval.local_bge import LocalBGEEmbedder, LocalBGEReranker
    from agentarts_rag.retrieval.local_hybrid import LocalHybridRetriever

__all__ = [
    "AgentArtsKBRetriever",
    "BaseEmbedder",
    "BaseReranker",
    "BaseRetriever",
    "DeterministicLocalEmbedder",
    "LocalBGEEmbedder",
    "LocalBGEReranker",
    "LocalHybridRetriever",
    "LocalLexicalReranker",
    "MaaSReranker",
    "NoOpReranker",
    "OpenAICompatibleEmbedder",
    "QueryRewriteResult",
    "build_embedder",
    "build_reranker",
    "build_retriever",
    "normalize_session_id",
    "parse_agentarts_segments",
    "rewrite_query_for_retrieval",
]


def __getattr__(name: str) -> Any:
    """Lazily expose local-only retrieval classes so cloud-mode imports need no local extras."""
    if name == "LocalHybridRetriever":
        from agentarts_rag.retrieval.local_hybrid import LocalHybridRetriever

        return LocalHybridRetriever
    if name in {"LocalBGEEmbedder", "LocalBGEReranker"}:
        from agentarts_rag.retrieval import local_bge

        return getattr(local_bge, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
