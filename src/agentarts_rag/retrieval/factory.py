"""Factory functions for 1-line backend switching via `.env` / `Settings`."""

from __future__ import annotations

import json
from collections.abc import Sequence

import httpx

from agentarts_rag.config import Settings
from agentarts_rag.ingest.models import Chunk
from agentarts_rag.retrieval.agentarts_kb import AgentArtsKBRetriever
from agentarts_rag.retrieval.base import BaseReranker, BaseRetriever, NoOpReranker
from agentarts_rag.retrieval.embedder import (
    BaseEmbedder,
    DeterministicLocalEmbedder,
    OpenAICompatibleEmbedder,
)
from agentarts_rag.retrieval.reranker import LocalLexicalReranker, MaaSReranker


def build_embedder(
    settings: Settings,
    *,
    offline: bool | None = None,
    embedder_backend: str | None = None,
    http_client: httpx.Client | None = None,
) -> BaseEmbedder:
    """Build embedder from explicit backend or `Settings.embedding_backend`."""
    if embedder_backend is not None:
        backend = embedder_backend.strip().lower()
    else:
        use_offline = settings.rag_offline_mode if offline is None else offline
        backend = "offline" if use_offline else settings.embedding_backend.strip().lower()

    if backend == "maas":
        backend = "openai_api"

    if backend == "offline":
        return DeterministicLocalEmbedder()

    if backend == "local_bge":
        from agentarts_rag.retrieval.local_bge import LocalBGEEmbedder

        return LocalBGEEmbedder(
            model_name=settings.local_bge_embed_model,
            hf_endpoint=settings.hf_endpoint or None,
        )

    if backend == "openai_api":
        api_key = (
            settings.effective_embedding_api_key.get_secret_value()
            if settings.effective_embedding_api_key is not None
            else ""
        )
        return OpenAICompatibleEmbedder(
            base_url=settings.effective_embedding_base_url,
            api_key=api_key,
            model=settings.maas_embedding_model,
            http_client=http_client,
        )

    raise ValueError(f"Unsupported embedding_backend: {backend!r}")


def _manifest_matches_embedder(manifest_path: object, embedder: BaseEmbedder) -> bool:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    except Exception:
        return True
    saved_class = manifest.get("embedder_class")
    if saved_class and saved_class != type(embedder).__name__:
        return False
    saved_model = manifest.get("embedder_model")
    current_model = getattr(embedder, "model_name", None) or getattr(embedder, "model", None)
    if saved_model and current_model and saved_model != current_model:
        return False
    return True


def build_retriever(
    settings: Settings,
    *,
    offline: bool | None = None,
    embedder_backend: str | None = None,
    embedder: BaseEmbedder | None = None,
    chunks: Sequence[Chunk] | None = None,
    http_client: httpx.Client | None = None,
) -> BaseRetriever:
    """Switch seamlessly between `local` (Qdrant Local + BM25) and `agentarts_kb`."""
    if settings.retriever_backend == "agentarts_kb":
        api_key = (
            settings.agentarts_kb_api_key.get_secret_value()
            if settings.agentarts_kb_api_key is not None
            else ""
        )
        return AgentArtsKBRetriever(
            endpoint=settings.agentarts_kb_endpoint,
            api_key=api_key,
            invoke_mode=settings.agentarts_kb_invoke_mode,
            input_key=settings.agentarts_kb_input_key,
            payload_style=settings.agentarts_kb_payload_style,
            http_client=http_client,
        )

    from agentarts_rag.ingest.chunker import read_chunks_jsonl
    from agentarts_rag.retrieval.local_hybrid import LocalHybridRetriever

    effective_embedder = embedder or build_embedder(
        settings,
        offline=offline,
        embedder_backend=embedder_backend,
        http_client=http_client,
    )

    if chunks is not None:
        retriever = LocalHybridRetriever(embedder=effective_embedder)
        retriever.index(chunks)
        return retriever

    index_dir = settings.local_index_dir
    manifest_file = index_dir / "manifest.json"
    if (
        (index_dir / "chunks.jsonl").is_file()
        and (index_dir / "qdrant").is_dir()
        and (
            not manifest_file.is_file()
            or _manifest_matches_embedder(manifest_file, effective_embedder)
        )
    ):
        return LocalHybridRetriever.load(index_dir, embedder=effective_embedder)

    # Fallback: build in-memory index directly from chunks.jsonl snapshot if present
    retriever = LocalHybridRetriever(embedder=effective_embedder)
    if settings.chunks_path.is_file():
        retriever.index(read_chunks_jsonl(settings.chunks_path))
    return retriever


def build_reranker(
    settings: Settings,
    *,
    offline: bool | None = None,
    rerank_mode: str | None = None,
    http_client: httpx.Client | None = None,
) -> BaseReranker:
    """Build reranker for `RERANK_MODE`: local_bge, local_lexical, api, agentarts_builtin, off."""
    mode = (rerank_mode or settings.rerank_mode).strip().lower()
    if mode in {"off", "agentarts_builtin"}:
        return NoOpReranker()

    if mode == "local_lexical":
        return LocalLexicalReranker()

    if mode == "local_bge":
        from agentarts_rag.retrieval.local_bge import LocalBGEReranker

        return LocalBGEReranker(
            model_name=settings.local_bge_rerank_model,
            hf_endpoint=settings.hf_endpoint or None,
        )

    if mode in {"api", "local_maas"}:
        use_offline = settings.rag_offline_mode if offline is None else offline
        if use_offline:
            return LocalLexicalReranker()

        api_key = (
            settings.effective_rerank_api_key.get_secret_value()
            if settings.effective_rerank_api_key is not None
            else ""
        )
        return MaaSReranker(
            base_url=settings.effective_rerank_base_url,
            api_key=api_key,
            model=settings.maas_rerank_model,
            http_client=http_client,
        )

    raise ValueError(f"Unsupported rerank_mode: {mode!r}")
