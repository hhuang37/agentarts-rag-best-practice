"""Local open-source ONNX Embedding & Reranking powered by `fastembed` (zero cloud cost)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from agentarts_rag.config import DEFAULT_LOCAL_BGE_EMBED_MODEL, DEFAULT_LOCAL_BGE_RERANK_MODEL
from agentarts_rag.ingest.models import RetrievedChunk
from agentarts_rag.retrieval.tokenizer import detect_mentioned_papers


def _apply_hf_endpoint(hf_endpoint: str | None) -> None:
    if hf_endpoint and hf_endpoint.strip():
        os.environ["HF_ENDPOINT"] = hf_endpoint.strip().rstrip("/")


def _lookup_fastembed_dim(model_name: str) -> int | None:
    try:
        from fastembed import TextEmbedding

        for info in TextEmbedding.list_supported_models():
            if info.get("model") == model_name and isinstance(info.get("dim"), int):
                return int(info["dim"])
    except Exception:
        return None
    return None


class LocalBGEEmbedder:
    """Lazy-loaded local ONNX embedder via `fastembed.TextEmbedding`.

    Defaults to `jinaai/jina-embeddings-v2-base-zh` (768-dim, ~0.64 GB, native Chinese-English
    cross-lingual support with 8192-token context) and can be switched via `LOCAL_BGE_EMBED_MODEL`.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_LOCAL_BGE_EMBED_MODEL,
        *,
        hf_endpoint: str | None = None,
        cache_dir: str | None = None,
        batch_size: int = 32,
        dimension: int | None = None,
        backend: Any | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name must be non-empty for LocalBGEEmbedder")
        self.model_name = model_name.strip()
        self.hf_endpoint = hf_endpoint.strip() if hf_endpoint else None
        _apply_hf_endpoint(self.hf_endpoint)
        self.cache_dir = cache_dir
        self.batch_size = max(1, batch_size)
        self._model: Any | None = backend
        self._dimension: int | None = dimension

        if self._dimension is None and backend is not None:
            backend_dim = getattr(backend, "embedding_size", None) or getattr(
                backend, "dimension", None
            )
            if isinstance(backend_dim, int) and backend_dim > 0:
                self._dimension = backend_dim

    @property
    def dimension(self) -> int:
        """Return vector dimension, auto-detecting from metadata or a probe vector if needed."""
        if self._dimension is not None:
            return self._dimension

        meta_dim = _lookup_fastembed_dim(self.model_name)
        if meta_dim is not None:
            self._dimension = meta_dim
            return meta_dim

        probe = self.embed_query("dimension probe")
        self._dimension = len(probe)
        return self._dimension

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        _apply_hf_endpoint(self.hf_endpoint)
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "fastembed is required for LocalBGEEmbedder. Install it with `uv sync`."
            ) from exc

        kwargs: dict[str, Any] = {"model_name": self.model_name}
        if self.cache_dir:
            kwargs["cache_dir"] = self.cache_dir
        self._model = TextEmbedding(**kwargs)

        detected_dim = getattr(self._model, "embedding_size", None)
        if isinstance(detected_dim, int) and detected_dim > 0:
            self._dimension = detected_dim
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_model()
        text_list = list(texts)
        if hasattr(model, "passage_embed"):
            raw_vectors = model.passage_embed(text_list)
        else:
            raw_vectors = model.embed(text_list, batch_size=self.batch_size)
        vectors = [[float(x) for x in vec] for vec in raw_vectors]
        if vectors:
            self._dimension = len(vectors[0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        model = self._ensure_model()
        if hasattr(model, "query_embed"):
            raw_vectors = list(model.query_embed(text))
        else:
            raw_vectors = list(model.embed([text]))
        if not raw_vectors:
            return [0.0] * (self._dimension or 0)
        vec = [float(x) for x in raw_vectors[0]]
        self._dimension = len(vec)
        return vec


class LocalBGEReranker:
    """Lazy-loaded local ONNX cross-encoder reranker via `fastembed.TextCrossEncoder`.

    Defaults to `BAAI/bge-reranker-v2-m3-int8` (~0.57 GB, multilingual INT8 ONNX) and can be
    switched via `LOCAL_BGE_RERANK_MODEL`.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_LOCAL_BGE_RERANK_MODEL,
        *,
        hf_endpoint: str | None = None,
        cache_dir: str | None = None,
        batch_size: int = 32,
        backend: Any | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name must be non-empty for LocalBGEReranker")
        self.model_name = model_name.strip()
        self.hf_endpoint = hf_endpoint.strip() if hf_endpoint else None
        _apply_hf_endpoint(self.hf_endpoint)
        self.cache_dir = cache_dir
        self.batch_size = max(1, batch_size)
        self._model: Any | None = backend

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        _apply_hf_endpoint(self.hf_endpoint)
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "fastembed is required for LocalBGEReranker. Install it with `uv sync`."
            ) from exc

        kwargs: dict[str, Any] = {"model_name": self.model_name}
        if self.cache_dir:
            kwargs["cache_dir"] = self.cache_dir
        self._model = TextCrossEncoder(**kwargs)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_n: int = 4,
    ) -> list[RetrievedChunk]:
        if top_n <= 0 or not candidates:
            return []

        model = self._ensure_model()
        documents = [
            f"{item.chunk.paper_short} ({item.chunk.section}): {item.chunk.text}"
            for item in candidates
        ]
        raw_scores = [float(score) for score in model.rerank(query, documents)]
        if len(raw_scores) != len(candidates):
            raise RuntimeError(
                f"LocalBGEReranker expected {len(candidates)} scores, got {len(raw_scores)}"
            )

        scored = list(zip(candidates, raw_scores, strict=True))
        scored.sort(key=lambda pair: (-pair[1], pair[0].rank, pair[0].chunk.chunk_id))

        # Preserve cross-paper coverage when the query explicitly compares 2+ papers
        mentioned_papers = detect_mentioned_papers(query)
        selected: list[tuple[RetrievedChunk, float]] = []
        if len(mentioned_papers) >= 2 and top_n >= 2:
            per_paper_cap = max(1, top_n // len(mentioned_papers))
            selected_ids: set[str] = set()
            paper_counts: dict[str, int] = {}

            for doc_id in mentioned_papers:
                for candidate, rel_score in scored:
                    if (
                        candidate.chunk.doc_id == doc_id
                        and candidate.chunk.chunk_id not in selected_ids
                    ):
                        selected.append((candidate, rel_score))
                        selected_ids.add(candidate.chunk.chunk_id)
                        paper_counts[doc_id] = paper_counts.get(doc_id, 0) + 1
                        if paper_counts[doc_id] >= per_paper_cap or len(selected) >= top_n:
                            break
                if len(selected) >= top_n:
                    break

            for candidate, rel_score in scored:
                if len(selected) >= top_n:
                    break
                if candidate.chunk.chunk_id not in selected_ids:
                    selected.append((candidate, rel_score))
                    selected_ids.add(candidate.chunk.chunk_id)

            selected.sort(key=lambda pair: (-pair[1], pair[0].rank, pair[0].chunk.chunk_id))
        else:
            selected = scored[:top_n]

        reranked: list[RetrievedChunk] = []
        for idx, (candidate, rel_score) in enumerate(selected[:top_n], start=1):
            reranked.append(
                candidate.model_copy(
                    update={
                        "rerank_score": round(rel_score, 6),
                        "rank": idx,
                    }
                )
            )
        return reranked
