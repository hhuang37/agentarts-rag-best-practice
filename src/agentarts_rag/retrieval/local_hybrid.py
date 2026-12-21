"""Local persistent hybrid retriever: Qdrant Local (zero Docker) + BM25 + RRF."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from agentarts_rag.ingest.chunker import read_chunks_jsonl, write_chunks_jsonl
from agentarts_rag.ingest.models import Chunk, RetrievedChunk
from agentarts_rag.retrieval.embedder import BaseEmbedder, DeterministicLocalEmbedder
from agentarts_rag.retrieval.tokenizer import tokenize

DEFAULT_COLLECTION_NAME = "agentarts_rag_chunks"


def _matches_filters(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if key in {"trace_id", "session_id"}:
            continue
        actual = getattr(chunk, key, None)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _build_qdrant_filter(filters: dict[str, Any] | None) -> models.Filter | None:
    if not filters:
        return None
    conditions: list[models.FieldCondition] = []
    for key, value in filters.items():
        if key in {"trace_id", "session_id"}:
            continue
        if isinstance(value, (list, tuple, set)):
            conditions.append(
                models.FieldCondition(key=key, match=models.MatchAny(any=list(value)))
            )
        else:
            conditions.append(
                models.FieldCondition(key=key, match=models.MatchValue(value=value))
            )
    return models.Filter(must=conditions) if conditions else None


class LocalHybridRetriever:
    """Zero-Docker local hybrid retriever combining Qdrant Local dense search and BM25 via RRF."""

    def __init__(
        self,
        *,
        embedder: BaseEmbedder | None = None,
        index_dir: Path | str | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        self.embedder: BaseEmbedder = embedder or DeterministicLocalEmbedder()
        self.index_dir: Path | None = Path(index_dir) if index_dir is not None else None
        self.collection_name = collection_name
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

        self._client: QdrantClient | None = None
        self._chunks: list[Chunk] = []
        self._chunk_by_id: dict[str, Chunk] = {}
        self._vectors: list[list[float]] = []
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus: list[list[str]] = []

    def _ensure_client(self) -> QdrantClient:
        if self._client is None:
            if self.index_dir is not None:
                qdrant_dir = self.index_dir / "qdrant"
                qdrant_dir.mkdir(parents=True, exist_ok=True)
                self._client = QdrantClient(path=str(qdrant_dir))
            else:
                self._client = QdrantClient(":memory:")
        return self._client

    def close(self) -> None:
        """Close the underlying Qdrant Local client to release file locks on Windows."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> LocalHybridRetriever:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _build_bm25(self, chunks: Sequence[Chunk]) -> None:
        self._bm25_corpus = [
            tokenize(f"{c.paper_short} {c.section} {c.text}", expand_bilingual=False)
            for c in chunks
        ]
        if self._bm25_corpus:
            self._bm25 = BM25Okapi(self._bm25_corpus)
        else:
            self._bm25 = None

    def _upsert_into_client(
        self,
        client: QdrantClient,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        if not chunks:
            return
        dim = len(vectors[0]) if vectors else self.embedder.dimension
        if client.collection_exists(self.collection_name):
            client.delete_collection(self.collection_name)
        client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        points = [
            models.PointStruct(
                id=idx,
                vector=[float(x) for x in vec],
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "paper_short": chunk.paper_short,
                    "page": chunk.page,
                    "section": chunk.section,
                    "chunk_index": chunk.chunk_index,
                },
            )
            for idx, (chunk, vec) in enumerate(zip(chunks, vectors, strict=True), start=1)
        ]
        client.upsert(collection_name=self.collection_name, points=points)

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Embed and index chunks into both Qdrant Local and the BM25 corpus."""
        self._chunks = list(chunks)
        self._chunk_by_id = {c.chunk_id: c for c in self._chunks}
        self._build_bm25(self._chunks)

        if not self._chunks:
            self._vectors = []
            return

        texts = [f"{c.paper_short} | {c.section}\n{c.text}" for c in self._chunks]
        self._vectors = self.embedder.embed_documents(texts)

        client = self._ensure_client()
        self._upsert_into_client(client, self._chunks, self._vectors)

    def save(self, index_dir: Path | str | None = None) -> Path:
        """Persist Qdrant Local vectors, chunks snapshot, and manifest to disk."""
        target = Path(index_dir) if index_dir is not None else self.index_dir
        if target is None:
            raise ValueError("index_dir must be specified either at init or in save()")
        target.mkdir(parents=True, exist_ok=True)

        chunks_file = write_chunks_jsonl(self._chunks, target / "chunks.jsonl")
        qdrant_dir = target / "qdrant"

        if self.index_dir is None or target.resolve() != self.index_dir.resolve():
            # Persist vectors to a fresh on-disk Qdrant directory without holding a lock afterwards
            if qdrant_dir.exists():
                shutil.rmtree(qdrant_dir)
            qdrant_dir.mkdir(parents=True, exist_ok=True)
            disk_client = QdrantClient(path=str(qdrant_dir))
            try:
                if self._chunks and not self._vectors:
                    texts = [f"{c.paper_short} | {c.section}\n{c.text}" for c in self._chunks]
                    self._vectors = self.embedder.embed_documents(texts)
                self._upsert_into_client(disk_client, self._chunks, self._vectors)
            finally:
                disk_client.close()
        else:
            # Flush active on-disk Qdrant client
            self.close()

        manifest = {
            "backend": "local_hybrid",
            "vector_store": "qdrant_local",
            "collection_name": self.collection_name,
            "chunk_count": len(self._chunks),
            "embedding_dimension": self.embedder.dimension,
            "embedder_class": type(self.embedder).__name__,
            "embedder_model": getattr(self.embedder, "model_name", None)
            or getattr(self.embedder, "model", None),
            "rrf_k": self.rrf_k,
            "chunks_file": chunks_file.name,
        }
        (target / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(
        cls,
        index_dir: Path | str,
        *,
        embedder: BaseEmbedder | None = None,
        rrf_k: int = 60,
    ) -> LocalHybridRetriever:
        """Load a previously saved Qdrant Local + BM25 index from disk."""
        target = Path(index_dir)
        chunks_file = target / "chunks.jsonl"
        manifest_file = target / "manifest.json"
        if not chunks_file.is_file():
            raise FileNotFoundError(f"Local index chunks file not found: {chunks_file}")

        collection_name = DEFAULT_COLLECTION_NAME
        if manifest_file.is_file():
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            collection_name = manifest.get("collection_name", DEFAULT_COLLECTION_NAME)
            if embedder is None:
                dim = int(manifest.get("embedding_dimension", 384))
                embedder = DeterministicLocalEmbedder(dimension=dim)

        retriever = cls(
            embedder=embedder,
            index_dir=target,
            collection_name=collection_name,
            rrf_k=rrf_k,
        )
        retriever._chunks = read_chunks_jsonl(chunks_file)
        retriever._chunk_by_id = {c.chunk_id: c for c in retriever._chunks}
        retriever._build_bm25(retriever._chunks)
        retriever._ensure_client()
        return retriever

    def retrieve(
        self,
        query: str,
        top_k: int = 12,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense Qdrant Local + BM25 retrieval and fuse rankings with RRF."""
        if top_k <= 0 or not self._chunks:
            return []

        candidate_pool = min(len(self._chunks), max(top_k * 4, 40))

        # 1. Dense retrieval via Qdrant Local
        query_vec = self.embedder.embed_query(query)
        qdrant_filter = _build_qdrant_filter(filters)
        client = self._ensure_client()
        dense_ranks: dict[str, int] = {}
        dense_scores: dict[str, float] = {}
        if client.collection_exists(self.collection_name):
            response = client.query_points(
                collection_name=self.collection_name,
                query=query_vec,
                query_filter=qdrant_filter,
                limit=candidate_pool,
            )
            for rank_idx, point in enumerate(response.points, start=1):
                payload = point.payload or {}
                cid = str(payload.get("chunk_id", ""))
                if cid in self._chunk_by_id:
                    dense_ranks[cid] = rank_idx
                    dense_scores[cid] = float(point.score)

        # 2. Lexical retrieval via BM25
        bm25_ranks: dict[str, int] = {}
        bm25_scores: dict[str, float] = {}
        query_tokens = tokenize(query, expand_bilingual=True)
        if self._bm25 is not None and query_tokens:
            raw_scores = self._bm25.get_scores(query_tokens)
            scored_bm25: list[tuple[str, float]] = []
            for chunk, score in zip(self._chunks, raw_scores, strict=True):
                if not _matches_filters(chunk, filters):
                    continue
                if float(score) > 0.0:
                    scored_bm25.append((chunk.chunk_id, float(score)))
            scored_bm25.sort(key=lambda item: (-item[1], item[0]))
            for rank_idx, (cid, score) in enumerate(scored_bm25[:candidate_pool], start=1):
                bm25_ranks[cid] = rank_idx
                bm25_scores[cid] = score

        # 3. Reciprocal Rank Fusion (RRF)
        fused_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        fused_items: list[tuple[str, float]] = []
        for cid in fused_ids:
            rrf_score = 0.0
            if cid in dense_ranks:
                rrf_score += self.dense_weight / (self.rrf_k + dense_ranks[cid])
            if cid in bm25_ranks:
                rrf_score += self.bm25_weight / (self.rrf_k + bm25_ranks[cid])
            fused_items.append((cid, rrf_score))

        fused_items.sort(key=lambda item: (-item[1], item[0]))

        results: list[RetrievedChunk] = []
        for rank_idx, (cid, rrf_score) in enumerate(fused_items[:top_k], start=1):
            chunk = self._chunk_by_id[cid]
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(rrf_score, 6),
                    rank=rank_idx,
                    retriever_name="local_hybrid",
                    metadata={
                        "backend": "local",
                        "dense_rank": dense_ranks.get(cid),
                        "bm25_rank": bm25_ranks.get(cid),
                        "dense_score": round(dense_scores[cid], 6) if cid in dense_scores else None,
                        "bm25_score": round(bm25_scores[cid], 6) if cid in bm25_scores else None,
                    },
                )
            )
        return results
