"""Offline unit tests for `BaseRetriever`, `BaseReranker`, and `NoOpReranker`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agentarts_rag.ingest.models import Chunk, RetrievedChunk
from agentarts_rag.retrieval.base import BaseReranker, BaseRetriever, NoOpReranker


def _sample_chunk(doc_id: str, page: int, idx: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}_p{page:02d}_c{idx:02d}",
        doc_id=doc_id,
        paper_short=doc_id,
        title=doc_id,
        arxiv_id="0000.00000",
        page=page,
        section="1 Intro",
        chunk_index=idx,
        text=text,
    )


class _InMemoryKeywordRetriever:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []

    def index(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 12,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        terms = query.lower().split()
        results: list[RetrievedChunk] = []
        for chunk in self._chunks:
            if filters and any(getattr(chunk, k, None) != v for k, v in filters.items()):
                continue
            score = float(sum(chunk.text.lower().count(t) for t in terms))
            results.append(
                RetrievedChunk(chunk=chunk, score=score, retriever_name="in_memory_test")
            )
        results.sort(key=lambda item: item.score, reverse=True)
        return [
            item.model_copy(update={"rank": idx})
            for idx, item in enumerate(results[:top_k], start=1)
        ]


def test_base_retriever_protocol_and_filtering() -> None:
    retriever = _InMemoryKeywordRetriever()
    assert isinstance(retriever, BaseRetriever)

    chunks = [
        _sample_chunk("lora_2021", 1, 1, "LoRA low-rank adaptation BA weights"),
        _sample_chunk("rag_2020", 2, 1, "RAG retrieval augmented generation FAISS"),
        _sample_chunk("react_2022", 1, 1, "ReAct thought action observation"),
    ]
    retriever.index(chunks)

    all_hits = retriever.retrieve("LoRA adaptation", top_k=2)
    assert len(all_hits) == 2
    assert all_hits[0].chunk.doc_id == "lora_2021"
    assert all_hits[0].rank == 1

    filtered = retriever.retrieve("FAISS", top_k=5, filters={"doc_id": "rag_2020"})
    assert len(filtered) == 1
    assert filtered[0].chunk.doc_id == "rag_2020"


def test_noop_reranker_preserves_order_and_truncates() -> None:
    reranker = NoOpReranker()
    assert isinstance(reranker, BaseReranker)

    candidates = [
        RetrievedChunk(
            chunk=_sample_chunk("rag_2020", 1, idx, f"chunk {idx}"),
            score=1.0 - idx * 0.1,
            rank=idx + 10,
            retriever_name="hybrid",
        )
        for idx in range(1, 7)
    ]

    selected = reranker.rerank("some query", candidates, top_n=4)
    assert len(selected) == 4
    assert [c.chunk.chunk_id for c in selected] == [c.chunk.chunk_id for c in candidates[:4]]
    assert [c.rank for c in selected] == [1, 2, 3, 4]
    # Originals remain untouched
    assert candidates[0].rank == 11

    assert reranker.rerank("some query", candidates, top_n=0) == []
