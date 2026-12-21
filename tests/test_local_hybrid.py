"""Offline unit tests for embedders and `LocalHybridRetriever` (Qdrant Local + BM25 + RRF)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import httpx

from agentarts_rag.ingest.models import Chunk
from agentarts_rag.retrieval.base import BaseRetriever
from agentarts_rag.retrieval.embedder import (
    BaseEmbedder,
    DeterministicLocalEmbedder,
    OpenAICompatibleEmbedder,
)
from agentarts_rag.retrieval.local_hybrid import LocalHybridRetriever


def _make_chunk(doc_id: str, paper_short: str, page: int, idx: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}_p{page:02d}_c{idx:02d}",
        doc_id=doc_id,
        paper_short=paper_short,
        title=paper_short,
        arxiv_id="0000.00000",
        page=page,
        section="1 Introduction",
        chunk_index=idx,
        text=text,
    )


def test_deterministic_local_embedder_is_reproducible_and_normalized() -> None:
    embedder = DeterministicLocalEmbedder(dimension=128)
    assert isinstance(embedder, BaseEmbedder)
    assert embedder.dimension == 128

    v1 = embedder.embed_query("LoRA low-rank adaptation BA merge inference latency")
    v2 = embedder.embed_query("LoRA low-rank adaptation BA merge inference latency")
    assert v1 == v2
    assert len(v1) == 128
    norm = math.sqrt(sum(x * x for x in v1))
    assert math.isclose(norm, 1.0, rel_tol=1e-5)


def test_openai_compatible_embedder_via_mock_transport() -> None:
    captured: dict[str, object] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0, 0.0]},
                    {"index": 0, "embedding": [1.0, 0.0, 0.0]},
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        embedder = OpenAICompatibleEmbedder(
            base_url="https://api.modelarts-maas.com/v1",
            api_key="test-embed-key",
            model="bge-m3",
            http_client=client,
        )
        vecs = embedder.embed_documents(["first doc", "second doc"])

    assert captured["url"] == "https://api.modelarts-maas.com/v1/embeddings"
    assert captured["auth"] == "Bearer test-embed-key"
    assert captured["body"] == {"model": "bge-m3", "input": ["first doc", "second doc"]}
    assert vecs == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert embedder.dimension == 3


def test_local_hybrid_retriever_persistence_rrf_and_filters(tmp_path: Path) -> None:
    chunks = [
        _make_chunk(
            "lora_2021",
            "LoRA",
            2,
            1,
            (
                "LoRA freezes pretrained weights and merges low-rank BA matrices "
                "with zero inference latency."
            ),
        ),
        _make_chunk(
            "rag_2020",
            "RAG",
            1,
            2,
            (
                "RAG combines parametric generation with a non-parametric "
                "Wikipedia vector index for updates."
            ),
        ),
        _make_chunk(
            "react_2022",
            "ReAct",
            3,
            3,
            (
                "ReAct interleaves Thought, Action, and Observation steps to "
                "reduce chain-of-thought hallucination."
            ),
        ),
        _make_chunk(
            "transformer_2017",
            "Attention Is All You Need",
            6,
            1,
            (
                "Self-attention achieves O(1) sequential operations and O(1) "
                "maximum path length vs RNN O(n)."
            ),
        ),
    ]

    embedder = DeterministicLocalEmbedder(dimension=128)
    index_dir = tmp_path / "local_idx"

    retriever = LocalHybridRetriever(embedder=embedder)
    assert isinstance(retriever, BaseRetriever)
    retriever.index(chunks)
    retriever.save(index_dir)
    retriever.close()

    assert (index_dir / "chunks.jsonl").is_file()
    assert (index_dir / "manifest.json").is_file()
    assert (index_dir / "qdrant").is_dir()

    with LocalHybridRetriever.load(index_dir, embedder=embedder) as loaded:
        hits = loaded.retrieve("LoRA low-rank BA merge inference latency", top_k=4)
        assert len(hits) >= 1
        assert hits[0].chunk.chunk_id == "lora_2021_p02_c01"
        assert hits[0].rank == 1
        assert hits[0].retriever_name == "local_hybrid"
        assert hits[0].metadata["dense_rank"] is not None
        assert hits[0].metadata["bm25_rank"] is not None

        # Filter by doc_id
        rag_only = loaded.retrieve("non-parametric index", top_k=4, filters={"doc_id": "rag_2020"})
        assert len(rag_only) == 1
        assert rag_only[0].chunk.doc_id == "rag_2020"

        # Filter by paper_short
        react_only = loaded.retrieve(
            "Thought Action Observation",
            top_k=4,
            filters={"paper_short": "ReAct"},
        )
        assert len(react_only) == 1
        assert react_only[0].chunk.paper_short == "ReAct"
