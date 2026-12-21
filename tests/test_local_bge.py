"""Offline unit tests for `LocalBGEEmbedder` and `LocalBGEReranker` with mocked fastembed."""

from __future__ import annotations

from collections.abc import Iterable

from agentarts_rag.config import Settings
from agentarts_rag.ingest.models import Chunk, RetrievedChunk
from agentarts_rag.retrieval.factory import build_embedder, build_reranker
from agentarts_rag.retrieval.local_bge import LocalBGEEmbedder, LocalBGEReranker


class _MockFastEmbedTextEmbedding:
    def __init__(self, dim: int = 8) -> None:
        self.embedding_size = dim
        self.passage_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def passage_embed(self, texts: Iterable[str]) -> list[list[float]]:
        batch = list(texts)
        self.passage_calls.append(batch)
        return [[float(idx + 1)] * self.embedding_size for idx, _ in enumerate(batch)]

    def query_embed(self, query: str) -> list[list[float]]:
        self.query_calls.append(query)
        return [[0.5] * self.embedding_size]


class _MockFastEmbedCrossEncoder:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, query: str, documents: Iterable[str]) -> list[float]:
        docs = list(documents)
        self.calls.append((query, docs))
        return self._scores[: len(docs)]


def _make_candidate(
    chunk_id: str,
    text: str,
    rank: int,
    score: float,
    *,
    doc_id: str = "lora_2021",
    paper_short: str = "LoRA",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            paper_short=paper_short,
            title=paper_short,
            arxiv_id="2106.09685" if doc_id == "lora_2021" else "2005.11401",
            page=rank,
            section="4 Method",
            chunk_index=rank,
            text=text,
        ),
        score=score,
        rank=rank,
        retriever_name="local_hybrid",
    )


def test_local_bge_embedder_contract_and_dimension_detection() -> None:
    mock_backend = _MockFastEmbedTextEmbedding(dim=16)
    embedder = LocalBGEEmbedder(
        model_name="jinaai/jina-embeddings-v2-base-zh",
        backend=mock_backend,
    )

    assert embedder.dimension == 16
    doc_vecs = embedder.embed_documents(["chunk a", "chunk b"])
    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == 16
    assert mock_backend.passage_calls == [["chunk a", "chunk b"]]

    q_vec = embedder.embed_query("LoRA 低秩分解原理")
    assert len(q_vec) == 16
    assert mock_backend.query_calls == ["LoRA 低秩分解原理"]
    assert embedder.embed_documents([]) == []


def test_local_bge_reranker_scores_sorts_and_preserves_chunk_ids() -> None:
    candidates = [
        _make_candidate("lora_2021_p01_c01", "Abstract overview", 1, 0.90),
        _make_candidate("lora_2021_p02_c02", "References list", 2, 0.85),
        _make_candidate("lora_2021_p05_c03", "Merge BA into W0 zero latency", 3, 0.70),
        _make_candidate("lora_2021_p10_c04", "Optimal rank r=1 or 4 suffices", 4, 0.60),
    ]
    mock_ce = _MockFastEmbedCrossEncoder([0.31, 0.05, 0.98, 0.77])
    reranker = LocalBGEReranker(
        model_name="BAAI/bge-reranker-v2-m3-int8",
        backend=mock_ce,
    )

    ranked = reranker.rerank("LoRA 推理延迟与秩 r 的结论", candidates, top_n=2)
    assert len(ranked) == 2
    assert [r.chunk.chunk_id for r in ranked] == ["lora_2021_p05_c03", "lora_2021_p10_c04"]
    assert [r.rank for r in ranked] == [1, 2]
    assert ranked[0].rerank_score == 0.98
    assert ranked[1].rerank_score == 0.77
    # Original coarse score is preserved
    assert ranked[0].score == 0.70
    assert len(mock_ce.calls) == 1
    assert len(mock_ce.calls[0][1]) == 4


def test_factory_builds_local_bge_lazily_without_network() -> None:
    settings = Settings(
        _env_file=None,
        rag_offline_mode=False,
        embedding_backend="local_bge",
        rerank_mode="local_bge",
        local_bge_embed_model="jinaai/jina-embeddings-v2-base-zh",
        local_bge_rerank_model="BAAI/bge-reranker-v2-m3-int8",
    )
    embedder = build_embedder(settings, offline=False)
    reranker = build_reranker(settings, offline=False)
    assert isinstance(embedder, LocalBGEEmbedder)
    assert isinstance(reranker, LocalBGEReranker)
    # Lazy-loaded: internal fastembed model objects remain None until first inference
    assert embedder._model is None
    assert reranker._model is None


def test_local_bge_reranker_preserves_cross_paper_coverage() -> None:
    """When query explicitly compares RAG and LoRA, Top-4 keeps top chunks from both papers."""
    candidates = [
        _make_candidate(
            "rag_2020_p01_c01", "RAG overview", 1, 0.90, doc_id="rag_2020", paper_short="RAG"
        ),
        _make_candidate(
            "rag_2020_p01_c02",
            "RAG non-parametric memory",
            2,
            0.88,
            doc_id="rag_2020",
            paper_short="RAG",
        ),
        _make_candidate(
            "rag_2020_p09_c02", "RAG updateability", 3, 0.86, doc_id="rag_2020", paper_short="RAG"
        ),
        _make_candidate(
            "rag_2020_p10_c01", "RAG broader impact", 4, 0.84, doc_id="rag_2020", paper_short="RAG"
        ),
        _make_candidate(
            "lora_2021_p05_c01",
            "LoRA parameter efficiency",
            5,
            0.80,
            doc_id="lora_2021",
            paper_short="LoRA",
        ),
        _make_candidate(
            "lora_2021_p05_c02",
            "LoRA zero inference latency",
            6,
            0.78,
            doc_id="lora_2021",
            paper_short="LoRA",
        ),
    ]
    # Even if raw cross-encoder scores rank all 4 RAG chunks above LoRA chunks:
    mock_ce = _MockFastEmbedCrossEncoder([0.95, 0.92, 0.91, 0.89, 0.70, 0.65])
    reranker = LocalBGEReranker(
        model_name="BAAI/bge-reranker-v2-m3-int8",
        backend=mock_ce,
    )

    ranked = reranker.rerank("从论文角度看 RAG 和 LoRA 分别解决什么问题？", candidates, top_n=4)
    doc_ids = [r.chunk.doc_id for r in ranked]
    assert doc_ids.count("rag_2020") == 2
    assert doc_ids.count("lora_2021") == 2
    assert [r.chunk.chunk_id for r in ranked] == [
        "rag_2020_p01_c01",
        "rag_2020_p01_c02",
        "lora_2021_p05_c01",
        "lora_2021_p05_c02",
    ]
