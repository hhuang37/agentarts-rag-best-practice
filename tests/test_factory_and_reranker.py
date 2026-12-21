"""Offline unit tests for backend factory switching and all three reranker modes."""

from __future__ import annotations

import json

import httpx

from agentarts_rag.config import Settings
from agentarts_rag.ingest.models import Chunk, RetrievedChunk
from agentarts_rag.retrieval.agentarts_kb import AgentArtsKBRetriever
from agentarts_rag.retrieval.base import NoOpReranker
from agentarts_rag.retrieval.factory import build_reranker, build_retriever
from agentarts_rag.retrieval.local_hybrid import LocalHybridRetriever
from agentarts_rag.retrieval.reranker import LocalLexicalReranker, MaaSReranker


def _cand(doc_id: str, paper: str, page: int, idx: int, text: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=f"{doc_id}_p{page:02d}_c{idx:02d}",
            doc_id=doc_id,
            paper_short=paper,
            title=paper,
            arxiv_id="0000.00000",
            page=page,
            section="2 Methods",
            chunk_index=idx,
            text=text,
        ),
        score=score,
        rank=idx,
        retriever_name="local_hybrid",
    )


def test_build_retriever_switches_backend_with_one_setting() -> None:
    sample_chunks = [
        _cand("lora_2021", "LoRA", 2, 1, "LoRA merges BA weights", 0.5).chunk,
    ]
    local_settings = Settings(_env_file=None, retriever_backend="local", rag_offline_mode=True)
    local_ret = build_retriever(local_settings, offline=True, chunks=sample_chunks)
    assert isinstance(local_ret, LocalHybridRetriever)
    local_ret.close()

    kb_settings = Settings(
        _env_file=None,
        retriever_backend="agentarts_kb",
        agentarts_kb_endpoint="https://agentarts.example.com/runtimes/kb/invocations",
        agentarts_kb_api_key="dummy-kb-key",
    )
    kb_ret = build_retriever(kb_settings, offline=True)
    assert isinstance(kb_ret, AgentArtsKBRetriever)


def test_build_reranker_supports_all_three_modes() -> None:
    s_off = Settings(_env_file=None, rerank_mode="off")
    assert isinstance(build_reranker(s_off, offline=True), NoOpReranker)

    s_builtin = Settings(_env_file=None, rerank_mode="agentarts_builtin")
    assert isinstance(build_reranker(s_builtin, offline=True), NoOpReranker)

    s_local_maas = Settings(
        _env_file=None,
        rerank_mode="local_maas",
        maas_base_url="https://api.modelarts-maas.com/v1",
        maas_api_key="dummy-rerank-key",
    )
    assert isinstance(build_reranker(s_local_maas, offline=True), LocalLexicalReranker)
    assert isinstance(build_reranker(s_local_maas, offline=False), MaaSReranker)


def test_maas_reranker_via_mock_transport() -> None:
    captured: dict[str, object] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.96},
                    {"index": 0, "relevance_score": 0.42},
                ]
            },
        )

    candidates = [
        _cand("rag_2020", "RAG", 1, 1, "First candidate", 0.9),
        _cand("lora_2021", "LoRA", 2, 1, "Second candidate", 0.5),
    ]
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        reranker = MaaSReranker(
            base_url="https://api.modelarts-maas.com/v1",
            api_key="dummy-rerank-key",
            model="bge-reranker-v2-m3",
            http_client=client,
        )
        ranked = reranker.rerank("LoRA merge", candidates, top_n=2)

    assert captured["url"] == "https://api.modelarts-maas.com/v1/rerank"
    assert [r.chunk.chunk_id for r in ranked] == ["lora_2021_p02_c01", "rag_2020_p01_c01"]
    assert [r.rank for r in ranked] == [1, 2]
    assert ranked[0].rerank_score == 0.96


def test_local_lexical_reranker_balances_cross_paper_candidates() -> None:
    candidates = [
        _cand("rag_2020", "RAG", 1, 1, "RAG non-parametric index revision", 0.90),
        _cand("rag_2020", "RAG", 2, 2, "RAG seq2seq retrieval", 0.85),
        _cand("rag_2020", "RAG", 3, 3, "RAG DPR MIPS retrieval", 0.80),
        _cand("rag_2020", "RAG", 7, 4, "RAG hot-swapping index update", 0.75),
        _cand("lora_2021", "LoRA", 5, 1, "LoRA low-rank VRAM benefits and limitations", 0.70),
    ]
    reranker = LocalLexicalReranker()
    selected = reranker.rerank("企业私有知识对比 RAG 和 LoRA 的优缺点", candidates, top_n=4)

    doc_ids = {item.chunk.doc_id for item in selected}
    assert doc_ids == {"rag_2020", "lora_2021"}
    assert [item.rank for item in selected] == [1, 2, 3, 4]
