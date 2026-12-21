"""Core data models for papers, parsed pages, chunks, and retrieval results."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PaperSpec(BaseModel):
    """Canonical metadata for a source arXiv paper in the corpus."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    paper_short: str
    title: str
    arxiv_id: str

    @property
    def pdf_url(self) -> str:
        return f"https://arxiv.org/pdf/{self.arxiv_id}.pdf"

    @property
    def filename(self) -> str:
        return f"{self.doc_id}.pdf"


CORE_PAPERS: tuple[PaperSpec, ...] = (
    PaperSpec(
        doc_id="transformer_2017",
        paper_short="Attention Is All You Need",
        title="Attention Is All You Need",
        arxiv_id="1706.03762",
    ),
    PaperSpec(
        doc_id="rag_2020",
        paper_short="RAG",
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        arxiv_id="2005.11401",
    ),
    PaperSpec(
        doc_id="lora_2021",
        paper_short="LoRA",
        title="LoRA: Low-Rank Adaptation of Large Language Models",
        arxiv_id="2106.09685",
    ),
    PaperSpec(
        doc_id="react_2022",
        paper_short="ReAct",
        title="ReAct: Synergizing Reasoning and Acting in Language Models",
        arxiv_id="2210.03629",
    ),
)

PAPER_BY_DOC_ID: dict[str, PaperSpec] = {paper.doc_id: paper for paper in CORE_PAPERS}


class PageContent(BaseModel):
    """Parsed text content of a single PDF page."""

    doc_id: str
    paper_short: str
    title: str
    arxiv_id: str
    page: int = Field(ge=1)
    section: str = ""
    text: str
    bbox: list[float] | None = None
    source_type: str = "pdf_text"


class Chunk(BaseModel):
    """Indexed text chunk with stable citation metadata and optional OCR bbox hook."""

    chunk_id: str
    doc_id: str
    paper_short: str
    title: str
    arxiv_id: str
    page: int = Field(ge=1)
    section: str = ""
    chunk_index: int = Field(ge=1)
    text: str
    bbox: list[float] | None = None
    source_type: str = "pdf_text"
    citation_label: str | None = None

    @property
    def citation(self) -> str:
        if self.citation_label:
            return self.citation_label
        return f"[{self.paper_short}, p.{self.page}]"


class RetrievedChunk(BaseModel):
    """A chunk returned by a retriever or reranker with scoring metadata."""

    chunk: Chunk
    score: float
    rank: int | None = Field(default=None, ge=1)
    retriever_name: str = ""
    rerank_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
