"""Offline unit tests for deterministic `ParagraphPageChunker` and JSONL persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentarts_rag.ingest.chunker import (
    ParagraphPageChunker,
    format_chunk_id,
    read_chunks_jsonl,
    write_chunks_jsonl,
)
from agentarts_rag.ingest.models import PageContent


def _make_page(page: int, text: str, section: str = "1 Introduction") -> PageContent:
    return PageContent(
        doc_id="rag_2020",
        paper_short="RAG",
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        arxiv_id="2005.11401",
        page=page,
        section=section,
        text=text,
    )


def test_format_chunk_id_matches_contract() -> None:
    assert format_chunk_id("rag_2020", 2, 3) == "rag_2020_p02_c03"
    assert format_chunk_id("transformer_2017", 12, 1) == "transformer_2017_p12_c01"


def test_chunker_is_deterministic_and_adds_overlap() -> None:
    para1 = "Paragraph one explains dense passage retrieval with FAISS indices. " * 15
    para2 = "Paragraph two explains marginalization over top-k retrieved documents. " * 15
    para3 = "2 Methods\n\nParagraph three details RAG-Sequence and RAG-Token decoding. " * 15
    pages = [_make_page(2, "\n\n".join([para1.strip(), para2.strip(), para3.strip()]))]

    chunker = ParagraphPageChunker(target_chars=1200, max_chars=1600, overlap_chars=200)
    run_a = chunker.chunk_pages(pages)
    run_b = chunker.chunk_pages(pages)

    assert len(run_a) >= 2
    assert [c.model_dump() for c in run_a] == [c.model_dump() for c in run_b]
    assert [c.chunk_id for c in run_a] == [
        f"rag_2020_p02_c{idx:02d}" for idx in range(1, len(run_a) + 1)
    ]
    assert all(len(c.text) <= 1600 for c in run_a)
    assert all(c.bbox is None and c.source_type == "pdf_text" for c in run_a)

    # Second chunk starts with trailing context from the first chunk.
    tail_probe = run_a[0].text[-60:].strip()
    assert tail_probe in run_a[1].text
    # Section heading encountered later on the page updates subsequent chunk metadata.
    assert any(c.section == "2 Methods" for c in run_a)


def test_chunker_splits_oversized_single_paragraph() -> None:
    long_para = " ".join(
        f"Sentence {idx} describes low-rank matrix decomposition BA merged into W0."
        for idx in range(60)
    )
    page = _make_page(4, long_para, section="4 Method")
    chunker = ParagraphPageChunker(target_chars=800, max_chars=1000, overlap_chars=120)
    chunks = chunker.chunk_page(page)

    assert len(chunks) >= 4
    assert all(len(c.text) <= 1000 for c in chunks)
    assert chunks[0].chunk_id == "rag_2020_p04_c01"
    assert chunks[0].citation == "[RAG, p.4]"


def test_chunks_jsonl_round_trip(tmp_path: Path) -> None:
    pages = [
        _make_page(1, "Abstract\n\nShort abstract paragraph."),
        _make_page(2, "2 Methods\n\nShort methods paragraph.", section="2 Methods"),
    ]
    chunks = ParagraphPageChunker().chunk_pages(pages)
    out_file = tmp_path / "processed" / "chunks.jsonl"

    write_chunks_jsonl(chunks, out_file)
    loaded = read_chunks_jsonl(out_file)

    assert len(loaded) == len(chunks) == 2
    assert [c.model_dump() for c in loaded] == [c.model_dump() for c in chunks]


def test_chunker_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValueError, match="target_chars"):
        ParagraphPageChunker(target_chars=3000, max_chars=2000)
    with pytest.raises(ValueError, match="overlap_chars"):
        ParagraphPageChunker(target_chars=500, max_chars=800, overlap_chars=500)
