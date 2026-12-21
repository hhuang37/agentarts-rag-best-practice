"""Offline unit tests for `DocumentParser` protocol and `PyMuPDFParser`."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from agentarts_rag.ingest.models import PAPER_BY_DOC_ID
from agentarts_rag.ingest.parser import DocumentParser, PyMuPDFParser, detect_section_heading


def _create_sample_pdf(path: Path) -> Path:
    doc = pymupdf.open()

    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "Abstract\n\nThis paper explores atten-\ntion mechanisms for sequence modeling.\n\n1",
        fontsize=11,
    )

    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "1 Introduction\n\nRecurrent models process tokens sequentially.\n\n"
        "Self-attention connects all positions with constant path length.\n\n2",
        fontsize=11,
    )

    page3 = doc.new_page()
    page3.insert_text(
        (72, 72),
        "Continued analysis without a new heading on this page.\n\n3",
        fontsize=11,
    )

    doc.save(path)
    doc.close()
    return path


def test_pymupdf_parser_conforms_to_protocol() -> None:
    parser = PyMuPDFParser()
    assert isinstance(parser, DocumentParser)


def test_pymupdf_parser_extracts_pages_and_sections(tmp_path: Path) -> None:
    pdf_path = _create_sample_pdf(tmp_path / "sample.pdf")
    paper = PAPER_BY_DOC_ID["transformer_2017"]

    pages = PyMuPDFParser().parse(pdf_path, paper)
    assert len(pages) == 3

    assert [p.page for p in pages] == [1, 2, 3]
    assert all(p.doc_id == "transformer_2017" for p in pages)
    assert all(p.source_type == "pdf_text" for p in pages)
    assert all(p.bbox is None for p in pages)

    assert "attention mechanisms" in pages[0].text
    assert pages[0].section == "Abstract"
    assert pages[1].section == "1 Introduction"
    # Carries previous section forward when a page has no new heading.
    assert pages[2].section == "1 Introduction"


def test_pymupdf_parser_raises_on_missing_file(tmp_path: Path) -> None:
    paper = PAPER_BY_DOC_ID["rag_2020"]
    with pytest.raises(FileNotFoundError):
        PyMuPDFParser().parse(tmp_path / "does_not_exist.pdf", paper)


def test_detect_section_heading_recognizes_common_academic_headings() -> None:
    assert detect_section_heading("Abstract") == "Abstract"
    assert detect_section_heading("2 Methods") == "2 Methods"
    assert detect_section_heading("3.1 Scaled Dot-Product Attention") == (
        "3.1 Scaled Dot-Product Attention"
    )
    assert detect_section_heading("A Additional Experiments") == "A Additional Experiments"
    assert detect_section_heading("This is a regular sentence ending in a period.") is None
