"""Document parser protocol (extensible to Phase 3 Huawei Cloud OCR) and PyMuPDF implementation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol, runtime_checkable

from agentarts_rag.ingest.models import PageContent, PaperSpec

_KNOWN_UNNUMBERED_HEADINGS = {
    "abstract",
    "acknowledgments",
    "acknowledgements",
    "broader impact",
    "conclusion",
    "conclusions",
    "discussion",
    "ethics statement",
    "introduction",
    "limitations",
    "references",
    "related work",
    "reproducibility statement",
}

_NUMBERED_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+){0,2})|(?:[A-Z](?:\.\d+){0,2}))\.?\s+([A-Z][A-Za-z0-9\-/,:() ]{1,80})$"
)
_STANDALONE_PAGE_NUM_RE = re.compile(r"^\d{1,3}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")


@runtime_checkable
class DocumentParser(Protocol):
    """Unified parser interface so PyMuPDF can later be swapped for Huawei Cloud OCR."""

    def parse(self, pdf_path: Path, paper: PaperSpec) -> list[PageContent]:
        """Extract page-level text and rough section metadata from a PDF file."""
        ...


def detect_section_heading(text: str) -> str | None:
    """Return a normalized section heading if `text` (or its first line) looks like a heading."""
    for raw_line in text.splitlines()[:2]:
        line = " ".join(raw_line.strip().split())
        if not line or len(line) > 90:
            continue
        if line.endswith((".", "?", "!", ";", ",")):
            continue
        if line.lower() in _KNOWN_UNNUMBERED_HEADINGS:
            return line
        match = _NUMBERED_HEADING_RE.match(line)
        if match:
            title_part = match.group(1).strip()
            # Filter out table/figure captions or numeric rows
            if title_part.lower().startswith(("figure ", "table ", "algorithm ", "arxiv")):
                continue
            if len(title_part.split()) <= 12:
                return line
    return None


def _clean_block_text(raw_block: str) -> str:
    text = raw_block.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _HYPHEN_WRAP_RE.sub(r"\1\2", text)
    lines = [" ".join(line.split()) for line in text.split("\n")]
    non_empty = [line for line in lines if line]
    if not non_empty:
        return ""
    if len(non_empty) == 1 and _STANDALONE_PAGE_NUM_RE.match(non_empty[0]):
        return ""

    # Preserve heading line break when a heading shares a block with paragraph body.
    if len(non_empty) > 1 and detect_section_heading(non_empty[0]):
        return f"{non_empty[0]}\n\n{' '.join(non_empty[1:])}"
    return " ".join(non_empty)


def clean_page_blocks(blocks: list[tuple]) -> str:
    """Clean PyMuPDF text blocks into paragraph-delimited UTF-8 text."""
    # PyMuPDF block tuple: (x0, y0, x1, y1, text, block_no, block_type)
    text_blocks = [block for block in blocks if len(block) >= 7 and block[6] == 0]
    cleaned_paragraphs: list[str] = []
    for block in text_blocks:
        cleaned = _clean_block_text(str(block[4]))
        if cleaned:
            cleaned_paragraphs.append(cleaned)
    return "\n\n".join(cleaned_paragraphs).strip()


class PyMuPDFParser:
    """Offline PDF text parser powered by PyMuPDF."""

    source_type: str = "pdf_text"

    def parse(self, pdf_path: Path, paper: PaperSpec) -> list[PageContent]:
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")

        try:
            import pymupdf
        except ImportError as exc:
            raise RuntimeError(
                "pymupdf is required for PyMuPDFParser.parse(). "
                "Install local PDF ingestion dependencies before parsing raw PDFs."
            ) from exc

        pages: list[PageContent] = []
        current_section = ""

        with pymupdf.open(path) as doc:
            if doc.page_count == 0:
                raise ValueError(f"PDF has no pages: {path}")

            for page_idx in range(doc.page_count):
                page = doc.load_page(page_idx)
                blocks = page.get_text("blocks", sort=True)
                page_text = clean_page_blocks(blocks)
                if not page_text:
                    # Fallback to plain text extraction if block mode produced nothing.
                    fallback = _clean_block_text(page.get_text("text"))
                    page_text = fallback

                page_section = current_section
                found_first_heading = False
                for para_idx, paragraph in enumerate(page_text.split("\n\n")):
                    heading = detect_section_heading(paragraph)
                    if heading:
                        if not found_first_heading and (para_idx == 0 or not page_section):
                            page_section = heading
                        found_first_heading = True
                        current_section = heading

                pages.append(
                    PageContent(
                        doc_id=paper.doc_id,
                        paper_short=paper.paper_short,
                        title=paper.title,
                        arxiv_id=paper.arxiv_id,
                        page=page_idx + 1,
                        section=page_section,
                        text=page_text,
                        bbox=None,
                        source_type=self.source_type,
                    )
                )

        return pages
