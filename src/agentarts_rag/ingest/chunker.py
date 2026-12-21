"""Deterministic page- and paragraph-boundary chunker plus JSONL I/O."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from agentarts_rag.ingest.models import Chunk, PageContent
from agentarts_rag.ingest.parser import detect_section_heading

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def format_chunk_id(doc_id: str, page: int, chunk_index: int) -> str:
    """Format deterministic chunk identifiers: `{doc_id}_p{page:02d}_c{idx:02d}`."""
    return f"{doc_id}_p{page:02d}_c{chunk_index:02d}"


def _split_oversized_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Split a paragraph larger than `max_chars` on sentence or word boundaries."""
    text = paragraph.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    pieces: list[str] = []
    buffer = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            if buffer:
                pieces.append(buffer)
                buffer = ""
            # Fallback: split long sentence/table text by whitespace words.
            words = sentence.split()
            word_buf = ""
            for word in words:
                if len(word) > max_chars:
                    if word_buf:
                        pieces.append(word_buf)
                        word_buf = ""
                    for start in range(0, len(word), max_chars):
                        pieces.append(word[start : start + max_chars])
                    continue
                candidate = f"{word_buf} {word}".strip()
                if len(candidate) <= max_chars:
                    word_buf = candidate
                else:
                    if word_buf:
                        pieces.append(word_buf)
                    word_buf = word
            if word_buf:
                pieces.append(word_buf)
            continue

        candidate = f"{buffer} {sentence}".strip()
        if len(candidate) <= max_chars:
            buffer = candidate
        else:
            if buffer:
                pieces.append(buffer)
            buffer = sentence

    if buffer:
        pieces.append(buffer)
    return pieces


def _extract_overlap_tail(text: str, overlap_chars: int) -> str:
    """Take up to `overlap_chars` from the end of `text`, snapped cleanly to a word boundary."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text.strip()
    raw_tail = text[-overlap_chars:]
    first_space = raw_tail.find(" ")
    if 0 <= first_space < len(raw_tail) - 1:
        return raw_tail[first_space + 1 :].strip()
    return raw_tail.strip()


class ParagraphPageChunker:
    """Chunk parsed pages along page and paragraph boundaries with controlled overlap.

    Default thresholds target ~500–700 tokens (~2000–2800 English chars) with
    ~80–100 tokens (~360 chars) of overlap between adjacent chunks on the same page.
    """

    def __init__(
        self,
        *,
        target_chars: int = 2400,
        max_chars: int = 2800,
        overlap_chars: int = 360,
    ) -> None:
        if target_chars <= 0 or max_chars <= 0:
            raise ValueError("target_chars and max_chars must be positive")
        if target_chars > max_chars:
            raise ValueError("target_chars cannot exceed max_chars")
        if overlap_chars < 0 or overlap_chars >= target_chars:
            raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < target_chars")

        self.target_chars = target_chars
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def chunk_page(self, page: PageContent) -> list[Chunk]:
        """Split a single page into deterministic chunks."""
        raw_paragraphs = [p.strip() for p in page.text.split("\n\n") if p.strip()]
        if not raw_paragraphs:
            return []

        units: list[tuple[str, str]] = []
        active_section = page.section
        for para in raw_paragraphs:
            heading = detect_section_heading(para)
            if heading:
                active_section = heading
            for part in _split_oversized_paragraph(para, self.max_chars):
                units.append((active_section, part))

        chunk_payloads: list[tuple[str, str]] = []
        current_parts: list[str] = []
        current_section = units[0][0]
        current_len = 0

        for unit_section, unit_text in units:
            if not current_parts:
                current_parts = [unit_text]
                current_section = unit_section
                current_len = len(unit_text)
                continue

            projected_len = current_len + 2 + len(unit_text)
            if projected_len <= self.target_chars or (
                current_len < self.target_chars // 2 and projected_len <= self.max_chars
            ):
                current_parts.append(unit_text)
                current_len = projected_len
                if not current_section and unit_section:
                    current_section = unit_section
                continue

            emitted_text = "\n\n".join(current_parts)
            chunk_payloads.append((current_section, emitted_text))

            overlap = _extract_overlap_tail(emitted_text, self.overlap_chars)
            if overlap and len(overlap) + 2 + len(unit_text) <= self.max_chars:
                current_parts = [overlap, unit_text]
                current_len = len(overlap) + 2 + len(unit_text)
            else:
                current_parts = [unit_text]
                current_len = len(unit_text)
            current_section = unit_section

        if current_parts:
            chunk_payloads.append((current_section, "\n\n".join(current_parts)))

        chunks: list[Chunk] = []
        for idx, (section, text) in enumerate(chunk_payloads, start=1):
            chunks.append(
                Chunk(
                    chunk_id=format_chunk_id(page.doc_id, page.page, idx),
                    doc_id=page.doc_id,
                    paper_short=page.paper_short,
                    title=page.title,
                    arxiv_id=page.arxiv_id,
                    page=page.page,
                    section=section,
                    chunk_index=idx,
                    text=text,
                    bbox=page.bbox,
                    source_type=page.source_type,
                )
            )
        return chunks

    def chunk_pages(self, pages: Sequence[PageContent]) -> list[Chunk]:
        """Split a sequence of pages into deterministic chunks."""
        all_chunks: list[Chunk] = []
        for page in pages:
            all_chunks.extend(self.chunk_page(page))
        return all_chunks


def write_chunks_jsonl(chunks: Sequence[Chunk], path: Path) -> Path:
    """Write chunks as UTF-8 JSONL (one serialized `Chunk` per line)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(chunk.model_dump_json() + "\n")
    return target


def read_chunks_jsonl(path: Path) -> list[Chunk]:
    """Read and validate chunks from a UTF-8 JSONL file."""
    source = Path(path)
    chunks: list[Chunk] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            chunks.append(Chunk.model_validate_json(stripped))
    return chunks
