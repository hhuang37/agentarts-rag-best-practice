"""Document ingestion models, PDF parser contracts, and deterministic chunking."""

from agentarts_rag.ingest.chunker import (
    ParagraphPageChunker,
    format_chunk_id,
    read_chunks_jsonl,
    write_chunks_jsonl,
)
from agentarts_rag.ingest.models import (
    CORE_PAPERS,
    PAPER_BY_DOC_ID,
    Chunk,
    PageContent,
    PaperSpec,
    RetrievedChunk,
)
from agentarts_rag.ingest.parser import DocumentParser, PyMuPDFParser, detect_section_heading

__all__ = [
    "CORE_PAPERS",
    "PAPER_BY_DOC_ID",
    "Chunk",
    "DocumentParser",
    "PageContent",
    "PaperSpec",
    "ParagraphPageChunker",
    "PyMuPDFParser",
    "RetrievedChunk",
    "detect_section_heading",
    "format_chunk_id",
    "read_chunks_jsonl",
    "write_chunks_jsonl",
]
