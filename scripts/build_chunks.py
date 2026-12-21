"""Parse the 4 classic AI papers in `data/raw/` and build `data/processed/chunks.jsonl`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from agentarts_rag.ingest.chunker import ParagraphPageChunker, write_chunks_jsonl
from agentarts_rag.ingest.models import CORE_PAPERS, Chunk
from agentarts_rag.ingest.parser import PyMuPDFParser


def build_all_chunks(
    raw_dir: Path,
    output_path: Path,
    *,
    target_chars: int = 2400,
    max_chars: int = 2800,
    overlap_chars: int = 360,
) -> tuple[list[Chunk], list[dict[str, int | str]]]:
    """Parse all 4 core papers, chunk deterministically, and write JSONL snapshot."""
    parser = PyMuPDFParser()
    chunker = ParagraphPageChunker(
        target_chars=target_chars,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )

    all_chunks: list[Chunk] = []
    stats: list[dict[str, int | str]] = []

    for paper in CORE_PAPERS:
        pdf_path = raw_dir / paper.filename
        if not pdf_path.is_file():
            raise FileNotFoundError(
                f"Missing PDF {pdf_path}. Run `python scripts/download_papers.py` first."
            )
        pages = parser.parse(pdf_path, paper)
        chunks = chunker.chunk_pages(pages)
        all_chunks.extend(chunks)
        avg_chars = int(sum(len(c.text) for c in chunks) / len(chunks)) if chunks else 0
        stats.append(
            {
                "doc_id": paper.doc_id,
                "paper_short": paper.paper_short,
                "arxiv_id": paper.arxiv_id,
                "pages": len(pages),
                "chunks": len(chunks),
                "avg_chars": avg_chars,
            }
        )

    write_chunks_jsonl(all_chunks, output_path)
    return all_chunks, stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse downloaded PDFs and export deterministic chunks to JSONL."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing downloaded PDFs (default: data/raw).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/chunks.jsonl"),
        help="Output JSONL path (default: data/processed/chunks.jsonl).",
    )
    parser.add_argument("--target-chars", type=int, default=2400)
    parser.add_argument("--max-chars", type=int, default=2800)
    parser.add_argument("--overlap-chars", type=int, default=360)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    all_chunks, stats = build_all_chunks(
        args.raw_dir,
        args.output,
        target_chars=args.target_chars,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
    )

    total_pages = sum(int(row["pages"]) for row in stats)
    total_chunks = sum(int(row["chunks"]) for row in stats)

    print("=== Corpus Chunking Summary ===")
    print(f"{'doc_id':18} {'paper_short':26} {'pages':>6} {'chunks':>7} {'avg_chars':>10}")
    print("-" * 73)
    for row in stats:
        print(
            f"{str(row['doc_id']):18} {str(row['paper_short']):26} "
            f"{int(row['pages']):6d} {int(row['chunks']):7d} {int(row['avg_chars']):10d}"
        )
    print("-" * 73)
    print(f"{'TOTAL':45} {total_pages:6d} {total_chunks:7d}")
    print(f"Wrote {len(all_chunks)} chunks to {args.output}")

    print("\n=== Sample Citations ===")
    seen_docs: set[str] = set()
    for chunk in all_chunks:
        if chunk.doc_id in seen_docs:
            continue
        seen_docs.add(chunk.doc_id)
        preview = " ".join(chunk.text.split())[:140]
        section_label = chunk.section or "(no section detected)"
        print(
            f"- {chunk.citation} | id={chunk.chunk_id} | section={section_label!r}\n"
            f"  preview: {preview}..."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
