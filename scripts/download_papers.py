"""Download the 4 classic AI papers from arXiv into `data/raw/` and validate each PDF."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import httpx
import pymupdf

from agentarts_rag.ingest.models import CORE_PAPERS, PaperSpec

USER_AGENT = "agentarts-rag-best-practice/0.1 (educational-research)"


def validate_pdf(pdf_path: Path) -> int:
    """Validate that `pdf_path` exists, is non-empty, starts with `%PDF-`, and opens in PyMuPDF."""
    if not pdf_path.is_file():
        raise ValueError(f"Missing PDF file: {pdf_path}")
    size = pdf_path.stat().st_size
    if size <= 0:
        raise ValueError(f"Empty PDF file: {pdf_path}")
    with pdf_path.open("rb") as handle:
        header = handle.read(5)
    if header != b"%PDF-":
        raise ValueError(f"Invalid PDF header in {pdf_path}: {header!r}")
    with pymupdf.open(pdf_path) as doc:
        if doc.page_count <= 0:
            raise ValueError(f"PDF has 0 pages: {pdf_path}")
        return doc.page_count


def download_paper(
    paper: PaperSpec,
    output_dir: Path,
    *,
    force: bool = False,
    timeout: float = 60.0,
    retries: int = 3,
) -> tuple[Path, int, bool]:
    """Download one paper if missing/invalid or `force=True`.

    Returns `(target_path, page_count, downloaded_now)`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / paper.filename

    if not force and target.is_file():
        try:
            pages = validate_pdf(target)
            return target, pages, False
        except ValueError:
            # Re-download corrupted local file.
            pass

    tmp_path = target.with_suffix(".pdf.part")
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            with httpx.Client(
                follow_redirects=True,
                timeout=timeout,
                headers={"User-Agent": USER_AGENT},
            ) as client:
                with client.stream("GET", paper.pdf_url) as response:
                    response.raise_for_status()
                    with tmp_path.open("wb") as handle:
                        for chunk in response.iter_bytes(chunk_size=65536):
                            if chunk:
                                handle.write(chunk)
            pages = validate_pdf(tmp_path)
            tmp_path.replace(target)
            return target, pages, True
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(1.5 * attempt)

    raise RuntimeError(
        f"Failed to download {paper.doc_id} ({paper.arxiv_id}) after {retries} attempts: "
        f"{last_error}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download the 4 core arXiv papers to data/raw/.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Destination directory for raw PDFs (default: data/raw).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download PDFs even if valid files already exist.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"Target directory: {args.output_dir.resolve()}")
    for paper in CORE_PAPERS:
        path, pages, downloaded = download_paper(paper, args.output_dir, force=args.force)
        size_kb = path.stat().st_size / 1024
        status = "DOWNLOADED" if downloaded else "CACHED"
        print(
            f"[{status:10}] {paper.doc_id:18} arXiv:{paper.arxiv_id} "
            f"| {pages:2d} pages | {size_kb:7.1f} KB | {path.name}"
        )
    print("All 4 papers downloaded and validated successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
