"""Build and persist the local hybrid index (Qdrant Local + BM25) from chunks.jsonl."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from agentarts_rag.config import Settings, get_settings
from agentarts_rag.ingest.chunker import read_chunks_jsonl
from agentarts_rag.retrieval.factory import build_embedder
from agentarts_rag.retrieval.local_hybrid import LocalHybridRetriever


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build persistent Qdrant Local + BM25 hybrid index "
            "from data/processed/chunks.jsonl."
        )
    )
    parser.add_argument(
        "--embedder",
        choices=("offline", "local_bge", "openai_api", "maas"),
        default="offline",
        help=(
            "Embedding provider: `offline` (hashed zero-download, default), "
            "`local_bge` (local ONNX via fastembed, zero cloud cost), "
            "or `openai_api` (OpenAI-compatible / MaaS embeddings API)."
        ),
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=None,
        help="Override path to chunks.jsonl (defaults to settings.chunks_path).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Override target index directory (defaults to settings.local_index_dir).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, settings: Settings | None = None) -> int:
    args = parse_args(argv)
    cfg = settings or get_settings()

    chunks_path = args.chunks_path or cfg.chunks_path
    index_dir = args.index_dir or cfg.local_index_dir

    if not chunks_path.is_file():
        print(f"[ERROR] Chunks snapshot not found: {chunks_path}", file=sys.stderr)
        print("Run `uv run python scripts/build_chunks.py` first.", file=sys.stderr)
        return 1

    chunks = read_chunks_jsonl(chunks_path)
    if not chunks:
        print(f"[ERROR] No chunks loaded from {chunks_path}", file=sys.stderr)
        return 1

    if args.embedder in {"openai_api", "maas"} and cfg.effective_embedding_api_key is None:
        print(
            "[ERROR] LLM_API_KEY / MAAS_API_KEY / MAAS_EMBEDDING_API_KEY is required "
            f"for --embedder {args.embedder}.",
            file=sys.stderr,
        )
        return 1

    embedder = build_embedder(cfg, embedder_backend=args.embedder)

    retriever = LocalHybridRetriever(embedder=embedder)
    try:
        retriever.index(chunks)
        saved_dir = retriever.save(index_dir)
    finally:
        retriever.close()

    # Verify reload from disk cleanly
    with LocalHybridRetriever.load(saved_dir, embedder=embedder) as reloaded:
        smoke_hits = reloaded.retrieve("LoRA low-rank adaptation inference latency", top_k=3)

    counts = Counter(c.doc_id for c in chunks)
    model_label = getattr(embedder, "model_name", None) or getattr(embedder, "model", None)
    print(f"Built local hybrid index (Qdrant Local + BM25) at: {saved_dir}")
    print(
        f"Embedder: {type(embedder).__name__}"
        + (f" ({model_label})" if model_label else "")
        + f" (dim={embedder.dimension})"
    )
    print(f"Total indexed chunks: {len(chunks)}")
    for doc_id, count in sorted(counts.items()):
        print(f"  - {doc_id}: {count} chunks")
    print(
        "Reload verification Top-3:",
        [f"{hit.chunk.chunk_id}({hit.score:.4f})" for hit in smoke_hits],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
