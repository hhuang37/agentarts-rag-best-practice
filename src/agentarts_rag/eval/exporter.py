"""Evaluation dataset loader and exporter for local A/B runs and AgentArts offline evaluation."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentarts_rag.ingest.models import RetrievedChunk

DEFAULT_MAX_SEGMENT_CHARS: int = 520
DEFAULT_MAX_TOTAL_CHARS: int = 2200
EVAL_CONTEXT_SEPARATOR: str = "\n\n---\n\n"
_ELLIPSIS: str = "..."
_SEGMENT_SPLIT_RE = re.compile(r"\r?\n\s*---\s*\r?\n")
_CITATION_HEADER_RE = re.compile(
    r"^(?:\[\d+\]\s+\[[^\]\n]+\]|\[[^\]\n]+\]\s*\([^)\n]+\)|\[\d+\]\s+\S.*\([^)\n]+\)\s*$)"
)
_SENTENCE_END_RE = re.compile(r"(?:[.!?](?=\s|$)|[。！？])")
_ABBREVIATION_TAIL_RE = re.compile(
    r"(?:\bet al|\be\.g|\bi\.e|\bvs|\bFig|\bSec|\bEq|\bNo)\.$",
    re.IGNORECASE,
)
_CJK_CLAUSE_PUNCT_RE = re.compile(r"[，；、：]")

AGENTARTS_CSV_FIELDS: tuple[str, ...] = (
    "input",
    "context",
    "reference_output",
    "actual_output",
)

AGENTARTS_FULL_CSV_FIELDS: tuple[str, ...] = (
    "id",
    "variant",
    "category",
    "actor_id",
    "input",
    "context",
    "reference_output",
    "actual_output",
    "retrieved_chunk_ids",
    "expected_chunk_ids",
    "evidence_status",
    "trace_id",
)


def load_golden_dataset(path: Path | str) -> list[dict[str, Any]]:
    """Read `evals/golden_12.jsonl` into a list of question dicts."""
    source = Path(path)
    records: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def format_contexts_for_eval(selected_contexts: Sequence[dict[str, Any] | RetrievedChunk]) -> str:
    """Concatenate the actual Top-N selected context passages with citations for AgentArts eval."""
    blocks: list[str] = []
    for idx, item in enumerate(selected_contexts, start=1):
        rc = item if isinstance(item, RetrievedChunk) else RetrievedChunk.model_validate(item)
        c = rc.chunk
        blocks.append(
            f"[{idx}] {c.citation} ({c.chunk_id} | {c.section})\n{c.text.strip()}"
        )
    return "\n\n---\n\n".join(blocks)


def make_run_directory(base_dir: Path | str = Path("evals/runs")) -> Path:
    """Create a timestamped directory under `evals/runs/<timestamp>/`."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(base_dir) / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _normalize_cell(value: Any) -> str:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    if value is None:
        return ""
    return str(value)


def _is_citation_header(line: str) -> bool:
    return bool(_CITATION_HEADER_RE.match(line.strip()))


def _split_header_and_body(segment: str) -> tuple[str, str]:
    stripped = segment.strip()
    if not stripped:
        return "", ""
    lines = stripped.split("\n", 1)
    first_line = lines[0].strip()
    if _is_citation_header(first_line):
        body = lines[1].strip() if len(lines) > 1 else ""
        return first_line, body
    return "", stripped


def _append_ellipsis(prefix: str, max_chars: int, ellipsis: str = _ELLIPSIS) -> str:
    clean = prefix.rstrip()
    if not clean:
        return ellipsis[:max_chars]
    if clean.endswith("."):
        if len(clean) + 1 + len(ellipsis) <= max_chars:
            return f"{clean} {ellipsis}"
        clean = clean.rstrip(".").rstrip()
    if not clean:
        return ellipsis[:max_chars]
    allowed = max_chars - len(ellipsis)
    if len(clean) > allowed:
        clean = clean[:allowed].rstrip()
    return f"{clean}{ellipsis}"


def _trim_text_cleanly(text: str, max_chars: int, ellipsis: str = _ELLIPSIS) -> str:
    """Trim text to <= max_chars at a sentence or word boundary with a trailing ellipsis."""
    cleaned = text.strip()
    if max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= len(ellipsis):
        return cleaned[:max_chars]

    limit = max_chars - len(ellipsis)
    min_sentence_cut = max(1, int(limit * 0.55))

    # 1) Prefer cutting at a sentence boundary within [55%..100%] of the available budget.
    best_sentence_prefix: str | None = None
    for match in _SENTENCE_END_RE.finditer(cleaned[: limit + 1]):
        end = match.end()
        if end < min_sentence_cut or end > limit:
            continue
        candidate_prefix = cleaned[:end].rstrip()
        if not candidate_prefix or _ABBREVIATION_TAIL_RE.search(candidate_prefix):
            continue
        if candidate_prefix.endswith("."):
            if len(candidate_prefix) + 1 + len(ellipsis) <= max_chars:
                best_sentence_prefix = candidate_prefix
        elif len(candidate_prefix) + len(ellipsis) <= max_chars:
            best_sentence_prefix = candidate_prefix

    if best_sentence_prefix is not None:
        return _append_ellipsis(best_sentence_prefix, max_chars, ellipsis)

    # 2) Fall back to a clean word boundary (whitespace) when available.
    if limit < len(cleaned) and cleaned[limit].isspace():
        word_prefix = cleaned[:limit].rstrip()
    else:
        word_match = re.search(r"\s+\S*$", cleaned[:limit])
        if word_match is not None and word_match.start() >= max(1, int(limit * 0.4)):
            word_prefix = cleaned[: word_match.start()].rstrip()
        else:
            word_prefix = ""

    if word_prefix:
        trimmed_punct = word_prefix.rstrip(",;:-–—([{")
        if trimmed_punct:
            word_prefix = trimmed_punct
        return _append_ellipsis(word_prefix, max_chars, ellipsis)

    # 3) For spaceless CJK text, prefer cutting at a clause punctuation mark.
    min_clause_cut = max(1, int(limit * 0.5))
    clause_cut: int | None = None
    for match in _CJK_CLAUSE_PUNCT_RE.finditer(cleaned[:limit]):
        if match.start() >= min_clause_cut:
            clause_cut = match.start()
    if clause_cut is not None:
        return _append_ellipsis(cleaned[:clause_cut], max_chars, ellipsis)

    # 4) Final hard-cut fallback (e.g., long URLs or unbroken tokens).
    return _append_ellipsis(cleaned[:limit], max_chars, ellipsis)


def _render_segment(header: str, body: str, max_chars: int) -> str:
    if header:
        body_budget = max_chars - len(header) - 1
        if not body or body_budget < len(_ELLIPSIS) + 1:
            return header
        trimmed = _trim_text_cleanly(body, body_budget)
        return f"{header}\n{trimmed}" if trimmed else header
    return _trim_text_cleanly(body, max_chars)


def compact_eval_context(
    context: str,
    *,
    max_segment_chars: int = DEFAULT_MAX_SEGMENT_CHARS,
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
) -> str:
    """Compact multi-evidence evaluation context while preserving every full citation header.

    Splits multi-evidence blocks separated by `---`, preserves every full citation header line
    (e.g. `[1] [Paper, p.X] (chunk_id | section)`), trims each segment body at a sentence or word
    boundary with an ellipsis when needed, and caps the combined context at `max_total_chars`.
    """
    if max_segment_chars <= 0:
        raise ValueError("max_segment_chars must be positive")
    if max_total_chars <= 0:
        raise ValueError("max_total_chars must be positive")
    if not context:
        return ""

    raw_segments = _SEGMENT_SPLIT_RE.split(context)
    if len(context) <= max_total_chars and all(
        len(seg) <= max_segment_chars for seg in raw_segments
    ):
        return context

    parsed = [_split_header_and_body(seg) for seg in raw_segments if seg.strip()]
    if not parsed:
        return ""

    compacted = [
        _render_segment(header, body, max_segment_chars) for header, body in parsed
    ]
    joined = EVAL_CONTEXT_SEPARATOR.join(compacted)
    if len(joined) <= max_total_chars:
        return joined

    sep_total = len(EVAL_CONTEXT_SEPARATOR) * max(len(parsed) - 1, 0)
    headers_total = sum(len(header) for header, _ in parsed)
    pool = max_total_chars - sep_total - headers_total

    if pool <= 0:
        # Preserve every full citation header line intact even under extreme budgets.
        return EVAL_CONTEXT_SEPARATOR.join(
            header for header, _ in parsed if header
        )

    # Water-fill remaining total budget across segment bodies so short segments stay intact.
    needs: list[int] = []
    for (header, _), rendered in zip(parsed, compacted, strict=True):
        needs.append(max(0, len(rendered) - len(header)))

    alloc = [0] * len(parsed)
    remaining_pool = pool
    ordered = sorted(range(len(parsed)), key=lambda idx: needs[idx])
    for pos, idx in enumerate(ordered):
        remaining_count = len(ordered) - pos
        fair_share = remaining_pool // remaining_count
        grant = min(needs[idx], fair_share)
        alloc[idx] = grant
        remaining_pool -= grant

    final_segments: list[str] = []
    for (header, body), grant in zip(parsed, alloc, strict=True):
        seg_budget = min(max_segment_chars, len(header) + grant)
        final_segments.append(_render_segment(header, body, seg_budget))

    return EVAL_CONTEXT_SEPARATOR.join(final_segments)


def _prepare_eval_rows(
    rows: Sequence[dict[str, Any]],
    *,
    compact_context: bool = False,
    max_segment_chars: int = DEFAULT_MAX_SEGMENT_CHARS,
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
) -> list[dict[str, Any]]:
    if not compact_context:
        return list(rows)
    prepared: list[dict[str, Any]] = []
    for row in rows:
        updated = dict(row)
        updated["context"] = compact_eval_context(
            _normalize_cell(row.get("context")),
            max_segment_chars=max_segment_chars,
            max_total_chars=max_total_chars,
        )
        prepared.append(updated)
    return prepared


def write_eval_csv(
    path: Path | str,
    rows: Sequence[dict[str, Any]],
    *,
    fieldnames: Sequence[str] = AGENTARTS_CSV_FIELDS,
    compact_context: bool = False,
    max_segment_chars: int = DEFAULT_MAX_SEGMENT_CHARS,
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
) -> Path:
    """Write evaluation rows to a UTF-8 (no BOM) CSV with an exact column list."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fieldnames)
    prepared_rows = _prepare_eval_rows(
        rows,
        compact_context=compact_context,
        max_segment_chars=max_segment_chars,
        max_total_chars=max_total_chars,
    )
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in prepared_rows:
            flat_row = {field: _normalize_cell(row.get(field)) for field in fields}
            writer.writerow(flat_row)
    return target


def write_eval_turns_jsonl(
    path: Path | str,
    rows: Sequence[dict[str, Any]],
    *,
    compact_context: bool = False,
    max_segment_chars: int = DEFAULT_MAX_SEGMENT_CHARS,
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
) -> Path:
    """Write rows in Huawei Cloud AgentArts official `{"turns": [...]}` JSONL schema."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    prepared_rows = _prepare_eval_rows(
        rows,
        compact_context=compact_context,
        max_segment_chars=max_segment_chars,
        max_total_chars=max_total_chars,
    )
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for row in prepared_rows:
            turn = {field: _normalize_cell(row.get(field)) for field in AGENTARTS_CSV_FIELDS}
            handle.write(json.dumps({"turns": [turn]}, ensure_ascii=False) + "\n")
    return target


def compact_eval_turns_jsonl(
    source_path: Path | str,
    target_path: Path | str,
    *,
    max_segment_chars: int = DEFAULT_MAX_SEGMENT_CHARS,
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
) -> Path:
    """Read an official `{"turns": [...]}` JSONL file and write a context-compacted copy."""
    source = Path(source_path)
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    compacted_records: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            raw_turns = record.get("turns")
            if not isinstance(raw_turns, list):
                raise ValueError("Expected each JSONL record to contain a `turns` list")
            compacted_turns: list[dict[str, str]] = []
            for turn in raw_turns:
                normalized = {
                    field: _normalize_cell(turn.get(field)) for field in AGENTARTS_CSV_FIELDS
                }
                normalized["context"] = compact_eval_context(
                    normalized["context"],
                    max_segment_chars=max_segment_chars,
                    max_total_chars=max_total_chars,
                )
                compacted_turns.append(normalized)
            compacted_records.append({"turns": compacted_turns})

    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for record in compacted_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target


def export_eval_run(
    output_dir: Path | str,
    *,
    summary: dict[str, Any],
    details: Sequence[dict[str, Any]],
    dataset_rows: Sequence[dict[str, Any]],
    compact_upload_context: bool = True,
    max_segment_chars: int = DEFAULT_MAX_SEGMENT_CHARS,
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS,
) -> dict[str, Path]:
    """Write run summaries, full metadata exports, and strict AgentArts upload CSV/JSONL files.

    Full exports (`agentarts_eval_full.jsonl`, `agentarts_eval_full.csv`) always retain untrimmed
    contexts, while strict cloud-upload exports apply `compact_eval_context` by default to avoid
    LLM-as-a-Judge timeouts on long multi-chunk passages.
    """
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    summary_path = target / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    details_path = target / "details.jsonl"
    with details_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in details:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    full_jsonl_path = target / "agentarts_eval_full.jsonl"
    with full_jsonl_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in dataset_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    dataset_jsonl_path = write_eval_turns_jsonl(
        target / "agentarts_eval_dataset.jsonl",
        dataset_rows,
        compact_context=compact_upload_context,
        max_segment_chars=max_segment_chars,
        max_total_chars=max_total_chars,
    )
    dataset_csv_path = write_eval_csv(
        target / "agentarts_eval_dataset.csv",
        dataset_rows,
        fieldnames=AGENTARTS_CSV_FIELDS,
        compact_context=compact_upload_context,
        max_segment_chars=max_segment_chars,
        max_total_chars=max_total_chars,
    )
    full_csv_path = write_eval_csv(
        target / "agentarts_eval_full.csv",
        dataset_rows,
        fieldnames=AGENTARTS_FULL_CSV_FIELDS,
        compact_context=False,
    )

    exported: dict[str, Path] = {
        "summary_json": summary_path,
        "details_jsonl": details_path,
        "agentarts_jsonl": dataset_jsonl_path,
        "agentarts_csv": dataset_csv_path,
        "agentarts_full_jsonl": full_jsonl_path,
        "agentarts_full_csv": full_csv_path,
    }

    variants = {
        str(row.get("variant")).strip()
        for row in dataset_rows
        if row.get("variant") is not None and str(row.get("variant")).strip()
    }
    rerank_on_rows = [row for row in dataset_rows if row.get("variant") == "rerank_on"]
    if len(variants) > 1 and rerank_on_rows:
        exported["agentarts_rerank_on_csv"] = write_eval_csv(
            target / "agentarts_eval_dataset_rerank_on.csv",
            rerank_on_rows,
            fieldnames=AGENTARTS_CSV_FIELDS,
            compact_context=compact_upload_context,
            max_segment_chars=max_segment_chars,
            max_total_chars=max_total_chars,
        )
        exported["agentarts_rerank_on_jsonl"] = write_eval_turns_jsonl(
            target / "agentarts_eval_dataset_rerank_on.jsonl",
            rerank_on_rows,
            compact_context=compact_upload_context,
            max_segment_chars=max_segment_chars,
            max_total_chars=max_total_chars,
        )

    return exported
