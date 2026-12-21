"""Validation tests for the fixed 12-question golden evaluation dataset."""

from __future__ import annotations

import json
from pathlib import Path

from agentarts_rag.ingest.chunker import read_chunks_jsonl
from agentarts_rag.ingest.models import PAPER_BY_DOC_ID

ROOT_DIR = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT_DIR / "evals" / "golden_12.jsonl"
CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "chunks.jsonl"

REQUIRED_FIELDS = {
    "id",
    "category",
    "actor_id",
    "query",
    "expected_papers",
    "expected_criteria",
    "expected_chunk_ids",
    "expected_refusal",
    "reference_output",
}


def test_golden_12_schema_and_contents() -> None:
    assert GOLDEN_PATH.is_file(), f"Missing evaluation set: {GOLDEN_PATH}"
    assert CHUNKS_PATH.is_file(), f"Missing chunks snapshot: {CHUNKS_PATH}"

    all_chunk_ids = {chunk.chunk_id for chunk in read_chunks_jsonl(CHUNKS_PATH)}
    assert len(all_chunk_ids) == 188

    lines = [line.strip() for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 12

    records = [json.loads(line) for line in lines]
    assert [r["id"] for r in records] == [f"Q{idx:02d}" for idx in range(1, 13)]

    by_id = {r["id"]: r for r in records}
    valid_doc_ids = set(PAPER_BY_DOC_ID.keys())

    for record in records:
        assert REQUIRED_FIELDS.issubset(record.keys())
        assert isinstance(record["category"], str) and record["category"].strip()
        assert isinstance(record["actor_id"], str) and record["actor_id"].strip()
        assert isinstance(record["query"], str) and record["query"].strip()
        assert isinstance(record["expected_criteria"], str) and record["expected_criteria"].strip()
        assert isinstance(record["reference_output"], str) and record["reference_output"].strip()
        assert isinstance(record["expected_papers"], list)
        assert set(record["expected_papers"]).issubset(valid_doc_ids)
        assert isinstance(record["expected_chunk_ids"], list)
        assert isinstance(record["expected_refusal"], bool)

    # Q01-Q09: verified non-empty expected_chunk_ids existing in chunks.jsonl
    for idx in range(1, 10):
        qid = f"Q{idx:02d}"
        rec = by_id[qid]
        assert rec["expected_refusal"] is False
        assert 1 <= len(rec["expected_chunk_ids"]) <= 4
        assert set(rec["expected_chunk_ids"]).issubset(all_chunk_ids)

    # Memory & isolation actors
    assert by_id["Q08"]["actor_id"] == "researcher_alex"
    assert by_id["Q09"]["actor_id"] == "researcher_sam"

    # Out-of-corpus refusal questions expect no source papers or chunk IDs
    for qid in ("Q10", "Q11", "Q12"):
        assert by_id[qid]["expected_papers"] == []
        assert by_id[qid]["expected_chunk_ids"] == []
        assert by_id[qid]["expected_refusal"] is True
