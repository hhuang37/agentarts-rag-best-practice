"""Unit tests for evaluation metrics (strict Recall@K denominator) and offline A/B export."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from agentarts_rag.config import Settings
from agentarts_rag.eval.exporter import (
    AGENTARTS_CSV_FIELDS,
    AGENTARTS_FULL_CSV_FIELDS,
    DEFAULT_MAX_SEGMENT_CHARS,
    DEFAULT_MAX_TOTAL_CHARS,
    compact_eval_context,
    compact_eval_turns_jsonl,
    export_eval_run,
)
from agentarts_rag.eval.metrics import (
    check_alex_preference_format,
    check_citation_format,
    check_refusal,
    compute_hit_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
RUN_EVAL_SCRIPT = ROOT_DIR / "scripts" / "run_eval.py"


def _load_run_eval_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_eval", RUN_EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_recall_at_k_uses_full_expected_denominator_and_catches_misses() -> None:
    expected = ["c1", "c2", "c3", "c4"]

    # Partial recall in Top-4: only 2 of 4 expected retrieved -> Recall@4 = 0.5 < 1.0
    retrieved_partial = ["c1", "x1", "c3", "x2", "c2", "c4"]
    assert compute_hit_at_k(retrieved_partial, expected, 4) == 1.0
    assert math.isclose(compute_precision_at_k(retrieved_partial, expected, 4), 0.5)
    assert math.isclose(compute_recall_at_k(retrieved_partial, expected, 4), 0.5)
    assert compute_recall_at_k(retrieved_partial, expected, 4) < 1.0

    # Top-2 all relevant, but 4 expected total -> Precision@2 = 1.0, Recall@2 = 0.5 (NOT 1.0!)
    retrieved_top2_hits = ["c1", "c2", "x1", "x2"]
    assert math.isclose(compute_precision_at_k(retrieved_top2_hits, expected, 2), 1.0)
    assert math.isclose(compute_recall_at_k(retrieved_top2_hits, expected, 2), 0.5)

    # Duplicate IDs cannot inflate Recall@4
    retrieved_dups = ["c1", "c1", "c1", "c1"]
    assert math.isclose(compute_recall_at_k(retrieved_dups, expected, 4), 0.25)

    # Total miss
    assert compute_hit_at_k(["x1", "x2", "x3", "x4"], expected, 4) == 0.0
    assert compute_recall_at_k(["x1", "x2", "x3", "x4"], expected, 4) == 0.0


def test_refusal_citation_and_alex_preference_checkers() -> None:
    assert check_refusal("insufficient", "无法基于当前知识库回答（安全拒答）。") is True
    assert check_refusal("sufficient", "无法回答") is False

    assert check_citation_format("LoRA 合并权重无延迟 [LoRA, p.2]。") is True
    assert check_citation_format("LoRA 合并权重无延迟 [LoRA, KB #3]。") is True
    assert check_citation_format("LoRA 合并权重无延迟 [LoRA, p. 4 #3]。") is True
    assert check_citation_format("LoRA 合并权重无延迟。") is False

    alex_answer = (
        "一句话结论：极小秩即可生效 [LoRA, p.10]。\n"
        "- 要点 1：r=1~4 接近全量微调 [LoRA, p.10]\n"
        "- 要点 2：工程成本与局限：显存降低但跨语言迁移受限 [LoRA, p.5]"
    )
    sam_answer = "LoRA 通过低秩分解冻结原权重并减少训练参数量 [LoRA, p.2]。"
    assert check_alex_preference_format(alex_answer) is True
    assert check_alex_preference_format(sam_answer) is False


def test_end_to_end_offline_eval_export(tmp_path: Path) -> None:
    module = _load_run_eval_module()
    cfg = Settings(
        _env_file=None,
        rag_offline_mode=True,
        retriever_backend="local",
        chunks_path=ROOT_DIR / "data" / "processed" / "chunks.jsonl",
        local_index_dir=tmp_path / "nonexistent_index_triggers_in_memory",
        golden_eval_path=ROOT_DIR / "evals" / "golden_12.jsonl",
    )

    out_dir = tmp_path / "eval_run"
    summary, paths = module.run_ab_evaluation(
        settings=cfg,
        mode="offline",
        output_dir=out_dir,
        coarse_top_k=12,
        final_top_n=4,
    )

    assert paths["summary_json"].is_file()
    assert paths["details_jsonl"].is_file()
    assert paths["agentarts_jsonl"].is_file()
    assert paths["agentarts_csv"].is_file()
    assert paths["agentarts_full_jsonl"].is_file()
    assert paths["agentarts_full_csv"].is_file()
    assert paths["agentarts_rerank_on_csv"].is_file()
    assert paths["agentarts_rerank_on_jsonl"].is_file()

    assert summary["variants"]["rerank_on"]["refusal_accuracy"] == 1.0
    assert summary["variants"]["rerank_on"]["citation_format_rate"] == 1.0
    assert summary["variants"]["rerank_on"]["alex_preference_format_ok"] is True
    assert summary["variants"]["rerank_on"]["sam_isolation_ok"] is True

    # 12 questions * 2 A/B variants = 24 exported full-metadata rows
    full_jsonl_rows = [
        json.loads(line)
        for line in paths["agentarts_full_jsonl"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(full_jsonl_rows) == 24
    for row in full_jsonl_rows:
        assert set(AGENTARTS_FULL_CSV_FIELDS).issubset(row.keys())
        assert row["input"]
        assert row["context"]
        assert row["reference_output"]
        assert row["actual_output"]
        assert row["trace_id"]
        assert isinstance(row["retrieved_chunk_ids"], list) and len(row["retrieved_chunk_ids"]) == 4

    expected_strict_header = ["input", "context", "reference_output", "actual_output"]
    assert list(AGENTARTS_CSV_FIELDS) == expected_strict_header

    # Strict 4-column all-variants CSV (UTF-8 without BOM)
    raw_csv_bytes = paths["agentarts_csv"].read_bytes()
    assert not raw_csv_bytes.startswith(b"\xef\xbb\xbf")
    with paths["agentarts_csv"].open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == expected_strict_header
        csv_rows = list(reader)
    assert len(csv_rows) == 24
    for row in csv_rows:
        assert list(row.keys()) == expected_strict_header

    # Strict 4-column rerank_on-only CSV (UTF-8 without BOM)
    raw_rerank_bytes = paths["agentarts_rerank_on_csv"].read_bytes()
    assert not raw_rerank_bytes.startswith(b"\xef\xbb\xbf")
    with paths["agentarts_rerank_on_csv"].open("r", encoding="utf-8", newline="") as handle:
        rerank_reader = csv.DictReader(handle)
        assert rerank_reader.fieldnames == expected_strict_header
        rerank_rows = list(rerank_reader)
    assert len(rerank_rows) == 12
    expected_rerank_inputs = [r["input"] for r in full_jsonl_rows if r["variant"] == "rerank_on"]
    assert [r["input"] for r in rerank_rows] == expected_rerank_inputs

    # Official AgentArts turns-wrapped JSONL (all 24 rows, UTF-8 without BOM)
    raw_turns_bytes = paths["agentarts_jsonl"].read_bytes()
    assert not raw_turns_bytes.startswith(b"\xef\xbb\xbf")
    turns_rows = [
        json.loads(line)
        for line in paths["agentarts_jsonl"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(turns_rows) == 24
    for obj in turns_rows:
        assert list(obj.keys()) == ["turns"]
        assert isinstance(obj["turns"], list) and len(obj["turns"]) == 1
        assert list(obj["turns"][0].keys()) == expected_strict_header

    # Official AgentArts turns-wrapped JSONL (12 rerank_on rows, UTF-8 without BOM)
    raw_rerank_turns_bytes = paths["agentarts_rerank_on_jsonl"].read_bytes()
    assert not raw_rerank_turns_bytes.startswith(b"\xef\xbb\xbf")
    rerank_turns_rows = [
        json.loads(line)
        for line in paths["agentarts_rerank_on_jsonl"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rerank_turns_rows) == 12
    for obj in rerank_turns_rows:
        assert list(obj.keys()) == ["turns"]
        assert isinstance(obj["turns"], list) and len(obj["turns"]) == 1
        assert list(obj["turns"][0].keys()) == expected_strict_header
    assert [obj["turns"][0]["input"] for obj in rerank_turns_rows] == expected_rerank_inputs

    # Full 12-column metadata CSV
    with paths["agentarts_full_csv"].open("r", encoding="utf-8", newline="") as handle:
        full_reader = csv.DictReader(handle)
        assert full_reader.fieldnames == list(AGENTARTS_FULL_CSV_FIELDS)
        full_rows = list(full_reader)
    assert len(full_rows) == 24


def test_export_eval_run_single_variant_strict_4col_and_no_split(tmp_path: Path) -> None:
    single_variant_rows = [
        {
            "id": "Q01",
            "variant": "rerank_on",
            "category": "single_hop",
            "actor_id": "default",
            "input": 'What is "LoRA", and why use it?',
            "context": "Line 1\nLine 2, with comma",
            "reference_output": "Low-rank adaptation freezes pretrained weights.",
            "actual_output": "LoRA freezes weights [LoRA, p.2].",
            "retrieved_chunk_ids": ["lora_p02_c01"],
            "expected_chunk_ids": ["lora_p02_c01"],
            "evidence_status": "sufficient",
            "trace_id": "trace_single_01",
        }
    ]
    paths = export_eval_run(
        tmp_path / "single_variant",
        summary={"mode": "offline"},
        details=[],
        dataset_rows=single_variant_rows,
    )

    assert "agentarts_rerank_on_csv" not in paths
    assert "agentarts_rerank_on_jsonl" not in paths
    assert not (tmp_path / "single_variant" / "agentarts_eval_dataset_rerank_on.csv").exists()
    assert not (tmp_path / "single_variant" / "agentarts_eval_dataset_rerank_on.jsonl").exists()

    expected_strict_header = ["input", "context", "reference_output", "actual_output"]
    expected_turn = {
        "input": 'What is "LoRA", and why use it?',
        "context": "Line 1\nLine 2, with comma",
        "reference_output": "Low-rank adaptation freezes pretrained weights.",
        "actual_output": "LoRA freezes weights [LoRA, p.2].",
    }

    raw_bytes = paths["agentarts_csv"].read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    with paths["agentarts_csv"].open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == expected_strict_header
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0] == expected_turn

    raw_jsonl_bytes = paths["agentarts_jsonl"].read_bytes()
    assert not raw_jsonl_bytes.startswith(b"\xef\xbb\xbf")
    turns_lines = [
        json.loads(line)
        for line in paths["agentarts_jsonl"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert turns_lines == [{"turns": [expected_turn]}]

    with paths["agentarts_full_csv"].open("r", encoding="utf-8", newline="") as handle:
        full_reader = csv.DictReader(handle)
        assert full_reader.fieldnames == list(AGENTARTS_FULL_CSV_FIELDS)
        full_rows = list(full_reader)
    assert len(full_rows) == 1
    assert full_rows[0]["trace_id"] == "trace_single_01"

    full_jsonl = [
        json.loads(line)
        for line in paths["agentarts_full_jsonl"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(full_jsonl) == 1
    assert full_jsonl[0]["trace_id"] == "trace_single_01"


def _make_long_multi_chunk_context() -> tuple[list[str], str]:
    headers = [
        "[1] [Attention Is All You Need, p.2] (transformer_2017_p02_c02 | 2 Background)",
        "[2] [LoRA, p.4] (chunk_id=lora_2021_p04_c02)",
        "[3] [ReAct, p.1] (react_2022_p01_c01 | ABSTRACT)",
        "[4] [RAG, p.1] (chunk_id=rag_2020_p01_c02)",
    ]
    sentences = [
        (
            "The Transformer eschews recurrence and relies entirely on self-attention to draw "
            "global dependencies between input and output positions. "
        ),
        (
            "LoRA freezes pretrained weights and injects trainable rank decomposition matrices "
            "so merged deployment adds zero extra inference latency. "
        ),
        (
            "ReAct interleaves reasoning traces with external actions and environment observations "
            "to mitigate hallucination and error propagation in multi-step tasks. "
        ),
        (
            "RAG combines parametric generation memory with non-parametric retrieval indices so "
            "factual knowledge can be revised, inspected, and expanded without retraining. "
        ),
    ]
    blocks = [
        f"{header}\n{(sent * 14).strip()}"
        for header, sent in zip(headers, sentences, strict=True)
    ]
    return headers, "\n\n---\n\n".join(blocks)


def test_compact_eval_context_preserves_headers_and_caps_lengths() -> None:
    headers, raw_context = _make_long_multi_chunk_context()
    assert len(raw_context) > 6000

    compacted = compact_eval_context(raw_context)
    assert len(compacted) <= DEFAULT_MAX_TOTAL_CHARS

    segments = compacted.split("\n\n---\n\n")
    assert len(segments) == 4
    for expected_header, segment in zip(headers, segments, strict=True):
        assert len(segment) <= DEFAULT_MAX_SEGMENT_CHARS
        lines = segment.splitlines()
        assert lines[0] == expected_header
        body = "\n".join(lines[1:])
        assert body.endswith("...")
        assert "...." not in body


def test_compact_eval_context_total_budget_redistribution_and_noop_short() -> None:
    short_context = (
        "[1] [LoRA, p.2] (chunk_id=lora_2021_p02_c01)\nShort passage within budget."
    )
    assert compact_eval_context(short_context) == short_context
    assert compact_eval_context("") == ""

    headers = [
        "[1] [LoRA, p.2] (chunk_id=lora_2021_p02_c01)",
        "[2] [RAG, p.1] (chunk_id=rag_2020_p01_c02)",
        "[3] [ReAct, p.2] (chunk_id=react_2022_p02_c02)",
        "[4] [Attention Is All You Need, p.2] (chunk_id=transformer_2017_p02_c02)",
    ]
    short_body = "Brief evidence sentence kept completely intact."
    long_body = (
        "This is a detailed paper passage describing model architecture, training efficiency, "
        "parallel computation, memory overhead, and empirical benchmark gains across tasks. "
    ) * 10
    raw = "\n\n---\n\n".join(
        [
            f"{headers[0]}\n{short_body}",
            f"{headers[1]}\n{long_body.strip()}",
            f"{headers[2]}\n{long_body.strip()}",
            f"{headers[3]}\n{long_body.strip()}",
        ]
    )

    compacted = compact_eval_context(raw, max_segment_chars=520, max_total_chars=720)
    assert len(compacted) <= 720
    assert "......" not in compacted

    segments = compacted.split("\n\n---\n\n")
    assert len(segments) == 4
    for expected_header, segment in zip(headers, segments, strict=True):
        assert segment.splitlines()[0] == expected_header
    # Short segment keeps its complete body without truncation
    assert segments[0] == f"{headers[0]}\n{short_body}"
    for segment in segments[1:]:
        assert segment.endswith("...")

    with pytest.raises(ValueError):
        compact_eval_context(short_context, max_segment_chars=0)
    with pytest.raises(ValueError):
        compact_eval_context(short_context, max_total_chars=-10)


def test_compact_eval_context_sentence_word_cjk_and_extreme_budget() -> None:
    # Sentence boundary preference and abbreviation handling ("et al.")
    header = "[1] [ReAct, p.2] (chunk_id=react_2022_p02_c02)"
    body = (
        "Prior work by Vaswani et al. introduced self-attention for sequence modeling. "
        "ReAct combines reasoning and acting in an interleaved trajectory for reliable QA. "
        "Additional trailing text that definitely overflows the segment character budget."
    )
    compacted_sentence = compact_eval_context(
        f"{header}\n{body}",
        max_segment_chars=len(header) + 1 + 170,
        max_total_chars=500,
    )
    assert compacted_sentence.splitlines()[0] == header
    assert compacted_sentence.endswith("reliable QA. ...")
    assert len(compacted_sentence) <= len(header) + 1 + 170

    # Word boundary fallback (never splits an English word mid-token)
    word_body = (
        "supercalifragilistic transparency benchmark evaluation protocol scalability "
        "verification throughput latency reliability instrumentation observability"
    )
    compacted_word = compact_eval_context(
        f"{header}\n{word_body}",
        max_segment_chars=len(header) + 1 + 65,
        max_total_chars=500,
    )
    trimmed_word_body = compacted_word.splitlines()[1]
    assert len(compacted_word) <= len(header) + 1 + 65
    assert trimmed_word_body.endswith("...")
    last_kept_word = trimmed_word_body[:-3].split()[-1]
    assert last_kept_word in word_body.split()

    # Spaceless CJK clause/sentence boundary truncation
    cjk_header = "[1] [RAG, p.1] (chunk_id=rag_2020_p01_c01)"
    cjk_body = (
        "检索增强生成将参数化语言模型与外部非参数向量索引结合，显著降低事实幻觉并支持知识热更新。"
        "在开放域问答和知识密集型生成任务中，该方法能够提供可追溯的引用依据，且无需重新训练整个大模型。"
    )
    compacted_cjk = compact_eval_context(
        f"{cjk_header}\n{cjk_body}",
        max_segment_chars=len(cjk_header) + 1 + 52,
        max_total_chars=500,
    )
    assert compacted_cjk.splitlines()[0] == cjk_header
    assert len(compacted_cjk) <= len(cjk_header) + 1 + 52
    assert compacted_cjk.endswith("...")

    # Extreme budget smaller than headers + separators: still preserves every citation header
    headers, raw_multi = _make_long_multi_chunk_context()
    extreme = compact_eval_context(raw_multi, max_segment_chars=520, max_total_chars=120)
    for expected_header in headers:
        assert expected_header in extreme


def test_export_eval_run_keeps_full_context_and_compacts_upload_exports(tmp_path: Path) -> None:
    headers, long_context = _make_long_multi_chunk_context()
    assert len(long_context) > 6000

    dataset_rows = [
        {
            "id": "Q01",
            "variant": variant,
            "category": "single_hop",
            "actor_id": "default",
            "input": "How do Transformer and LoRA reduce training cost?",
            "context": long_context,
            "reference_output": "Transformer enables parallelism and LoRA freezes base weights.",
            "actual_output": (
                "Transformer parallelizes self-attention [Attention Is All You Need, p.2]."
            ),
            "retrieved_chunk_ids": ["c1", "c2", "c3", "c4"],
            "expected_chunk_ids": ["c1"],
            "evidence_status": "sufficient",
            "trace_id": f"trace_{variant}_01",
        }
        for variant in ("rerank_off", "rerank_on")
    ]

    paths = export_eval_run(
        tmp_path / "compact_default",
        summary={"mode": "offline"},
        details=[],
        dataset_rows=dataset_rows,
    )

    # Full metadata exports MUST preserve full untrimmed context verbatim
    full_jsonl_rows = [
        json.loads(line)
        for line in paths["agentarts_full_jsonl"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(row["context"] == long_context for row in full_jsonl_rows)

    with paths["agentarts_full_csv"].open("r", encoding="utf-8", newline="") as handle:
        full_csv_rows = list(csv.DictReader(handle))
    assert all(row["context"] == long_context for row in full_csv_rows)

    # Strict cloud-upload exports MUST compact contexts <= 2200 while preserving every header
    for key in ("agentarts_jsonl", "agentarts_rerank_on_jsonl"):
        turns_rows = [
            json.loads(line)
            for line in paths[key].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for obj in turns_rows:
            ctx = obj["turns"][0]["context"]
            assert len(ctx) <= DEFAULT_MAX_TOTAL_CHARS
            assert len(ctx) < len(long_context)
            for expected_header in headers:
                assert expected_header in ctx

    for key in ("agentarts_csv", "agentarts_rerank_on_csv"):
        with paths[key].open("r", encoding="utf-8", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
        for row in csv_rows:
            assert len(row["context"]) <= DEFAULT_MAX_TOTAL_CHARS
            for expected_header in headers:
                assert expected_header in row["context"]

    # Opting out of compacting keeps strict exports untrimmed
    uncompacted_paths = export_eval_run(
        tmp_path / "uncompacted",
        summary={"mode": "offline"},
        details=[],
        dataset_rows=dataset_rows,
        compact_upload_context=False,
    )
    uncompacted_turns = [
        json.loads(line)
        for line in uncompacted_paths["agentarts_rerank_on_jsonl"]
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert uncompacted_turns[0]["turns"][0]["context"] == long_context


def test_compact_eval_turns_jsonl_preserves_schema_and_original_file(tmp_path: Path) -> None:
    headers, long_context = _make_long_multi_chunk_context()
    source_path = tmp_path / "source_turns.jsonl"
    target_path = tmp_path / "source_turns_compact.jsonl"

    source_record = {
        "turns": [
            {
                "input": "Compare RAG and LoRA.",
                "context": long_context,
                "reference_output": "RAG retrieves external docs; LoRA adapts weights.",
                "actual_output": (
                    "RAG uses retrieval [RAG, p.1] and LoRA uses low-rank adapters [LoRA, p.4]."
                ),
            }
        ]
    }
    original_content = json.dumps(source_record, ensure_ascii=False) + "\n"
    source_path.write_text(original_content, encoding="utf-8")

    compact_eval_turns_jsonl(source_path, target_path)

    # Original file is untouched
    assert source_path.read_text(encoding="utf-8") == original_content

    raw_bytes = target_path.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    out_records = [
        json.loads(line)
        for line in target_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(out_records) == 1
    assert list(out_records[0].keys()) == ["turns"]
    assert len(out_records[0]["turns"]) == 1

    out_turn = out_records[0]["turns"][0]
    src_turn = source_record["turns"][0]
    assert list(out_turn.keys()) == list(AGENTARTS_CSV_FIELDS)
    assert out_turn["input"] == src_turn["input"]
    assert out_turn["reference_output"] == src_turn["reference_output"]
    assert out_turn["actual_output"] == src_turn["actual_output"]
    assert len(out_turn["context"]) <= DEFAULT_MAX_TOTAL_CHARS
    for expected_header in headers:
        assert expected_header in out_turn["context"]
