"""Deterministic evaluation metrics for retrieval, refusal, citations, and memory formatting."""

from __future__ import annotations

import re
from collections.abc import Sequence

_CITATION_RE = re.compile(r"\[[^\[\],]+,\s*(?:p\.\s*\d+|KB)(?:\s*#\d+)?\]")
_REFUSAL_PHRASES = (
    "无法",
    "安全拒答",
    "未收录",
    "不含",
    "拒绝编造",
    "不足以",
    "无法回答",
    "cannot answer",
    "not covered",
)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.、)])\s+", re.MULTILINE)


def _unique_top_k(retrieved_ids: Sequence[str], k: int) -> list[str]:
    if k <= 0:
        return []
    seen: set[str] = set()
    unique: list[str] = []
    for cid in retrieved_ids:
        if cid in seen:
            continue
        seen.add(cid)
        unique.append(cid)
        if len(unique) >= k:
            break
    return unique


def compute_hit_at_k(
    retrieved_ids: Sequence[str],
    expected_ids: Sequence[str],
    k: int,
) -> float:
    """Return 1.0 if at least one expected chunk appears in top-k unique retrieved IDs, else 0.0."""
    expected_set = set(expected_ids)
    if not expected_set or k <= 0:
        return 0.0
    top_k = _unique_top_k(retrieved_ids, k)
    return 1.0 if any(cid in expected_set for cid in top_k) else 0.0


def compute_precision_at_k(
    retrieved_ids: Sequence[str],
    expected_ids: Sequence[str],
    k: int,
) -> float:
    """Compute Precision@K over the top-k retrieved IDs (denominator is `k`)."""
    expected_set = set(expected_ids)
    if not expected_set or k <= 0:
        return 0.0
    top_k = _unique_top_k(retrieved_ids, k)
    hits = sum(1 for cid in top_k if cid in expected_set)
    return hits / float(k)


def compute_recall_at_k(
    retrieved_ids: Sequence[str],
    expected_ids: Sequence[str],
    k: int,
) -> float:
    """Compute Recall@K using the FULL `len(set(expected_ids))` as denominator.

    Explicitly avoids the broken pattern of capping the denominator by `top_k` or only iterating
    over retrieved chunks.
    """
    expected_set = set(expected_ids)
    if not expected_set or k <= 0:
        return 0.0
    top_k = _unique_top_k(retrieved_ids, k)
    hits = sum(1 for cid in top_k if cid in expected_set)
    return hits / float(len(expected_set))


def check_refusal(evidence_status: str, answer: str) -> bool:
    """Return True when the workflow triggered `insufficient` and emitted a clear refusal."""
    if evidence_status != "insufficient":
        return False
    lowered = answer.lower()
    return any(phrase in lowered or phrase in answer for phrase in _REFUSAL_PHRASES)


def check_citation_format(answer: str) -> bool:
    """Return True if the answer includes at least one `[paper_short, p.X]` citation."""
    return bool(_CITATION_RE.search(answer))


def check_alex_preference_format(answer: str) -> bool:
    """Verify Alex's preference: one-sentence conclusion + <=3 bullets + citations + cost/limits."""
    has_conclusion = "一句话结论" in answer or answer.lstrip().startswith("结论")
    bullets = _BULLET_LINE_RE.findall(answer)
    has_valid_bullets = 1 <= len(bullets) <= 3
    has_citation = check_citation_format(answer)
    has_cost_or_limit = any(term in answer for term in ("工程成本", "局限", "成本", "显存"))
    return has_conclusion and has_valid_bullets and has_citation and has_cost_or_limit
