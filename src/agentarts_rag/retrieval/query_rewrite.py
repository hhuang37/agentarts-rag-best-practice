"""Deterministic, zero-LLM-latency bilingual (CN-to-EN) query rewrite for retrieval.

Bridges Chinese user queries against English academic PDFs (Attention Is All You Need,
RAG, LoRA, ReAct) in Huawei Cloud AgentArts Knowledge Base and local hybrid indices
without adding any extra LLM round-trip.

Design invariants:
- Sub-millisecond, pure-Python regex/rule expansion with zero external dependencies.
- Pass-through for pure-English queries or when `enabled=False`.
- Strict out-of-corpus guard for commercial pricing / SLA / post-corpus model queries
  (e.g. DeepSeek-R1, GPT-5, 2026 pricing, GraphRAG, QPS/SLA) so `safe_refuse` never
  suffers keyword pollution.
- Normalizes mixed-language `Attention 机制` to `自注意力机制` on long-range-dependency /
  recurrent queries so bare English `Attention` does not hijack BM25/hybrid recall away
  from Section 4 (`4 Why Self-Attention`) when cloud rerankers fall back to raw hybrid
  scoring.
- Never mutates the original user query used for LLM generation, grading, or memory.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# Guard against out-of-corpus commercial pricing, SLA/quota, and newer external models
# not covered by the 2017-2022 four-paper corpus. When triggered, return query untouched.
_OUT_OF_CORPUS_GUARD_RE = re.compile(
    r"(?:"
    r"报价|单价|价格|收费|计费|配额|赔付|商业价格|云服务配额"
    r"|(?<![A-Za-z0-9_])(?:pricing|price|quote|sla|qps|quota|billing|usd|rmb|cny)(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_])(?:deepseek(?:-[a-z0-9]+)?|gpt-?5|gpt-?4o|claude|gemini|qwen|llama-?3|graphrag|202[5-9])(?![A-Za-z0-9_])"
    r")",
    re.IGNORECASE,
)

# Mixed-language `Attention 机制` normalization for long-range-dependency / path-length queries:
# prevents standalone `Attention` TF domination in Section 3.2 / appendix attention plots
# during cloud hybrid fallback, keeping Section 4 (`4 Why Self-Attention`) at Rank 1.
_MIXED_ATTENTION_RE = re.compile(r"(?<![A-Za-z0-9_])attention\s*机制", re.IGNORECASE)
_LONG_RANGE_PATH_RE = re.compile(r"长距离依赖|长程依赖|路径长度")
_SELF_ATTENTION_GENERAL_RE = re.compile(
    r"自注意力|注意力机制|多头注意力|缩放点积|(?<![A-Za-z0-9_])attention\s*机制",
    re.IGNORECASE,
)
_ATTENTION_ARCH_DETAIL_RE = re.compile(r"多头注意力|缩放点积|投影矩阵|点积")

# Concise, high-signal CN-to-EN concept expansion rules ordered for clean deduplication.
_CONCEPT_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    # Recurrent networks / RNN (avoid matching bare "循环" in ReAct's "思考—行动—观察循环")
    (
        re.compile(
            r"循环网络|循环神经网络|循环结构|循环和卷积|(?<![A-Za-z0-9_])rnn(?![A-Za-z0-9_])",
            re.IGNORECASE,
        ),
        ("recurrent", "RNN"),
    ),
    # Long-range dependencies & path length (Attention Is All You Need Section 4)
    (
        _LONG_RANGE_PATH_RE,
        ("long-range dependencies", "path length", "O(1)"),
    ),
    # Training efficiency / parallelization
    (
        re.compile(r"训练效率|并行计算|顺序操作"),
        ("parallelization", "sequential operations"),
    ),
    # Attention projection matrices
    (
        re.compile(r"投影矩阵"),
        ("Wq Wk Wv Wo", "linear projections"),
    ),
    # RAG / private knowledge / hot-swappable non-parametric memory
    (
        re.compile(
            r"私有知识|检索增强|热更新|实时更新|非参数|可溯源|参数记忆"
            r"|(?<![A-Za-z0-9_])rag(?![A-Za-z0-9_])",
            re.IGNORECASE,
        ),
        ("RAG", "non-parametric memory", "dense vector index"),
    ),
    # LoRA / low-rank adaptation / zero inference latency / fine-tuning
    (
        re.compile(
            r"零额外延迟|无额外.{0,4}延迟|不增加.{0,4}延迟|低秩|微调|冻结.{0,4}权重|合并.{0,4}权重|微调显存"
            r"|(?<![A-Za-z0-9_])lora(?![A-Za-z0-9_])",
            re.IGNORECASE,
        ),
        ("LoRA", "low-rank adaptation", "merge weights", "no additional inference latency"),
    ),
    # Intrinsic rank for LoRA
    (
        re.compile(r"内在秩|秩\s*r(?![A-Za-z0-9_])", re.IGNORECASE),
        ("intrinsic rank",),
    ),
    # ReAct / Reasoning + Acting / Tool use
    (
        re.compile(
            r"推理与行动|思考[—\-－与和]*行动|行动[—\-－与和]*观察|工具调用|外部工具|交替机制|多步.{0,4}排查"
            r"|(?<![A-Za-z0-9_])react(?![A-Za-z0-9_])",
            re.IGNORECASE,
        ),
        ("ReAct", "Thought", "Action", "Observation", "hallucination", "grounding"),
    ),
    # Hallucination / error propagation (standalone without polluting non-ReAct queries)
    (
        re.compile(r"幻觉|错误传播"),
        ("hallucination", "grounding"),
    ),
)


@dataclass(frozen=True, slots=True)
class QueryRewriteResult:
    """Structured output of `rewrite_query_for_retrieval`."""

    original_query: str
    rewritten_query: str
    rewritten: bool
    added_terms: tuple[str, ...] = ()


def _term_present(term: str, text: str) -> bool:
    """Return True if `term` already appears as a case-insensitive standalone phrase in `text`."""
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    return pattern.search(text) is not None


def rewrite_query_for_retrieval(
    query: str,
    *,
    enabled: bool = True,
) -> QueryRewriteResult:
    """Deterministically append concise English AI/RAG terms to Chinese retrieval queries.

    Args:
        query: Raw user query string.
        enabled: When False, returns `query` untouched.

    Returns:
        `QueryRewriteResult` containing the original query, rewritten retrieval query,
        boolean rewrite flag, and tuple of appended English terms.
    """
    if not enabled or not query or not query.strip():
        return QueryRewriteResult(
            original_query=query,
            rewritten_query=query,
            rewritten=False,
            added_terms=(),
        )

    # Pure non-Chinese (e.g. English) queries pass through untouched.
    if _CJK_RE.search(query) is None:
        return QueryRewriteResult(
            original_query=query,
            rewritten_query=query,
            rewritten=False,
            added_terms=(),
        )

    # Strict out-of-corpus guard: never inject terms into commercial/pricing/SLA/external queries.
    if _OUT_OF_CORPUS_GUARD_RE.search(query) is not None:
        return QueryRewriteResult(
            original_query=query,
            rewritten_query=query,
            rewritten=False,
            added_terms=(),
        )

    base_query = query.strip()
    is_long_range_query = _LONG_RANGE_PATH_RE.search(query) is not None
    normalized_attention = False
    if is_long_range_query and _MIXED_ATTENTION_RE.search(base_query) is not None:
        base_query = _MIXED_ATTENTION_RE.sub("自注意力机制", base_query)
        normalized_attention = True

    added: list[str] = []
    existing_context = base_query

    for trigger_re, candidate_terms in _CONCEPT_RULES:
        if trigger_re.search(query) is None:
            continue
        for term in candidate_terms:
            if not _term_present(term, existing_context):
                added.append(term)
                existing_context = f"{existing_context} {term}"

    # Append Self-Attention / scaled dot-product / multi-head for attention architecture queries,
    # while avoiding bare `Attention` token hijacking on pure long-range/path-length queries.
    if _SELF_ATTENTION_GENERAL_RE.search(query) is not None and (
        not is_long_range_query or _ATTENTION_ARCH_DETAIL_RE.search(query) is not None
    ):
        for term in ("Self-Attention", "scaled dot-product", "multi-head"):
            if not _term_present(term, existing_context):
                added.append(term)
                existing_context = f"{existing_context} {term}"

    if not added and not normalized_attention:
        return QueryRewriteResult(
            original_query=query,
            rewritten_query=query,
            rewritten=False,
            added_terms=(),
        )

    rewritten_query = f"{base_query} {' '.join(added)}" if added else base_query
    return QueryRewriteResult(
        original_query=query,
        rewritten_query=rewritten_query,
        rewritten=True,
        added_terms=tuple(added),
    )
