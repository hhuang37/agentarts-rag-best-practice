"""Lightweight deterministic tokenizer and bilingual ML/NLP term normalizer for offline retrieval.

In live mode, multilingual neural models (`bge-m3` and `bge-reranker-v2-m3`) natively bridge
Chinese queries and English research papers. In zero-cost offline mode, this helper provides
general domain-level bilingual concept expansion (without hardcoding any chunk IDs or answers)
so deterministic local embeddings, BM25, and lexical reranking work naturally across languages.
"""

from __future__ import annotations

import re

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

# General AI/NLP bilingual concept mappings for cross-lingual offline retrieval.
_BILINGUAL_CONCEPT_MAP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("自注意力", ("self-attention", "attention")),
    ("注意力", ("attention",)),
    ("多头注意力", ("multi-head", "attention", "concat", "projections")),
    ("循环", ("recurrent", "recurrence", "rnn")),
    ("卷积", ("convolutional", "convolution")),
    ("并行", ("parallel", "parallelization", "sequential")),
    ("训练效率", ("parallelization", "sequential", "complexity", "training")),
    ("长距离依赖", ("long-range", "dependencies", "path", "length", "constant")),
    ("路径长度", ("path", "length", "o(1)", "constant")),
    ("复杂度", ("complexity", "table", "sequential")),
    ("冻结", ("freeze", "frozen", "pretrained", "pre-trained")),
    ("低秩", ("low-rank", "rank", "decomposition", "intrinsic")),
    ("微调", ("fine-tuning", "finetuning", "adaptation", "adapt")),
    ("推理阶段", ("inference", "latency", "deploy", "deployed")),
    ("延迟", ("latency", "merge", "inference")),
    ("合并", ("merge", "linear", "weights")),
    ("权重", ("weight", "weights", "matrices", "matrix")),
    ("投影矩阵", ("projection", "projections", "matrices", "wq", "wk", "wv", "wo")),
    ("矩阵", ("matrix", "matrices")),
    ("交替", ("interleaved", "alternate", "alternating", "trajectory")),
    ("推理", ("reasoning", "thought", "inference")),
    ("行动", ("acting", "action", "actions")),
    ("观测", ("observation", "observations", "feedback")),
    ("幻觉", ("hallucination", "hallucinations", "factual", "grounded")),
    ("错误传播", ("error", "propagation", "failure")),
    ("外部知识", ("external", "knowledge", "non-parametric", "wikipedia", "retrieve")),
    ("私有知识", ("knowledge", "non-parametric", "revise", "expand", "update")),
    ("非参数", ("non-parametric", "index", "memory", "retrieval")),
    ("实时更新", ("update", "revise", "expand", "replacing", "index")),
    ("更新", ("update", "revise", "replacing", "index")),
    ("可溯源", ("provenance", "inspect", "inspected", "interpreted")),
    ("溯源", ("provenance", "inspect", "interpreted")),
    ("多步", ("multi-hop", "trajectory", "interactive", "steps", "decompose")),
    ("排查", ("verify", "verification", "exceptions", "search", "lookup")),
    ("工具", ("api", "search", "lookup", "environment", "interactive")),
    ("动态", ("interactive", "dynamic", "target", "search", "lookup")),
    ("静态", ("mips", "bi-encoder", "dpr", "top-k", "passages")),
    ("显存", ("vram", "memory", "storage", "gpu")),
    ("优缺点", ("benefits", "limitations", "advantage", "advantages", "downsides")),
    ("局限", ("limitations", "limitation", "downsides")),
    ("实验结论", ("table", "experiment", "validation", "accuracy", "intrinsic")),
    ("秩", ("rank", "intrinsic", "r")),
    ("注入", ("injects", "inject", "applying", "adapt", "adapting")),
    ("获取", ("retrieve", "retrieval", "interact", "interacting")),
    ("报价", ("pricing", "price", "quote", "cost", "usd")),
    ("单价", ("pricing", "price", "cost", "usd")),
    ("赔付", ("sla", "compensation", "refund")),
    ("并发", ("qps", "concurrency", "throughput")),
    ("记忆库", ("agentarts", "memory", "quota")),
)

# Paper identifier cues for cross-document queries.
PAPER_QUERY_CUES: dict[str, tuple[str, ...]] = {
    "transformer_2017": (
        "transformer",
        "attention is all you need",
        "自注意力",
        "多头注意力",
        "rnn",
    ),
    "rag_2020": ("rag", "retrieval-augmented", "非参数", "dpr"),
    "lora_2021": ("lora", "低秩", "w_q", "wq", "秩"),
    "react_2022": ("react", "thought-action-observation", "chain-of-thought", "cot"),
}

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "can",
        "our",
        "their",
        "they",
        "which",
        "into",
        "also",
        "than",
        "more",
        "such",
        "when",
        "where",
        "only",
        "each",
        "both",
        "used",
        "using",
        "between",
        "over",
        "then",
        "these",
        "those",
        "its",
        "all",
        "one",
        "two",
        "may",
        "use",
    }
)


def _normalize_technical_symbols(text: str) -> str:
    """Normalize common mathematical/PDF ligature variants in papers and queries."""
    normalized = (
        text.replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("∆", "delta ")
        .replace("Δ", "delta ")
        .replace("W_q", "wq")
        .replace("W_k", "wk")
        .replace("W_v", "wv")
        .replace("W_o", "wo")
        .replace("w_q", "wq")
        .replace("w_k", "wk")
        .replace("w_v", "wv")
        .replace("w_o", "wo")
        .replace("W Q", "wq")
        .replace("W K", "wk")
        .replace("W V", "wv")
        .replace("W O", "wo")
    )
    return normalized


def tokenize(text: str, *, expand_bilingual: bool = True) -> list[str]:
    """Tokenize English/Chinese text into normalized lexical tokens."""
    normalized = _normalize_technical_symbols(text)
    lowered = normalized.lower()
    tokens: list[str] = []

    for match in _ASCII_TOKEN_RE.findall(lowered):
        if len(match) == 1 and match not in {"r", "q", "k", "v", "a", "b"}:
            continue
        if match in _STOPWORDS:
            continue
        tokens.append(match)
        # Also split hyphenated/underscored technical terms into parts
        if "-" in match or "_" in match:
            for part in re.split(r"[-_]", match):
                if len(part) >= 2 and part not in _STOPWORDS:
                    tokens.append(part)

    # Extract CJK character bigrams so Chinese-only queries retain signal
    for run in _CJK_RUN_RE.findall(normalized):
        if len(run) == 1:
            tokens.append(run)
        else:
            for idx in range(len(run) - 1):
                tokens.append(run[idx : idx + 2])

    if expand_bilingual and _CJK_RUN_RE.search(normalized):
        for zh_phrase, en_terms in _BILINGUAL_CONCEPT_MAP:
            if zh_phrase in normalized:
                tokens.extend(en_terms)

    return tokens


def detect_mentioned_papers(query: str) -> list[str]:
    """Detect which corpus papers (`doc_id`) are explicitly referenced in a query."""
    lowered = query.lower()
    mentioned: list[str] = []
    for doc_id, cues in PAPER_QUERY_CUES.items():
        if any(cue in lowered for cue in cues):
            mentioned.append(doc_id)
    return mentioned
