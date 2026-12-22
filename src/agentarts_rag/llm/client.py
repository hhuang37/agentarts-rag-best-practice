"""LLM abstractions plus OpenAI-compatible (MiniMax / MaaS / GLM) and offline clients."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from agentarts_rag.ingest.models import RetrievedChunk
from agentarts_rag.memory.base import MemoryRecord
from agentarts_rag.retrieval.agentarts_kb import sanitize_section_title
from agentarts_rag.retrieval.tokenizer import detect_mentioned_papers, tokenize

ResponseLanguage = Literal["en", "zh"]
ReasoningEffort = Literal["low", "medium", "high"]
ALLOWED_LLM_MODELS: tuple[str, ...] = ("MiniMax-M3.1-Flash", "MiniMax-M4")
ALLOWED_REASONING_EFFORTS: tuple[str, ...] = ("low", "medium", "high")
_CANONICAL_LLM_MODEL_MAP: dict[str, str] = {
    model.lower(): model for model in ALLOWED_LLM_MODELS
}
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def normalize_llm_model(value: Any) -> str | None:
    """Validate and canonicalize an explicit `llm_model` override, or return None if omitted."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"Unsupported llm_model {value!r}; must be one of: {', '.join(ALLOWED_LLM_MODELS)}."
        )
    stripped = value.strip()
    if not stripped:
        return None
    canonical = _CANONICAL_LLM_MODEL_MAP.get(stripped.lower())
    if canonical is None:
        raise ValueError(
            f"Unsupported llm_model {value!r}; must be one of: {', '.join(ALLOWED_LLM_MODELS)}."
        )
    return canonical


def normalize_reasoning_effort(value: Any) -> ReasoningEffort | None:
    """Validate and normalize an explicit `reasoning_effort` (`low`/`medium`/`high`)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"Unsupported reasoning_effort {value!r}; "
            f"must be one of: {', '.join(ALLOWED_REASONING_EFFORTS)}."
        )
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized not in ALLOWED_REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported reasoning_effort {value!r}; "
            f"must be one of: {', '.join(ALLOWED_REASONING_EFFORTS)}."
        )
    return normalized  # type: ignore[return-value]


def _normalize_explicit_language(lang: str | None) -> ResponseLanguage | None:
    """Normalize an explicit `lang` hint (`en`/`zh`, case-insensitive) or return None."""
    if not isinstance(lang, str):
        return None
    normalized = lang.strip().lower()
    if normalized in ("en", "zh"):
        return normalized
    return None


def resolve_response_language(query: str, lang: str | None = None) -> ResponseLanguage:
    """Resolve the response language with explicit `lang` taking precedence over auto-detect.

    Priority: valid explicit `lang` (`en`/`zh`, case-insensitive) > detect CJK characters in
    `query` (`zh`) > default `en` for pure non-CJK queries.
    """
    explicit = _normalize_explicit_language(lang)
    if explicit is not None:
        return explicit
    if query and _CJK_CHAR_RE.search(query):
        return "zh"
    return "en"


def _contains_cjk(text: str) -> bool:
    return bool(text and _CJK_CHAR_RE.search(text))


_OUT_OF_CORPUS_PATTERNS: tuple[tuple[str, str, str], ...] = (
    (
        r"deepseek[- ]?r1|gpt[- ]?5|2026\s*年|报价|单价|价格",
        "2026 年商业模型推理单价或企业微调报价",
        "2026 commercial model inference pricing or enterprise fine-tuning quotes",
    ),
    (
        r"graphrag|微软\s*graphrag",
        "微软 GraphRAG 论文及其 HotpotQA F1 对比数据",
        "the Microsoft GraphRAG paper and its HotpotQA F1 comparison data",
    ),
    (
        r"agentarts.*(qps|sla|赔付|并发)|最大并发\s*qps|sla\s*赔付",
        "华为云 AgentArts 记忆库并发 QPS 与 SLA 赔付条款",
        "Huawei Cloud AgentArts memory concurrency QPS and SLA compensation terms",
    ),
)

_ALEX_PREF_MARKERS_ZH: tuple[str, ...] = (
    "一句话结论",
    "不超过3条要点",
    "≤3",
    "工程成本",
    "局限",
)
_ALEX_PREF_MARKERS_EN: tuple[str, ...] = (
    "one-line conclusion",
    "at most 3",
    "3 concise bullet",
    "3 bullet",
    "bullet point",
    "engineering cost",
    "limitation",
)
_ALEX_PREF_MARKERS: tuple[str, ...] = _ALEX_PREF_MARKERS_ZH + _ALEX_PREF_MARKERS_EN
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_SENTENCE_END_RE = re.compile(r"(?:[.!?](?=\s|$)|[。！？])")
_CLAUSE_END_RE = re.compile(r"(?:[,;:](?=\s)|[，、；：])")
_WHITESPACE_RE = re.compile(r"\s+")
_LIGATURE_TABLE = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",
        "\u00ad": "",
        "\u200b": "",
    }
)
CITATION_TEXT_MAX_CHARS = 1200
CITATION_SNIPPET_MIN_CHARS = 220
CITATION_SNIPPET_MAX_CHARS = 260
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_INNER_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def strip_thinking_content(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks emitted by reasoning models."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned.lower():
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def _extract_raw_content_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


def _extract_raw_reasoning_field(message: Any) -> str:
    """Extract separate `reasoning_content` (or `reasoning_details`) text if present."""
    if message is None:
        return ""
    candidates: list[Any] = []
    if isinstance(message, dict):
        candidates.append(message.get("reasoning_content"))
        candidates.append(message.get("reasoning_details"))
        add_kw = message.get("additional_kwargs")
        if isinstance(add_kw, dict):
            candidates.append(add_kw.get("reasoning_content"))
            candidates.append(add_kw.get("reasoning_details"))
    else:
        add_kw = getattr(message, "additional_kwargs", None)
        if isinstance(add_kw, dict):
            candidates.append(add_kw.get("reasoning_content"))
            candidates.append(add_kw.get("reasoning_details"))
        candidates.append(getattr(message, "reasoning_content", None))
        model_extra = getattr(message, "model_extra", None)
        if isinstance(model_extra, dict):
            candidates.append(model_extra.get("reasoning_content"))
            candidates.append(model_extra.get("reasoning_details"))
        candidates.append(getattr(message, "reasoning_details", None))

    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
        if isinstance(candidate, list):
            parts: list[str] = []
            for item in candidate:
                if isinstance(item, str) and item.strip():
                    parts.append(item.strip())
                elif isinstance(item, dict):
                    txt = item.get("text") or item.get("content")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
            if parts:
                return "\n".join(parts)
    return ""


def extract_reasoning_chars(message: Any) -> int:
    """Return character count of hidden reasoning (`reasoning_content` or `<think>` blocks)."""
    separate = _extract_raw_reasoning_field(message)
    if separate:
        return len(separate)
    raw_text = _extract_raw_content_text(message)
    if not raw_text:
        return 0
    think_parts = [m.strip() for m in _THINK_INNER_RE.findall(raw_text) if m.strip()]
    if think_parts:
        return sum(len(part) for part in think_parts)
    return 0


def extract_message_content(message: Any) -> str:
    """Extract clean assistant content from a LangChain AIMessage or OpenAI chat message.

    Safely ignores separate `reasoning_content` fields (both top-level attributes and
    `additional_kwargs["reasoning_content"]`) and strips inline `<think>` tags.
    """
    return strip_thinking_content(_extract_raw_content_text(message))


class _ReasoningAwareChatOpenAI(ChatOpenAI):
    """`ChatOpenAI` subclass preserving OpenAI-compatible `reasoning_content` on `AIMessage`."""

    def _create_chat_result(
        self,
        response: dict[str, Any] | Any,
        generation_info: dict[str, Any] | None = None,
    ) -> Any:
        result = super()._create_chat_result(response, generation_info=generation_info)
        choices = (
            response.get("choices")
            if isinstance(response, dict)
            else getattr(response, "choices", None)
        )
        if choices and getattr(result, "generations", None):
            for gen, choice in zip(result.generations, choices, strict=False):
                raw_msg = (
                    choice.get("message")
                    if isinstance(choice, dict)
                    else getattr(choice, "message", None)
                )
                reasoning = _extract_raw_reasoning_field(raw_msg)
                if reasoning and hasattr(gen.message, "additional_kwargs"):
                    gen.message.additional_kwargs["reasoning_content"] = reasoning
        return result


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _read_usage_mapping(
    source: Any,
    key_map: tuple[tuple[str, str], ...],
) -> dict[str, int]:
    if source is None:
        return {}
    result: dict[str, int] = {}
    for target_key, source_key in key_map:
        if isinstance(source, dict):
            raw_val = source.get(source_key)
        else:
            raw_val = getattr(source, source_key, None)
        coerced = _coerce_int(raw_val)
        if coerced is not None:
            result[target_key] = coerced
    return result


def _has_positive_usage(usage: dict[str, int]) -> bool:
    return any(val > 0 for val in usage.values())


def _extract_usage(response: Any) -> dict[str, int]:
    """Extract token counts from LangChain `AIMessage` or raw OpenAI `ChatCompletion`."""
    # 1. LangChain AIMessage.usage_metadata (input_tokens / output_tokens / total_tokens)
    usage_meta = getattr(response, "usage_metadata", None)
    result = _read_usage_mapping(
        usage_meta,
        (
            ("prompt_tokens", "input_tokens"),
            ("completion_tokens", "output_tokens"),
            ("total_tokens", "total_tokens"),
        ),
    )

    # 2. Fallback: LangChain AIMessage.response_metadata["token_usage"]
    if not _has_positive_usage(result):
        resp_meta = getattr(response, "response_metadata", None)
        token_usage = resp_meta.get("token_usage") if isinstance(resp_meta, dict) else None
        fallback = _read_usage_mapping(
            token_usage,
            (
                ("prompt_tokens", "prompt_tokens"),
                ("completion_tokens", "completion_tokens"),
                ("total_tokens", "total_tokens"),
            ),
        )
        if not fallback and token_usage is not None:
            fallback = _read_usage_mapping(
                token_usage,
                (
                    ("prompt_tokens", "input_tokens"),
                    ("completion_tokens", "output_tokens"),
                    ("total_tokens", "total_tokens"),
                ),
            )
        if _has_positive_usage(fallback) or (fallback and not result):
            result = fallback

    # 3. Fallback: raw OpenAI SDK ChatCompletion.usage (legacy injected mocks)
    if not _has_positive_usage(result):
        usage_obj = getattr(response, "usage", None)
        legacy = _read_usage_mapping(
            usage_obj,
            (
                ("prompt_tokens", "prompt_tokens"),
                ("completion_tokens", "completion_tokens"),
                ("total_tokens", "total_tokens"),
            ),
        )
        if _has_positive_usage(legacy) or (legacy and not result):
            result = legacy

    if (
        "total_tokens" not in result
        and "prompt_tokens" in result
        and "completion_tokens" in result
    ):
        result["total_tokens"] = result["prompt_tokens"] + result["completion_tokens"]
    return result


class EvidenceGrade(BaseModel):
    """Structured evidence sufficiency decision emitted by `grade_evidence`."""

    status: Literal["sufficient", "insufficient"]
    reason: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    model_name: str = ""
    reasoning_effort: str = ""
    reasoning_chars: int = Field(default=0, ge=0)
    token_usage: dict[str, int] = Field(default_factory=dict)


class GeneratedAnswer(BaseModel):
    """Grounded answer paired with structured citation entries."""

    answer: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    used_memory_preference: bool = False
    model_name: str = ""
    reasoning_effort: str = ""
    reasoning_chars: int = Field(default=0, ge=0)
    token_usage: dict[str, int] = Field(default_factory=dict)


@runtime_checkable
class BaseLLMClient(Protocol):
    """Unified LLM contract for evidence grading and grounded citation generation."""

    def grade_evidence(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
        *,
        response_lang: str | None = None,
        model_name: str | None = None,
        reasoning_effort: str | None = None,
    ) -> EvidenceGrade:
        """Decide whether `contexts` contain sufficient evidence to answer `query`."""
        ...

    def generate_answer(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
        memories: Sequence[MemoryRecord],
        *,
        response_lang: str | None = None,
        model_name: str | None = None,
        reasoning_effort: str | None = None,
    ) -> GeneratedAnswer:
        """Generate a grounded answer citing `[paper_short, p.X]` and respecting user memories."""
        ...


def clean_chunk_text(text: str) -> str:
    """Normalize chunk body text by restoring PDF ligatures and collapsing excess whitespace."""
    if not text:
        return ""
    return _WHITESPACE_RE.sub(" ", text.translate(_LIGATURE_TABLE)).strip()


def truncate_chunk_text(
    cleaned_text: str,
    *,
    max_len: int = CITATION_TEXT_MAX_CHARS,
) -> str:
    """Truncate cleaned chunk text to `max_len` chars on a natural sentence/word boundary."""
    if max_len <= 0:
        return ""
    if len(cleaned_text) <= max_len:
        return cleaned_text

    budget = max_len - 1  # reserve 1 char for trailing "…"
    sentence_min = int(max_len * 0.7)
    sentence_ends = [
        m.end()
        for m in _SENTENCE_END_RE.finditer(cleaned_text[: budget + 1])
        if sentence_min <= m.end() <= budget
    ]
    if sentence_ends:
        return cleaned_text[: sentence_ends[-1]].rstrip() + "…"

    word_min = int(max_len * 0.6)
    space_idx = cleaned_text.rfind(" ", word_min, budget + 1)
    if space_idx >= word_min:
        return cleaned_text[:space_idx].rstrip(" ,;:-") + "…"

    clause_ends = [
        m.end()
        for m in _CLAUSE_END_RE.finditer(cleaned_text[: budget + 1])
        if word_min <= m.end() <= budget
    ]
    if clause_ends:
        return cleaned_text[: clause_ends[-1]].rstrip(" ,;:-") + "…"

    return cleaned_text[:budget].rstrip() + "…"


def build_chunk_snippet(
    cleaned_text: str,
    *,
    min_len: int = CITATION_SNIPPET_MIN_CHARS,
    max_len: int = CITATION_SNIPPET_MAX_CHARS,
) -> str:
    """Build a natural-sentence preview snippet (~220-260 chars) for citation cards."""
    if max_len <= 0:
        return ""
    if len(cleaned_text) <= max_len:
        return cleaned_text

    sentence_ends = [
        m.end()
        for m in _SENTENCE_END_RE.finditer(cleaned_text[: max_len + 1])
        if m.end() <= max_len
    ]
    preferred = [end for end in sentence_ends if min_len <= end <= max_len]
    if preferred:
        return cleaned_text[: preferred[-1]].rstrip()

    fallback_min = max(140, min_len - 50)
    near_sentence = [end for end in sentence_ends if fallback_min <= end < min_len]
    if near_sentence:
        return cleaned_text[: near_sentence[-1]].rstrip()

    budget = max_len - 1  # reserve 1 char for trailing "…"
    word_min = max(120, min_len - 60)
    space_idx = cleaned_text.rfind(" ", word_min, budget + 1)
    if space_idx >= word_min:
        return cleaned_text[:space_idx].rstrip(" ,;:-") + "…"

    clause_ends = [
        m.end()
        for m in _CLAUSE_END_RE.finditer(cleaned_text[: budget + 1])
        if word_min <= m.end() <= budget
    ]
    if clause_ends:
        return cleaned_text[: clause_ends[-1]].rstrip(" ,;:-") + "…"

    return cleaned_text[:budget].rstrip() + "…"


def _resolve_citation_document_name(item: RetrievedChunk) -> str:
    meta_name = str(
        item.metadata.get("document_name") or item.metadata.get("file_name") or ""
    ).strip()
    if meta_name:
        return meta_name
    doc_id = str(item.chunk.doc_id or "").strip()
    if doc_id and doc_id != "agentarts_kb":
        return doc_id if doc_id.lower().endswith(".pdf") else f"{doc_id}.pdf"
    return ""


def _resolve_citation_source_type(item: RetrievedChunk) -> str:
    chunk_source = str(item.chunk.source_type or "").strip()
    retriever_name = str(item.retriever_name or "").strip()
    if chunk_source and chunk_source != "pdf_text":
        return chunk_source
    if retriever_name:
        return retriever_name
    return chunk_source or "unknown"


def _resolve_has_explicit_page(item: RetrievedChunk) -> bool:
    raw_flag = item.metadata.get("has_explicit_page")
    if isinstance(raw_flag, bool):
        return raw_flag
    return not item.chunk.citation.endswith(", KB]") and item.chunk.page >= 1


_CITATION_BRACKET_RE = re.compile(r"\[([^\[\]\n]{1,180})\]")
_CITATION_RANK_RE = re.compile(r"#\s*(\d+)\b")
_CITATION_BARE_RESIDUE_RE = re.compile(
    r"(?:#\s*\d+\b|\bkb\b|\bp\.\s*\d+\b|[\s,.:;\-/|]+)",
    re.IGNORECASE,
)
_LEGACY_CITATION_SEG_RE = re.compile(
    r"^(?P<label>.+?)\s*,\s*(?:(?P<kb>kb)|p\.\s*(?P<page>\d+))\s*$",
    re.IGNORECASE,
)
_DOC_ID_EXTRA_ALIASES: dict[str, tuple[str, ...]] = {
    "transformer_2017": ("attention is all you need", "transformer"),
    "rag_2020": ("rag", "retrieval-augmented generation"),
    "lora_2021": ("lora", "low-rank adaptation"),
    "react_2022": ("react",),
}


def _dedupe_contexts(contexts: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    deduped: list[RetrievedChunk] = []
    seen: set[str] = set()
    for item in contexts:
        cid = item.chunk.chunk_id
        if cid in seen:
            continue
        seen.add(cid)
        deduped.append(item)
    return deduped


def format_indexed_citation(item: RetrievedChunk, *, rank: int) -> str:
    """Format a unique 1-to-1 citation badge for a ranked context chunk."""
    if _resolve_has_explicit_page(item):
        return f"[{item.chunk.paper_short}, p. {item.chunk.page} #{rank}]"
    return f"[{item.chunk.paper_short}, KB #{rank}]"


def _paper_aliases_for_citation(entry: dict[str, Any]) -> tuple[str, ...]:
    aliases: list[str] = []
    seen: set[str] = set()
    doc_id = str(entry.get("doc_id") or "").strip().lower()
    for candidate in (
        str(entry.get("paper_short") or "").strip().lower(),
        doc_id,
        str(entry.get("title") or "").strip().lower(),
        *_DOC_ID_EXTRA_ALIASES.get(doc_id, ()),
    ):
        if candidate and candidate not in seen:
            seen.add(candidate)
            aliases.append(candidate)
    return tuple(aliases)


def _segment_matches_aliases(segment_lower: str, aliases: tuple[str, ...]) -> bool:
    for alias in aliases:
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", segment_lower):
            return True
    return False


def _is_bare_rank_segment(segment: str) -> bool:
    return _CITATION_BARE_RESIDUE_RE.sub("", segment).strip() == ""


def _count_citation_mentions(
    citations: Sequence[dict[str, Any]],
    answer_text: str | None,
) -> dict[int, int]:
    """Count per-rank mentions in `answer_text` with exact `#N` priority + legacy fallback."""
    counts: dict[int, int] = {int(c["rank"]): 0 for c in citations}
    if not citations or not answer_text or not answer_text.strip():
        return counts

    by_rank: dict[int, dict[str, Any]] = {int(c["rank"]): c for c in citations}
    aliases_by_rank: dict[int, tuple[str, ...]] = {
        int(c["rank"]): _paper_aliases_for_citation(c) for c in citations
    }
    aliases_by_doc: dict[str, tuple[str, ...]] = {}
    for c in citations:
        doc_id = str(c["doc_id"])
        if doc_id not in aliases_by_doc:
            aliases_by_doc[doc_id] = aliases_by_rank[int(c["rank"])]

    indexed_counts: dict[int, int] = {r: 0 for r in by_rank}
    doc_has_indexed: set[str] = set()
    legacy_kb_counts: dict[str, int] = {}
    legacy_page_counts: dict[tuple[str, int], int] = {}

    for bracket_match in _CITATION_BRACKET_RE.finditer(answer_text):
        raw_inner = bracket_match.group(1)
        for seg in re.split(r"[;；]", raw_inner):
            seg_stripped = seg.strip()
            if not seg_stripped:
                continue
            seg_lower = seg_stripped.lower()
            rank_matches = [int(m.group(1)) for m in _CITATION_RANK_RE.finditer(seg_stripped)]
            if rank_matches:
                is_bare = _is_bare_rank_segment(seg_stripped)
                for rank_num in rank_matches:
                    entry = by_rank.get(rank_num)
                    if entry is None:
                        continue
                    if is_bare or _segment_matches_aliases(seg_lower, aliases_by_rank[rank_num]):
                        indexed_counts[rank_num] += 1
                        doc_has_indexed.add(str(entry["doc_id"]))
                continue

            legacy_match = _LEGACY_CITATION_SEG_RE.match(seg_stripped)
            if not legacy_match:
                continue
            label_lower = legacy_match.group("label").strip().lower()
            matched_doc_ids = [
                doc_id
                for doc_id, aliases in aliases_by_doc.items()
                if _segment_matches_aliases(label_lower, aliases)
            ]
            if not matched_doc_ids:
                continue
            if legacy_match.group("kb"):
                for doc_id in matched_doc_ids:
                    legacy_kb_counts[doc_id] = legacy_kb_counts.get(doc_id, 0) + 1
            else:
                page_num = int(legacy_match.group("page"))
                for doc_id in matched_doc_ids:
                    key = (doc_id, page_num)
                    legacy_page_counts[key] = legacy_page_counts.get(key, 0) + 1

    # Apply exact `#rank` counts first for papers that have indexed mentions.
    for rank_num, entry in by_rank.items():
        if str(entry["doc_id"]) in doc_has_indexed:
            counts[rank_num] = indexed_counts[rank_num]

    # Legacy fallback ONLY for papers with zero `#N` citations in `answer_text`.
    for (doc_id, page_num), cnt in legacy_page_counts.items():
        if doc_id in doc_has_indexed or cnt <= 0:
            continue
        target = next(
            (
                c
                for c in citations
                if str(c["doc_id"]) == doc_id
                and bool(c.get("has_explicit_page"))
                and int(c.get("page", 0)) == page_num
            ),
            None,
        )
        if target is not None:
            counts[int(target["rank"])] += cnt

    for doc_id, cnt in legacy_kb_counts.items():
        if doc_id in doc_has_indexed or cnt <= 0:
            continue
        target = next(
            (
                c
                for c in citations
                if str(c["doc_id"]) == doc_id and not bool(c.get("has_explicit_page"))
            ),
            None,
        )
        if target is None:
            target = next((c for c in citations if str(c["doc_id"]) == doc_id), None)
        if target is not None:
            counts[int(target["rank"])] += cnt

    return counts


def _build_citations(
    contexts: Sequence[RetrievedChunk],
    *,
    answer_text: str | None = None,
) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []
    for rank, item in enumerate(_dedupe_contexts(contexts), start=1):
        cid = item.chunk.chunk_id
        cleaned_text = clean_chunk_text(item.chunk.text)
        section = sanitize_section_title(item.chunk.section)
        has_explicit_page = _resolve_has_explicit_page(item)
        citations.append(
            {
                "chunk_id": cid,
                "doc_id": item.chunk.doc_id,
                "paper_short": item.chunk.paper_short,
                "page": item.chunk.page,
                "section": section,
                "citation": format_indexed_citation(item, rank=rank),
                "score": item.rerank_score if item.rerank_score is not None else item.score,
                "text": truncate_chunk_text(cleaned_text),
                "snippet": build_chunk_snippet(cleaned_text),
                "char_count": len(cleaned_text),
                "document_name": _resolve_citation_document_name(item),
                "title": str(item.chunk.title or "").strip() or item.chunk.paper_short,
                "arxiv_id": str(item.chunk.arxiv_id or "").strip(),
                "rank": rank,
                "source_type": _resolve_citation_source_type(item),
                "has_explicit_page": has_explicit_page,
                "used_in_answer": False,
                "mention_count": 0,
            }
        )

    mention_counts = _count_citation_mentions(citations, answer_text)
    for entry in citations:
        cnt = mention_counts.get(int(entry["rank"]), 0)
        entry["mention_count"] = cnt
        entry["used_in_answer"] = cnt > 0

    return citations


def _has_alex_preference(memories: Sequence[MemoryRecord]) -> bool:
    for mem in memories:
        content = mem.content or ""
        lowered = content.lower()
        if mem.strategy_type == "user_preference":
            if any(marker in content for marker in _ALEX_PREF_MARKERS_ZH) or any(
                marker in lowered for marker in _ALEX_PREF_MARKERS_EN
            ):
                return True
        elif ("一句话结论" in content and ("不超过3条要点" in content or "≤3" in content)) or (
            "one-line conclusion" in lowered
            and any(
                tok in lowered
                for tok in ("at most 3", "3 concise bullet", "3 bullet", "bullet point")
            )
        ):
            return True
    return False


def _pick_relevant_snippet(query_tokens: set[str], text: str, max_len: int = 180) -> str:
    cleaned = " ".join(text.replace("\ufb01", "fi").replace("\ufb02", "fl").split())
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if len(s.strip()) >= 30]
    if not sentences:
        return cleaned[:max_len].rstrip()

    best_sentence = sentences[0]
    best_overlap = -1
    for sent in sentences[:12]:
        overlap = len(query_tokens & set(tokenize(sent, expand_bilingual=False)))
        if overlap > best_overlap:
            best_overlap = overlap
            best_sentence = sent

    if len(best_sentence) > max_len:
        return best_sentence[: max_len - 3].rstrip() + "..."
    return best_sentence


_MOCK_REASONING_CHARS: dict[tuple[str, str, str], int] = {
    ("MiniMax-M4", "low", "grade"): 120,
    ("MiniMax-M4", "medium", "grade"): 260,
    ("MiniMax-M4", "high", "grade"): 520,
    ("MiniMax-M4", "low", "generate"): 280,
    ("MiniMax-M4", "medium", "generate"): 640,
    ("MiniMax-M4", "high", "generate"): 1450,
    ("MiniMax-M3.1-Flash", "low", "grade"): 70,
    ("MiniMax-M3.1-Flash", "medium", "grade"): 150,
    ("MiniMax-M3.1-Flash", "high", "grade"): 310,
    ("MiniMax-M3.1-Flash", "low", "generate"): 160,
    ("MiniMax-M3.1-Flash", "medium", "generate"): 360,
    ("MiniMax-M3.1-Flash", "high", "generate"): 780,
}


def _mock_reasoning_chars(
    model_name: str,
    reasoning_effort: str,
    *,
    stage: Literal["grade", "generate"],
) -> int:
    model_key = "MiniMax-M4" if model_name == "MiniMax-M4" else "MiniMax-M3.1-Flash"
    effort_key = reasoning_effort if reasoning_effort in ALLOWED_REASONING_EFFORTS else "medium"
    return _MOCK_REASONING_CHARS[(model_key, effort_key, stage)]


class DeterministicMockLLMClient:
    """Zero-cost deterministic offline LLM for grading, grounded answers, and memory tests."""

    def __init__(self, min_token_overlap: int = 2) -> None:
        self.min_token_overlap = min_token_overlap
        self.model = "deterministic-offline-mock"

    def grade_evidence(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
        *,
        response_lang: str | None = None,
        model_name: str | None = None,
        reasoning_effort: str | None = None,
    ) -> EvidenceGrade:
        lowered_query = query.lower()
        resolved_lang = resolve_response_language(query, response_lang)
        effective_model = normalize_llm_model(model_name) or self.model
        effective_effort = normalize_reasoning_effort(reasoning_effort) or ""
        reasoning_chars = _mock_reasoning_chars(
            effective_model,
            effective_effort,
            stage="grade",
        )

        # 1. Explicit out-of-corpus entity/topic check (guards against false positives)
        for pattern, zh_description, en_description in _OUT_OF_CORPUS_PATTERNS:
            if re.search(pattern, lowered_query, re.IGNORECASE):
                reason = (
                    f"问题涉及 4 篇论文未收录的外部信息（{zh_description}），"
                    "检索证据不足以支撑作答。"
                    if resolved_lang == "zh"
                    else (
                        "The question asks for out-of-corpus external information not covered "
                        f"by the 4 papers ({en_description}); the retrieved evidence is "
                        "insufficient to support an answer."
                    )
                )
                return EvidenceGrade(
                    status="insufficient",
                    reason=reason,
                    confidence=0.98,
                    model_name=effective_model,
                    reasoning_effort=effective_effort,
                    reasoning_chars=reasoning_chars,
                )

        if not contexts:
            return EvidenceGrade(
                status="insufficient",
                reason=(
                    "未检索到任何论文片段，无法提供有依据的回答。"
                    if resolved_lang == "zh"
                    else "No paper excerpts were retrieved; a grounded answer cannot be provided."
                ),
                confidence=1.0,
                model_name=effective_model,
                reasoning_effort=effective_effort,
                reasoning_chars=reasoning_chars,
            )

        # 2. Lexical grounding check between query concepts and selected contexts
        query_tokens = set(tokenize(query, expand_bilingual=True))
        context_tokens: set[str] = set()
        for item in contexts:
            context_tokens.update(
                tokenize(
                    f"{item.chunk.paper_short} {item.chunk.section} {item.chunk.text}",
                    expand_bilingual=False,
                )
            )
        overlap = len(query_tokens & context_tokens)
        if overlap < self.min_token_overlap:
            return EvidenceGrade(
                status="insufficient",
                reason=(
                    f"Top-{len(contexts)} 证据与问题的核心术语重合度过低"
                    f"（overlap={overlap}），无法严谨作答。"
                    if resolved_lang == "zh"
                    else (
                        f"Top-{len(contexts)} evidence has too little core-term overlap with "
                        f"the question (overlap={overlap}) to support a rigorous answer."
                    )
                ),
                confidence=0.85,
                model_name=effective_model,
                reasoning_effort=effective_effort,
                reasoning_chars=reasoning_chars,
            )

        # 3. For explicit cross-document queries, verify at least one mentioned paper is present
        mentioned = set(detect_mentioned_papers(query))
        present_papers = {item.chunk.doc_id for item in contexts}
        if mentioned and not (mentioned & present_papers):
            return EvidenceGrade(
                status="insufficient",
                reason=(
                    "检索片段未覆盖问题所指定的目标论文。"
                    if resolved_lang == "zh"
                    else "Retrieved excerpts do not cover the target paper named in the question."
                ),
                confidence=0.9,
                model_name=effective_model,
                reasoning_effort=effective_effort,
                reasoning_chars=reasoning_chars,
            )

        coverage_ratio = round(overlap / max(1, len(query_tokens)), 3)
        return EvidenceGrade(
            status="sufficient",
            reason=(
                f"Top-{len(contexts)} 论文片段覆盖问题核心概念"
                f"（overlap={overlap}, ratio={coverage_ratio}）。"
                if resolved_lang == "zh"
                else (
                    f"Top-{len(contexts)} paper excerpts cover the query's core concepts "
                    f"(overlap={overlap}, ratio={coverage_ratio})."
                )
            ),
            confidence=min(0.99, 0.65 + coverage_ratio * 0.35),
            model_name=effective_model,
            reasoning_effort=effective_effort,
            reasoning_chars=reasoning_chars,
        )

    def generate_answer(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
        memories: Sequence[MemoryRecord],
        *,
        response_lang: str | None = None,
        model_name: str | None = None,
        reasoning_effort: str | None = None,
    ) -> GeneratedAnswer:
        resolved_lang = resolve_response_language(query, response_lang)
        effective_model = normalize_llm_model(model_name) or self.model
        effective_effort = normalize_reasoning_effort(reasoning_effort) or ""
        reasoning_chars = _mock_reasoning_chars(
            effective_model,
            effective_effort,
            stage="generate",
        )
        deduped_contexts = _dedupe_contexts(contexts)
        badge_by_cid: dict[str, str] = {
            item.chunk.chunk_id: format_indexed_citation(item, rank=rank)
            for rank, item in enumerate(deduped_contexts, start=1)
        }
        query_tokens = set(tokenize(query, expand_bilingual=True))
        use_alex_style = _has_alex_preference(memories)

        # Deduplicate representative contexts across papers first so cross-doc answers cite both
        ordered_contexts: list[RetrievedChunk] = []
        seen_docs: set[str] = set()
        for item in deduped_contexts:
            if item.chunk.doc_id not in seen_docs:
                ordered_contexts.append(item)
                seen_docs.add(item.chunk.doc_id)
        for item in deduped_contexts:
            if item not in ordered_contexts:
                ordered_contexts.append(item)

        paper_names = list(dict.fromkeys(item.chunk.paper_short for item in ordered_contexts))
        lead_citations = "".join(
            dict.fromkeys(badge_by_cid[item.chunk.chunk_id] for item in ordered_contexts[:3])
        )

        if resolved_lang == "en":
            if use_alex_style:
                point_1_ctx = ordered_contexts[0]
                point_2_ctx = (
                    ordered_contexts[1] if len(ordered_contexts) > 1 else ordered_contexts[0]
                )
                point_3_ctx = (
                    ordered_contexts[2] if len(ordered_contexts) > 2 else ordered_contexts[-1]
                )
                s1 = _pick_relevant_snippet(query_tokens, point_1_ctx.chunk.text, max_len=150)
                s2 = _pick_relevant_snippet(query_tokens, point_2_ctx.chunk.text, max_len=150)
                s3 = _pick_relevant_snippet(query_tokens, point_3_ctx.chunk.text, max_len=150)
                answer = (
                    f"**One-line conclusion:** Based on the original evidence from "
                    f"{', '.join(paper_names)}, the core mechanism and experimental "
                    f"conclusions are verified {lead_citations}.\n"
                    f"- Point 1 (Core mechanism): {s1} "
                    f"{badge_by_cid[point_1_ctx.chunk.chunk_id]}\n"
                    f"- Point 2 (Experiments and comparison): {s2} "
                    f"{badge_by_cid[point_2_ctx.chunk.chunk_id]}\n"
                    f"- Point 3 (Engineering cost and limitations): Evaluate the adaptation "
                    f"strategy against GPU memory/throughput costs and task-distribution "
                    f"boundaries ({s3}) {badge_by_cid[point_3_ctx.chunk.chunk_id]}"
                )
                return GeneratedAnswer(
                    answer=answer,
                    citations=_build_citations(contexts, answer_text=answer),
                    used_memory_preference=True,
                    model_name=effective_model,
                    reasoning_effort=effective_effort,
                    reasoning_chars=reasoning_chars,
                )

            paragraphs: list[str] = [
                f"Based on the retrieved original text of {', '.join(paper_names)}, "
                f'the evidence for "{query}" is summarized as follows:'
            ]
            for item in ordered_contexts[:4]:
                snippet = _pick_relevant_snippet(query_tokens, item.chunk.text, max_len=200)
                clean_sec = sanitize_section_title(item.chunk.section)
                section_label = f" ({clean_sec})" if clean_sec else ""
                paragraphs.append(
                    f"In {item.chunk.paper_short}{section_label}, the paper states: "
                    f"{snippet} {badge_by_cid[item.chunk.chunk_id]}"
                )
            answer = "\n\n".join(paragraphs)
            return GeneratedAnswer(
                answer=answer,
                citations=_build_citations(contexts, answer_text=answer),
                used_memory_preference=False,
                model_name=effective_model,
                reasoning_effort=effective_effort,
                reasoning_chars=reasoning_chars,
            )

        if use_alex_style:
            point_1_ctx = ordered_contexts[0]
            point_2_ctx = ordered_contexts[1] if len(ordered_contexts) > 1 else ordered_contexts[0]
            point_3_ctx = ordered_contexts[2] if len(ordered_contexts) > 2 else ordered_contexts[-1]

            s1 = _pick_relevant_snippet(query_tokens, point_1_ctx.chunk.text, max_len=150)
            s2 = _pick_relevant_snippet(query_tokens, point_2_ctx.chunk.text, max_len=150)
            s3 = _pick_relevant_snippet(query_tokens, point_3_ctx.chunk.text, max_len=150)

            answer = (
                f"一句话结论：依据 {', '.join(paper_names)} 原文证据，"
                f"核心机制与实验结论均已得到验证 {lead_citations}。\n"
                f"- 要点 1（核心机制）：{s1} {badge_by_cid[point_1_ctx.chunk.chunk_id]}\n"
                f"- 要点 2（实验与对比依据）：{s2} {badge_by_cid[point_2_ctx.chunk.chunk_id]}\n"
                f"- 要点 3（工程成本与局限）：需结合显存/吞吐成本与任务分布边界评估适配策略"
                f"（{s3}）{badge_by_cid[point_3_ctx.chunk.chunk_id]}"
            )
            return GeneratedAnswer(
                answer=answer,
                citations=_build_citations(contexts, answer_text=answer),
                used_memory_preference=True,
                model_name=effective_model,
                reasoning_effort=effective_effort,
                reasoning_chars=reasoning_chars,
            )

        # Standard multi-paragraph grounded answer (distinct from Alex's bullet template)
        paragraphs = []
        paragraphs.append(
            f"根据检索到的 {', '.join(paper_names)} 论文原文，针对「{query}」的依据整理如下："
        )
        for item in ordered_contexts[:4]:
            snippet = _pick_relevant_snippet(query_tokens, item.chunk.text, max_len=200)
            clean_sec = sanitize_section_title(item.chunk.section)
            section_label = f"（{clean_sec}）" if clean_sec else ""
            paragraphs.append(
                f"在《{item.chunk.paper_short}》{section_label}中指出："
                f"{snippet} {badge_by_cid[item.chunk.chunk_id]}"
            )

        answer = "\n\n".join(paragraphs)
        return GeneratedAnswer(
            answer=answer,
            citations=_build_citations(contexts, answer_text=answer),
            used_memory_preference=False,
            model_name=effective_model,
            reasoning_effort=effective_effort,
            reasoning_chars=reasoning_chars,
        )


_ALEX_ENGLISH_MEMORY_GUIDANCE = (
    "- [user_preference] Formatting preference: start with "
    "**One-line conclusion:**, followed by at most 3 concise bullet points in total; "
    "cite each bullet with the exact indexed tag (`[paper_short, p. X #N]` or "
    "`[paper_short, KB #N]`), and fold engineering costs and limitations directly into "
    "those at most 3 bullet points (do not append a separate Limitations section or "
    "extra sub-list). Apply this format in English ONLY and never output any Chinese "
    "characters."
)

_ALEX_CHINESE_MEMORY_GUIDANCE = (
    "- [格式执行要求] 严格遵循上述用户长期偏好规则（即使偏好原文以英文存储，也必须全部使用自然、"
    "专业的中文输出最终答案）：先以「一句话结论：」开头，随后给出不超过 3 条精炼要点；"
    "每条要点必须附带检索证据头部给定的带 `#N` 论文简称与页码/KB 引用角标，"
    "并明确点出工程成本与局限。"
)


def _format_memories_for_english(memories: Sequence[MemoryRecord]) -> str:
    """Render recalled memories as a pure-English block safe for English answer generation.

    Chinese-stored memories (e.g. Alex's formatting preference) are translated into English
    structural guidance instead of being copied verbatim so the model never echoes CJK text.
    """
    if not memories:
        return (
            "None (write a standard, neutral professional English answer; "
            "do not apply any persona template)."
        )
    lines: list[str] = []
    emitted_alex_guidance = False
    for mem in memories:
        if _has_alex_preference([mem]):
            if not emitted_alex_guidance:
                lines.append(_ALEX_ENGLISH_MEMORY_GUIDANCE)
                emitted_alex_guidance = True
        elif _contains_cjk(mem.content):
            lines.append(
                f"- [{mem.strategy_type}] Non-English memory record present: apply ONLY its "
                "structural/formatting preference translated into English; never copy or echo "
                "any non-English words from the memory."
            )
        else:
            lines.append(f"- [{mem.strategy_type}] {mem.content}")
    return "\n".join(lines)


def _format_memories_for_chinese(memories: Sequence[MemoryRecord]) -> str:
    """Render recalled memories for Chinese answer generation, enforcing Chinese output."""
    if not memories:
        return "无（保持标准专业中文回答，不要套用任何特定用户模板）"
    lines = [f"- [{m.strategy_type}] {m.content}" for m in memories]
    if _has_alex_preference(memories):
        lines.append(_ALEX_CHINESE_MEMORY_GUIDANCE)
    return "\n".join(lines)


class OpenAICompatibleLLMClient:
    """Vendor-agnostic OpenAI-compatible Chat client powered by `langchain_openai.ChatOpenAI`."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.1,
        timeout: float = 60.0,
        client: Any | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError(
                "LLM_BASE_URL (or MAAS_BASE_URL) must be configured for OpenAICompatibleLLMClient"
            )
        if not api_key.strip():
            raise ValueError(
                "LLM_API_KEY (or MAAS_API_KEY) must be configured for OpenAICompatibleLLMClient"
            )
        if not model.strip():
            raise ValueError(
                "LLM_MODEL (or MAAS_CHAT_MODEL) must be configured for OpenAICompatibleLLMClient"
            )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.temperature = max(float(temperature), 0.01)
        self.timeout = float(timeout)
        self._client_lock = threading.Lock()
        self._custom_client = client is not None
        self._client: Any = (
            client
            if client is not None
            else self._build_chat_model(
                model=self.model,
                temperature=self.temperature,
                reasoning_effort=None,
            )
        )
        self._chat_clients: dict[tuple[str, float, str | None], Any] = (
            {} if self._custom_client else {(self.model, self.temperature, None): self._client}
        )

    def _build_chat_model(
        self,
        *,
        model: str,
        temperature: float,
        reasoning_effort: str | None,
    ) -> _ReasoningAwareChatOpenAI:
        kwargs: dict[str, Any] = {
            "model": model,
            "api_key": self.api_key,
            "base_url": self.base_url,
            "temperature": temperature,
            "timeout": self.timeout,
            "extra_body": {"reasoning_split": True},
        }
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        return _ReasoningAwareChatOpenAI(**kwargs)

    def _get_chat_model(
        self,
        *,
        model: str,
        temperature: float,
        reasoning_effort: str | None,
    ) -> Any:
        key = (model, temperature, reasoning_effort)
        cached = self._chat_clients.get(key)
        if cached is not None:
            return cached
        with self._client_lock:
            cached = self._chat_clients.get(key)
            if cached is None:
                cached = self._build_chat_model(
                    model=model,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                )
                self._chat_clients[key] = cached
            return cached

    def _invoke_chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        model_name: str | None = None,
        reasoning_effort: str | None = None,
    ) -> tuple[str, dict[str, int], int]:
        effective_temp = max(float(temperature), 0.01)
        normalized_model = normalize_llm_model(model_name)
        effective_model = normalized_model or self.model
        effective_effort = normalize_reasoning_effort(reasoning_effort)

        if not self._custom_client:
            chat_model = self._get_chat_model(
                model=effective_model,
                temperature=effective_temp,
                reasoning_effort=effective_effort,
            )
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            response = chat_model.invoke(messages)
            return (
                extract_message_content(response),
                _extract_usage(response),
                extract_reasoning_chars(response),
            )

        invoke_fn = getattr(self._client, "invoke", None)
        if callable(invoke_fn):
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            invoke_kwargs: dict[str, Any] = {}
            if effective_temp != self.temperature:
                invoke_kwargs["temperature"] = effective_temp
            if normalized_model is not None:
                invoke_kwargs["model"] = effective_model
            if effective_effort is not None:
                invoke_kwargs["reasoning_effort"] = effective_effort
            if normalized_model is not None or effective_effort is not None:
                invoke_kwargs["extra_body"] = {"reasoning_split": True}
            if invoke_kwargs:
                response = invoke_fn(messages, **invoke_kwargs)
            else:
                response = invoke_fn(messages)
            return (
                extract_message_content(response),
                _extract_usage(response),
                extract_reasoning_chars(response),
            )

        # Backward compatibility for injected raw OpenAI SDK clients or test doubles
        create_kwargs: dict[str, Any] = {
            "model": effective_model,
            "temperature": effective_temp,
            "extra_body": {"reasoning_split": True},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if effective_effort is not None:
            create_kwargs["reasoning_effort"] = effective_effort
        completion = self._client.chat.completions.create(**create_kwargs)
        raw_message = completion.choices[0].message
        return (
            extract_message_content(raw_message),
            _extract_usage(completion),
            extract_reasoning_chars(raw_message),
        )

    def _format_contexts(self, contexts: Sequence[RetrievedChunk]) -> str:
        blocks: list[str] = []
        for rank, item in enumerate(_dedupe_contexts(contexts), start=1):
            c = item.chunk
            section = sanitize_section_title(c.section)
            badge = format_indexed_citation(item, rank=rank)
            blocks.append(
                f"[Evidence {rank}] {badge} "
                f"(chunk_id={c.chunk_id}, section={section})\n{c.text}"
            )
        return "\n\n".join(blocks)

    def grade_evidence(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
        *,
        response_lang: str | None = None,
        model_name: str | None = None,
        reasoning_effort: str | None = None,
    ) -> EvidenceGrade:
        resolved_lang = resolve_response_language(query, response_lang)
        normalized_model = normalize_llm_model(model_name)
        effective_model = normalized_model or self.model
        effective_effort = normalize_reasoning_effort(reasoning_effort)
        if not contexts:
            return EvidenceGrade(
                status="insufficient",
                reason=(
                    "No retrieved contexts available."
                    if resolved_lang != "zh"
                    else "未检索到任何论文片段，无法提供有依据的回答。"
                ),
                confidence=1.0,
                model_name=effective_model,
                reasoning_effort=effective_effort or "",
                reasoning_chars=0,
            )

        language_instruction = (
            '\nLanguage requirement: Write the `reason` field value in concise, '
            "professional English with zero Chinese characters."
            if resolved_lang == "en"
            else '\n语言要求：请用简洁中文填写 `reason` 字段的值。'
        )
        system_prompt = (
            "You are a calibrated RAG evidence gatekeeper for a 4-paper corpus "
            "(Attention Is All You Need, RAG, LoRA, ReAct).\n"
            "Decision rules (apply strictly):\n"
            "1. `sufficient` (REQUIRED whenever applicable): the retrieved excerpts "
            "cover the core mechanism(s) the query asks about; for a multi-paper "
            "comparison, every paper explicitly named in the query has at least one "
            "substantive excerpt hit. If this holds, you MUST return `sufficient` — "
            "even when the excerpts do not exhaustively list every implementation "
            "drawback, engineering detail, or comparison dimension. Partial coverage "
            "of those details is NOT a reason to return `insufficient`; the answer "
            "generator will truthfully note what the excerpts do not cover.\n"
            "2. `insufficient` (ONLY for these three cases):\n"
            "   a) the query explicitly asks for out-of-corpus facts, external "
            "papers/models (e.g. DeepSeek, GPT-5, GraphRAG), commercial licensing/"
            "pricing/dates (e.g. 2026 pricing), SLA/QPS/cloud-service quotas, or "
            "specific metric numbers completely absent from the excerpts;\n"
            "   b) in a multi-paper comparison, a target paper named in the query is "
            "completely missing from the retrieved excerpts (0 snippets);\n"
            "   c) the retrieved snippets are completely unrelated to the query topic.\n"
            "Never reject an on-topic conceptual mechanism question merely because "
            "some sub-details (e.g. drawbacks) are not fully enumerated. Do not "
            "invent any other rejection criteria.\n"
            'Respond ONLY with valid JSON: '
            '{"status": "sufficient"|"insufficient", "reason": "..."}'
            f"{language_instruction}"
        )
        user_prompt = (
            f"User Query:\n{query}\n\n"
            f"Retrieved Evidence:\n{self._format_contexts(contexts)}"
        )
        raw, usage, reasoning_chars = self._invoke_chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.01,
            model_name=normalized_model,
            reasoning_effort=effective_effort,
        )
        cleaned = _CODE_FENCE_RE.sub("", raw).strip()
        try:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            parsed = json.loads(match.group(0) if match else cleaned)
            status = "sufficient" if parsed.get("status") == "sufficient" else "insufficient"
            reason = str(parsed.get("reason") or cleaned)
            return EvidenceGrade(
                status=status,
                reason=reason,
                confidence=0.9,
                model_name=effective_model,
                reasoning_effort=effective_effort or "",
                reasoning_chars=reasoning_chars,
                token_usage=usage,
            )
        except Exception:
            raw_lower = cleaned.lower()
            is_suff = "sufficient" in raw_lower and "insufficient" not in raw_lower
            status = "sufficient" if is_suff else "insufficient"
            return EvidenceGrade(
                status=status,
                reason=cleaned or "Unable to parse grader JSON",
                model_name=effective_model,
                reasoning_effort=effective_effort or "",
                reasoning_chars=reasoning_chars,
                token_usage=usage,
            )

    def generate_answer(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
        memories: Sequence[MemoryRecord],
        *,
        response_lang: str | None = None,
        model_name: str | None = None,
        reasoning_effort: str | None = None,
    ) -> GeneratedAnswer:
        resolved_lang = resolve_response_language(query, response_lang)
        normalized_model = normalize_llm_model(model_name)
        effective_model = normalized_model or self.model
        effective_effort = normalize_reasoning_effort(reasoning_effort)
        use_alex_style = _has_alex_preference(memories)

        if resolved_lang == "en":
            system_prompt = (
                "You are a rigorous research assistant grounded in 4 classic AI papers "
                "(Attention Is All You Need, RAG, LoRA, ReAct).\n"
                "Rules:\n"
                "1. Respond strictly in natural, professional English. Output ZERO Chinese "
                "characters anywhere in the answer (including headings, bullet labels, "
                "citation notes, and limitations).\n"
                "2. Strictly ground every claim in the provided excerpts using the exact "
                "unique indexed citation tag given in each excerpt header "
                "(`[paper_short, p. X #N]` for local PDF chunks, `[paper_short, KB #N]` "
                "for cloud knowledge-base chunks, e.g. `[LoRA, KB #3]`, `[RAG, KB #1]`, "
                "`[LoRA, p. 4 #3]`); NEVER omit `#N` to write bare `[paper_short, KB]` or "
                "`[paper_short, p.X]`. If a single sentence relies on multiple excerpts, "
                "attach each corresponding tag separately (e.g. `[LoRA, KB #2][LoRA, KB #3]`). "
                "Never fabricate numbers, dates, page numbers, or out-of-corpus facts. In a "
                "multi-paper comparison, every paper named in the question must be supported "
                "by cited excerpts.\n"
                "3. If a requested nuance (e.g. certain deployment drawbacks or engineering "
                "details) is not directly expanded in the excerpts, state objectively in "
                'English ("The retrieved paper excerpts do not directly cover this detail.") '
                "while completing everything supported by the excerpts.\n"
                "4. Crucial memory translation rule: If recalled long-term user memories are "
                "present (even if stored in Chinese, e.g. Alex's preferences), apply ONLY "
                "their structural/formatting preferences translated into English (e.g. "
                "`**One-line conclusion:**`, at most 3 concise bullet points with citations "
                "and engineering costs/limitations folded inside those bullets), and NEVER "
                "copy or echo any Chinese words from the memory records. If no memories are "
                "recalled, write a standard, neutral professional English answer without "
                "applying any persona template."
            )
            memory_block = _format_memories_for_english(memories)
            user_prompt = (
                f"Recalled long-term user memories:\n{memory_block}\n\n"
                f"Retrieved evidence (Top-{len(contexts)}):\n"
                f"{self._format_contexts(contexts)}\n\n"
                f"User question:\n{query}"
            )
            answer_text, usage, reasoning_chars = self._invoke_chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=self.temperature,
                model_name=normalized_model,
                reasoning_effort=effective_effort,
            )
            return GeneratedAnswer(
                answer=answer_text,
                citations=_build_citations(contexts, answer_text=answer_text),
                used_memory_preference=use_alex_style,
                model_name=effective_model,
                reasoning_effort=effective_effort or "",
                reasoning_chars=reasoning_chars,
                token_usage=usage,
            )

        memory_block = _format_memories_for_chinese(memories)

        system_prompt = (
            "你是基于 4 篇经典 AI 论文（Attention Is All You Need、RAG、LoRA、ReAct）"
            "的严谨研究助手。\n"
            "规则：\n"
            "1. 严格依据给定的检索片段回答，严禁编造论文中不存在的数据、数字或结论；"
            "摘录中没有的数字或库外事实绝对不能猜测或补全。\n"
            "2. 每个核心结论后必须严格使用检索证据头部给出的带 `#N` 唯一引用角标"
            "（本地 PDF 切片为 `[paper_short, p. X #N]`，云端知识库切片为 "
            "`[paper_short, KB #N]`，例如 `[LoRA, KB #3]`、`[RAG, KB #1]`），"
            "严禁省略 `#N` 写成裸的 `[paper_short, KB]` 或 `[paper_short, p.X]`；"
            "一句话若引用多段切片，请分别标注对应角标"
            "（例如 `[LoRA, KB #2][LoRA, KB #3]`）。严禁编造页码；多论文对比题中"
            "每篇被问到的论文都要有带引用的摘录依据。\n"
            "3. 若提问问到的某个细分角度（如部分落地缺点、工程细节）在摘录中未直接展开，"
            "只需客观简明说明「当前论文摘录未直接展开该细节」，绝不编造数字或库外事实，"
            "同时仍基于已有摘录完成能回答的部分。\n"
            "4. 若召回了用户长期偏好记忆（即使偏好记录以英文存储），请严格遵循其输出格式"
            "与关注维度（如一句话结论、不超过 3 条要点、标注论文简称与页码/角标、"
            "点出工程成本与局限），但最终回答必须完全使用自然、专业的中文输出；"
            "若无记忆则采用标准清晰中文论述。"
        )
        user_prompt = (
            f"已召回用户长期记忆：\n{memory_block}\n\n"
            f"检索证据（Top-{len(contexts)}）：\n{self._format_contexts(contexts)}\n\n"
            f"用户问题：\n{query}"
        )

        answer_text, usage, reasoning_chars = self._invoke_chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=self.temperature,
            model_name=normalized_model,
            reasoning_effort=effective_effort,
        )
        return GeneratedAnswer(
            answer=answer_text,
            citations=_build_citations(contexts, answer_text=answer_text),
            used_memory_preference=use_alex_style,
            model_name=effective_model,
            reasoning_effort=effective_effort or "",
            reasoning_chars=reasoning_chars,
            token_usage=usage,
        )
