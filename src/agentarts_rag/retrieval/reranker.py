"""Toggleable second-stage rerankers: NoOp, Huawei Cloud MaaS, and offline local lexical."""

from __future__ import annotations

import re
from collections.abc import Sequence

import httpx

from agentarts_rag.ingest.models import RetrievedChunk
from agentarts_rag.retrieval.base import BaseReranker, NoOpReranker
from agentarts_rag.retrieval.tokenizer import detect_mentioned_papers, tokenize

__all__ = [
    "BaseReranker",
    "NoOpReranker",
    "MaaSReranker",
    "LocalLexicalReranker",
]

_CORE_SECTION_KEYWORDS = (
    "abstract",
    "introduction",
    "method",
    "why self-attention",
    "multi-head",
    "low-rank",
    "applying lora",
    "understanding",
    "results",
    "setup",
    "background",
)
_LOW_SIGNAL_SECTIONS = ("reference", "appendix", "acknowledg")
_ASCII_GARBAGE_RE = re.compile(r"[\\@<>]{2,}|[A-Z0-9]{15,}")


class MaaSReranker:
    """Huawei Cloud MaaS Rerank API client (`/v1/rerank`, defaults to `bge-reranker-v2-m3`)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str = "bge-reranker-v2-m3",
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must be non-empty for MaaSReranker")
        if not api_key.strip():
            raise ValueError("api_key must be non-empty for MaaSReranker")
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.timeout = timeout
        self._http_client = http_client

    @property
    def _rerank_url(self) -> str:
        if self.base_url.endswith("/rerank"):
            return self.base_url
        return f"{self.base_url}/rerank"

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_n: int = 4,
    ) -> list[RetrievedChunk]:
        if top_n <= 0 or not candidates:
            return []

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload = {
            "model": self.model,
            "query": query,
            "documents": [item.chunk.text for item in candidates],
            "top_n": min(top_n, len(candidates)),
        }

        if self._http_client is not None:
            response = self._http_client.post(self._rerank_url, headers=headers, json=payload)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(self._rerank_url, headers=headers, json=payload)

        response.raise_for_status()
        body = response.json()
        raw_results = body.get("results") or body.get("data") or []

        reranked: list[RetrievedChunk] = []
        seen_indices: set[int] = set()
        for entry in sorted(
            raw_results,
            key=lambda r: float(r.get("relevance_score", r.get("score", 0.0))),
            reverse=True,
        ):
            idx = int(entry["index"])
            if idx < 0 or idx >= len(candidates) or idx in seen_indices:
                continue
            seen_indices.add(idx)
            rel_score = float(entry.get("relevance_score", entry.get("score", 0.0)))
            reranked.append(
                candidates[idx].model_copy(
                    update={
                        "rerank_score": round(rel_score, 6),
                        "rank": len(reranked) + 1,
                    }
                )
            )
            if len(reranked) >= top_n:
                break

        return reranked


class LocalLexicalReranker:
    """Zero-cost offline reranker using query coverage, phrase matching, and cross-paper balance."""

    def _score_candidate(
        self,
        query_tokens: list[str],
        query_bigrams: set[str],
        mentioned_papers: set[str],
        candidate: RetrievedChunk,
    ) -> float:
        chunk = candidate.chunk
        doc_tokens = tokenize(
            f"{chunk.paper_short} {chunk.section} {chunk.text}",
            expand_bilingual=False,
        )
        doc_token_set = set(doc_tokens)
        doc_bigrams = {
            f"{doc_tokens[i]} {doc_tokens[i + 1]}" for i in range(len(doc_tokens) - 1)
        }

        # 1. Distinct query-term coverage
        unique_q = set(query_tokens)
        coverage = len(unique_q & doc_token_set) / max(1, len(unique_q))

        # 2. Exact bigram / phrase match ratio
        phrase_hits = len(query_bigrams & doc_bigrams)
        phrase_score = min(1.0, phrase_hits / max(1, min(len(query_bigrams), 8)))

        # 3. Mentioned paper alignment
        paper_bonus = 0.25 if (mentioned_papers and chunk.doc_id in mentioned_papers) else 0.0

        # 4. Section quality & anti-noise adjustment
        sec_lower = chunk.section.lower()
        section_bonus = 0.0
        if any(kw in sec_lower for kw in _CORE_SECTION_KEYWORDS):
            section_bonus += 0.14
        if chunk.page <= 10:
            section_bonus += 0.06
        if any(bad in sec_lower for bad in _LOW_SIGNAL_SECTIONS):
            section_bonus -= 0.25
        if _ASCII_GARBAGE_RE.search(chunk.text):
            section_bonus -= 0.20

        # 5. Small tie-break from coarse RRF score
        coarse_bonus = min(0.15, float(candidate.score) * 2.0)

        return round(
            0.52 * coverage + 0.23 * phrase_score + paper_bonus + section_bonus + coarse_bonus,
            6,
        )

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_n: int = 4,
    ) -> list[RetrievedChunk]:
        if top_n <= 0 or not candidates:
            return []

        query_tokens = tokenize(query, expand_bilingual=True)
        query_bigrams = {
            f"{query_tokens[i]} {query_tokens[i + 1]}" for i in range(len(query_tokens) - 1)
        }
        mentioned_papers = detect_mentioned_papers(query)
        mentioned_set = set(mentioned_papers)

        scored: list[tuple[RetrievedChunk, float]] = [
            (
                cand,
                self._score_candidate(query_tokens, query_bigrams, mentioned_set, cand),
            )
            for cand in candidates
        ]
        scored.sort(key=lambda item: (-item[1], item[0].chunk.chunk_id))

        # Cross-paper diversity selection when query compares 2+ papers
        selected: list[tuple[RetrievedChunk, float]] = []
        if len(mentioned_papers) >= 2 and top_n >= 2:
            per_paper_cap = max(1, top_n // len(mentioned_papers))
            selected_ids: set[str] = set()
            paper_counts: dict[str, int] = {}

            # First pass: guarantee balanced coverage of every mentioned paper
            for doc_id in mentioned_papers:
                for cand, score in scored:
                    if cand.chunk.doc_id == doc_id and cand.chunk.chunk_id not in selected_ids:
                        selected.append((cand, score))
                        selected_ids.add(cand.chunk.chunk_id)
                        paper_counts[doc_id] = paper_counts.get(doc_id, 0) + 1
                        if paper_counts[doc_id] >= per_paper_cap or len(selected) >= top_n:
                            break
                if len(selected) >= top_n:
                    break

            # Second pass: fill any remaining slots by highest rerank score
            for cand, score in scored:
                if len(selected) >= top_n:
                    break
                if cand.chunk.chunk_id not in selected_ids:
                    selected.append((cand, score))
                    selected_ids.add(cand.chunk.chunk_id)

            selected.sort(key=lambda item: (-item[1], item[0].chunk.chunk_id))
        else:
            selected = scored[:top_n]

        return [
            cand.model_copy(update={"rerank_score": score, "rank": idx})
            for idx, (cand, score) in enumerate(selected[:top_n], start=1)
        ]
