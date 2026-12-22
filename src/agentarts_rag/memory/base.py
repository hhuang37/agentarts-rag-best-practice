"""Long-term memory protocol and strictly isolated in-memory mock for offline testing."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from agentarts_rag.retrieval.tokenizer import tokenize

StrategyType = Literal["user_preference", "semantic"]

_PREFERENCE_CUES = (
    "偏好",
    "一句话结论",
    "要点",
    "论文简称",
    "页码",
    "工程成本",
    "局限",
    "格式",
    "请用",
    "回答风格",
    "输出要求",
    "preference",
    "bullet",
    "concise",
    "one-line conclusion",
    "at most 3",
    "engineering cost",
    "limitation",
    "paper short name",
    "page number",
)


class MemoryRecord(BaseModel):
    """Canonical memory record aligned with Huawei Cloud AgentArts Memory strategies."""

    memory_id: str = Field(default_factory=lambda: f"mem_{uuid.uuid4().hex[:12]}")
    actor_id: str
    session_id: str
    strategy_type: StrategyType
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@runtime_checkable
class BaseMemoryClient(Protocol):
    """Memory client abstraction shared by offline mocks and Phase 2 AgentArts MemoryClient."""

    def add_messages(
        self,
        *,
        actor_id: str,
        session_id: str,
        messages: Sequence[dict[str, str]],
        metadata: dict[str, Any] | None = None,
        is_force_extract: bool = False,
    ) -> list[MemoryRecord]:
        """Persist conversation messages and extract long-term memories."""
        ...

    def search_memories(
        self,
        *,
        actor_id: str,
        query: str,
        session_id: str | None = None,
        strategy_type: StrategyType | None = None,
        top_k: int = 5,
    ) -> list[MemoryRecord]:
        """Search memories strictly scoped to `actor_id` (empty `session_id` = cross-session)."""
        ...


class InMemoryMockMemoryClient:
    """Offline mock implementing strict `actor_id` isolation and cross-session retrieval."""

    def __init__(self) -> None:
        self._records_by_actor: dict[str, list[MemoryRecord]] = {}

    def _add_unique(self, record: MemoryRecord) -> bool:
        bucket = self._records_by_actor.setdefault(record.actor_id, [])
        for existing in bucket:
            if (
                existing.strategy_type == record.strategy_type
                and existing.content.strip() == record.content.strip()
            ):
                return False
        bucket.append(record)
        return True

    def add_messages(
        self,
        *,
        actor_id: str,
        session_id: str,
        messages: Sequence[dict[str, str]],
        metadata: dict[str, Any] | None = None,
        is_force_extract: bool = False,
    ) -> list[MemoryRecord]:
        _ = is_force_extract
        if not actor_id.strip():
            raise ValueError("actor_id must be non-empty")

        added: list[MemoryRecord] = []
        extra = dict(metadata or {})

        for msg in messages:
            role = str(msg.get("role", "")).lower()
            content = str(msg.get("content", "")).strip()
            if not content or role != "user":
                continue

            lowered = content.lower()
            is_preference = any(cue in lowered or cue in content for cue in _PREFERENCE_CUES)
            strategy: StrategyType = "user_preference" if is_preference else "semantic"
            record = MemoryRecord(
                actor_id=actor_id,
                session_id=session_id,
                strategy_type=strategy,
                content=content,
                metadata={"role": role, **extra},
            )
            if self._add_unique(record):
                added.append(record)

        return added

    def search_memories(
        self,
        *,
        actor_id: str,
        query: str,
        session_id: str | None = None,
        strategy_type: StrategyType | None = None,
        top_k: int = 5,
    ) -> list[MemoryRecord]:
        if top_k <= 0:
            return []

        # Strict user isolation: never access records belonging to another actor_id
        actor_records = list(self._records_by_actor.get(actor_id, []))
        if not actor_records:
            return []

        filtered: list[MemoryRecord] = []
        for rec in actor_records:
            if session_id is not None and session_id.strip() and rec.session_id != session_id:
                continue
            if strategy_type is not None and rec.strategy_type != strategy_type:
                continue
            filtered.append(rec)

        if not filtered:
            return []

        query_tokens = set(tokenize(query, expand_bilingual=True))

        def _rank_key(rec: MemoryRecord) -> tuple[int, int, str]:
            # User preferences always surface with priority for consistent cross-session formatting
            pref_priority = 1 if rec.strategy_type == "user_preference" else 0
            rec_tokens = set(tokenize(rec.content, expand_bilingual=True))
            overlap = len(query_tokens & rec_tokens)
            return (pref_priority, overlap, rec.created_at)

        filtered.sort(key=_rank_key, reverse=True)
        return filtered[:top_k]

    def list_memories(
        self,
        actor_id: str,
        *,
        strategy_type: StrategyType | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        """Return stored memory records for `actor_id` with optional strategy filtering."""
        records = list(self._records_by_actor.get(actor_id, []))
        if strategy_type is not None:
            records = [rec for rec in records if rec.strategy_type == strategy_type]
        if offset > 0:
            records = records[offset:]
        if limit >= 0:
            records = records[:limit]
        return records


ALEX_PREFERENCE_STATEMENT = (
    "记住我的回答偏好：以后所有技术问题都请用「一句话结论 + 不超过3条要点」的结构回答，"
    "每条必须标注论文简称与页码（例如 [论文简称, p.X]），并主动点出工程成本与局限。"
)

ALEX_PREFERENCE_STATEMENT_EN = (
    "Please remember my standing preference for all technical questions going forward: "
    "always start with a one-line conclusion, followed by at most 3 concise bullet points. "
    "Every bullet point must cite the paper short name and page number (e.g., [RAG, p.2]), "
    "and explicitly highlight engineering costs and limitations."
)


def seed_alex_preferences(
    client: BaseMemoryClient,
    *,
    actor_id: str = "researcher_alex",
    session_id: str = "alex_session_a",
    is_force_extract: bool = False,
) -> list[MemoryRecord]:
    """Pre-seed Alex's canonical formatting preference for demo and eval runs."""
    return client.add_messages(
        actor_id=actor_id,
        session_id=session_id,
        messages=[
            {"role": "user", "content": ALEX_PREFERENCE_STATEMENT},
            {
                "role": "assistant",
                "content": (
                    "已记录您的输出偏好：一句话结论 + ≤3 条要点 + "
                    "论文简称与页码 + 工程成本与局限。"
                ),
            },
        ],
        metadata={"source": "seed_alex_preferences"},
        is_force_extract=is_force_extract,
    )
