"""Huawei Cloud AgentArts MemoryClient adapter aligned with `agentarts-sdk-python` (`45f100ca`)."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from agentarts_rag.memory.base import MemoryRecord, StrategyType

_T = TypeVar("_T")

_VALID_ROLES = {"user", "assistant", "system"}
_MAX_ID_LEN = 64


@dataclass
class _FallbackTextMessage:
    """Structural mirror of `agentarts.memory.TextMessage` for offline mock-SDK unit tests."""

    role: str
    content: str
    actor_id: str | None = None
    assistant_id: str | None = None


@dataclass
class _FallbackMemorySearchFilter:
    """Structural mirror of `agentarts.memory.MemorySearchFilter` for offline mock-SDK tests."""

    query: str
    actor_id: str | None = None
    assistant_id: str | None = None
    strategy_type: str | None = None
    session_id: str | None = None
    top_k: int = 5


@dataclass
class _FallbackMemoryListFilter:
    """Structural mirror of `agentarts.memory.MemoryListFilter` for offline mock-SDK tests."""

    actor_id: str | None = None
    assistant_id: str | None = None
    strategy_type: str | None = None
    session_id: str | None = None


def _clean_optional_id(value: str | None, *, field_name: str) -> str | None:
    """Normalize optional IDs so empty strings become `None` (server enforces size 1..64)."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) > _MAX_ID_LEN:
        raise ValueError(f"{field_name} length must be 1..{_MAX_ID_LEN}, got {len(cleaned)}")
    return cleaned


def _require_id(value: str, *, field_name: str) -> str:
    cleaned = _clean_optional_id(value, field_name=field_name)
    if cleaned is None:
        raise ValueError(f"{field_name} must be a non-empty string (1..{_MAX_ID_LEN} chars)")
    return cleaned


def _is_session_not_found_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 404:
        return True
    msg = str(exc).lower()
    return "session not found" in msg or ("404" in msg and "session" in msg)


def _is_already_exists_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 409:
        return True
    msg = str(exc).lower()
    return "already exists" in msg or "409" in msg


def _is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "too many requests" in msg


def _call_with_rate_limit_retry(
    fn: Callable[[], _T],
    *,
    max_retries: int = 4,
    base_delay: float = 1.5,
) -> _T:
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            if not _is_rate_limit_error(exc) or attempt >= max_retries:
                raise
            time.sleep(base_delay * (2**attempt))
    raise RuntimeError("Unreachable retry loop")


def _load_sdk_types() -> tuple[Any, Any, Any, Any] | None:
    """Attempt to import official Huawei Cloud AgentArts Memory SDK classes."""
    try:
        from agentarts.sdk.memory import (
            MemoryClient,
            MemoryListFilter,
            MemorySearchFilter,
            TextMessage,
        )

        return MemoryClient, TextMessage, MemorySearchFilter, MemoryListFilter
    except ImportError:
        pass

    try:
        from agentarts.sdk.memory.client import MemoryClient
        from agentarts.sdk.memory.inner.config import (
            MemoryListFilter,
            MemorySearchFilter,
            TextMessage,
        )

        return MemoryClient, TextMessage, MemorySearchFilter, MemoryListFilter
    except ImportError:
        pass

    try:
        from agentarts.memory import (
            MemoryClient,
            MemoryListFilter,
            MemorySearchFilter,
            TextMessage,
        )

        return MemoryClient, TextMessage, MemorySearchFilter, MemoryListFilter
    except ImportError:
        pass

    try:
        from agentarts.memory import MemoryClient
        from agentarts.memory.models import (
            MemoryListFilter,
            MemorySearchFilter,
            TextMessage,
        )

        return MemoryClient, TextMessage, MemorySearchFilter, MemoryListFilter
    except ImportError:
        return None


def _extract_attr(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj and obj[name] is not None:
            return obj[name]
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return default


def _parse_memory_response(
    response: Any,
    *,
    default_actor_id: str,
    default_strategy_type: StrategyType,
) -> list[MemoryRecord]:
    if response is None:
        return []

    raw_items: Any
    if isinstance(response, list):
        raw_items = response
    elif isinstance(response, dict):
        raw_items = (
            response.get("memories")
            or response.get("items")
            or response.get("data")
            or response.get("results")
            or []
        )
    else:
        raw_items = (
            getattr(response, "memories", None)
            or getattr(response, "items", None)
            or getattr(response, "data", None)
            or getattr(response, "results", None)
            or []
        )

    records: list[MemoryRecord] = []
    for item in raw_items:
        outer_score = _extract_attr(item, "score", "similarity", default=None)
        nested_record = _extract_attr(item, "record", default=None)
        payload = nested_record if nested_record is not None else item

        content = str(_extract_attr(payload, "content", "memory", "text", default="")).strip()
        if not content:
            continue

        raw_strategy = str(
            _extract_attr(payload, "strategy_type", "strategy", default=default_strategy_type)
        ).strip()
        if raw_strategy.endswith("user_preference"):
            strategy: StrategyType = "user_preference"
        elif raw_strategy.endswith("semantic"):
            strategy = "semantic"
        else:
            strategy = default_strategy_type

        memory_id = str(_extract_attr(payload, "memory_id", "id", default="")).strip()
        actor_id = str(_extract_attr(payload, "actor_id", default=default_actor_id)).strip()
        session_id = str(_extract_attr(payload, "session_id", default="") or "").strip()
        raw_meta = _extract_attr(payload, "metadata", default=None)
        metadata = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        score = _extract_attr(payload, "score", "similarity", default=outer_score)
        if score is not None:
            metadata.setdefault("score", float(score))

        created_at = _extract_attr(payload, "created_at", "create_time", default=None)
        kwargs: dict[str, Any] = {
            "actor_id": actor_id or default_actor_id,
            "session_id": session_id,
            "strategy_type": strategy,
            "content": content,
            "metadata": metadata,
        }
        if memory_id:
            kwargs["memory_id"] = memory_id
        if created_at:
            kwargs["created_at"] = str(created_at)
        records.append(MemoryRecord(**kwargs))

    return records


class AgentArtsMemoryClient:
    """Adapter wrapping Huawei Cloud `agentarts.memory.MemoryClient`.

    Strictly conforms to `huaweicloud/agentarts-sdk-python` (`45f100ca`):
    - `MemoryClient(region_name=..., api_key=...)`
    - `TextMessage(role, content, actor_id, assistant_id)` (`None` instead of `""`)
    - `add_messages(space_id=..., session_id=..., messages=..., is_force_extract=...)`
    - `search_memories(space_id=..., filters=MemorySearchFilter(..., session_id=None, top_k=...))`
    - `list_memories(space_id=..., limit=..., offset=0, filters=MemoryListFilter(...))`
    """

    def __init__(
        self,
        *,
        space_id: str,
        region_name: str = "cn-southwest-2",
        api_key: str = "",
        assistant_id: str | None = "agentarts-rag-assistant",
        sdk_client: Any | None = None,
    ) -> None:
        self.space_id = _require_id(space_id, field_name="space_id")
        self.region_name = region_name.strip() or "cn-southwest-2"
        self._api_key = api_key.strip()
        self.assistant_id = _clean_optional_id(assistant_id, field_name="assistant_id")
        self._sdk_client = sdk_client

        loaded = _load_sdk_types()
        if loaded is not None:
            (
                self._sdk_client_cls,
                self._text_message_cls,
                self._search_filter_cls,
                self._list_filter_cls,
            ) = loaded
        else:
            self._sdk_client_cls = None
            self._text_message_cls = _FallbackTextMessage
            self._search_filter_cls = _FallbackMemorySearchFilter
            self._list_filter_cls = _FallbackMemoryListFilter

    def _ensure_sdk_client(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client

        if self._sdk_client_cls is None:
            raise RuntimeError(
                "Official Huawei Cloud AgentArts SDK (`agentarts`) is not installed. "
                "Install it with `uv sync --extra agentarts` or "
                "`uv pip install agentarts-sdk[langgraph]` before using MEMORY_BACKEND=agentarts."
            )
        if not self._api_key:
            raise ValueError(
                "AGENTARTS_MEMORY_API_KEY (or HUAWEICLOUD_SDK_MEMORY_API_KEY) "
                "must be configured for AgentArtsMemoryClient"
            )
        self._sdk_client = self._sdk_client_cls(
            region_name=self.region_name,
            api_key=self._api_key,
        )
        return self._sdk_client

    def add_messages(
        self,
        *,
        actor_id: str,
        session_id: str,
        messages: Sequence[dict[str, str]],
        metadata: dict[str, Any] | None = None,
        is_force_extract: bool = False,
    ) -> list[MemoryRecord]:
        _ = metadata
        clean_actor_id = _require_id(actor_id, field_name="actor_id")
        clean_session_id = _require_id(session_id, field_name="session_id")

        sdk_messages: list[Any] = []
        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            if role not in _VALID_ROLES:
                role = "user"
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            sdk_messages.append(
                self._text_message_cls(
                    role=role,
                    content=content,
                    actor_id=clean_actor_id,
                    assistant_id=self.assistant_id,
                )
            )

        if not sdk_messages:
            return []

        client = self._ensure_sdk_client()
        try:
            response = _call_with_rate_limit_retry(
                lambda: client.add_messages(
                    space_id=self.space_id,
                    session_id=clean_session_id,
                    messages=sdk_messages,
                    is_force_extract=is_force_extract,
                )
            )
        except Exception as exc:  # noqa: BLE001
            if not _is_session_not_found_error(exc) or not hasattr(
                client, "create_memory_session"
            ):
                raise
            try:
                _call_with_rate_limit_retry(
                    lambda: client.create_memory_session(
                        space_id=self.space_id,
                        id=clean_session_id,
                        actor_id=clean_actor_id,
                        assistant_id=self.assistant_id,
                    )
                )
            except Exception as create_exc:  # noqa: BLE001
                if not _is_already_exists_error(create_exc):
                    raise
            response = _call_with_rate_limit_retry(
                lambda: client.add_messages(
                    space_id=self.space_id,
                    session_id=clean_session_id,
                    messages=sdk_messages,
                    is_force_extract=is_force_extract,
                )
            )
        parsed = _parse_memory_response(
            response,
            default_actor_id=clean_actor_id,
            default_strategy_type="semantic",
        )
        return parsed

    def _search_single_strategy(
        self,
        *,
        actor_id: str,
        query: str,
        strategy_type: StrategyType,
        session_id: str | None,
        top_k: int,
    ) -> list[MemoryRecord]:
        client = self._ensure_sdk_client()
        clean_session = _clean_optional_id(session_id, field_name="session_id")
        search_filter = self._search_filter_cls(
            query=query,
            actor_id=actor_id,
            assistant_id=self.assistant_id,
            strategy_type=strategy_type,
            session_id=clean_session,
            top_k=top_k,
        )
        response = _call_with_rate_limit_retry(
            lambda: client.search_memories(
                space_id=self.space_id,
                filters=search_filter,
            )
        )
        return _parse_memory_response(
            response,
            default_actor_id=actor_id,
            default_strategy_type=strategy_type,
        )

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
        clean_actor_id = _require_id(actor_id, field_name="actor_id")
        # Keep session_id=None for cross-session recall unless explicitly non-empty
        clean_session = _clean_optional_id(session_id, field_name="session_id")

        if strategy_type is not None:
            return self._search_single_strategy(
                actor_id=clean_actor_id,
                query=query,
                strategy_type=strategy_type,
                session_id=clean_session,
                top_k=top_k,
            )

        # Merge both user_preference and semantic strategies when strategy_type is omitted
        merged: list[MemoryRecord] = []
        seen: set[tuple[str, str]] = set()
        for strat in ("user_preference", "semantic"):
            hits = self._search_single_strategy(
                actor_id=clean_actor_id,
                query=query,
                strategy_type=strat,
                session_id=clean_session,
                top_k=top_k,
            )
            for rec in hits:
                dedup_key = (rec.memory_id, rec.content.strip())
                if dedup_key not in seen:
                    seen.add(dedup_key)
                    merged.append(rec)
        return merged[:top_k]

    def list_memories(
        self,
        actor_id: str,
        *,
        strategy_type: StrategyType | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        clean_actor_id = _require_id(actor_id, field_name="actor_id")
        client = self._ensure_sdk_client()
        list_filter = self._list_filter_cls(
            actor_id=clean_actor_id,
            assistant_id=self.assistant_id,
            strategy_type=strategy_type,
            session_id=None,
        )
        response = _call_with_rate_limit_retry(
            lambda: client.list_memories(
                space_id=self.space_id,
                limit=limit,
                offset=offset,
                filters=list_filter,
            )
        )
        return _parse_memory_response(
            response,
            default_actor_id=clean_actor_id,
            default_strategy_type=strategy_type or "semantic",
        )
