"""Offline unit tests for `AgentArtsMemoryClient` and `build_memory_client`."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from agentarts_rag.config import Settings
from agentarts_rag.memory.agentarts_client import AgentArtsMemoryClient
from agentarts_rag.memory.base import InMemoryMockMemoryClient
from agentarts_rag.memory.factory import build_memory_client


class _FakeAgentArtsSDKClient:
    def __init__(self) -> None:
        self.add_calls: list[dict[str, Any]] = []
        self.search_calls: list[dict[str, Any]] = []
        self.list_calls: list[dict[str, Any]] = []

    def add_messages(
        self,
        *,
        space_id: str,
        session_id: str,
        messages: list[Any],
        is_force_extract: bool = False,
    ) -> dict[str, Any]:
        self.add_calls.append(
            {
                "space_id": space_id,
                "session_id": session_id,
                "messages": messages,
                "is_force_extract": is_force_extract,
            }
        )
        return {"status": "accepted"}

    def search_memories(self, *, space_id: str, filters: Any) -> Any:
        self.search_calls.append({"space_id": space_id, "filters": filters})
        if filters.strategy_type == "user_preference":
            return SimpleNamespace(
                memories=[
                    SimpleNamespace(
                        memory_id="mem_pref_1",
                        actor_id=filters.actor_id,
                        session_id="alex_session_a",
                        strategy_type="user_preference",
                        content="一句话结论 + 不超过3条要点 + 论文简称与页码",
                        score=0.95,
                    )
                ]
            )
        return SimpleNamespace(
            memories=[
                SimpleNamespace(
                    memory_id="mem_sem_1",
                    actor_id=filters.actor_id,
                    session_id="alex_session_a",
                    strategy_type="semantic",
                    content="Alex 正在评估企业 RAG 与 LoRA 的工程落地方案",
                    score=0.88,
                )
            ]
        )

    def list_memories(
        self,
        *,
        space_id: str,
        limit: int,
        offset: int,
        filters: Any,
    ) -> list[dict[str, Any]]:
        self.list_calls.append(
            {
                "space_id": space_id,
                "limit": limit,
                "offset": offset,
                "filters": filters,
            }
        )
        return [
            {
                "memory_id": "mem_list_1",
                "actor_id": filters.actor_id,
                "session_id": "alex_session_a",
                "strategy_type": "user_preference",
                "content": "偏好要点式带页码回答",
            }
        ]


def test_agentarts_memory_client_exact_sdk_parameter_mapping() -> None:
    fake_sdk = _FakeAgentArtsSDKClient()
    client = AgentArtsMemoryClient(
        space_id="space-001",
        region_name="cn-southwest-2",
        api_key="dummy-key",
        assistant_id="   ",  # empty/whitespace MUST become None, never ""
        sdk_client=fake_sdk,
    )
    assert client.assistant_id is None

    # 1. add_messages with is_force_extract=True
    client.add_messages(
        actor_id="researcher_alex",
        session_id="alex_session_a",
        messages=[
            {"role": "user", "content": "记住我的偏好：一句话结论"},
            {"role": "assistant", "content": "已记住"},
        ],
        is_force_extract=True,
    )
    assert len(fake_sdk.add_calls) == 1
    add_call = fake_sdk.add_calls[0]
    assert add_call["space_id"] == "space-001"
    assert add_call["session_id"] == "alex_session_a"
    assert add_call["is_force_extract"] is True
    assert len(add_call["messages"]) == 2
    assert add_call["messages"][0].role == "user"
    assert add_call["messages"][0].actor_id == "researcher_alex"
    assert add_call["messages"][0].assistant_id is None

    # 2. search_memories merges user_preference + semantic with session_id=None (cross-session)
    merged = client.search_memories(
        actor_id="researcher_alex",
        query="LoRA 秩 r",
        session_id="",  # empty string MUST normalize to None
        strategy_type=None,
        top_k=5,
    )
    assert len(fake_sdk.search_calls) == 2
    assert [c["filters"].strategy_type for c in fake_sdk.search_calls] == [
        "user_preference",
        "semantic",
    ]
    assert all(c["filters"].session_id is None for c in fake_sdk.search_calls)
    assert all(c["filters"].actor_id == "researcher_alex" for c in fake_sdk.search_calls)
    assert all(c["filters"].assistant_id is None for c in fake_sdk.search_calls)
    assert [m.memory_id for m in merged] == ["mem_pref_1", "mem_sem_1"]

    # 3. list_memories exact signature & session_id=None
    listed = client.list_memories(
        "researcher_alex",
        strategy_type="user_preference",
        limit=10,
        offset=0,
    )
    assert len(fake_sdk.list_calls) == 1
    list_call = fake_sdk.list_calls[0]
    assert list_call["space_id"] == "space-001"
    assert list_call["limit"] == 10
    assert list_call["offset"] == 0
    assert list_call["filters"].actor_id == "researcher_alex"
    assert list_call["filters"].session_id is None
    assert list_call["filters"].strategy_type == "user_preference"
    assert len(listed) == 1
    assert listed[0].memory_id == "mem_list_1"


def test_agentarts_memory_client_rejects_empty_actor_id() -> None:
    fake_sdk = _FakeAgentArtsSDKClient()
    client = AgentArtsMemoryClient(
        space_id="space-001",
        api_key="dummy-key",
        sdk_client=fake_sdk,
    )
    with pytest.raises(ValueError, match="actor_id"):
        client.add_messages(
            actor_id="   ",
            session_id="sess_1",
            messages=[{"role": "user", "content": "hello"}],
        )
    with pytest.raises(ValueError, match="actor_id"):
        client.search_memories(actor_id="", query="hello")
    with pytest.raises(ValueError, match="actor_id"):
        client.list_memories("")


def test_agentarts_memory_client_missing_sdk_raises_clear_install_guide(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agentarts_rag.memory.agentarts_client as mod

    monkeypatch.setattr(mod, "_load_sdk_types", lambda: None)
    client = AgentArtsMemoryClient(space_id="space-001", api_key="dummy-key")
    with pytest.raises(RuntimeError, match="uv sync --extra agentarts"):
        client.list_memories("researcher_alex")


def test_build_memory_client_factory() -> None:
    cfg = Settings(
        _env_file=None,
        memory_backend="agentarts",
        agentarts_memory_space_id="space-abc",
        agentarts_memory_api_key="secret-mem-key",
    )
    assert isinstance(build_memory_client(cfg, mode="offline"), InMemoryMockMemoryClient)
    live_client = build_memory_client(cfg, mode="live", sdk_client=_FakeAgentArtsSDKClient())
    assert isinstance(live_client, AgentArtsMemoryClient)
    assert live_client.space_id == "space-abc"
    assert live_client.assistant_id == "agentarts-rag-assistant"


class _Session404Error(RuntimeError):
    def __init__(self, message: str = "HTTP 404: Session not found") -> None:
        super().__init__(message)
        self.status_code = 404


class _AutoSessionAndNestedSearchSDKClient:
    """Mimics `agentarts-sdk==0.1.13` cloud behavior (404 session create + nested records)."""

    def __init__(self) -> None:
        self.created_sessions: list[dict[str, Any]] = []
        self.add_attempts = 0

    def create_memory_session(
        self,
        *,
        space_id: str,
        id: str | None = None,
        actor_id: str | None = None,
        assistant_id: str | None = None,
    ) -> dict[str, Any]:
        entry = {
            "space_id": space_id,
            "id": id,
            "actor_id": actor_id,
            "assistant_id": assistant_id,
        }
        self.created_sessions.append(entry)
        return entry

    def add_messages(
        self,
        *,
        space_id: str,
        session_id: str,
        messages: list[Any],
        is_force_extract: bool = False,
    ) -> Any:
        _ = space_id, messages, is_force_extract
        self.add_attempts += 1
        if self.add_attempts == 1:
            raise _Session404Error(
                f"[AgentArts.01020005] HTTP 404: Session not found: {session_id}"
            )
        return SimpleNamespace(items=[])

    def search_memories(self, *, space_id: str, filters: Any) -> Any:
        _ = space_id
        return SimpleNamespace(
            results=[
                {
                    "record": {
                        "id": "mem_nested_1",
                        "actor_id": filters.actor_id,
                        "session_id": "alex_session_a",
                        "strategy_type": "semantic",
                        "content": '{"fact": "一句话结论 + 不超过3条要点"}',
                        "created_at": "2026-12-18T11:06:35+08:00",
                    },
                    "score": 0.00426,
                }
            ],
            total=1,
            query=filters.query,
        )


def test_agentarts_memory_client_auto_creates_session_and_parses_nested_search_records() -> None:
    fake_sdk = _AutoSessionAndNestedSearchSDKClient()
    client = AgentArtsMemoryClient(
        space_id="space-001",
        region_name="cn-southwest-2",
        api_key="dummy-key",
        assistant_id="agentarts-rag-assistant",
        sdk_client=fake_sdk,
    )

    client.add_messages(
        actor_id="researcher_alex",
        session_id="alex_session_b",
        messages=[{"role": "user", "content": "测试自动建会话"}],
        is_force_extract=False,
    )
    assert fake_sdk.add_attempts == 2
    assert len(fake_sdk.created_sessions) == 1
    assert fake_sdk.created_sessions[0] == {
        "space_id": "space-001",
        "id": "alex_session_b",
        "actor_id": "researcher_alex",
        "assistant_id": "agentarts-rag-assistant",
    }

    hits = client.search_memories(
        actor_id="researcher_alex",
        query="RAG vs LoRA",
        strategy_type="semantic",
        top_k=3,
    )
    assert len(hits) == 1
    assert hits[0].memory_id == "mem_nested_1"
    assert hits[0].strategy_type == "semantic"
    assert hits[0].actor_id == "researcher_alex"
    assert hits[0].session_id == "alex_session_a"
    assert hits[0].content == '{"fact": "一句话结论 + 不超过3条要点"}'
    assert hits[0].metadata["score"] == pytest.approx(0.00426)
