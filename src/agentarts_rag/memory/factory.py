"""Factory for switching between offline Mock memory and Huawei Cloud AgentArts Memory."""

from __future__ import annotations

from typing import Any

from agentarts_rag.config import Settings
from agentarts_rag.memory.agentarts_client import AgentArtsMemoryClient
from agentarts_rag.memory.base import BaseMemoryClient, InMemoryMockMemoryClient


def build_memory_client(
    settings: Settings,
    *,
    mode: str | None = None,
    memory_backend: str | None = None,
    sdk_client: Any | None = None,
) -> BaseMemoryClient:
    """Build either `InMemoryMockMemoryClient` or `AgentArtsMemoryClient`.

    - `mode="offline"` always defaults to `"mock"` unless `memory_backend` overrides it.
    - `mode="live"` uses `settings.memory_backend` (`"mock"` or `"agentarts"`).
    """
    if memory_backend is not None:
        backend = memory_backend.strip().lower()
    elif mode is not None:
        normalized_mode = mode.strip().lower()
        backend = "mock" if normalized_mode == "offline" else settings.memory_backend
    else:
        backend = "mock" if settings.rag_offline_mode else settings.memory_backend

    if backend == "mock":
        return InMemoryMockMemoryClient()

    if backend == "agentarts":
        api_key = (
            settings.effective_memory_api_key.get_secret_value()
            if settings.effective_memory_api_key is not None
            else ""
        )
        return AgentArtsMemoryClient(
            space_id=settings.agentarts_memory_space_id,
            region_name=settings.effective_memory_region,
            api_key=api_key,
            assistant_id=settings.agentarts_memory_assistant_id or None,
            sdk_client=sdk_client,
        )

    raise ValueError(f"Unsupported memory_backend: {backend!r}")
