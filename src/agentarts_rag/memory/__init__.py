"""Memory abstractions, offline mock client, and Huawei Cloud AgentArts Memory adapter."""

from agentarts_rag.memory.agentarts_client import AgentArtsMemoryClient
from agentarts_rag.memory.base import (
    ALEX_PREFERENCE_STATEMENT,
    ALEX_PREFERENCE_STATEMENT_EN,
    BaseMemoryClient,
    InMemoryMockMemoryClient,
    MemoryRecord,
    StrategyType,
    seed_alex_preferences,
)
from agentarts_rag.memory.factory import build_memory_client

__all__ = [
    "ALEX_PREFERENCE_STATEMENT",
    "ALEX_PREFERENCE_STATEMENT_EN",
    "AgentArtsMemoryClient",
    "BaseMemoryClient",
    "InMemoryMockMemoryClient",
    "MemoryRecord",
    "StrategyType",
    "build_memory_client",
    "seed_alex_preferences",
]
