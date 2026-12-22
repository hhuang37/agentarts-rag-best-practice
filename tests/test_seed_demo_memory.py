"""Offline unit tests for `scripts/seed_demo_memory.py`."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from agentarts_rag.config import Settings
from agentarts_rag.memory.base import MemoryRecord

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "seed_demo_memory.py"


def _load_seeder_module() -> Any:
    spec = importlib.util.spec_from_file_location("seed_demo_memory", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_seed_demo_memory_dry_run_default_makes_no_network_calls_or_secret_leaks(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_seeder_module()
    secret_key = "SECRET_AGENTARTS_MEM_KEY_NEVER_PRINT"
    cfg = Settings(
        _env_file=None,
        agentarts_memory_space_id="space-demo",
        agentarts_memory_api_key=secret_key,
        agentarts_memory_region="cn-southwest-2",
    )

    exit_code = module.main(["--dry-run", "--force-extract"], settings=cfg)
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "dry-run" in out
    assert "researcher_alex" in out
    assert "Force Extract   : True" in out
    assert secret_key not in out

    # Default invocation without flags also runs dry-run
    assert module.main([], settings=cfg) == 0


def test_seed_demo_memory_live_force_extract_and_wait_with_mock_client(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_seeder_module()

    class _MockMemoryClient:
        def __init__(self) -> None:
            self.added: list[dict[str, Any]] = []
            self.list_attempts = 0

        def add_messages(self, **kwargs: Any) -> list[MemoryRecord]:
            self.added.append(kwargs)
            return []

        def list_memories(
            self,
            actor_id: str,
            *,
            limit: int = 20,
            offset: int = 0,
        ) -> list[MemoryRecord]:
            self.list_attempts += 1
            if self.list_attempts < 2:
                return []
            return [
                MemoryRecord(
                    actor_id=actor_id,
                    session_id="alex_session_a",
                    strategy_type="user_preference",
                    content="一句话结论 + 不超过3条要点 + 论文简称与页码",
                )
            ]

    mock_client = _MockMemoryClient()
    cfg = Settings(_env_file=None)
    exit_code = module.main(
        ["--live", "--force-extract", "--wait", "--poll-interval", "0.01", "--wait-timeout", "5"],
        settings=cfg,
        client=mock_client,
    )
    out = capsys.readouterr().out
    assert exit_code == 0
    assert len(mock_client.added) == 1
    assert mock_client.added[0]["is_force_extract"] is True
    assert mock_client.added[0]["actor_id"] == "researcher_alex"
    assert mock_client.list_attempts == 2
    assert "Cloud extraction persisted 1 memory record(s)" in out


def test_seed_demo_memory_supports_lang_en_and_zh(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_seeder_module()
    cfg = Settings(_env_file=None)

    # Default --lang is en
    assert module.main(["--dry-run"], settings=cfg) == 0
    out_en = capsys.readouterr().out
    assert "Language        : en" in out_en
    assert "standing preference" in out_en
    assert "one-line conclusion" in module.get_demo_messages("en")[0]["content"]

    # Explicit --lang zh uses Chinese seed statement
    assert module.main(["--dry-run", "--lang", "zh"], settings=cfg) == 0
    out_zh = capsys.readouterr().out
    assert "Language        : zh" in out_zh
    assert "一句话结论" in out_zh
    assert "一句话结论" in module.get_demo_messages("zh")[0]["content"]
