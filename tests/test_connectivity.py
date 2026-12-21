"""Offline unit tests for 5-item `scripts/check_connectivity.py` dry-run guarantees."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from agentarts_rag.config import Settings

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "check_connectivity.py"


def _load_connectivity_module() -> Any:
    spec = importlib.util.spec_from_file_location("check_connectivity", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_dry_run_makes_no_network_calls_and_reports_all_five_checks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_connectivity_module()

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network call is forbidden in --dry-run mode!")

    monkeypatch.setattr(httpx, "Client", _forbid_network)

    empty_settings = Settings(_env_file=None, retriever_backend="local")
    exit_code = module.main(["--dry-run"], settings=empty_settings)
    captured = capsys.readouterr().out

    assert exit_code == 0
    assert "Connectivity Check (dry-run)" in captured
    assert "Chat LLM / MiniMax" in captured
    assert "Local BGE Embed/Rerank" in captured
    assert "AgentArts Memory" in captured
    assert "AgentArts OTel" in captured
    assert "AgentArts KB Workflow" in captured
    # Local BGE is CONFIGURED (fastembed ready), KB is OPTIONAL when local, 3 cloud items MISSING
    assert "[OPTIONAL  ]" in captured
    assert captured.count("[MISSING") == 3

    # Default invocation (no flags) also runs in dry-run mode
    assert module.main([], settings=empty_settings) == 0
    # Strict mode returns 1 when required variables are missing
    assert module.main(["--dry-run", "--strict"], settings=empty_settings) == 1


def test_dry_run_never_prints_secret_values_and_handles_optional_vs_required_kb(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_connectivity_module()
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No network allowed")),
    )

    secret_llm = "SECRET_MINIMAX_TOKEN_DO_NOT_PRINT"
    secret_mem = "SECRET_MEMORY_TOKEN_DO_NOT_PRINT"
    secret_otel = "Authentication=SECRET_OTEL_DO_NOT_PRINT"
    secret_kb = "SECRET_KB_TOKEN_DO_NOT_PRINT"

    # 1. Local retriever -> KB is OPTIONAL, so --strict still exits 0 without KB creds
    configured_local = Settings(
        _env_file=None,
        retriever_backend="local",
        llm_base_url="https://api.minimaxi.com/v1",
        llm_api_key=secret_llm,
        llm_model="MiniMax-M3.1-Flash",
        agentarts_memory_space_id="space-abc",
        agentarts_memory_api_key=secret_mem,
        otel_exporter_otlp_endpoint="https://otel.example.com/v1/traces",
        otel_exporter_otlp_headers=secret_otel,
    )

    exit_code = module.main(["--dry-run", "--strict"], settings=configured_local)
    output = capsys.readouterr().out

    assert exit_code == 0
    assert output.count("[CONFIGURED]") == 4
    assert output.count("[OPTIONAL  ]") == 1
    assert secret_llm not in output
    assert secret_mem not in output
    assert secret_otel not in output
    assert "SECRET_OTEL_DO_NOT_PRINT" not in output

    # 2. AgentArts KB retriever -> KB is REQUIRED, missing KB creds fail --strict
    kb_missing = configured_local.model_copy(update={"retriever_backend": "agentarts_kb"})
    assert module.main(["--dry-run", "--strict"], settings=kb_missing) == 1
    kb_missing_out = capsys.readouterr().out
    assert "[MISSING   ] AgentArts KB Workflow" in kb_missing_out

    # 3. With KB creds provided -> all 5 CONFIGURED and secret never printed
    kb_configured = Settings(
        _env_file=None,
        retriever_backend="agentarts_kb",
        llm_base_url="https://api.minimaxi.com/v1",
        llm_api_key=secret_llm,
        llm_model="MiniMax-M3.1-Flash",
        agentarts_memory_space_id="space-abc",
        agentarts_memory_api_key=secret_mem,
        otel_exporter_otlp_endpoint="https://otel.example.com/v1/traces",
        otel_exporter_otlp_headers=secret_otel,
        agentarts_kb_endpoint="https://agentarts.example.com/runtimes/kb/invocations",
        agentarts_kb_api_key=secret_kb,
    )
    assert module.main(["--dry-run", "--strict"], settings=kb_configured) == 0
    kb_out = capsys.readouterr().out
    assert kb_out.count("[CONFIGURED]") == 5
    assert secret_kb not in kb_out


def test_dry_run_recognizes_official_agentarts_otel_probe_vars_without_leaking_token(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_connectivity_module()
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No network allowed")),
    )

    secret_apm_token = "SECRET_AGENTARTS_APM_TOKEN_NEVER_PRINT"
    probe_configured = Settings(
        _env_file=None,
        retriever_backend="local",
        llm_base_url="https://api.minimaxi.com/v1",
        llm_api_key="dummy-llm",
        llm_model="MiniMax-M2.7",
        agentarts_memory_space_id="space-abc",
        agentarts_memory_api_key="dummy-mem",
        enable_otel=False,
        agentarts_agentops_otel_agent_apm_enable=True,
        agent_resource_id="res-123456",
        agent_name="agentarts-rag-best-practice",
        agentarts_agentops_apm_token=secret_apm_token,
        agentarts_agentops_apm_exporter_endpoint="https://apm-access.cn-southwest-2.myhuaweicloud.com",
        otel_instrumentation_genai_capture_message_content="true",
    )

    exit_code = module.main(["--dry-run", "--strict"], settings=probe_configured)
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "[CONFIGURED] AgentArts OTel" in out
    assert "official probe enabled" in out
    assert "res-123456" in out
    assert secret_apm_token not in out

    # Partial probe config must report MISSING with exact missing variable name
    probe_partial = probe_configured.model_copy(update={"agentarts_agentops_apm_token": None})
    assert module.main(["--dry-run", "--strict"], settings=probe_partial) == 1
    partial_out = capsys.readouterr().out
    assert "[MISSING   ] AgentArts OTel" in partial_out
    assert "agentarts_agentops_apm_token" in partial_out
