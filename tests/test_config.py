"""Offline unit tests for `agentarts_rag.config`."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentarts_rag.config import (
    DEFAULT_LOCAL_BGE_EMBED_MODEL,
    DEFAULT_LOCAL_BGE_RERANK_MODEL,
    Settings,
)


def test_default_settings_are_offline_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "RAG_OFFLINE_MODE",
        "RETRIEVAL_BACKEND",
        "ENABLE_RERANK",
        "COARSE_TOP_K",
        "FINAL_TOP_N",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "MAAS_API_KEY",
        "MAAS_CHAT_MODEL",
        "AGENTARTS_MEMORY_SPACE_ID",
        "AGENTARTS_MEMORY_API_KEY",
        "HUAWEICLOUD_SDK_MEMORY_API_KEY",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "agentarts_agentops_otel_agent_apm_enable",
        "agent_resource_id",
        "agent_name",
        "agentarts_agentops_apm_token",
        "agentarts_agentops_apm_exporter_endpoint",
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)
    assert settings.rag_offline_mode is True
    assert settings.retrieval_backend == "local_hybrid"
    assert settings.embedding_backend == "local_bge"
    assert settings.memory_backend == "mock"
    assert settings.enable_otel is False
    assert settings.local_bge_embed_model == DEFAULT_LOCAL_BGE_EMBED_MODEL
    assert settings.local_bge_rerank_model == DEFAULT_LOCAL_BGE_RERANK_MODEL
    assert settings.agentarts_memory_region == "cn-southwest-2"
    assert settings.agentarts_memory_assistant_id == "agentarts-rag-assistant"
    assert settings.enable_rerank is True
    assert settings.coarse_top_k == 12
    assert settings.final_top_n == 4

    report = settings.cloud_config_report()
    assert set(report.keys()) == {
        "maas_chat",
        "maas_embedding_rerank",
        "agentarts_memory",
        "agentarts_otel",
    }
    assert "MAAS_API_KEY" in report["maas_chat"]
    assert "MAAS_CHAT_MODEL" in report["maas_chat"]
    assert "AGENTARTS_MEMORY_SPACE_ID" in report["agentarts_memory"]
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" in report["agentarts_otel"]


def test_final_top_n_cannot_exceed_coarse_top_k() -> None:
    with pytest.raises(ValidationError, match="final_top_n"):
        Settings(_env_file=None, coarse_top_k=4, final_top_n=6)


def test_embedding_and_rerank_fall_back_to_maas_credentials() -> None:
    settings = Settings(
        _env_file=None,
        maas_base_url="https://maas.example.com/v1",
        maas_api_key="dummy-maas-key",
        maas_chat_model="qwen-max",
        agentarts_memory_space_id="space-123",
        huaweicloud_sdk_memory_api_key="dummy-mem-key",
        otel_exporter_otlp_endpoint="https://otel.example.com/v1/traces",
        otel_exporter_otlp_headers="Authorization=Bearer dummy-otel",
    )

    assert settings.effective_embedding_base_url == "https://maas.example.com/v1"
    assert settings.effective_rerank_base_url == "https://maas.example.com/v1"
    assert settings.effective_embedding_api_key is not None
    assert settings.effective_rerank_api_key is not None
    assert all(len(missing) == 0 for missing in settings.cloud_config_report().values())

    # Secrets must never leak in repr/str
    serialized = repr(settings) + str(settings)
    assert "dummy-maas-key" not in serialized
    assert "dummy-mem-key" not in serialized
    assert "dummy-otel" not in serialized


def test_generalized_llm_minimax_and_legacy_fallbacks() -> None:
    # 1. Generalized LLM_* takes precedence over legacy MAAS_*
    minimax = Settings(
        _env_file=None,
        llm_base_url="https://api.minimaxi.com/v1",
        llm_api_key="secret-minimax-key",
        llm_model="MiniMax-M3.1-Flash",
        maas_base_url="https://api.modelarts-maas.com/v1",
        maas_api_key="secret-legacy-maas",
        maas_chat_model="legacy-model",
        rerank_mode="local_maas",
        agentarts_memory_space_id="space-mm",
        agentarts_memory_api_key="secret-agentarts-mem",
        agentarts_memory_region="cn-north-4",
    )
    assert minimax.effective_llm_base_url == "https://api.minimaxi.com/v1"
    assert minimax.effective_llm_model == "MiniMax-M3.1-Flash"
    assert minimax.effective_llm_api_key is not None
    assert minimax.effective_llm_api_key.get_secret_value() == "secret-minimax-key"
    # Legacy rerank_mode="local_maas" maps to "api"
    assert minimax.rerank_mode == "api"
    assert minimax.effective_memory_region == "cn-north-4"
    assert minimax.effective_memory_api_key is not None
    assert minimax.effective_memory_api_key.get_secret_value() == "secret-agentarts-mem"
    assert minimax.missing_llm_chat_vars() == []
    assert minimax.missing_agentarts_memory_vars() == []
    assert "secret-minimax-key" not in repr(minimax)
    assert "secret-agentarts-mem" not in repr(minimax)

    # 2. Legacy MAAS_* and HUAWEICLOUD_SDK_* fall back cleanly when new vars are unset
    legacy = Settings(
        _env_file=None,
        maas_base_url="https://legacy.maas.example/v1",
        maas_api_key="legacy-key",
        maas_chat_model="qwen-72b",
        huaweicloud_sdk_region="cn-east-3",
        huaweicloud_sdk_memory_api_key="legacy-mem-key",
        agentarts_memory_space_id="space-legacy",
    )
    assert legacy.effective_llm_base_url == "https://legacy.maas.example/v1"
    assert legacy.effective_llm_model == "qwen-72b"
    assert legacy.effective_llm_api_key is not None
    assert legacy.effective_llm_api_key.get_secret_value() == "legacy-key"
    assert legacy.effective_memory_region == "cn-east-3"
    assert legacy.effective_memory_api_key is not None
    assert legacy.effective_memory_api_key.get_secret_value() == "legacy-mem-key"
