"""Application settings with strict separation between offline and cloud configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_LOCAL_BGE_EMBED_MODEL = "jinaai/jina-embeddings-v2-base-zh"
DEFAULT_LOCAL_BGE_RERANK_MODEL = "BAAI/bge-reranker-v2-m3-int8"


def _is_set(value: str | SecretStr | None) -> bool:
    if value is None:
        return False
    raw = value.get_secret_value() if isinstance(value, SecretStr) else value
    return bool(raw.strip())


class Settings(BaseSettings):
    """Project configuration loaded from environment variables and optional local `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Offline / runtime settings (safe defaults, zero cloud cost) ---
    rag_offline_mode: bool = True
    retriever_backend: Literal["local", "agentarts_kb"] = "local"
    embedding_backend: Literal["local_bge", "openai_api", "offline"] = "local_bge"
    rerank_mode: Literal["local_bge", "api", "agentarts_builtin", "off"] = "off"
    retrieval_backend: Literal["local_hybrid", "qdrant", "weaviate"] = "local_hybrid"
    memory_backend: Literal["mock", "agentarts"] = "mock"
    enable_rerank: bool = True
    enable_query_rewrite: bool = True
    coarse_top_k: int = Field(default=12, ge=1)
    final_top_n: int = Field(default=4, ge=1)

    raw_data_dir: Path = Path("data/raw")
    chunks_path: Path = Path("data/processed/chunks.jsonl")
    local_index_dir: Path = Path("data/index")
    golden_eval_path: Path = Path("evals/golden_12.jsonl")

    # --- Local Open-Source Embedding & Rerank (fastembed ONNX, zero cloud cost) ---
    local_bge_embed_model: str = DEFAULT_LOCAL_BGE_EMBED_MODEL
    local_bge_rerank_model: str = DEFAULT_LOCAL_BGE_RERANK_MODEL
    hf_endpoint: str = ""

    # --- Cloud: Vendor-agnostic Chat LLM (MiniMax Token Plan / OpenAI-compatible) ---
    llm_base_url: str = ""
    llm_api_key: SecretStr | None = None
    llm_model: str = ""

    # --- Cloud: Huawei Cloud AgentArts Knowledge Base Workflow API ---
    agentarts_kb_endpoint: str = ""
    agentarts_kb_api_key: SecretStr | None = None
    agentarts_kb_invoke_mode: Literal["published", "debug"] = "published"
    agentarts_kb_input_key: str = "query"
    agentarts_kb_payload_style: Literal["flat", "inputs"] = "flat"

    # --- Legacy / Backward-Compatible: Huawei Cloud MaaS Chat (OpenAI-compatible) ---
    maas_base_url: str = "https://api.modelarts-maas.com/v1"
    maas_api_key: SecretStr | None = None
    maas_chat_model: str = ""

    # --- Optional API Embedding & Rerank (OpenAI-compatible / MaaS / BigModel) ---
    maas_embedding_base_url: str = ""
    maas_embedding_api_key: SecretStr | None = None
    maas_embedding_model: str = "bge-m3"
    maas_rerank_base_url: str = ""
    maas_rerank_api_key: SecretStr | None = None
    maas_rerank_model: str = "bge-reranker-v2-m3"

    # --- Cloud: Huawei Cloud AgentArts Memory ---
    agentarts_memory_region: str = "cn-southwest-2"
    agentarts_memory_space_id: str = ""
    agentarts_memory_api_key: SecretStr | None = None
    agentarts_memory_assistant_id: str = "agentarts-rag-assistant"
    # Legacy aliases kept for backward compatibility
    huaweicloud_sdk_memory_api_key: SecretStr | None = None
    huaweicloud_sdk_region: str = "cn-southwest-2"

    # --- Cloud: Huawei Cloud AgentArts OTel Observability ---
    enable_otel: bool = False
    otel_exporter_otlp_endpoint: str = ""
    otel_exporter_otlp_headers: SecretStr | None = None
    otel_service_name: str = "agentarts-rag-best-practice"

    # --- Cloud: Huawei Cloud AgentArts Official OTel Probe (opentelemetry-instrument) ---
    agentarts_agentops_otel_agent_apm_enable: bool = False
    agent_resource_id: str = ""
    agent_name: str = ""
    agentarts_agentops_apm_token: SecretStr | None = None
    agentarts_agentops_apm_exporter_endpoint: str = ""
    otel_instrumentation_genai_capture_message_content: str = ""

    @field_validator("rerank_mode", mode="before")
    @classmethod
    def _normalize_rerank_mode(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized == "local_maas":
                return "api"
            return normalized
        return value

    @model_validator(mode="after")
    def _validate_and_sync_aliases(self) -> Settings:
        if self.final_top_n > self.coarse_top_k:
            raise ValueError(
                f"final_top_n ({self.final_top_n}) cannot exceed coarse_top_k ({self.coarse_top_k})"
            )
        if (
            "huaweicloud_sdk_region" in self.model_fields_set
            and "agentarts_memory_region" not in self.model_fields_set
            and self.huaweicloud_sdk_region.strip()
        ):
            self.agentarts_memory_region = self.huaweicloud_sdk_region.strip()
        return self

    # --- Effective Vendor-Agnostic LLM Properties (with legacy MAAS_* fallback) ---
    @property
    def effective_llm_base_url(self) -> str:
        return self.llm_base_url.strip() or self.maas_base_url.strip()

    @property
    def effective_llm_api_key(self) -> SecretStr | None:
        if _is_set(self.llm_api_key):
            return self.llm_api_key
        return self.maas_api_key if _is_set(self.maas_api_key) else None

    @property
    def effective_llm_model(self) -> str:
        return self.llm_model.strip() or self.maas_chat_model.strip()

    # --- Effective API Embedding & Rerank Properties ---
    @property
    def effective_embedding_base_url(self) -> str:
        return self.maas_embedding_base_url.strip() or self.effective_llm_base_url

    @property
    def effective_embedding_api_key(self) -> SecretStr | None:
        if _is_set(self.maas_embedding_api_key):
            return self.maas_embedding_api_key
        return self.effective_llm_api_key

    @property
    def effective_rerank_base_url(self) -> str:
        return self.maas_rerank_base_url.strip() or self.effective_llm_base_url

    @property
    def effective_rerank_api_key(self) -> SecretStr | None:
        if _is_set(self.maas_rerank_api_key):
            return self.maas_rerank_api_key
        return self.effective_llm_api_key

    # --- Effective AgentArts Memory Properties ---
    @property
    def effective_memory_region(self) -> str:
        return self.agentarts_memory_region.strip() or self.huaweicloud_sdk_region.strip()

    @property
    def effective_memory_api_key(self) -> SecretStr | None:
        if _is_set(self.agentarts_memory_api_key):
            return self.agentarts_memory_api_key
        if _is_set(self.huaweicloud_sdk_memory_api_key):
            return self.huaweicloud_sdk_memory_api_key
        return None

    # --- Missing-variable Helpers (never expose secret values) ---
    def missing_llm_chat_vars(self) -> list[str]:
        missing: list[str] = []
        if not _is_set(self.effective_llm_base_url):
            missing.append("LLM_BASE_URL|MAAS_BASE_URL")
        if not _is_set(self.effective_llm_api_key):
            missing.append("LLM_API_KEY|MAAS_API_KEY")
        if not _is_set(self.effective_llm_model):
            missing.append("LLM_MODEL|MAAS_CHAT_MODEL")
        return missing

    def missing_maas_chat_vars(self) -> list[str]:
        """Backward-compatible alias checking Chat LLM configuration."""
        missing: list[str] = []
        if not _is_set(self.effective_llm_base_url):
            missing.append("MAAS_BASE_URL")
        if not _is_set(self.effective_llm_api_key):
            missing.append("MAAS_API_KEY")
        if not _is_set(self.effective_llm_model):
            missing.append("MAAS_CHAT_MODEL")
        return missing

    def missing_maas_embedding_rerank_vars(self) -> list[str]:
        missing: list[str] = []
        if not _is_set(self.effective_embedding_base_url):
            missing.append("MAAS_BASE_URL|MAAS_EMBEDDING_BASE_URL")
        if not _is_set(self.effective_embedding_api_key):
            missing.append("MAAS_API_KEY|MAAS_EMBEDDING_API_KEY")
        if not _is_set(self.maas_embedding_model):
            missing.append("MAAS_EMBEDDING_MODEL")
        if not _is_set(self.effective_rerank_base_url):
            missing.append("MAAS_BASE_URL|MAAS_RERANK_BASE_URL")
        if not _is_set(self.effective_rerank_api_key):
            missing.append("MAAS_API_KEY|MAAS_RERANK_API_KEY")
        if not _is_set(self.maas_rerank_model):
            missing.append("MAAS_RERANK_MODEL")
        return missing

    def missing_local_bge_vars(self) -> list[str]:
        missing: list[str] = []
        if not _is_set(self.local_bge_embed_model):
            missing.append("LOCAL_BGE_EMBED_MODEL")
        if not _is_set(self.local_bge_rerank_model):
            missing.append("LOCAL_BGE_RERANK_MODEL")
        return missing

    def missing_agentarts_memory_vars(self) -> list[str]:
        missing: list[str] = []
        if not _is_set(self.agentarts_memory_space_id):
            missing.append("AGENTARTS_MEMORY_SPACE_ID")
        if not _is_set(self.effective_memory_api_key):
            missing.append("AGENTARTS_MEMORY_API_KEY|HUAWEICLOUD_SDK_MEMORY_API_KEY")
        if not _is_set(self.effective_memory_region):
            missing.append("AGENTARTS_MEMORY_REGION|HUAWEICLOUD_SDK_REGION")
        return missing

    def missing_agentarts_kb_vars(self) -> list[str]:
        missing: list[str] = []
        if not _is_set(self.agentarts_kb_endpoint):
            missing.append("AGENTARTS_KB_ENDPOINT")
        if not _is_set(self.agentarts_kb_api_key):
            missing.append("AGENTARTS_KB_API_KEY")
        return missing

    def has_agentarts_otel_probe_config(self) -> bool:
        """Return True if any Huawei Cloud AgentArts official OTel probe var is configured."""
        return (
            self.agentarts_agentops_otel_agent_apm_enable
            or _is_set(self.agentarts_agentops_apm_exporter_endpoint)
            or _is_set(self.agentarts_agentops_apm_token)
            or _is_set(self.agent_resource_id)
        )

    def missing_agentarts_otel_probe_vars(self) -> list[str]:
        """Return missing official Huawei Cloud AgentArts OTel probe environment variables."""
        missing: list[str] = []
        if not self.agentarts_agentops_otel_agent_apm_enable:
            missing.append("agentarts_agentops_otel_agent_apm_enable")
        if not _is_set(self.agent_resource_id):
            missing.append("agent_resource_id")
        if not _is_set(self.agent_name):
            missing.append("agent_name")
        if not _is_set(self.agentarts_agentops_apm_token):
            missing.append("agentarts_agentops_apm_token")
        if not _is_set(self.agentarts_agentops_apm_exporter_endpoint):
            missing.append("agentarts_agentops_apm_exporter_endpoint")
        if not _is_set(self.otel_instrumentation_genai_capture_message_content):
            missing.append("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT")
        return missing

    def missing_agentarts_otel_vars(self) -> list[str]:
        if self.agentarts_agentops_otel_agent_apm_enable or (
            not _is_set(self.otel_exporter_otlp_endpoint)
            and self.has_agentarts_otel_probe_config()
        ):
            return self.missing_agentarts_otel_probe_vars()

        missing: list[str] = []
        if not _is_set(self.otel_exporter_otlp_endpoint):
            missing.append("OTEL_EXPORTER_OTLP_ENDPOINT")
        if not _is_set(self.otel_exporter_otlp_headers):
            missing.append("OTEL_EXPORTER_OTLP_HEADERS")
        if not _is_set(self.otel_service_name):
            missing.append("OTEL_SERVICE_NAME")
        return missing

    def cloud_config_report(self) -> dict[str, list[str]]:
        """Return missing environment variables per cloud integration (never exposes secrets)."""
        return {
            "maas_chat": self.missing_maas_chat_vars(),
            "maas_embedding_rerank": self.missing_maas_embedding_rerank_vars(),
            "agentarts_memory": self.missing_agentarts_memory_vars(),
            "agentarts_otel": self.missing_agentarts_otel_vars(),
        }


def get_settings() -> Settings:
    """Instantiate settings from the current environment and `.env` if present."""
    return Settings()
