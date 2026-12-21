"""Huawei Cloud AgentArts Runtime ASGI server (`GET /ping`, `POST /invocations`).

Wraps `RagWorkflow` inside `agentarts.sdk.runtime.AgentArtsRuntimeApp` with:
- Thread-safe lazy singleton workflow initialization (never blocks `/ping` on startup)
- Clean dependency-injection hooks (`create_runtime_app`, `set_default_workflow`) for offline tests
- Non-blocking invocation via `asyncio.to_thread` so `/ping` remains responsive under load
- Cloud-first configuration with zero eager imports of local-only packages (`fastembed`,
  `qdrant-client`, `rank-bm25`, `pymupdf`)
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import uuid
from collections.abc import Callable
from typing import Any

from agentarts.sdk.runtime import AgentArtsRuntimeApp, RequestContext
from starlette.responses import JSONResponse

from agentarts_rag.config import Settings, get_settings
from agentarts_rag.graph.workflow import RagWorkflow
from agentarts_rag.llm.client import (
    ALLOWED_LLM_MODELS,
    ALLOWED_REASONING_EFFORTS,
    BaseLLMClient,
    DeterministicMockLLMClient,
    OpenAICompatibleLLMClient,
    normalize_llm_model,
    normalize_reasoning_effort,
    resolve_response_language,
)
from agentarts_rag.memory.factory import build_memory_client
from agentarts_rag.observability.tracing import (
    build_trace_recorder,
    is_agentarts_otel_probe_active,
)
from agentarts_rag.retrieval.factory import build_reranker, build_retriever

logger = logging.getLogger("agentarts_rag.runtime")

QUERY_ALIASES: tuple[str, ...] = ("query", "message", "input", "prompt")
DEFAULT_ACTOR_ID = "default_user"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080
MAX_ID_LENGTH = 64
OFFICIAL_SESSION_HEADER = "x-hw-agentarts-session-id"
OFFICIAL_USER_ID_HEADER = "X-HW-AgentGateway-User-Id"


def _resolve_offline_mode(settings: Settings) -> bool:
    """Decide whether the runtime should run in live cloud mode or deterministic offline mode.

    - Explicit `RAG_RUNTIME_OFFLINE=true` forces deterministic offline execution.
    - When Chat LLM credentials (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` or `MAAS_*`)
      are configured, the runtime runs in live mode even if `.env` leaves the CLI default
      `RAG_OFFLINE_MODE=true`.
    - When Chat LLM credentials are absent and `settings.rag_offline_mode` is True,
      fall back to offline deterministic components for local smoke tests.
    - When `settings.rag_offline_mode` is False and LLM credentials are missing, fail fast
      with missing variable names (never leaking secret values).
    """
    if os.getenv("RAG_RUNTIME_OFFLINE", "").strip().lower() == "true":
        return True
    missing_llm = settings.missing_llm_chat_vars()
    if not missing_llm:
        return False
    if settings.rag_offline_mode:
        return True
    raise RuntimeError(
        "Missing required Chat LLM environment variables for live runtime mode: "
        f"{', '.join(missing_llm)}"
    )


def _build_runtime_llm(settings: Settings, *, offline: bool) -> BaseLLMClient:
    if offline:
        return DeterministicMockLLMClient()
    api_key = (
        settings.effective_llm_api_key.get_secret_value()
        if settings.effective_llm_api_key is not None
        else ""
    )
    return OpenAICompatibleLLMClient(
        base_url=settings.effective_llm_base_url,
        api_key=api_key,
        model=settings.effective_llm_model,
    )


def build_runtime_workflow(settings: Settings) -> RagWorkflow:
    """Construct a `RagWorkflow` wired to cloud or local backends according to `settings`."""
    offline = _resolve_offline_mode(settings)

    retriever = build_retriever(settings, offline=offline)
    reranker = build_reranker(settings, offline=offline)
    llm_client = _build_runtime_llm(settings, offline=offline)
    memory_client = build_memory_client(
        settings,
        mode="offline" if offline else "live",
    )

    if offline:
        use_otel: bool | None = False
    elif is_agentarts_otel_probe_active():
        # Reuse global TracerProvider initialized by `opentelemetry-instrument`
        use_otel = None
    else:
        use_otel = settings.enable_otel and bool(settings.otel_exporter_otlp_endpoint.strip())

    trace_recorder = build_trace_recorder(
        settings,
        trace_dir=None,
        enable_otel=use_otel,
    )

    logger.info(
        "Initialized RagWorkflow (offline=%s, retriever=%s, rerank_mode=%s, "
        "memory=%s, query_rewrite=%s)",
        offline,
        settings.retriever_backend,
        settings.rerank_mode,
        "mock" if offline else settings.memory_backend,
        settings.enable_query_rewrite,
    )
    return RagWorkflow(
        retriever=retriever,
        reranker=reranker,
        memory_client=memory_client,
        llm_client=llm_client,
        trace_recorder=trace_recorder,
        coarse_top_k=settings.coarse_top_k,
        final_top_n=settings.final_top_n,
        enable_query_rewrite=settings.enable_query_rewrite,
    )


class RuntimeWorkflowHolder:
    """Thread-safe lazy singleton holder for `RagWorkflow` with clean test DI hooks."""

    def __init__(
        self,
        *,
        workflow: Any | None = None,
        workflow_factory: Callable[[Settings], Any] | None = None,
        settings: Settings | None = None,
        settings_factory: Callable[[], Settings] = get_settings,
    ) -> None:
        self._lock = threading.Lock()
        self._workflow: Any | None = workflow
        self._workflow_factory: Callable[[Settings], Any] = (
            workflow_factory or build_runtime_workflow
        )
        self._settings: Settings | None = settings
        self._settings_factory = settings_factory

    def _get_settings_unlocked(self) -> Settings:
        """Resolve settings while the caller already owns `self._lock`.

        Keeping the lock non-reentrant and splitting out this helper makes lock
        ownership explicit: `get_workflow()` can initialize settings without
        re-acquiring the same lock (the cold-start deadlock regression).
        """
        if self._settings is None:
            self._settings = self._settings_factory()
        return self._settings

    def get_settings(self) -> Settings:
        if self._settings is None:
            with self._lock:
                return self._get_settings_unlocked()
        return self._settings

    def get_workflow(self) -> Any:
        if self._workflow is None:
            with self._lock:
                if self._workflow is None:
                    cfg = self._get_settings_unlocked()
                    self._workflow = self._workflow_factory(cfg)
        return self._workflow

    def set_workflow(self, workflow: Any | None) -> None:
        """Inject or replace the active workflow instance (intended for tests)."""
        with self._lock:
            self._workflow = workflow

    def set_settings(self, settings: Settings | None) -> None:
        """Inject or replace runtime settings (intended for tests)."""
        with self._lock:
            self._settings = settings

    def reset(self) -> None:
        """Clear cached workflow and settings so next invocation re-initializes lazily."""
        with self._lock:
            self._workflow = None
            self._settings = None


def _extract_query_from_mapping(mapping: dict[str, Any]) -> str | None:
    for key in QUERY_ALIASES:
        raw = mapping.get(key)
        if isinstance(raw, str):
            stripped = raw.strip()
            if stripped:
                return stripped
    return None


def _extract_query(payload: dict[str, Any], nested_inputs: dict[str, Any]) -> str | None:
    """Resolve query text with top-level aliases taking precedence over `inputs.*`."""
    return _extract_query_from_mapping(payload) or _extract_query_from_mapping(nested_inputs)


def _parse_optional_bool(
    payload: dict[str, Any],
    key: str,
    *,
    default: bool,
) -> tuple[bool | None, str | None]:
    if key not in payload or payload[key] is None:
        return default, None
    raw = payload[key]
    if isinstance(raw, bool):
        return raw, None
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True, None
        if lowered in {"false", "0", "no", "off"}:
            return False, None
    return None, f"Field `{key}` must be a boolean value."


def _resolve_optional_str(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def _extract_optional_override_value(
    payload: dict[str, Any],
    nested_inputs: dict[str, Any],
    key: str,
) -> tuple[bool, Any]:
    for mapping in (payload, nested_inputs):
        if key not in mapping:
            continue
        candidate = mapping[key]
        if candidate is None:
            continue
        if isinstance(candidate, str) and not candidate.strip():
            continue
        return True, candidate
    return False, None


def _resolve_optional_llm_model(
    payload: dict[str, Any],
    nested_inputs: dict[str, Any],
) -> tuple[str | None, str | None]:
    found, raw = _extract_optional_override_value(payload, nested_inputs, "llm_model")
    if not found:
        return None, None
    try:
        return normalize_llm_model(raw), None
    except ValueError:
        return (
            None,
            f"Field `llm_model` must be one of: {', '.join(ALLOWED_LLM_MODELS)}.",
        )


def _resolve_optional_reasoning_effort(
    payload: dict[str, Any],
    nested_inputs: dict[str, Any],
) -> tuple[str | None, str | None]:
    found, raw = _extract_optional_override_value(
        payload, nested_inputs, "reasoning_effort"
    )
    if not found:
        return None, None
    try:
        return normalize_reasoning_effort(raw), None
    except ValueError:
        return (
            None,
            f"Field `reasoning_effort` must be one of: {', '.join(ALLOWED_REASONING_EFFORTS)}.",
        )


def _resolve_optional_lang(
    payload: dict[str, Any],
    nested_inputs: dict[str, Any],
) -> tuple[str | None, str | None]:
    """Resolve optional `lang` (top-level > `inputs.*`), validating `en`/`zh`.

    Missing, null, or blank values mean auto-detect (`None`). Any other non-empty value
    that is not a case-insensitive `en`/`zh` string yields a validation error message.
    """
    raw: Any = None
    found = False
    for mapping in (payload, nested_inputs):
        if "lang" not in mapping:
            continue
        candidate = mapping["lang"]
        if candidate is None:
            continue
        if isinstance(candidate, str) and not candidate.strip():
            continue
        raw = candidate
        found = True
        break
    if not found:
        return None, None
    if not isinstance(raw, str):
        return None, "Field `lang` must be one of: en, zh."
    normalized = raw.strip().lower()
    if normalized not in ("en", "zh"):
        return None, "Field `lang` must be one of: en, zh."
    return normalized, None


def _context_header(context: RequestContext, name: str) -> str:
    request = getattr(context, "request", None)
    headers = getattr(request, "headers", None)
    if headers is None:
        return ""
    try:
        raw = headers.get(name)
    except Exception:  # noqa: BLE001 - defensive against custom context doubles
        return ""
    return _resolve_optional_str(raw)


def _resolve_actor_id(
    payload: dict[str, Any],
    nested_inputs: dict[str, Any],
    context: RequestContext,
) -> str:
    """Priority: official header > top-level field > `inputs.*` > default."""
    return (
        _context_header(context, OFFICIAL_USER_ID_HEADER)
        or _resolve_optional_str(payload.get("actor_id"))
        or _resolve_optional_str(nested_inputs.get("actor_id"))
        or DEFAULT_ACTOR_ID
    )


def _resolve_session_id(
    payload: dict[str, Any],
    nested_inputs: dict[str, Any],
    context: RequestContext,
) -> str:
    """Priority: official header > top-level field > `inputs.*` > generated UUID."""
    official_session = _resolve_optional_str(
        getattr(context, "session_id", None)
    ) or _context_header(context, OFFICIAL_SESSION_HEADER)
    return (
        official_session
        or _resolve_optional_str(payload.get("session_id"))
        or _resolve_optional_str(nested_inputs.get("session_id"))
        or str(uuid.uuid4())
    )


def _validate_identifier_lengths(
    *,
    actor_id: str,
    session_id: str,
) -> JSONResponse | None:
    for field_name, value in (("actor_id", actor_id), ("session_id", session_id)):
        if len(value) > MAX_ID_LENGTH:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "invalid_parameter",
                    "message": (
                        f"Field `{field_name}` length must be 1..{MAX_ID_LENGTH} characters, "
                        f"got {len(value)}."
                    ),
                },
            )
    return None


def _invoke_sync(
    holder: RuntimeWorkflowHolder,
    *,
    query: str,
    actor_id: str,
    session_id: str,
    thread_id: str,
    enable_rerank_override: bool | None,
    skip_save_memory: bool,
    lang: str | None,
    response_lang: str,
    llm_model: str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Run lazy initialization and synchronous `RagWorkflow.invoke` inside a worker thread."""
    cfg = holder.get_settings()
    workflow = holder.get_workflow()
    effective_enable_rerank = (
        cfg.enable_rerank if enable_rerank_override is None else enable_rerank_override
    )

    invoke_kwargs: dict[str, Any] = {
        "actor_id": actor_id,
        "session_id": session_id,
        "thread_id": thread_id,
        "enable_rerank": effective_enable_rerank,
        "skip_save_memory": skip_save_memory,
    }
    if lang is not None:
        invoke_kwargs["lang"] = lang
    if llm_model is not None:
        invoke_kwargs["llm_model"] = llm_model
    if reasoning_effort is not None:
        invoke_kwargs["reasoning_effort"] = reasoning_effort
    result = workflow.invoke(query, **invoke_kwargs)

    answer_text = str(result.get("answer") or "")
    recalled_memories = result.get("recalled_memories") or []
    citations = result.get("citations") or []
    node_timings = result.get("node_timings") or {}
    resolved_model = str(result.get("llm_model") or llm_model or cfg.effective_llm_model or "")
    resolved_effort = str(result.get("reasoning_effort") or reasoning_effort or "")
    raw_reasoning_chars = result.get("reasoning_chars")
    try:
        resolved_reasoning_chars = (
            max(0, int(raw_reasoning_chars)) if raw_reasoning_chars is not None else 0
        )
    except (TypeError, ValueError):
        resolved_reasoning_chars = 0

    return {
        "answer": answer_text,
        "response": answer_text,
        "evidence_status": str(result.get("evidence_status") or ""),
        "evidence_reason": str(result.get("evidence_reason") or "").strip(),
        "citations": list(citations),
        "recalled_memories_count": len(recalled_memories),
        "trace_id": str(result.get("trace_id") or ""),
        "actor_id": str(result.get("actor_id") or actor_id),
        "session_id": str(result.get("session_id") or session_id),
        "response_lang": str(result.get("response_lang") or response_lang),
        "llm_model": resolved_model,
        "reasoning_effort": resolved_effort,
        "reasoning_chars": resolved_reasoning_chars,
        "retriever_backend": cfg.retriever_backend,
        "rerank_mode": cfg.rerank_mode,
        "node_timings": dict(node_timings),
    }


def create_runtime_app(
    *,
    workflow: Any | None = None,
    workflow_factory: Callable[[Settings], Any] | None = None,
    settings: Settings | None = None,
    settings_factory: Callable[[], Settings] = get_settings,
    max_concurrency: int = 15,
) -> AgentArtsRuntimeApp:
    """Create an `AgentArtsRuntimeApp` exposing `GET /ping` and `POST /invocations`."""
    holder = RuntimeWorkflowHolder(
        workflow=workflow,
        workflow_factory=workflow_factory,
        settings=settings,
        settings_factory=settings_factory,
    )
    runtime_app = AgentArtsRuntimeApp(max_concurrency=max_concurrency)
    # Attach holder on app state for clean test inspection / DI without global mutation
    runtime_app.state.workflow_holder = holder

    @runtime_app.entrypoint
    async def invoke_rag(
        payload: Any,
        context: RequestContext,
    ) -> dict[str, Any] | JSONResponse:
        if not isinstance(payload, dict):
            return JSONResponse(
                status_code=400,
                content={
                    "error": "invalid_payload",
                    "message": "Request body must be a JSON object.",
                },
            )

        raw_inputs = payload.get("inputs")
        if raw_inputs is None:
            nested_inputs: dict[str, Any] = {}
        elif isinstance(raw_inputs, dict):
            nested_inputs = raw_inputs
        else:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "invalid_parameter",
                    "message": "Field `inputs` must be a JSON object.",
                },
            )

        query = _extract_query(payload, nested_inputs)
        if not query:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "missing_query",
                    "message": (
                        "Request payload must include a non-empty string under one of: "
                        "query, message, input, prompt (top-level or under `inputs`)."
                    ),
                },
            )

        enable_rerank_override: bool | None = None
        if "enable_rerank" in payload and payload["enable_rerank"] is not None:
            parsed_rerank, err = _parse_optional_bool(
                payload,
                "enable_rerank",
                default=True,
            )
            if err is not None:
                return JSONResponse(
                    status_code=400,
                    content={"error": "invalid_parameter", "message": err},
                )
            enable_rerank_override = parsed_rerank

        skip_save_memory, skip_err = _parse_optional_bool(
            payload,
            "skip_save_memory",
            default=False,
        )
        if skip_err is not None or skip_save_memory is None:
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_parameter", "message": skip_err or "Invalid flag."},
            )

        lang, lang_err = _resolve_optional_lang(payload, nested_inputs)
        if lang_err is not None:
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_parameter", "message": lang_err},
            )

        llm_model, model_err = _resolve_optional_llm_model(payload, nested_inputs)
        if model_err is not None:
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_parameter", "message": model_err},
            )

        reasoning_effort, effort_err = _resolve_optional_reasoning_effort(
            payload, nested_inputs
        )
        if effort_err is not None:
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_parameter", "message": effort_err},
            )

        actor_id = _resolve_actor_id(payload, nested_inputs, context)
        session_id = _resolve_session_id(payload, nested_inputs, context)
        length_error = _validate_identifier_lengths(
            actor_id=actor_id,
            session_id=session_id,
        )
        if length_error is not None:
            return length_error
        thread_id = _resolve_optional_str(payload.get("thread_id")) or f"thread_{session_id}"

        return await asyncio.to_thread(
            _invoke_sync,
            holder,
            query=query,
            actor_id=actor_id,
            session_id=session_id,
            thread_id=thread_id,
            enable_rerank_override=enable_rerank_override,
            skip_save_memory=skip_save_memory,
            lang=lang,
            response_lang=resolve_response_language(query, lang),
            llm_model=llm_model,
            reasoning_effort=reasoning_effort,
        )

    return runtime_app


app = create_runtime_app()


def set_default_workflow(workflow: Any | None) -> None:
    """Replace the default runtime app's workflow instance (convenience DI hook for tests)."""
    app.state.workflow_holder.set_workflow(workflow)


def reset_default_workflow() -> None:
    """Reset the default runtime app's cached workflow and settings."""
    app.state.workflow_holder.reset()


def resolve_bind_config() -> tuple[str, int]:
    """Read host/port bind configuration from environment (`HOST`, `PORT`)."""
    host = os.getenv("HOST", DEFAULT_HOST).strip() or DEFAULT_HOST
    raw_port = os.getenv("PORT", str(DEFAULT_PORT)).strip() or str(DEFAULT_PORT)
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError(f"Invalid PORT environment variable: {raw_port!r}") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"PORT must be in 1..65535, got {port}")
    return host, port


def run_server(
    *,
    runtime_app: AgentArtsRuntimeApp | None = None,
    host: str | None = None,
    port: int | None = None,
    **uvicorn_kwargs: Any,
) -> None:
    """Start the AgentArts Runtime ASGI server on `0.0.0.0:8080` (overridable via `PORT`)."""
    default_host, default_port = resolve_bind_config()
    effective_host = host or default_host
    effective_port = port if port is not None else default_port
    target_app = runtime_app or app
    target_app.run(host=effective_host, port=effective_port, **uvicorn_kwargs)
