"""OpenInference-compatible local trace recorder integrated with OpenTelemetry OTLP HTTP export."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from opentelemetry import baggage as otel_baggage
from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from pydantic import BaseModel, Field

from agentarts_rag.config import Settings
from agentarts_rag.ingest.models import RetrievedChunk

_TRACER_NAME = "agentarts_rag"
AGENTARTS_OTEL_PROBE_ENABLE_ENV = "agentarts_agentops_otel_agent_apm_enable"
DEFAULT_MAX_TRACES = 1000

logger = logging.getLogger("agentarts_rag.tracing")


def is_agentarts_otel_probe_active() -> bool:
    """Return True when the official Huawei Cloud AgentArts OTel probe is enabled via env."""
    return os.getenv(AGENTARTS_OTEL_PROBE_ENABLE_ENV, "").strip().lower() == "true"


def generate_trace_id() -> str:
    """Generate a 32-hex OTel-compatible trace identifier."""
    return uuid.uuid4().hex


def parse_otlp_headers(raw_headers: str | dict[str, str] | None) -> dict[str, str]:
    """Parse comma-separated `OTEL_EXPORTER_OTLP_HEADERS` (e.g. `Authentication=<token>`)."""
    if raw_headers is None:
        return {}
    if isinstance(raw_headers, dict):
        return {str(k).strip(): str(v).strip() for k, v in raw_headers.items() if str(k).strip()}

    parsed: dict[str, str] = {}
    for entry in raw_headers.split(","):
        item = entry.strip()
        if not item or "=" not in item:
            continue
        key, value = item.split("=", 1)
        clean_key = unquote(key.strip())
        clean_value = unquote(value.strip())
        if clean_key:
            parsed[clean_key] = clean_value
    return parsed


def _sanitize_otel_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        if not value:
            return []
        if all(isinstance(v, bool) for v in value):
            return list(value)
        if all(isinstance(v, int) and not isinstance(v, bool) for v in value):
            return list(value)
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            return [float(v) for v in value]
        return [str(v) for v in value]
    return json.dumps(value, ensure_ascii=False, default=str)


def sanitize_otel_attributes(attributes: dict[str, Any] | None) -> dict[str, Any]:
    """Convert arbitrary metadata dicts into OpenTelemetry-safe primitive attribute values."""
    if not attributes:
        return {}
    clean: dict[str, Any] = {}
    for key, raw_val in attributes.items():
        if not key:
            continue
        sanitized = _sanitize_otel_value(raw_val)
        if sanitized is not None:
            clean[str(key)] = sanitized
    return clean


def build_otel_tracer_provider(
    *,
    service_name: str = "agentarts-rag-best-practice",
    endpoint: str = "",
    headers: str | dict[str, str] | None = None,
    span_exporter: SpanExporter | None = None,
    use_simple_processor: bool = False,
) -> TracerProvider:
    """Create an OpenTelemetry `TracerProvider` backed by an OTLP HTTP or custom exporter."""
    resource = Resource.create({"service.name": service_name.strip() or "agentarts-rag"})
    provider = TracerProvider(resource=resource)

    if span_exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(span_exporter))
        return provider

    clean_endpoint = endpoint.strip()
    if clean_endpoint:
        parsed_headers = parse_otlp_headers(headers)
        otlp_exporter = OTLPSpanExporter(
            endpoint=clean_endpoint,
            headers=parsed_headers or None,
        )
        processor = (
            SimpleSpanProcessor(otlp_exporter)
            if use_simple_processor
            else BatchSpanProcessor(otlp_exporter)
        )
        provider.add_span_processor(processor)

    return provider


class SpanRecord(BaseModel):
    """Single LangGraph node execution span with OpenInference-style attributes."""

    name: str
    duration_ms: float
    recorded_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    attributes: dict[str, Any] = Field(default_factory=dict)


class TraceRecord(BaseModel):
    """Full end-to-end execution trace for a single RAG invocation."""

    trace_id: str
    actor_id: str
    session_id: str
    thread_id: str
    query: str
    enable_rerank: bool
    started_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    finished_at: str | None = None
    total_duration_ms: float = 0.0
    spans: list[SpanRecord] = Field(default_factory=list)


def build_retrieval_attributes(
    candidates: Sequence[RetrievedChunk],
    *,
    prefix: str = "retrieval.documents",
) -> dict[str, Any]:
    """Build OpenInference-compatible document attributes for a list of retrieved chunks."""
    attrs: dict[str, Any] = {
        f"{prefix}.count": len(candidates),
        f"{prefix}.chunk_ids": [item.chunk.chunk_id for item in candidates],
    }
    for idx, item in enumerate(candidates):
        base = f"{prefix}.{idx}.document"
        attrs[f"{base}.id"] = item.chunk.chunk_id
        attrs[f"{base}.score"] = item.rerank_score if item.rerank_score is not None else item.score
        attrs[f"{base}.metadata.doc_id"] = item.chunk.doc_id
        attrs[f"{base}.metadata.paper_short"] = item.chunk.paper_short
        attrs[f"{base}.metadata.page"] = item.chunk.page
    return attrs


class TraceRecorder:
    """In-memory + JSON trace collector with optional OpenTelemetry OTLP span export."""

    def __init__(
        self,
        trace_dir: Path | str | None = None,
        *,
        tracer_provider: TracerProvider | None = None,
        tracer: Any | None = None,
        owns_tracer_provider: bool | None = None,
        emit_node_otel_spans: bool = True,
        max_traces: int = DEFAULT_MAX_TRACES,
    ) -> None:
        self.trace_dir: Path | None = Path(trace_dir) if trace_dir is not None else None
        self._tracer_provider: TracerProvider | None = tracer_provider
        self._owns_tracer_provider: bool = (
            owns_tracer_provider
            if owns_tracer_provider is not None
            else tracer_provider is not None
        )
        self._emit_node_otel_spans: bool = emit_node_otel_spans
        if tracer is not None:
            self._tracer = tracer
        elif tracer_provider is not None:
            self._tracer = tracer_provider.get_tracer(_TRACER_NAME)
        else:
            self._tracer = None
        self._lock = threading.RLock()
        self._max_traces = max(1, int(max_traces))
        self._traces: dict[str, TraceRecord] = {}
        self._active_otel_roots: dict[str, tuple[Any, Any, Any]] = {}
        self._evicted_count = 0

    @property
    def max_traces(self) -> int:
        return self._max_traces

    @property
    def evicted_count(self) -> int:
        with self._lock:
            return self._evicted_count

    @property
    def otel_enabled(self) -> bool:
        return self._tracer is not None

    @property
    def uses_global_tracer(self) -> bool:
        return self._tracer is not None and not self._owns_tracer_provider

    @property
    def emit_node_otel_spans(self) -> bool:
        return self._emit_node_otel_spans

    def _attach_attributes_to_current_span(
        self,
        trace_id: str,
        node_name: str,
        attrs: dict[str, Any],
        *,
        elapsed_ms: float | None = None,
    ) -> None:
        """Attach RAG business attributes to the active LangGraph/probe span without new spans."""
        current_span = otel_trace.get_current_span()
        if current_span is None or not current_span.is_recording():
            return

        with self._lock:
            active_root = self._active_otel_roots.get(trace_id)
        root_span = active_root[0] if active_root is not None else None
        is_root_span = root_span is not None and current_span is root_span

        clean_attrs = sanitize_otel_attributes(attrs)
        # Preserve the official probe's span kind classification on LangGraph / root spans.
        clean_attrs.pop("openinference.span.kind", None)
        for key, val in clean_attrs.items():
            current_span.set_attribute(key, val)
        if not is_root_span:
            current_span.set_attribute("rag.node.name", node_name)
            if elapsed_ms is not None:
                current_span.set_attribute("rag.node.duration_ms", elapsed_ms)

    def start_trace(
        self,
        *,
        actor_id: str,
        session_id: str,
        thread_id: str,
        query: str,
        enable_rerank: bool,
        trace_id: str | None = None,
    ) -> str:
        if self._tracer is not None:
            root_attrs = sanitize_otel_attributes(
                {
                    "openinference.span.kind": "CHAIN",
                    "actor_id": actor_id,
                    "session_id": session_id,
                    "thread_id": thread_id,
                    "enable_rerank": enable_rerank,
                    "input.value": query,
                }
            )
            root_span = self._tracer.start_span("agentarts_rag.invoke", attributes=root_attrs)
            root_ctx = otel_trace.set_span_in_context(root_span)
            if session_id:
                root_ctx = otel_baggage.set_baggage("session_id", session_id, context=root_ctx)
            if actor_id:
                root_ctx = otel_baggage.set_baggage("user_id", actor_id, context=root_ctx)
            ctx_token = otel_context.attach(root_ctx)
            span_ctx = root_span.get_span_context()
            if getattr(span_ctx, "is_valid", False) and span_ctx.trace_id:
                tid = f"{span_ctx.trace_id:032x}"
            else:
                tid = trace_id or generate_trace_id()
            with self._lock:
                self._active_otel_roots[tid] = (root_span, root_ctx, ctx_token)
        else:
            tid = trace_id or generate_trace_id()

        with self._lock:
            if tid not in self._traces and len(self._traces) >= self._max_traces:
                while self._traces and len(self._traces) >= self._max_traces:
                    oldest_tid = next(iter(self._traces))
                    self._traces.pop(oldest_tid, None)
                    self._active_otel_roots.pop(oldest_tid, None)
                    self._evicted_count += 1
                    logger.warning(
                        "TraceRecorder capacity (%d) reached; evicted oldest trace_id=%s",
                        self._max_traces,
                        oldest_tid,
                    )
            self._traces[tid] = TraceRecord(
                trace_id=tid,
                actor_id=actor_id,
                session_id=session_id,
                thread_id=thread_id,
                query=query,
                enable_rerank=enable_rerank,
            )
        return tid

    @contextmanager
    def node_span(
        self,
        trace_id: str,
        name: str,
        *,
        initial_attributes: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Context manager recording a local `SpanRecord` and optional child OTel span.

        When `emit_node_otel_spans` is False (official Huawei Cloud probe mode), no
        duplicate sibling OTel span is started; instead, business attributes are attached
        directly to the currently active LangGraph span (`otel_trace.get_current_span()`).
        """
        attrs: dict[str, Any] = dict(initial_attributes or {})
        t0 = time.perf_counter()
        otel_span = None
        span_token = None
        with self._lock:
            has_active_root = self._tracer is not None and trace_id in self._active_otel_roots
            active_root = self._active_otel_roots.get(trace_id)

        if has_active_root and active_root is not None and self._emit_node_otel_spans:
            _, root_ctx, _ = active_root
            otel_span = self._tracer.start_span(
                name,
                context=root_ctx,
                attributes=sanitize_otel_attributes(attrs),
            )
            span_token = otel_context.attach(otel_trace.set_span_in_context(otel_span, root_ctx))

        try:
            yield attrs
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            if span_token is not None:
                otel_context.detach(span_token)
            if otel_span is not None:
                for key, val in sanitize_otel_attributes(attrs).items():
                    otel_span.set_attribute(key, val)
                otel_span.set_attribute("duration_ms", elapsed_ms)
                otel_span.end()
            elif has_active_root and not self._emit_node_otel_spans:
                self._attach_attributes_to_current_span(
                    trace_id,
                    name,
                    attrs,
                    elapsed_ms=elapsed_ms,
                )

            if trace_id:
                self._append_local_span(
                    trace_id,
                    name,
                    duration_ms=elapsed_ms,
                    attributes=attrs,
                )

    def _append_local_span(
        self,
        trace_id: str,
        name: str,
        *,
        duration_ms: float,
        attributes: dict[str, Any] | None = None,
    ) -> SpanRecord:
        span = SpanRecord(
            name=name,
            duration_ms=round(float(duration_ms), 3),
            attributes=dict(attributes or {}),
        )
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is not None:
                trace.spans.append(span)
                trace.total_duration_ms = round(
                    sum(s.duration_ms for s in trace.spans),
                    3,
                )
        return span

    def record_node(
        self,
        trace_id: str,
        name: str,
        *,
        duration_ms: float,
        attributes: dict[str, Any] | None = None,
    ) -> SpanRecord:
        """Record a completed node span locally and emit or enrich an OTel span if enabled."""
        with self._lock:
            active_root = (
                self._active_otel_roots.get(trace_id) if self._tracer is not None else None
            )
        if active_root is not None:
            if self._emit_node_otel_spans:
                _, root_ctx, _ = active_root
                clean_attrs = sanitize_otel_attributes(attributes)
                clean_attrs["duration_ms"] = round(float(duration_ms), 3)
                otel_span = self._tracer.start_span(name, context=root_ctx, attributes=clean_attrs)
                otel_span.end()
            else:
                self._attach_attributes_to_current_span(
                    trace_id,
                    name,
                    dict(attributes or {}),
                    elapsed_ms=round(float(duration_ms), 3),
                )

        return self._append_local_span(
            trace_id,
            name,
            duration_ms=duration_ms,
            attributes=attributes,
        )

    def finish_trace(
        self,
        trace_id: str,
        *,
        output: str | None = None,
        extra_attributes: dict[str, Any] | None = None,
    ) -> TraceRecord | None:
        with self._lock:
            active = self._active_otel_roots.pop(trace_id, None)
        if active is not None:
            root_span, _, ctx_token = active
            try:
                if output is not None:
                    root_span.set_attribute("output.value", output)
                for key, val in sanitize_otel_attributes(extra_attributes).items():
                    root_span.set_attribute(key, val)
                root_span.end()
            finally:
                if ctx_token is not None:
                    otel_context.detach(ctx_token)

        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                return None
            trace.finished_at = datetime.now(timezone.utc).isoformat()
            trace.total_duration_ms = round(sum(s.duration_ms for s in trace.spans), 3)
        if self.trace_dir is not None:
            self.save_trace(trace_id, self.trace_dir / f"trace_{trace_id}.json")
        return trace

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        if self._tracer_provider is not None:
            return bool(self._tracer_provider.force_flush(timeout_millis=timeout_millis))
        if self._tracer is not None:
            global_provider = otel_trace.get_tracer_provider()
            active_sp = getattr(global_provider, "_active_span_processor", None)
            processors = getattr(active_sp, "_span_processors", None)
            if processors is not None:
                all_ok = True
                for sp in processors:
                    sp_flush = getattr(sp, "force_flush", None)
                    if callable(sp_flush):
                        all_ok = bool(sp_flush(timeout_millis)) and all_ok
                return all_ok
            flush_fn = getattr(global_provider, "force_flush", None)
            if callable(flush_fn):
                try:
                    return bool(flush_fn(timeout_millis=timeout_millis))
                except AttributeError:
                    return True
        return True

    def shutdown(self) -> None:
        if self._owns_tracer_provider and self._tracer_provider is not None:
            self._tracer_provider.shutdown()
        elif self._tracer is not None:
            self.force_flush()

    def get_trace(self, trace_id: str) -> TraceRecord | None:
        with self._lock:
            return self._traces.get(trace_id)

    def save_trace(self, trace_id: str, output_path: Path | str) -> Path:
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                raise KeyError(f"Unknown trace_id: {trace_id}")
            snapshot = trace.model_copy(deep=True)
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(snapshot.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target


def build_trace_recorder(
    settings: Settings,
    *,
    trace_dir: Path | str | None = None,
    enable_otel: bool | None = None,
    span_exporter: SpanExporter | None = None,
    use_simple_processor: bool = False,
) -> TraceRecorder:
    """Build a `TraceRecorder`, activating OpenTelemetry export when configured or injected.

    When Huawei Cloud AgentArts official OTel probe is active
    (`agentarts_agentops_otel_agent_apm_enable=true`), this reuses the global
    `TracerProvider` initialized by `opentelemetry-instrument` instead of creating or
    overwriting a separate `TracerProvider`. When `ENABLE_OTEL` is False (standard probe
    mode), `emit_node_otel_spans` is set to False so `node_span` attaches business
    attributes to the active LangGraph span instead of emitting duplicate sibling spans.
    """
    if span_exporter is None and enable_otel is not False and is_agentarts_otel_probe_active():
        return TraceRecorder(
            trace_dir=trace_dir,
            tracer=otel_trace.get_tracer(_TRACER_NAME),
            owns_tracer_provider=False,
            emit_node_otel_spans=bool(settings.enable_otel),
        )

    should_enable = (
        span_exporter is not None
        or (enable_otel is True)
        or (
            enable_otel is None
            and settings.enable_otel
            and bool(settings.otel_exporter_otlp_endpoint.strip())
        )
    )

    if not should_enable:
        return TraceRecorder(trace_dir=trace_dir)

    raw_headers = (
        settings.otel_exporter_otlp_headers.get_secret_value()
        if settings.otel_exporter_otlp_headers is not None
        else None
    )
    provider = build_otel_tracer_provider(
        service_name=settings.otel_service_name,
        endpoint=settings.otel_exporter_otlp_endpoint,
        headers=raw_headers,
        span_exporter=span_exporter,
        use_simple_processor=use_simple_processor,
    )
    return TraceRecorder(trace_dir=trace_dir, tracer_provider=provider, owns_tracer_provider=True)
