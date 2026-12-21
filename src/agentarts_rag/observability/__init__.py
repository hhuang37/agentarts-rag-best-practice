"""Observability and trace recording primitives (local JSON + OpenTelemetry OTLP)."""

from agentarts_rag.observability.tracing import (
    SpanRecord,
    TraceRecord,
    TraceRecorder,
    build_otel_tracer_provider,
    build_retrieval_attributes,
    build_trace_recorder,
    generate_trace_id,
    parse_otlp_headers,
    sanitize_otel_attributes,
)

__all__ = [
    "SpanRecord",
    "TraceRecord",
    "TraceRecorder",
    "build_otel_tracer_provider",
    "build_retrieval_attributes",
    "build_trace_recorder",
    "generate_trace_id",
    "parse_otlp_headers",
    "sanitize_otel_attributes",
]
