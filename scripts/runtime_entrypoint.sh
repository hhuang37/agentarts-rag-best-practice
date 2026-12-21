#!/usr/bin/env sh
set -eu

# Auto-switch between Huawei Cloud AgentArts official OTel probe (`opentelemetry-instrument`)
# and plain Python startup based on `agentarts_agentops_otel_agent_apm_enable`.
probe_flag="$(printf '%s' "${agentarts_agentops_otel_agent_apm_enable:-false}" | tr '[:upper:]' '[:lower:]' | tr -d '\r' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"

if [ "$probe_flag" = "true" ]; then
    # Resilient gRPC OTLP defaults (gzip + 30s timeout) unless caller overrides via env
    export OTEL_EXPORTER_OTLP_COMPRESSION="${OTEL_EXPORTER_OTLP_COMPRESSION:-gzip}"
    export OTEL_EXPORTER_OTLP_TIMEOUT="${OTEL_EXPORTER_OTLP_TIMEOUT:-30}"

    if command -v opentelemetry-instrument >/dev/null 2>&1; then
        echo "[runtime-entrypoint] Starting app.py via opentelemetry-instrument (AgentArts OTel probe enabled)"
        exec opentelemetry-instrument python app.py "$@"
    else
        echo "[runtime-entrypoint] WARNING: agentarts_agentops_otel_agent_apm_enable=true but opentelemetry-instrument not found; falling back to python app.py" >&2
    fi
fi

echo "[runtime-entrypoint] Starting app.py (plain Python runtime)"
exec python app.py "$@"
