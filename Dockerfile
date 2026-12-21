# Slim cloud-first ARM64 image for Huawei Cloud AgentArts Runtime hosting.
# Installs only cloud runtime dependencies (agentarts-sdk, langgraph, langchain-openai,
# OpenTelemetry) WITHOUT local-only heavy packages (fastembed, onnxruntime, qdrant-client,
# rank-bm25, pymupdf, or local BGE model weights).
#
# Build for Huawei Cloud SWR + AgentArts Runtime (non-OCI linux/arm64):
#   .\scripts\build_runtime_image.ps1 -Image swr.<region>.myhuaweicloud.com/<org>/agentarts-rag-runtime:v0.1.0 -Push

FROM python:3.12-slim

ARG PIP_INDEX_URL=""
ARG INSTALL_HUAWEICLOUD_OTEL_PROBE="true"
ARG HUAWEICLOUD_OTEL_PROBE_URL="https://obs-apm2-cn-southwest-2.obs.cn-southwest-2.myhuaweicloud.com/PYTHON/version.26.11.30/huaweicloud_opentelemetry_instrumentation_langchain-1.0.1-py3-none-any.whl"

WORKDIR /app

# Install cloud-only runtime dependencies in one resolver pass (no latest-then-downgrade):
# OTel API/SDK/exporter/instrumentation are pinned to the versions expected by the
# Huawei Cloud official OTel probe (1.39.1 / 0.60b1) so `opentelemetry-instrument`
# is always present and the build-time self-check can fail fast if it is missing.
RUN set -eux; \
    PIP_EXTRA=""; \
    PIP_PROBE=""; \
    if [ -n "${PIP_INDEX_URL}" ]; then \
        PIP_EXTRA="-i ${PIP_INDEX_URL}"; \
    fi; \
    if [ "${INSTALL_HUAWEICLOUD_OTEL_PROBE}" = "true" ] && [ -n "${HUAWEICLOUD_OTEL_PROBE_URL}" ]; then \
        PIP_PROBE="${HUAWEICLOUD_OTEL_PROBE_URL}"; \
    fi; \
    pip install --no-cache-dir --upgrade pip ${PIP_EXTRA}; \
    pip install --no-cache-dir ${PIP_EXTRA} \
        "agentarts-sdk[langgraph]>=0.1.13" \
        "langchain-openai>=0.2.0" \
        "openai>=1.50.0" \
        "httpx>=0.27.0" \
        "pydantic-settings>=2.6.0" \
        "opentelemetry-api==1.39.1" \
        "opentelemetry-sdk==1.39.1" \
        "opentelemetry-exporter-otlp-proto-http==1.39.1" \
        "opentelemetry-instrumentation==0.60b1" \
        ${PIP_PROBE}; \
    command -v opentelemetry-instrument

# Copy only runtime source files (defense-in-depth alongside .dockerignore)
COPY pyproject.toml README.md app.py ./
COPY src ./src
COPY scripts/runtime_entrypoint.sh ./scripts/runtime_entrypoint.sh

# Install local package metadata without re-installing local-only pyproject dependencies
RUN pip install --no-cache-dir --no-deps . \
    && sed -i 's/\r$//' /app/scripts/runtime_entrypoint.sh \
    && chmod +x /app/scripts/runtime_entrypoint.sh

# Cloud-first defaults (all credentials must be injected at runtime via AgentArts console env vars)
ENV RAG_OFFLINE_MODE=false \
    RETRIEVER_BACKEND=agentarts_kb \
    RERANK_MODE=agentarts_builtin \
    MEMORY_BACKEND=agentarts \
    ENABLE_OTEL=false \
    HOST=0.0.0.0 \
    PORT=8080 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8080

ENTRYPOINT ["/app/scripts/runtime_entrypoint.sh"]
