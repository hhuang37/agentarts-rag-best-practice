"""Connectivity & configuration pre-flight checks (default `--dry-run`, zero network calls).

Covers all 5 Phase 2 integrations:
1. Chat LLM / MiniMax (OpenAI-compatible, with legacy MAAS_* fallback)
2. Local Open-Source Embedding & Rerank (Local BGE via fastembed)
3. AgentArts Memory
4. AgentArts OTel Observability
5. AgentArts Cloud KB Workflow API (OPTIONAL unless RETRIEVER_BACKEND=agentarts_kb)
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import httpx

from agentarts_rag.config import Settings, get_settings
from agentarts_rag.observability.tracing import parse_otlp_headers

CHECK_LABELS: dict[str, str] = {
    "llm_chat": "Chat LLM / MiniMax",
    "local_bge": "Local BGE Embed/Rerank",
    "agentarts_memory": "AgentArts Memory",
    "agentarts_otel": "AgentArts OTel",
    "agentarts_kb": "AgentArts KB Workflow",
}


@dataclass(frozen=True)
class CheckResult:
    name: str
    label: str
    mode: str
    status: str  # CONFIGURED | MISSING | OPTIONAL | OK | ERROR | SKIPPED
    detail: str


def _has_fastembed() -> bool:
    return importlib.util.find_spec("fastembed") is not None


def _has_agentarts_sdk() -> bool:
    return importlib.util.find_spec("agentarts") is not None


def _agentarts_otel_probe_version() -> str | None:
    """Inspect installed Huawei Cloud AgentArts OTel probe metadata without importing it."""
    try:
        return importlib.metadata.version(
            "huaweicloud-opentelemetry-instrumentation-langchain"
        )
    except importlib.metadata.PackageNotFoundError:
        return None


def run_dry_run_checks(settings: Settings) -> list[CheckResult]:
    """Validate configuration readiness across all 5 integrations without network calls."""
    results: list[CheckResult] = []

    # 1. Chat LLM / MiniMax
    llm_missing = settings.missing_llm_chat_vars()
    if llm_missing:
        results.append(
            CheckResult(
                name="llm_chat",
                label=CHECK_LABELS["llm_chat"],
                mode="dry-run",
                status="MISSING",
                detail=f"Missing env vars: {', '.join(llm_missing)}",
            )
        )
    else:
        results.append(
            CheckResult(
                name="llm_chat",
                label=CHECK_LABELS["llm_chat"],
                mode="dry-run",
                status="CONFIGURED",
                detail=(
                    f"base_url={settings.effective_llm_base_url}, "
                    f"model={settings.effective_llm_model} (no network call made)."
                ),
            )
        )

    # 2. Local BGE Embedding / Rerank
    bge_missing = settings.missing_local_bge_vars()
    if not _has_fastembed():
        results.append(
            CheckResult(
                name="local_bge",
                label=CHECK_LABELS["local_bge"],
                mode="dry-run",
                status="MISSING",
                detail="`fastembed` package not installed. Run `uv sync`.",
            )
        )
    elif bge_missing:
        results.append(
            CheckResult(
                name="local_bge",
                label=CHECK_LABELS["local_bge"],
                mode="dry-run",
                status="MISSING",
                detail=f"Missing env vars: {', '.join(bge_missing)}",
            )
        )
    else:
        mirror_note = (
            f", hf_endpoint={settings.hf_endpoint}" if settings.hf_endpoint.strip() else ""
        )
        results.append(
            CheckResult(
                name="local_bge",
                label=CHECK_LABELS["local_bge"],
                mode="dry-run",
                status="CONFIGURED",
                detail=(
                    f"embed={settings.local_bge_embed_model}, "
                    f"rerank={settings.local_bge_rerank_model}{mirror_note} "
                    "(fastembed installed, zero cloud cost)."
                ),
            )
        )

    # 3. AgentArts Memory
    mem_missing = settings.missing_agentarts_memory_vars()
    if mem_missing:
        results.append(
            CheckResult(
                name="agentarts_memory",
                label=CHECK_LABELS["agentarts_memory"],
                mode="dry-run",
                status="MISSING",
                detail=f"Missing env vars: {', '.join(mem_missing)}",
            )
        )
    else:
        sdk_note = (
            "agentarts SDK installed"
            if _has_agentarts_sdk()
            else "install `agentarts` extra for live SDK calls"
        )
        assistant_label = settings.agentarts_memory_assistant_id or "<NONE>"
        results.append(
            CheckResult(
                name="agentarts_memory",
                label=CHECK_LABELS["agentarts_memory"],
                mode="dry-run",
                status="CONFIGURED",
                detail=(
                    f"region={settings.effective_memory_region}, "
                    f"space_id={settings.agentarts_memory_space_id}, "
                    f"assistant_id={assistant_label} ({sdk_note})."
                ),
            )
        )

    # 4. AgentArts OTel (supports official Huawei Cloud probe vars OR legacy OTLP HTTP vars)
    probe_missing = settings.missing_agentarts_otel_probe_vars()
    otel_missing = settings.missing_agentarts_otel_vars()
    if not probe_missing:
        probe_ver = _agentarts_otel_probe_version()
        probe_pkg_note = (
            f"probe_pkg={probe_ver}" if probe_ver else "probe_pkg=not-installed"
        )
        capture_content = settings.otel_instrumentation_genai_capture_message_content
        results.append(
            CheckResult(
                name="agentarts_otel",
                label=CHECK_LABELS["agentarts_otel"],
                mode="dry-run",
                status="CONFIGURED",
                detail=(
                    f"official probe enabled (agent_name={settings.agent_name}, "
                    f"resource_id={settings.agent_resource_id}, "
                    f"endpoint={settings.agentarts_agentops_apm_exporter_endpoint}, "
                    f"capture_content={capture_content}, "
                    f"{probe_pkg_note}, token=SET)."
                ),
            )
        )
    elif otel_missing:
        results.append(
            CheckResult(
                name="agentarts_otel",
                label=CHECK_LABELS["agentarts_otel"],
                mode="dry-run",
                status="MISSING",
                detail=f"Missing env vars: {', '.join(otel_missing)}",
            )
        )
    else:
        raw_headers = (
            settings.otel_exporter_otlp_headers.get_secret_value()
            if settings.otel_exporter_otlp_headers is not None
            else ""
        )
        header_keys = sorted(parse_otlp_headers(raw_headers).keys())
        results.append(
            CheckResult(
                name="agentarts_otel",
                label=CHECK_LABELS["agentarts_otel"],
                mode="dry-run",
                status="CONFIGURED",
                detail=(
                    f"endpoint={settings.otel_exporter_otlp_endpoint}, "
                    f"service={settings.otel_service_name}, "
                    f"header_keys={header_keys}, enable_otel={settings.enable_otel}."
                ),
            )
        )

    # 5. AgentArts Cloud KB Workflow API (required ONLY when RETRIEVER_BACKEND=agentarts_kb)
    kb_missing = settings.missing_agentarts_kb_vars()
    kb_required = settings.retriever_backend == "agentarts_kb"
    if not kb_required:
        if kb_missing:
            results.append(
                CheckResult(
                    name="agentarts_kb",
                    label=CHECK_LABELS["agentarts_kb"],
                    mode="dry-run",
                    status="OPTIONAL",
                    detail=(
                        "RETRIEVER_BACKEND=local; cloud KB workflow API is optional "
                        f"(unset: {', '.join(kb_missing)})."
                    ),
                )
            )
        else:
            results.append(
                CheckResult(
                    name="agentarts_kb",
                    label=CHECK_LABELS["agentarts_kb"],
                    mode="dry-run",
                    status="CONFIGURED",
                    detail=(
                        f"Optional KB workflow API configured "
                        f"(mode={settings.agentarts_kb_invoke_mode}, RETRIEVER_BACKEND=local)."
                    ),
                )
            )
    else:
        if kb_missing:
            results.append(
                CheckResult(
                    name="agentarts_kb",
                    label=CHECK_LABELS["agentarts_kb"],
                    mode="dry-run",
                    status="MISSING",
                    detail=(
                        "RETRIEVER_BACKEND=agentarts_kb requires env vars: "
                        f"{', '.join(kb_missing)}"
                    ),
                )
            )
        else:
            results.append(
                CheckResult(
                    name="agentarts_kb",
                    label=CHECK_LABELS["agentarts_kb"],
                    mode="dry-run",
                    status="CONFIGURED",
                    detail=(
                        f"endpoint={settings.agentarts_kb_endpoint}, "
                        f"mode={settings.agentarts_kb_invoke_mode} (required by RETRIEVER_BACKEND)."
                    ),
                )
            )

    return results


def _probe_http_endpoint(
    url: str,
    headers: dict[str, str],
    timeout: float = 10.0,
) -> tuple[bool, str]:
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            response = client.get(url, headers=headers)
        if response.status_code < 400:
            return True, f"HTTP {response.status_code} from {url}"
        return False, f"HTTP {response.status_code} from {url}"
    except Exception as exc:  # noqa: BLE001
        return False, f"Request failed ({type(exc).__name__}): {exc}"


def run_live_checks(settings: Settings, *, timeout: float = 10.0) -> list[CheckResult]:
    """Run live reachability checks (ONLY invoked when `--live` is explicitly passed)."""
    results: list[CheckResult] = []

    # 1. Chat LLM / MiniMax
    llm_missing = settings.missing_llm_chat_vars()
    if llm_missing:
        results.append(
            CheckResult(
                name="llm_chat",
                label=CHECK_LABELS["llm_chat"],
                mode="live",
                status="SKIPPED",
                detail=f"Missing env vars: {', '.join(llm_missing)}",
            )
        )
    else:
        api_key = (
            settings.effective_llm_api_key.get_secret_value()
            if settings.effective_llm_api_key
            else ""
        )
        url = f"{settings.effective_llm_base_url.rstrip('/')}/models"
        ok, detail = _probe_http_endpoint(
            url,
            {"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        results.append(
            CheckResult(
                name="llm_chat",
                label=CHECK_LABELS["llm_chat"],
                mode="live",
                status="OK" if ok else "ERROR",
                detail=detail,
            )
        )

    # 2. Local BGE
    if _has_fastembed():
        results.append(
            CheckResult(
                name="local_bge",
                label=CHECK_LABELS["local_bge"],
                mode="live",
                status="OK",
                detail=(
                    f"fastembed ready (embed={settings.local_bge_embed_model}, "
                    f"rerank={settings.local_bge_rerank_model})."
                ),
            )
        )
    else:
        results.append(
            CheckResult(
                name="local_bge",
                label=CHECK_LABELS["local_bge"],
                mode="live",
                status="ERROR",
                detail="`fastembed` package is not installed. Run `uv sync`.",
            )
        )

    # 3. AgentArts Memory
    mem_missing = settings.missing_agentarts_memory_vars()
    if mem_missing:
        results.append(
            CheckResult(
                name="agentarts_memory",
                label=CHECK_LABELS["agentarts_memory"],
                mode="live",
                status="SKIPPED",
                detail=f"Missing env vars: {', '.join(mem_missing)}",
            )
        )
    elif not _has_agentarts_sdk():
        results.append(
            CheckResult(
                name="agentarts_memory",
                label=CHECK_LABELS["agentarts_memory"],
                mode="live",
                status="ERROR",
                detail=(
                    "AgentArts SDK (`agentarts`) not installed. "
                    "Install via `uv sync --extra agentarts`."
                ),
            )
        )
    else:
        try:
            from agentarts_rag.memory.agentarts_client import AgentArtsMemoryClient

            api_key = (
                settings.effective_memory_api_key.get_secret_value()
                if settings.effective_memory_api_key
                else ""
            )
            client = AgentArtsMemoryClient(
                space_id=settings.agentarts_memory_space_id,
                region_name=settings.effective_memory_region,
                api_key=api_key,
                assistant_id=settings.agentarts_memory_assistant_id or None,
            )
            hits = client.list_memories("researcher_alex", limit=1, offset=0)
            results.append(
                CheckResult(
                    name="agentarts_memory",
                    label=CHECK_LABELS["agentarts_memory"],
                    mode="live",
                    status="OK",
                    detail=(
                        f"MemoryClient list_memories succeeded "
                        f"(region={settings.effective_memory_region}, sample_count={len(hits)})."
                    ),
                )
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                CheckResult(
                    name="agentarts_memory",
                    label=CHECK_LABELS["agentarts_memory"],
                    mode="live",
                    status="ERROR",
                    detail=f"MemoryClient probe failed ({type(exc).__name__}): {exc}",
                )
            )

    # 4. AgentArts OTel
    probe_missing = settings.missing_agentarts_otel_probe_vars()
    otel_missing = settings.missing_agentarts_otel_vars()
    if not probe_missing:
        endpoint = settings.agentarts_agentops_apm_exporter_endpoint.strip()
        probe_ver = _agentarts_otel_probe_version()
        ok = endpoint.startswith(("http://", "https://")) and probe_ver is not None
        if not endpoint.startswith(("http://", "https://")):
            detail = "Invalid agentarts_agentops_apm_exporter_endpoint scheme."
        elif probe_ver is None:
            detail = (
                "Official probe env vars are set, but "
                "`huaweicloud-opentelemetry-instrumentation-langchain` is not installed in .venv."
            )
        else:
            detail = (
                f"Official AgentArts OTel probe ready (v{probe_ver}, "
                f"agent_name={settings.agent_name}, resource_id={settings.agent_resource_id}, "
                f"endpoint={endpoint}, token=SET)."
            )
        results.append(
            CheckResult(
                name="agentarts_otel",
                label=CHECK_LABELS["agentarts_otel"],
                mode="live",
                status="OK" if ok else "ERROR",
                detail=detail,
            )
        )
    elif otel_missing:
        results.append(
            CheckResult(
                name="agentarts_otel",
                label=CHECK_LABELS["agentarts_otel"],
                mode="live",
                status="SKIPPED",
                detail=f"Missing env vars: {', '.join(otel_missing)}",
            )
        )
    else:
        raw_headers = (
            settings.otel_exporter_otlp_headers.get_secret_value()
            if settings.otel_exporter_otlp_headers is not None
            else ""
        )
        parsed = parse_otlp_headers(raw_headers)
        ok = settings.otel_exporter_otlp_endpoint.startswith(("http://", "https://")) and bool(
            parsed
        )
        detail = (
            f"OTLP endpoint & headers valid "
            f"({settings.otel_service_name}, keys={sorted(parsed.keys())})."
            if ok
            else (
                "Invalid OTEL_EXPORTER_OTLP_ENDPOINT scheme or "
                "unparseable OTEL_EXPORTER_OTLP_HEADERS."
            )
        )
        results.append(
            CheckResult(
                name="agentarts_otel",
                label=CHECK_LABELS["agentarts_otel"],
                mode="live",
                status="OK" if ok else "ERROR",
                detail=detail,
            )
        )

    # 5. AgentArts KB Workflow API
    kb_missing = settings.missing_agentarts_kb_vars()
    if settings.retriever_backend != "agentarts_kb":
        results.append(
            CheckResult(
                name="agentarts_kb",
                label=CHECK_LABELS["agentarts_kb"],
                mode="live",
                status="OPTIONAL",
                detail="RETRIEVER_BACKEND=local; skipping cloud KB workflow probe.",
            )
        )
    elif kb_missing:
        results.append(
            CheckResult(
                name="agentarts_kb",
                label=CHECK_LABELS["agentarts_kb"],
                mode="live",
                status="SKIPPED",
                detail=f"Missing env vars: {', '.join(kb_missing)}",
            )
        )
    else:
        if not settings.agentarts_kb_endpoint.startswith(("http://", "https://")):
            results.append(
                CheckResult(
                    name="agentarts_kb",
                    label=CHECK_LABELS["agentarts_kb"],
                    mode="live",
                    status="ERROR",
                    detail="AGENTARTS_KB_ENDPOINT must start with http:// or https://",
                )
            )
        else:
            try:
                from agentarts_rag.retrieval.agentarts_kb import AgentArtsKBRetriever

                kb_api_key = (
                    settings.agentarts_kb_api_key.get_secret_value()
                    if settings.agentarts_kb_api_key is not None
                    else ""
                )
                kb_retriever = AgentArtsKBRetriever(
                    endpoint=settings.agentarts_kb_endpoint,
                    api_key=kb_api_key,
                    invoke_mode=settings.agentarts_kb_invoke_mode,
                    input_key=settings.agentarts_kb_input_key,
                    payload_style=settings.agentarts_kb_payload_style,
                    timeout=max(timeout, 25.0),
                )
                hits = kb_retriever.retrieve("LoRA", top_k=2, session_id="connectivity_probe")
                papers = sorted({item.chunk.paper_short for item in hits})
                ok = len(hits) > 0
                results.append(
                    CheckResult(
                        name="agentarts_kb",
                        label=CHECK_LABELS["agentarts_kb"],
                        mode="live",
                        status="OK" if ok else "ERROR",
                        detail=(
                            f"KB workflow probe succeeded (hits={len(hits)}, papers={papers}, "
                            f"payload_style={settings.agentarts_kb_payload_style})."
                            if ok
                            else "KB workflow returned HTTP 200 but 0 parsed segments."
                        ),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    CheckResult(
                        name="agentarts_kb",
                        label=CHECK_LABELS["agentarts_kb"],
                        mode="live",
                        status="ERROR",
                        detail=f"KB workflow probe failed ({type(exc).__name__}): {exc}",
                    )
                )

    return results


def format_results(results: Sequence[CheckResult], *, mode: str) -> str:
    lines = [f"=== Connectivity Check ({mode}) ==="]
    for item in results:
        lines.append(f"[{item.status:10}] {item.label:24} | {item.detail}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify 5-item configuration readiness (defaults to --dry-run, zero cloud cost)."
        )
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Check required environment variables only without making network requests (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Explicitly execute live network checks against configured cloud endpoints.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Return exit code 1 if any required check is MISSING, SKIPPED, or ERROR.",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    active_settings = settings or get_settings()

    if args.live:
        mode = "live"
        results = run_live_checks(active_settings)
    else:
        mode = "dry-run"
        results = run_dry_run_checks(active_settings)

    print(format_results(results, mode=mode))

    has_issues = any(r.status in {"MISSING", "SKIPPED", "ERROR"} for r in results)
    if args.strict and has_issues:
        return 1
    if args.live and any(r.status == "ERROR" for r in results):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
