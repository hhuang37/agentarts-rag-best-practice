"""Offline unit, concurrency, and static security tests for AgentArts Runtime hosting."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.testclient import TestClient

from agentarts_rag.config import Settings
from agentarts_rag.runtime.server import create_runtime_app, resolve_bind_config

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeWorkflow:
    """Deterministic test double recording `invoke(...)` kwargs."""

    def __init__(self, *, delay_seconds: float = 0.0) -> None:
        self.delay_seconds = delay_seconds
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.started_event = threading.Event()
        self.release_event = threading.Event()

    def invoke(
        self,
        query: str,
        *,
        actor_id: str = "default",
        session_id: str = "default",
        thread_id: str = "default",
        enable_rerank: bool = True,
        skip_save_memory: bool = False,
        lang: str | None = None,
        llm_model: str | None = None,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.calls.append(
                {
                    "query": query,
                    "actor_id": actor_id,
                    "session_id": session_id,
                    "thread_id": thread_id,
                    "enable_rerank": enable_rerank,
                    "skip_save_memory": skip_save_memory,
                    "lang": lang,
                    "llm_model": llm_model,
                    "reasoning_effort": reasoning_effort,
                }
            )
        self.started_event.set()
        if self.delay_seconds > 0:
            self.release_event.wait(timeout=self.delay_seconds)
        answer = f"Grounded answer for: {query} [LoRA, KB]"
        return {
            "answer": answer,
            "evidence_status": "sufficient",
            "evidence_reason": "Top-1 paper excerpt directly covers the query mechanism.",
            "citations": [
                {
                    "chunk_id": "lora_2021_kb_01",
                    "doc_id": "lora_2021",
                    "paper_short": "LoRA",
                    "page": 1,
                    "section": "4 Method",
                    "citation": "[LoRA, KB]",
                    "score": 0.91,
                    "text": "LoRA merges BA into W0 so deployed inference adds zero latency.",
                    "snippet": "LoRA merges BA into W0 so deployed inference adds zero latency.",
                    "char_count": 63,
                    "document_name": "lora_2021.pdf",
                    "title": "LoRA: Low-Rank Adaptation of Large Language Models",
                    "arxiv_id": "2106.09685",
                    "rank": 1,
                    "source_type": "agentarts_kb",
                    "has_explicit_page": False,
                }
            ],
            "recalled_memories": [{"memory_id": "m1", "content": "pref"}],
            "trace_id": "0123456789abcdef0123456789abcdef",
            "actor_id": actor_id,
            "session_id": session_id,
            "llm_model": llm_model or "MiniMax-M3.1-Flash",
            "reasoning_effort": reasoning_effort or "",
            "reasoning_chars": 666 if reasoning_effort == "high" else 280,
            "node_timings": {
                "recall_memory": 1.2,
                "retrieve": 12.5,
                "rerank": 0.1,
                "grade_evidence": 8.0,
                "generate_with_citations": 15.0,
                "save_memory": 2.0,
            },
        }


def _cloud_settings() -> Settings:
    return Settings(
        _env_file=None,
        rag_offline_mode=False,
        retriever_backend="agentarts_kb",
        rerank_mode="agentarts_builtin",
        memory_backend="agentarts",
        enable_rerank=True,
    )


def test_ping_is_healthy_and_does_not_trigger_lazy_workflow_init() -> None:
    factory_called = 0

    def _factory(_settings: Settings) -> _FakeWorkflow:
        nonlocal factory_called
        factory_called += 1
        return _FakeWorkflow()

    runtime_app = create_runtime_app(
        workflow_factory=_factory,
        settings=_cloud_settings(),
    )
    with TestClient(runtime_app) as client:
        resp = client.get("/ping")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "Healthy"
    assert isinstance(body["time_of_last_update"], int)
    assert factory_called == 0


@pytest.mark.parametrize("field_name", ["query", "message", "input", "prompt"])
def test_invocations_accepts_all_query_aliases_and_returns_standard_schema(
    field_name: str,
) -> None:
    fake_wf = _FakeWorkflow()
    runtime_app = create_runtime_app(workflow=fake_wf, settings=_cloud_settings())

    with TestClient(runtime_app) as client:
        resp = client.post(
            "/invocations",
            json={field_name: f"What is LoRA via {field_name}?"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"] == f"Grounded answer for: What is LoRA via {field_name}? [LoRA, KB]"
    assert data["response"] == data["answer"]
    assert data["evidence_status"] == "sufficient"
    assert data["evidence_reason"] == "Top-1 paper excerpt directly covers the query mechanism."
    assert len(data["citations"]) == 1
    assert data["citations"][0]["paper_short"] == "LoRA"
    assert data["recalled_memories_count"] == 1
    assert data["trace_id"] == "0123456789abcdef0123456789abcdef"
    assert data["actor_id"] == "default_user"
    assert data["retriever_backend"] == "agentarts_kb"
    assert data["rerank_mode"] == "agentarts_builtin"
    assert isinstance(data["node_timings"], dict)
    assert "retrieve" in data["node_timings"]

    # Auto-generated UUID session_id and default thread_<session_id>
    parsed_uuid = uuid.UUID(data["session_id"])
    assert str(parsed_uuid) == data["session_id"]
    assert len(fake_wf.calls) == 1
    assert fake_wf.calls[0]["thread_id"] == f"thread_{data['session_id']}"
    assert fake_wf.calls[0]["actor_id"] == "default_user"
    assert fake_wf.calls[0]["enable_rerank"] is True
    assert fake_wf.calls[0]["skip_save_memory"] is False


def test_invocations_session_id_priority_and_parameter_overrides() -> None:
    fake_wf = _FakeWorkflow()
    runtime_app = create_runtime_app(workflow=fake_wf, settings=_cloud_settings())

    with TestClient(runtime_app) as client:
        # 1. Header session_id used when payload omits session_id
        resp_header = client.post(
            "/invocations",
            headers={"x-hw-agentarts-session-id": "hdr-session-01"},
            json={
                "query": "Explain ReAct",
                "actor_id": "researcher_alex",
                "enable_rerank": False,
                "skip_save_memory": True,
            },
        )
        assert resp_header.status_code == 200
        body_hdr = resp_header.json()
        assert body_hdr["session_id"] == "hdr-session-01"
        assert body_hdr["actor_id"] == "researcher_alex"
        assert resp_header.headers.get("x-hw-agentarts-session-id") == "hdr-session-01"

        # 2. Official header session_id takes precedence over payload session_id
        resp_payload = client.post(
            "/invocations",
            headers={"x-hw-agentarts-session-id": "hdr-session-02"},
            json={
                "query": "Explain RAG",
                "session_id": "payload-session-99",
                "thread_id": "custom-thread-99",
            },
        )
        assert resp_payload.status_code == 200
        body_payload = resp_payload.json()
        assert body_payload["session_id"] == "hdr-session-02"

    assert fake_wf.calls[0]["session_id"] == "hdr-session-01"
    assert fake_wf.calls[0]["thread_id"] == "thread_hdr-session-01"
    assert fake_wf.calls[0]["enable_rerank"] is False
    assert fake_wf.calls[0]["skip_save_memory"] is True

    assert fake_wf.calls[1]["session_id"] == "hdr-session-02"
    assert fake_wf.calls[1]["thread_id"] == "custom-thread-99"
    assert fake_wf.calls[1]["enable_rerank"] is True
    assert fake_wf.calls[1]["skip_save_memory"] is False


@pytest.mark.parametrize("field_name", ["query", "message", "input", "prompt"])
def test_invocations_accepts_nested_inputs_envelope(field_name: str) -> None:
    fake_wf = _FakeWorkflow()
    runtime_app = create_runtime_app(workflow=fake_wf, settings=_cloud_settings())

    with TestClient(runtime_app) as client:
        resp = client.post(
            "/invocations",
            json={"inputs": {field_name: f"Nested {field_name}?"}},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"] == f"Grounded answer for: Nested {field_name}? [LoRA, KB]"
    assert fake_wf.calls[0]["query"] == f"Nested {field_name}?"
    assert fake_wf.calls[0]["actor_id"] == "default_user"


def test_inputs_actor_and_session_fallbacks_and_precedence() -> None:
    fake_wf = _FakeWorkflow()
    runtime_app = create_runtime_app(workflow=fake_wf, settings=_cloud_settings())

    with TestClient(runtime_app) as client:
        # Official headers beat both top-level and nested values.
        resp_header = client.post(
            "/invocations",
            headers={
                "x-hw-agentarts-session-id": "hdr-session",
                "X-HW-AgentGateway-User-Id": "hdr-user",
            },
            json={
                "query": "top query",
                "actor_id": "top-actor",
                "session_id": "top-session",
                "inputs": {
                    "query": "nested query",
                    "actor_id": "nested-actor",
                    "session_id": "nested-session",
                },
            },
        )
        # Without headers, top-level beats nested.
        resp_top = client.post(
            "/invocations",
            json={
                "query": "top query",
                "actor_id": "top-actor",
                "session_id": "top-session",
                "inputs": {
                    "query": "nested query",
                    "actor_id": "nested-actor",
                    "session_id": "nested-session",
                },
            },
        )
        # Nested values are used as fallback when top-level/header are absent.
        resp_nested = client.post(
            "/invocations",
            json={
                "inputs": {
                    "query": "nested query",
                    "actor_id": "nested-actor",
                    "session_id": "nested-session",
                },
            },
        )

    for response in (resp_header, resp_top):
        assert response.status_code == 200
        assert response.json()["answer"] == "Grounded answer for: top query [LoRA, KB]"
    assert resp_nested.status_code == 200
    assert resp_nested.json()["answer"] == "Grounded answer for: nested query [LoRA, KB]"

    assert fake_wf.calls[0]["actor_id"] == "hdr-user"
    assert fake_wf.calls[0]["session_id"] == "hdr-session"
    assert fake_wf.calls[0]["thread_id"] == "thread_hdr-session"

    assert fake_wf.calls[1]["actor_id"] == "top-actor"
    assert fake_wf.calls[1]["session_id"] == "top-session"
    assert fake_wf.calls[1]["thread_id"] == "thread_top-session"

    assert fake_wf.calls[2]["query"] == "nested query"
    assert fake_wf.calls[2]["actor_id"] == "nested-actor"
    assert fake_wf.calls[2]["session_id"] == "nested-session"
    assert fake_wf.calls[2]["thread_id"] == "thread_nested-session"


@pytest.mark.parametrize(
    "headers,payload,expected_field",
    [
        ({}, {"query": "ok", "actor_id": "a" * 65}, "actor_id"),
        ({}, {"query": "ok", "session_id": "s" * 65}, "session_id"),
        ({}, {"query": "ok", "inputs": {"query": "ok", "actor_id": "a" * 65}}, "actor_id"),
        ({}, {"query": "ok", "inputs": {"query": "ok", "session_id": "s" * 65}}, "session_id"),
        ({"x-hw-agentarts-session-id": "s" * 65}, {"query": "ok"}, "session_id"),
        ({"X-HW-AgentGateway-User-Id": "u" * 65}, {"query": "ok"}, "actor_id"),
    ],
)
def test_identifier_over_64_returns_structured_400(
    headers: dict[str, str],
    payload: dict[str, Any],
    expected_field: str,
) -> None:
    fake_wf = _FakeWorkflow()
    runtime_app = create_runtime_app(workflow=fake_wf, settings=_cloud_settings())

    with TestClient(runtime_app) as client:
        resp = client.post(
            "/invocations",
            headers=headers or None,
            json=payload,
        )

    assert resp.status_code == 400
    body = resp.json()
    assert body["error"] == "invalid_parameter"
    assert expected_field in body["message"]
    assert "64" in body["message"]
    assert fake_wf.calls == []


def test_identifier_length_64_is_accepted() -> None:
    fake_wf = _FakeWorkflow()
    runtime_app = create_runtime_app(workflow=fake_wf, settings=_cloud_settings())

    with TestClient(runtime_app) as client:
        resp = client.post(
            "/invocations",
            json={"query": "boundary", "actor_id": "a" * 64, "session_id": "s" * 64},
        )

    assert resp.status_code == 200
    assert fake_wf.calls[0]["actor_id"] == "a" * 64
    assert fake_wf.calls[0]["session_id"] == "s" * 64


@pytest.mark.parametrize(
    "bad_payload,expected_error",
    [
        ({}, "missing_query"),
        ({"query": ""}, "missing_query"),
        ({"query": "   \t\n  "}, "missing_query"),
        ({"message": ""}, "missing_query"),
        (["not", "a", "dict"], "invalid_payload"),
        ({"query": "ok", "enable_rerank": "not-a-bool"}, "invalid_parameter"),
        ({"query": "ok", "skip_save_memory": 123}, "invalid_parameter"),
        ({"query": "ok", "lang": "fr"}, "invalid_parameter"),
        ({"query": "ok", "lang": 123}, "invalid_parameter"),
        ({"query": "ok", "inputs": {"lang": "english"}}, "invalid_parameter"),
        ({"query": "ok", "llm_model": "MiniMax-M2.7"}, "invalid_parameter"),
        ({"query": "ok", "llm_model": "gpt-5"}, "invalid_parameter"),
        ({"query": "ok", "llm_model": 123}, "invalid_parameter"),
        ({"query": "ok", "inputs": {"llm_model": "MiniMax-M2.7"}}, "invalid_parameter"),
        ({"query": "ok", "reasoning_effort": "none"}, "invalid_parameter"),
        ({"query": "ok", "reasoning_effort": "disabled"}, "invalid_parameter"),
        ({"query": "ok", "reasoning_effort": "off"}, "invalid_parameter"),
        ({"query": "ok", "reasoning_effort": 42}, "invalid_parameter"),
        ({"query": "ok", "inputs": {"reasoning_effort": "none"}}, "invalid_parameter"),
        ({"query": "ok", "inputs": "not-an-object"}, "invalid_parameter"),
        ({"inputs": ["not", "an", "object"]}, "invalid_parameter"),
    ],
)
def test_invocations_returns_structured_400_on_invalid_input(
    bad_payload: Any,
    expected_error: str,
) -> None:
    fake_wf = _FakeWorkflow()
    runtime_app = create_runtime_app(workflow=fake_wf, settings=_cloud_settings())

    with TestClient(runtime_app) as client:
        resp = client.post("/invocations", json=bad_payload)

    assert resp.status_code == 400
    body = resp.json()
    assert body["error"] == expected_error
    assert "message" in body
    assert len(fake_wf.calls) == 0


def test_invocations_optional_lang_resolution_and_response_lang() -> None:
    fake_wf = _FakeWorkflow()
    runtime_app = create_runtime_app(workflow=fake_wf, settings=_cloud_settings())

    with TestClient(runtime_app) as client:
        # Explicit top-level lang, case-insensitive and trimmed.
        resp_top = client.post(
            "/invocations",
            json={"query": "Explain self-attention", "lang": " EN "},
        )
        # Nested inputs.lang fallback.
        resp_nested = client.post(
            "/invocations",
            json={"inputs": {"query": "Explain LoRA", "lang": "zh"}},
        )
        # Null / blank lang means auto-detect based on the query.
        resp_null_en = client.post(
            "/invocations",
            json={"query": "Explain RAG", "lang": None},
        )
        resp_blank_zh = client.post(
            "/invocations",
            json={"query": "解释 RAG 和 LoRA 的区别", "lang": "   "},
        )
        # Nested invalid value still rejected.
        resp_bad_nested = client.post(
            "/invocations",
            json={"query": "ok", "inputs": {"lang": "jp"}},
        )

    assert resp_top.status_code == 200
    assert resp_top.json()["response_lang"] == "en"
    assert resp_top.json()["answer"] == "Grounded answer for: Explain self-attention [LoRA, KB]"
    assert fake_wf.calls[0]["lang"] == "en"

    assert resp_nested.status_code == 200
    assert resp_nested.json()["response_lang"] == "zh"
    assert fake_wf.calls[1]["lang"] == "zh"

    assert resp_null_en.status_code == 200
    assert resp_null_en.json()["response_lang"] == "en"
    assert fake_wf.calls[2]["lang"] is None

    assert resp_blank_zh.status_code == 200
    assert resp_blank_zh.json()["response_lang"] == "zh"
    assert fake_wf.calls[3]["lang"] is None

    assert resp_bad_nested.status_code == 400
    body = resp_bad_nested.json()
    assert body["error"] == "invalid_parameter"
    assert "`lang`" in body["message"]


def test_lazy_singleton_workflow_is_thread_safe() -> None:
    init_count = 0
    init_lock = threading.Lock()
    shared_wf = _FakeWorkflow()

    def _slow_factory(_settings: Settings) -> _FakeWorkflow:
        nonlocal init_count
        time.sleep(0.05)
        with init_lock:
            init_count += 1
        return shared_wf

    runtime_app = create_runtime_app(
        workflow_factory=_slow_factory,
        settings=_cloud_settings(),
    )

    async def _run_concurrent() -> list[httpx.Response]:
        transport = httpx.ASGITransport(app=runtime_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            tasks = [
                client.post("/invocations", json={"query": f"Q{i}"})
                for i in range(4)
            ]
            return list(await asyncio.gather(*tasks))

    responses = asyncio.run(_run_concurrent())
    assert all(r.status_code == 200 for r in responses)
    assert init_count == 1
    assert len(shared_wf.calls) == 4


def test_ping_never_blocks_while_invocation_runs_in_worker_thread() -> None:
    blocking_wf = _FakeWorkflow(delay_seconds=3.0)
    runtime_app = create_runtime_app(workflow=blocking_wf, settings=_cloud_settings())

    async def _run_ping_during_invocation() -> tuple[httpx.Response, httpx.Response, float]:
        transport = httpx.ASGITransport(app=runtime_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            invoke_task = asyncio.create_task(
                client.post("/invocations", json={"query": "Slow blocking invoke"})
            )
            # Wait until worker thread is inside blocking workflow.invoke()
            for _ in range(100):
                if blocking_wf.started_event.is_set():
                    break
                await asyncio.sleep(0.01)
            assert blocking_wf.started_event.is_set()

            t0 = time.perf_counter()
            ping_resp = await client.get("/ping")
            ping_elapsed = time.perf_counter() - t0

            blocking_wf.release_event.set()
            invoke_resp = await invoke_task
            return ping_resp, invoke_resp, ping_elapsed

    ping_resp, invoke_resp, ping_elapsed = asyncio.run(_run_ping_during_invocation())
    assert ping_resp.status_code == 200
    assert ping_resp.json()["status"] == "Healthy"
    assert ping_elapsed < 1.0
    assert invoke_resp.status_code == 200


def test_resolve_bind_config_reads_port_and_host_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    assert resolve_bind_config() == ("0.0.0.0", 8080)

    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.setenv("PORT", "9090")
    assert resolve_bind_config() == ("127.0.0.1", 9090)

    monkeypatch.setenv("PORT", "invalid")
    with pytest.raises(ValueError, match="Invalid PORT"):
        resolve_bind_config()


def test_cloud_mode_imports_require_no_fastembed_or_qdrant() -> None:
    """Verify cloud-mode server & workflow build cleanly when local-only packages are absent."""
    probe_code = """
import sys
BLOCKED = {"fastembed", "onnxruntime", "qdrant_client", "rank_bm25", "pymupdf", "fitz"}
class _Blocker:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"Blocked local-only package: {fullname}")
        return None
sys.meta_path.insert(0, _Blocker())

import app
from agentarts_rag.config import Settings
from agentarts_rag.runtime.server import build_runtime_workflow

cfg = Settings(
    _env_file=None,
    rag_offline_mode=False,
    retriever_backend="agentarts_kb",
    rerank_mode="agentarts_builtin",
    memory_backend="agentarts",
    llm_base_url="https://api.example.com/v1",
    llm_api_key="dummy-llm-key",
    llm_model="dummy-model",
    agentarts_kb_endpoint="https://kb.example.com/runtimes/kb/invocations",
    agentarts_kb_api_key="dummy-kb-key",
    agentarts_memory_space_id="dummy-space",
    agentarts_memory_api_key="dummy-mem-key",
)
wf = build_runtime_workflow(cfg)
assert type(wf.retriever).__name__ == "AgentArtsKBRetriever"
assert type(wf.reranker).__name__ == "NoOpReranker"
assert type(wf.memory_client).__name__ == "AgentArtsMemoryClient"
loaded = [m for m in sys.modules if m.split(".")[0] in BLOCKED]
assert not loaded, f"Unexpected local-only modules loaded: {loaded}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Cloud import isolation failed:\n{proc.stderr}\n{proc.stdout}"


def test_cold_start_without_preseeded_settings_does_not_deadlock() -> None:
    """Regression: settings=None must not deadlock `RuntimeWorkflowHolder.get_workflow()`.

    Runs in a child process with a hard timeout so a deadlock regression fails fast
    instead of hanging the pytest suite forever.
    """
    probe_code = r"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))

from starlette.testclient import TestClient

from agentarts_rag.config import Settings
from agentarts_rag.runtime.server import RuntimeWorkflowHolder, create_runtime_app


class _Workflow:
    def __init__(self) -> None:
        self.calls = []

    def invoke(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return {
            "answer": f"cold:{query}",
            "citations": [],
            "recalled_memories": [],
            "trace_id": "0" * 32,
            "evidence_status": "sufficient",
            "node_timings": {},
        }


def _settings_factory() -> Settings:
    return Settings(
        _env_file=None,
        rag_offline_mode=False,
        retriever_backend="agentarts_kb",
        rerank_mode="agentarts_builtin",
        memory_backend="agentarts",
    )


holder_direct = RuntimeWorkflowHolder(
    workflow_factory=lambda cfg: _Workflow(),
    settings_factory=_settings_factory,
)
assert holder_direct._settings is None
assert holder_direct.get_workflow() is not None

holder_http = RuntimeWorkflowHolder(
    workflow_factory=lambda cfg: _Workflow(),
    settings_factory=_settings_factory,
)
assert holder_http._settings is None

wf = _Workflow()
app = create_runtime_app(
    workflow_factory=lambda cfg: wf,
    settings_factory=_settings_factory,
)
assert app.state.workflow_holder._settings is None
with TestClient(app) as client:
    resp = client.post("/invocations", json={"query": "cold start without settings"})
assert resp.status_code == 200, resp.text
data = resp.json()
assert data["answer"] == "cold:cold start without settings"
assert len(wf.calls) == 1
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"Cold-start /invocations deadlocked (timeout): {exc}")

    assert proc.returncode == 0, (
        f"Cold-start probe failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_static_security_checks_on_dockerignore_and_dockerfile() -> None:
    dockerignore_path = REPO_ROOT / ".dockerignore"
    dockerfile_path = REPO_ROOT / "Dockerfile"
    entrypoint_path = REPO_ROOT / "scripts" / "runtime_entrypoint.sh"
    build_script_path = REPO_ROOT / "scripts" / "build_runtime_image.ps1"
    deploy_doc_path = REPO_ROOT / "docs" / "runtime-deployment.md"

    for required_file in (
        dockerignore_path,
        dockerfile_path,
        entrypoint_path,
        build_script_path,
        deploy_doc_path,
    ):
        assert required_file.is_file(), f"Missing required deployment artifact: {required_file}"

    # 1. Strict .dockerignore entries
    ignore_lines = {
        line.strip()
        for line in dockerignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    required_ignores = {
        ".env",
        ".env.*",
        "**/.env",
        "**/.env.*",
        "各种API-KEY/",
        "**/各种API-KEY/",
        "*apiKey*.json",
        "**/*apiKey*.json",
        "credentials.csv",
        "**/credentials.csv",
        ".venv/",
        "data/raw/",
        "data/index/",
        "evals/runs/",
        "tests/",
        "*.whl",
        ".git/",
        "__pycache__/",
        "**/__pycache__/",
        ".pytest_cache/",
        ".ruff_cache/",
    }
    missing_ignores = required_ignores - ignore_lines
    assert not missing_ignores, f".dockerignore missing required patterns: {missing_ignores}"

    # 2. Slim cloud-first Dockerfile checks
    dockerfile_text = dockerfile_path.read_text(encoding="utf-8")
    dockerfile_active_lines = [
        line.strip()
        for line in dockerfile_text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    active_joined = "\n".join(dockerfile_active_lines)

    assert "agentarts-sdk" in active_joined
    assert "langchain-openai" in active_joined
    assert "RETRIEVER_BACKEND=agentarts_kb" in active_joined
    assert "RERANK_MODE=agentarts_builtin" in active_joined
    assert "MEMORY_BACKEND=agentarts" in active_joined
    assert "PORT=8080" in active_joined
    assert "PYTHONUNBUFFERED=1" in active_joined
    assert "EXPOSE 8080" in active_joined
    assert "runtime_entrypoint.sh" in active_joined

    # Single dependency resolver pass with pinned OTel stack + build-time probe check
    assert active_joined.count("pip install --no-cache-dir ${PIP_EXTRA} \\") == 1
    assert "opentelemetry-api==1.39.1" in active_joined
    assert "opentelemetry-sdk==1.39.1" in active_joined
    assert "opentelemetry-exporter-otlp-proto-http==1.39.1" in active_joined
    assert "opentelemetry-instrumentation==0.60b1" in active_joined
    assert "opentelemetry-api>=1.27.0" not in active_joined
    assert "opentelemetry-sdk>=1.27.0" not in active_joined
    assert "command -v opentelemetry-instrument" in active_joined

    # Must NEVER install heavy local-only packages or copy entire repo / secrets
    lower_active = active_joined.lower()
    assert "fastembed" not in lower_active
    assert "onnxruntime" not in lower_active
    assert "qdrant-client" not in lower_active
    assert "copy . ." not in lower_active
    assert "各种api-key" not in lower_active
    assert "copy .env" not in lower_active

    # 3. Entrypoint script must use pure LF line endings and auto-switch OTel probe
    entrypoint_bytes = entrypoint_path.read_bytes()
    assert b"\r" not in entrypoint_bytes, "scripts/runtime_entrypoint.sh must use LF line endings"
    entrypoint_text = entrypoint_bytes.decode("utf-8")
    assert "agentarts_agentops_otel_agent_apm_enable" in entrypoint_text
    assert "opentelemetry-instrument python app.py" in entrypoint_text
    assert "exec python app.py" in entrypoint_text
    assert "tr -d '\\r'" in entrypoint_text
    assert "sed 's/^[[:space:]]*//; s/[[:space:]]*$//'" in entrypoint_text
    assert not entrypoint_bytes.startswith(b"\xef\xbb\xbf"), "entrypoint must not have UTF-8 BOM"

    # 4. PowerShell non-OCI ARM64 build helper checks
    build_ps1 = build_script_path.read_text(encoding="utf-8")
    assert "linux/arm64" in build_ps1
    assert "--provenance=false" in build_ps1
    assert "--sbom=false" in build_ps1
    assert "BUILDKIT_USE_OCI_MEDIA_TYPES" in build_ps1
    assert "type=registry,oci-mediatypes=false" in build_ps1
    assert "$buildArgs.Add('--output')" in build_ps1
    assert "$buildArgs.Add('--push')" not in build_ps1
    assert "docker-container" in build_ps1
    assert "-ne 'docker-container'" in build_ps1

    # 5. Deployment doc must include all 4 mandatory console settings + non-OCI checks + envelopes
    deploy_doc = deploy_doc_path.read_text(encoding="utf-8")
    for required_heading in ("前缀配置", "公网访问", "开启观测", "API Key 认证"):
        assert required_heading in deploy_doc
    assert "type=registry,oci-mediatypes=false" in deploy_doc
    assert "application/vnd.docker.distribution.manifest.v2+json" in deploy_doc
    assert "docker-container" in deploy_doc
    assert '"inputs"' in deploy_doc


def test_invocations_llm_model_and_reasoning_effort_overrides_and_defaults() -> None:
    fake_wf = _FakeWorkflow()
    runtime_app = create_runtime_app(workflow=fake_wf, settings=_cloud_settings())

    with TestClient(runtime_app) as client:
        # 1. Explicit top-level model & effort (case-insensitive normalization)
        resp_top = client.post(
            "/invocations",
            json={
                "query": "Compare RAG and LoRA",
                "llm_model": "  minimax-m4  ",
                "reasoning_effort": " HIGH ",
            },
        )
        # 2. Nested inputs fallback
        resp_nested = client.post(
            "/invocations",
            json={
                "inputs": {
                    "query": "Explain Attention",
                    "llm_model": "MiniMax-M3.1-Flash",
                    "reasoning_effort": "low",
                }
            },
        )
        # 3. Omitted / null / blank falls back cleanly without error
        resp_omitted = client.post(
            "/invocations",
            json={
                "query": "Explain ReAct",
                "llm_model": None,
                "reasoning_effort": "   ",
            },
        )

    assert resp_top.status_code == 200
    body_top = resp_top.json()
    assert body_top["llm_model"] == "MiniMax-M4"
    assert body_top["reasoning_effort"] == "high"
    assert body_top["reasoning_chars"] == 666
    assert fake_wf.calls[0]["llm_model"] == "MiniMax-M4"
    assert fake_wf.calls[0]["reasoning_effort"] == "high"

    assert resp_nested.status_code == 200
    body_nested = resp_nested.json()
    assert body_nested["llm_model"] == "MiniMax-M3.1-Flash"
    assert body_nested["reasoning_effort"] == "low"
    assert body_nested["reasoning_chars"] == 280
    assert fake_wf.calls[1]["llm_model"] == "MiniMax-M3.1-Flash"
    assert fake_wf.calls[1]["reasoning_effort"] == "low"

    assert resp_omitted.status_code == 200
    body_omitted = resp_omitted.json()
    assert body_omitted["llm_model"] == "MiniMax-M3.1-Flash"
    assert body_omitted["reasoning_effort"] == ""
    assert fake_wf.calls[2]["llm_model"] is None
    assert fake_wf.calls[2]["reasoning_effort"] is None


def test_invocations_passes_evidence_reason_and_enriched_citations_end_to_end() -> None:
    from agentarts_rag.graph.workflow import RagWorkflow
    from agentarts_rag.ingest.models import Chunk, RetrievedChunk
    from agentarts_rag.llm.client import DeterministicMockLLMClient
    from agentarts_rag.memory.base import InMemoryMockMemoryClient

    class _StaticKBRetriever:
        def index(self, chunks: Any) -> None:
            _ = chunks

        def retrieve(
            self,
            query: str,
            top_k: int = 12,
            filters: dict[str, Any] | None = None,
        ) -> list[RetrievedChunk]:
            _ = (query, filters)
            return [
                RetrievedChunk(
                    chunk=Chunk(
                        chunk_id="transformer_2017_kb_01",
                        doc_id="transformer_2017",
                        paper_short="Attention Is All You Need",
                        title="Attention Is All You Need",
                        arxiv_id="1706.03762",
                        page=1,
                        section="<E(1)",
                        chunk_index=1,
                        text=(
                            "Self-attention connects all positions with O(1) path length "
                            "and ef\ufb01cient parallel computation across sequence tokens."
                        ),
                        source_type="agentarts_kb",
                        citation_label="[Attention Is All You Need, KB]",
                    ),
                    score=0.93,
                    rank=1,
                    retriever_name="agentarts_kb",
                    metadata={
                        "document_name": "transformer_2017.pdf",
                        "has_explicit_page": False,
                    },
                )
            ][:top_k]

    workflow = RagWorkflow(
        retriever=_StaticKBRetriever(),
        memory_client=InMemoryMockMemoryClient(),
        llm_client=DeterministicMockLLMClient(),
        coarse_top_k=4,
        final_top_n=2,
    )
    runtime_app = create_runtime_app(workflow=workflow, settings=_cloud_settings())

    with TestClient(runtime_app) as client:
        # 1. Normal grounded answer passes through evidence_reason and full citation schema
        resp_ok = client.post(
            "/invocations",
            json={
                "query": "How does self-attention achieve parallel computation?",
                "skip_save_memory": True,
            },
        )
        # 2. Safe refusal also passes through evidence_reason cleanly
        resp_refuse = client.post(
            "/invocations",
            json={
                "query": "What is the 2026 pricing for GPT-5 and DeepSeek-R1?",
                "skip_save_memory": True,
            },
        )

    assert resp_ok.status_code == 200
    ok_body = resp_ok.json()
    assert ok_body["evidence_status"] == "sufficient"
    assert isinstance(ok_body["evidence_reason"], str) and ok_body["evidence_reason"]
    assert "Traceback" not in ok_body["evidence_reason"]
    assert len(ok_body["citations"]) == 1
    cit = ok_body["citations"][0]
    assert cit["section"] == ""
    assert "efficient" in cit["text"]
    assert cit["snippet"] == cit["text"]
    assert cit["char_count"] == len(cit["text"])
    assert cit["document_name"] == "transformer_2017.pdf"
    assert cit["title"] == "Attention Is All You Need"
    assert cit["arxiv_id"] == "1706.03762"
    assert cit["rank"] == 1
    assert cit["citation"] == "[Attention Is All You Need, KB #1]"
    assert cit["source_type"] == "agentarts_kb"
    assert cit["has_explicit_page"] is False
    assert cit["used_in_answer"] is True
    assert cit["mention_count"] >= 1

    assert resp_refuse.status_code == 200
    refuse_body = resp_refuse.json()
    assert refuse_body["evidence_status"] == "insufficient"
    assert isinstance(refuse_body["evidence_reason"], str) and refuse_body["evidence_reason"]
    assert "Traceback" not in refuse_body["evidence_reason"]
    assert refuse_body["citations"] == []
