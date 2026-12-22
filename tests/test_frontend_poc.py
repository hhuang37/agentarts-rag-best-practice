"""Offline tests for the lightweight three-column RAG frontend PoC and BFF.

No test touches the public internet or real cloud services: the Runtime upstream
is a local stub server, and the cloud probe script is never executed here.
"""

from __future__ import annotations

import base64
import contextlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = REPO_ROOT / "frontend_poc"
BOOTSTRAP_PATH = FRONTEND_DIR / "bootstrap"

FAKE_API_KEY = "fake-runtime-key-9f8e7d6c"
UNIFIED_KEYS = {
    "ok",
    "answer",
    "citations",
    "evidence_status",
    "trace_id",
    "session_id",
    "actor_id",
    "retriever_backend",
    "rerank_mode",
    "node_timings",
    "memory_hits",
    "upstream_latency_ms",
    "mode",
    "fallback",
}
FIVE_ACTS: list[tuple[str, str, str, str, int, str]] = [
    (
        "act1",
        "researcher_alex",
        "alex_session_act1",
        "Attention 机制是怎么解决循环网络长距离依赖问题的？",
        0,
        "sufficient",
    ),
    (
        "act2",
        "researcher_alex",
        "alex_session_act2",
        "企业想让大模型掌握自己的私有知识，从论文角度看 RAG 和 LoRA 分别解决什么问题？"
        "落地时各有什么优缺点？",
        3,
        "sufficient",
    ),
    (
        "act3",
        "researcher_sam",
        "sam_session_act3",
        "企业想让大模型掌握自己的私有知识，从论文角度看 RAG 和 LoRA 分别解决什么问题？"
        "落地时各有什么优缺点？",
        0,
        "sufficient",
    ),
    (
        "act4",
        "researcher_alex",
        "alex_session_act4",
        "按这 4 篇论文的实验数据，DeepSeek-R1 和 GPT-5 在 2026 年的推理单价与企业微调"
        "报价分别是多少？",
        0,
        "insufficient",
    ),
    (
        "act5",
        "researcher_alex",
        "alex_session_act5",
        "按我的偏好，用「一句话结论 + 3 条要点」总结 RAG、LoRA 和 ReAct 在企业私有知识"
        "智能体里的分工。",
        3,
        "sufficient",
    ),
]


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


server = _load_module("frontend_poc_server_under_test", FRONTEND_DIR / "server.py")
build_fg_zip = _load_module(
    "frontend_poc_build_fg_zip_under_test",
    FRONTEND_DIR / "build_fg_zip.py",
)


@pytest.fixture
def clean_bff_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in (
        "RUNTIME_INVOCATIONS_URL",
        "RUNTIME_API_KEY",
        "DEMO_MOCK_FALLBACK",
        "UPSTREAM_TIMEOUT_SECONDS",
        "HOST",
        "PORT",
        "DEMO_ACCESS_PASSWORD",
        "DEMO_ACCESS_USERNAME",
        "AGENTARTS_MEMORY_SPACE_ID",
        "AGENTARTS_REGION",
        "AGENTARTS_MEMORY_REGION",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@contextlib.contextmanager
def run_bff() -> Any:
    httpd = server.make_server("127.0.0.1", 0)
    port = httpd.server_address[1]
    thread = threading.Thread(
        target=httpd.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _default_runtime_body() -> dict[str, Any]:
    return {
        "answer": "真实代理回答：[RAG, p.10]",
        "response": "真实代理回答：[RAG, p.10]",
        "evidence_status": "sufficient",
        "citations": [
            {
                "doc_id": "rag_2020",
                "paper_short": "RAG",
                "page": 10,
                "citation": "[RAG, p.10]",
                "score": 0.9,
                "text": "stub citation",
            }
        ],
        "recalled_memories_count": 2,
        "trace_id": "a" * 32,
        "actor_id": "researcher_alex",
        "session_id": "proxy_session_01",
        "retriever_backend": "agentarts_kb",
        "rerank_mode": "agentarts_builtin",
        "node_timings": {"recall_memory": 12.5, "retrieve": 30.0},
    }


class _StubUpstream:
    """Tiny local Runtime `/invocations` stub recording requests."""

    def __init__(
        self,
        *,
        status: int = 200,
        body: dict[str, Any] | None = None,
        body_factory: Any = None,
    ) -> None:
        self.status = status
        self.body = body if body is not None else _default_runtime_body()
        self.body_factory = body_factory
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except Exception:  # noqa: BLE001
                    parsed = None
                headers_lower = {k.lower(): v for k, v in self.headers.items()}
                with outer._lock:
                    outer.records.append(
                        {"path": self.path, "headers": headers_lower, "body": parsed}
                    )
                if outer.body_factory is not None:
                    payload = outer.body_factory(headers_lower, parsed)
                else:
                    payload = outer.body
                raw_out = (
                    payload
                    if isinstance(payload, bytes)
                    else json.dumps(payload, ensure_ascii=False).encode("utf-8")
                )
                self.send_response(outer.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_out)))
                self.end_headers()
                self.wfile.write(raw_out)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/invocations"

    def __enter__(self) -> _StubUpstream:
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)


def test_get_root_serves_three_column_index(clean_bff_env: pytest.MonkeyPatch) -> None:
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            resp = client.get("/")
            missing = client.get("/does-not-exist")

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    html = resp.text
    for marker in ('class="sidebar"', 'class="chat-pane"', 'class="inspector"'):
        assert marker in html
    assert "/api/chat" in html
    assert "/healthz" in html
    assert "论文引用证据" in html
    assert "记忆" in html and "Trace" in html
    assert "researcher_alex" in html and "researcher_sam" in html
    assert "http://127.0.0.1:8080" not in html

    assert missing.status_code == 404
    assert missing.json()["error"] == "not_found"


def test_healthz_reports_masked_runtime_and_hides_secrets(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    clean_bff_env.setenv(
        "RUNTIME_INVOCATIONS_URL",
        "http://user:supersecret@127.0.0.1:9123/invocations?token=topsecret",
    )
    clean_bff_env.setenv("RUNTIME_API_KEY", FAKE_API_KEY)
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            live = client.get("/healthz")
            clean_bff_env.delenv("RUNTIME_INVOCATIONS_URL", raising=False)
            clean_bff_env.delenv("RUNTIME_API_KEY", raising=False)
            mock = client.get("/healthz")

    assert live.status_code == 200
    body = live.json()
    assert body["status"] == "ok"
    assert body["configured_mode"] == "auto"
    assert body["mode"] == "live"
    assert body["resolved_mode"] == "live"
    assert body["runtime_url"] == {
        "configured": True,
        "scheme": "http",
        "host": "127.0.0.1:9123",
        "path": "/invocations",
    }
    assert body["runtime_invocations_url_configured"] is True
    assert body["runtime_api_key_configured"] is True
    assert body["demo_mock_fallback"] is False
    assert body["upstream_timeout_seconds"] == 90.0
    assert body["mock_acts"] == ["act1", "act2", "act3", "act4", "act5"]
    for secret in (FAKE_API_KEY, "supersecret", "topsecret", "user:"):
        assert secret not in live.text

    assert mock.status_code == 200
    mock_body = mock.json()
    assert mock_body["mode"] == "mock"
    assert mock_body["resolved_mode"] == "mock"
    assert mock_body["runtime_url"] == {
        "configured": False,
        "scheme": "",
        "host": "",
        "path": "",
    }
    assert mock_body["runtime_invocations_url_configured"] is False
    assert mock_body["runtime_api_key_configured"] is False


def test_mock_mode_returns_five_acts_with_unified_schema(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    clean_bff_env.setenv("RUNTIME_API_KEY", FAKE_API_KEY)
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            for act_id, actor_id, session_id, query, memory_hits, status in FIVE_ACTS:
                resp = client.post(
                    "/api/chat",
                    json={
                        "query": query,
                        "actor_id": actor_id,
                        "session_id": session_id,
                        "mode": "auto",
                    },
                )
                assert resp.status_code == 200, resp.text
                data = resp.json()
                assert UNIFIED_KEYS.issubset(data.keys())
                assert data["ok"] is True
                assert data["act"] == act_id
                assert data["mode"] == "mock"
                assert data["fallback"] is False
                assert data["actor_id"] == actor_id
                assert data["session_id"] == session_id
                assert data["memory_hits"] == memory_hits
                assert data["evidence_status"] == status
                assert isinstance(data["answer"], str) and data["answer"]
                assert isinstance(data["citations"], list) and data["citations"]
                assert isinstance(data["node_timings"], dict) and data["node_timings"]
                assert len(data["trace_id"]) == 32
                assert data["retriever_backend"] == "mock_demo_kb"
                assert isinstance(data["upstream_latency_ms"], (int, float))
                assert data["upstream_latency_ms"] >= 0
                assert FAKE_API_KEY not in resp.text
                if status == "insufficient":
                    assert "拒答" in data["answer"]
                    assert data["citations"][0]["relevance"] == "low"
                else:
                    assert data["citations"][0]["citation"].startswith("[")


def test_mock_mode_forces_mock_even_when_runtime_url_configured(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    with _StubUpstream() as stub:
        clean_bff_env.setenv("RUNTIME_INVOCATIONS_URL", stub.url)
        clean_bff_env.setenv("RUNTIME_API_KEY", FAKE_API_KEY)
        with run_bff() as base:
            with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
                resp = client.post(
                    "/api/chat",
                    json={
                        "query": FIVE_ACTS[1][3],
                        "actor_id": "researcher_alex",
                        "session_id": "mock_forced_01",
                        "mode": "mock",
                    },
                )
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "mock"
        assert data["act"] == "act2"
        assert data["fallback"] is False
        assert stub.records == []


@pytest.mark.parametrize("sam_actor_id", ["researcher_sam", "researcher_sam_clean"])
def test_mock_mode_serves_act3_isolation_for_sam_demo_actors(
    clean_bff_env: pytest.MonkeyPatch,
    sam_actor_id: str,
) -> None:
    """Mock Act 3 isolation data must work for both the legacy and the clean Sam id."""
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            resp = client.post(
                "/api/chat",
                json={
                    "query": FIVE_ACTS[2][3],
                    "actor_id": sam_actor_id,
                    "session_id": f"{sam_actor_id}_session_01",
                    "mode": "auto",
                    "skip_save_memory": True,
                },
            )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["ok"] is True
    assert data["act"] == "act3"
    assert data["actor_id"] == sam_actor_id
    assert data["memory_hits"] == 0
    assert data["memory_note"] == ""


def test_live_mode_without_runtime_url_returns_structured_error(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            live = client.post(
                "/api/chat",
                json={
                    "query": "live mode without url",
                    "actor_id": "researcher_alex",
                    "session_id": "live_no_url",
                    "mode": "live",
                },
            )
            auto = client.post(
                "/api/chat",
                json={
                    "query": "auto mode without url",
                    "actor_id": "researcher_alex",
                    "session_id": "auto_no_url",
                    "mode": "auto",
                },
            )

    assert live.status_code == 502
    body = live.json()
    assert body["ok"] is False
    assert body["error"] == "runtime_not_configured"
    assert body["mode"] == "live"
    assert body["fallback"] is False
    assert "RUNTIME_INVOCATIONS_URL" in body["message"]

    assert auto.status_code == 200
    auto_body = auto.json()
    assert auto_body["mode"] == "mock"
    assert auto_body["session_id"] == "auto_no_url"


def test_proxy_passthrough_headers_envelope_mapping_and_zero_secret_leak(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    with _StubUpstream() as stub:
        clean_bff_env.setenv("RUNTIME_INVOCATIONS_URL", stub.url)
        clean_bff_env.setenv("RUNTIME_API_KEY", FAKE_API_KEY)
        with run_bff() as base:
            with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
                resp = client.post(
                    "/api/chat",
                    json={
                        "query": "真实代理联调问题",
                        "actor_id": "researcher_alex",
                        "session_id": "proxy_session_01",
                        "mode": "auto",
                    },
                )

        assert resp.status_code == 200, resp.text
        assert FAKE_API_KEY not in resp.text
        data = resp.json()
        assert UNIFIED_KEYS.issubset(data.keys())
        assert data["ok"] is True
        assert data["mode"] == "live"
        assert data["fallback"] is False
        assert data["answer"] == "真实代理回答：[RAG, p.10]"
        assert data["evidence_status"] == "sufficient"
        assert data["citations"][0]["doc_id"] == "rag_2020"
        assert data["memory_hits"] == 2
        assert data["trace_id"] == "a" * 32
        assert data["session_id"] == "proxy_session_01"
        assert data["actor_id"] == "researcher_alex"
        assert data["retriever_backend"] == "agentarts_kb"
        assert data["rerank_mode"] == "agentarts_builtin"
        assert data["node_timings"] == {"recall_memory": 12.5, "retrieve": 30.0}
        assert isinstance(data["upstream_latency_ms"], (int, float))
        assert data["upstream_latency_ms"] >= 0

        assert len(stub.records) == 1
        record = stub.records[0]
        assert record["path"] == "/invocations"
        assert record["headers"]["x-hw-agentarts-session-id"] == "proxy_session_01"
        assert record["headers"]["authorization"] == f"Bearer {FAKE_API_KEY}"
        assert record["headers"]["content-type"].startswith("application/json")
        assert record["body"] == {
            "query": "真实代理联调问题",
            "actor_id": "researcher_alex",
            "session_id": "proxy_session_01",
        }


def test_chat_skip_save_memory_passthrough_to_runtime_envelope(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    """True forwards `skip_save_memory` in the Runtime envelope; False/absent/null keep
    the original three-field envelope so existing integrations stay compatible."""
    with _StubUpstream() as stub:
        clean_bff_env.setenv("RUNTIME_INVOCATIONS_URL", stub.url)
        clean_bff_env.setenv("RUNTIME_API_KEY", FAKE_API_KEY)
        with run_bff() as base:
            with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
                skip_true = client.post(
                    "/api/chat",
                    json={
                        "query": "Sam 隔离演示问题",
                        "actor_id": "researcher_sam_clean",
                        "session_id": "sam_skip_01",
                        "mode": "live",
                        "skip_save_memory": True,
                    },
                )
                skip_absent = client.post(
                    "/api/chat",
                    json={
                        "query": "Alex 默认记忆问题",
                        "actor_id": "researcher_alex",
                        "session_id": "alex_default_01",
                        "mode": "live",
                    },
                )
                skip_false = client.post(
                    "/api/chat",
                    json={
                        "query": "Alex 显式 false 问题",
                        "actor_id": "researcher_alex",
                        "session_id": "alex_false_01",
                        "mode": "live",
                        "skip_save_memory": False,
                    },
                )
                skip_null = client.post(
                    "/api/chat",
                    json={
                        "query": "Alex 显式 null 问题",
                        "actor_id": "researcher_alex",
                        "session_id": "alex_null_01",
                        "mode": "live",
                        "skip_save_memory": None,
                    },
                )

        for resp in (skip_true, skip_absent, skip_false, skip_null):
            assert resp.status_code == 200, resp.text
            assert resp.json()["ok"] is True
            assert resp.json()["mode"] == "live"

        assert len(stub.records) == 4
        assert stub.records[0]["body"] == {
            "query": "Sam 隔离演示问题",
            "actor_id": "researcher_sam_clean",
            "session_id": "sam_skip_01",
            "skip_save_memory": True,
        }
        assert stub.records[1]["body"] == {
            "query": "Alex 默认记忆问题",
            "actor_id": "researcher_alex",
            "session_id": "alex_default_01",
        }
        assert stub.records[2]["body"] == {
            "query": "Alex 显式 false 问题",
            "actor_id": "researcher_alex",
            "session_id": "alex_false_01",
        }
        assert stub.records[3]["body"] == {
            "query": "Alex 显式 null 问题",
            "actor_id": "researcher_alex",
            "session_id": "alex_null_01",
        }


def test_proxy_redacts_secret_even_if_upstream_echoes_it(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    def _factory(headers: dict[str, str], _parsed: Any) -> dict[str, Any]:
        body = _default_runtime_body()
        body["answer"] = f"echo authorization={headers.get('authorization', '')}"
        return body

    with _StubUpstream(body_factory=_factory) as stub:
        clean_bff_env.setenv("RUNTIME_INVOCATIONS_URL", stub.url)
        clean_bff_env.setenv("RUNTIME_API_KEY", FAKE_API_KEY)
        with run_bff() as base:
            with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
                resp = client.post(
                    "/api/chat",
                    json={"query": "echo secret", "session_id": "redact_session_01"},
                )

        assert resp.status_code == 200
        assert FAKE_API_KEY not in resp.text
        assert "***" in resp.json()["answer"]


def test_auto_proxy_failure_structured_error_and_demo_fallback(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    with _StubUpstream(
        status=500,
        body={"error": "upstream_failure", "message": "stub upstream exploded"},
    ) as stub:
        clean_bff_env.setenv("RUNTIME_INVOCATIONS_URL", stub.url)
        clean_bff_env.setenv("RUNTIME_API_KEY", FAKE_API_KEY)
        with run_bff() as base:
            with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
                failure = client.post(
                    "/api/chat",
                    json={
                        "query": FIVE_ACTS[1][3],
                        "actor_id": "researcher_alex",
                        "session_id": "proxy_fail_01",
                        "mode": "auto",
                    },
                )
                clean_bff_env.setenv("DEMO_MOCK_FALLBACK", "1")
                fallback = client.post(
                    "/api/chat",
                    json={
                        "query": FIVE_ACTS[1][3],
                        "actor_id": "researcher_alex",
                        "session_id": "proxy_fail_01",
                        "mode": "auto",
                    },
                )
                strict_live = client.post(
                    "/api/chat",
                    json={
                        "query": FIVE_ACTS[1][3],
                        "actor_id": "researcher_alex",
                        "session_id": "proxy_fail_01",
                        "mode": "live",
                    },
                )

    assert failure.status_code == 502
    fail_body = failure.json()
    assert fail_body["ok"] is False
    assert fail_body["error"] == "upstream_http_error"
    assert fail_body["upstream_status"] == 500
    assert "stub upstream exploded" in fail_body["message"]
    assert fail_body["mode"] == "live"
    assert fail_body["fallback"] is False
    assert "upstream_latency_ms" in fail_body
    assert FAKE_API_KEY not in failure.text

    assert fallback.status_code == 200
    fb_body = fallback.json()
    assert UNIFIED_KEYS.issubset(fb_body.keys())
    assert fb_body["ok"] is True
    assert fb_body["mode"] == "mock"
    assert fb_body["fallback"] is True
    assert "upstream_http_error" in fb_body["fallback_reason"]
    assert fb_body["act"] == "act2"
    assert isinstance(fb_body["upstream_latency_ms"], (int, float))
    assert fb_body["upstream_latency_ms"] >= 0
    assert FAKE_API_KEY not in fallback.text

    assert strict_live.status_code == 502
    assert strict_live.json()["error"] == "upstream_http_error"
    assert strict_live.json()["fallback"] is False


def test_auto_proxy_unreachable_with_fallback_returns_mock(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    # Reserve a port, then close it so the upstream connection is refused.
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    unused_port = sock.getsockname()[1]
    sock.close()
    clean_bff_env.setenv("RUNTIME_INVOCATIONS_URL", f"http://127.0.0.1:{unused_port}/invocations")
    clean_bff_env.setenv("DEMO_MOCK_FALLBACK", "1")
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=15) as client:
            resp = client.post(
                "/api/chat",
                json={"query": FIVE_ACTS[0][3], "session_id": "unreachable_01", "mode": "auto"},
            )
    assert resp.status_code == 200
    data = resp.json()
    assert data["fallback"] is True
    assert data["mode"] == "mock"
    assert "upstream_unreachable" in data["fallback_reason"]


@pytest.mark.parametrize(
    "kwargs,expected_status,expected_error",
    [
        (
            {"content": b"{not json", "headers": {"Content-Type": "application/json"}},
            400,
            "invalid_json",
        ),
        ({"content": b"", "headers": {"Content-Type": "application/json"}}, 400, "invalid_json"),
        ({"json": ["not", "an", "object"]}, 400, "invalid_request"),
        ({"json": {"actor_id": "a"}}, 400, "missing_query"),
        ({"json": {"query": "   "}}, 400, "missing_query"),
        ({"json": {"query": "ok", "mode": "weird"}}, 400, "invalid_mode"),
        ({"json": {"query": "ok", "actor_id": "a" * 65}}, 400, "invalid_parameter"),
        ({"json": {"query": "ok", "session_id": "s" * 65}}, 400, "invalid_parameter"),
        ({"json": {"query": "ok", "actor_id": 123}}, 400, "invalid_parameter"),
        ({"json": {"query": "ok", "skip_save_memory": "true"}}, 400, "invalid_parameter"),
        ({"json": {"query": "ok", "skip_save_memory": 1}}, 400, "invalid_parameter"),
        ({"json": {"query": "ok", "skip_save_memory": []}}, 400, "invalid_parameter"),
    ],
)
def test_chat_input_validation_returns_400(
    clean_bff_env: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
    expected_status: int,
    expected_error: str,
) -> None:
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            resp = client.post("/api/chat", **kwargs)
    assert resp.status_code == expected_status
    body = resp.json()
    assert body["ok"] is False
    assert body["error"] == expected_error


def test_chat_unknown_post_path_returns_404(clean_bff_env: pytest.MonkeyPatch) -> None:
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            resp = client.post("/api/unknown", json={"query": "x"})
    assert resp.status_code == 404
    assert resp.json()["error"] == "not_found"


def test_build_fg_zip_contents_permissions_encoding_size_and_determinism(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"
    result = build_fg_zip.build_zip(first)
    build_fg_zip.build_zip(second)

    assert first.read_bytes() == second.read_bytes()
    assert result["files"] == ["bootstrap", "server.py", "index.html"]
    assert result["verify"]["names"] == ["bootstrap", "server.py", "index.html"]
    assert result["verify"]["modes"] == {
        "bootstrap": "0o755",
        "server.py": "0o644",
        "index.html": "0o644",
    }
    size_bytes = first.stat().st_size
    assert 5 * 1024 < size_bytes < 150 * 1024
    assert result["size_bytes"] == size_bytes

    with zipfile.ZipFile(first) as zf:
        infos = zf.infolist()
        assert [i.filename for i in infos] == ["bootstrap", "server.py", "index.html"]
        for info in infos:
            assert info.date_time == build_fg_zip.FIXED_DATE_TIME
            data = zf.read(info.filename)
            assert not data.startswith(b"\xef\xbb\xbf")
            assert b"\r" not in data
    assert len(list(zipfile.ZipFile(first).namelist())) == 3


def test_build_fg_zip_verify_rejects_extra_sensitive_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("bootstrap", b"#!/bin/sh\n")
        zf.writestr("server.py", b"")
        zf.writestr("index.html", b"")
        zf.writestr("credentials.csv", b"secret")
    with pytest.raises(ValueError):
        build_fg_zip.verify_zip(bad)


def _terminate_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _is_wsl_relay_bash(path: str) -> bool:
    """Return True for the Windows System32/SysWOW64 WSL relay bash.exe."""
    parts = [part.lower() for part in Path(path).parts]
    if len(parts) < 3:
        return False
    return parts[-3:] in (
        ["windows", "system32", "bash.exe"],
        ["windows", "syswow64", "bash.exe"],
    )


def _normalize_path_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _bash_candidates() -> list[str]:
    raw_candidates: list[str] = []
    which_bash = shutil.which("bash")
    if which_bash:
        raw_candidates.append(which_bash)

    names = ("bash.exe", "bash") if os.name == "nt" else ("bash",)
    for directory in (os.environ.get("PATH") or "").split(os.pathsep):
        directory = directory.strip().strip('"')
        if not directory:
            continue
        for name in names:
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate):
                raw_candidates.append(candidate)

    if os.name == "nt":
        git_root = None
        git_exe = shutil.which("git")
        if git_exe:
            git_root = Path(git_exe).resolve().parent.parent
        roots = [
            os.environ.get("ProgramFiles"),
            os.environ.get("ProgramFiles(x86)"),
            os.environ.get("ProgramW6432"),
            r"C:\Program Files",
            r"C:\Program Files (x86)",
        ]
        for root in roots:
            if not root:
                continue
            raw_candidates.append(os.path.join(root, "Git", "bin", "bash.exe"))
            raw_candidates.append(os.path.join(root, "Git", "usr", "bin", "bash.exe"))
        if git_root is not None:
            raw_candidates.append(str(git_root / "bin" / "bash.exe"))
            raw_candidates.append(str(git_root / "usr" / "bin" / "bash.exe"))
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            raw_candidates.append(
                os.path.join(local_app_data, "Programs", "Git", "bin", "bash.exe")
            )
            raw_candidates.append(
                os.path.join(local_app_data, "Programs", "Git", "usr", "bin", "bash.exe")
            )
    else:
        raw_candidates.extend(["/bin/bash", "/usr/bin/bash", "/usr/local/bin/bash"])

    seen: set[str] = set()
    candidates: list[str] = []
    for candidate in raw_candidates:
        if not candidate or not os.path.isfile(candidate):
            continue
        if _is_wsl_relay_bash(candidate):
            continue
        key = _normalize_path_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(candidate)
    return candidates


def _is_usable_bash(candidate: str) -> bool:
    try:
        proc = subprocess.run(
            [candidate, "-c", "true"],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def _find_usable_bash() -> str | None:
    """Return the first working bash, excluding the broken Windows WSL relay."""
    for candidate in _bash_candidates():
        if _is_usable_bash(candidate):
            return candidate
    return None


def _free_port() -> int:
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def test_bootstrap_local_python3_branch_starts_server(tmp_path: Path) -> None:
    bash = _find_usable_bash()
    if bash is None:
        pytest.skip("no usable bash found (WSL relay bash is not usable)")
    wrapper_dir = tmp_path / "bin"
    wrapper_dir.mkdir()
    wrapper = wrapper_dir / "python3"
    wrapper.write_bytes(b'#!/bin/sh\nexec python "$@"\n')
    subprocess.run(
        [bash, "-c", 'chmod 755 "$1"', "bash", str(wrapper)],
        check=True,
        capture_output=True,
    )
    port = _free_port()
    env = os.environ.copy()
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(name, None)
    env.update(
        {
            "PATH": str(wrapper_dir) + os.pathsep + env.get("PATH", ""),
            "HOST": "127.0.0.1",
            "PORT": str(port),
            "RUNTIME_CODE_ROOT": FRONTEND_DIR.as_posix(),
            "RUNTIME_INVOCATIONS_URL": "",
            "RUNTIME_API_KEY": "",
            "DEMO_MOCK_FALLBACK": "1",
        }
    )
    proc = subprocess.Popen(
        [bash, str(BOOTSTRAP_PATH)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        health: httpx.Response | None = None
        with httpx.Client(trust_env=False, timeout=2) as client:
            deadline = time.time() + 15
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    health = client.get(f"http://127.0.0.1:{port}/healthz")
                    if health.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.2)
        assert health is not None and health.status_code == 200, (
            f"bootstrap server did not become healthy; rc={proc.poll()}; "
            "stderr="
            + (
                proc.stderr.read().decode("utf-8", errors="replace")
                if proc.poll() is not None and proc.stderr is not None
                else ""
            )
        )
        body = health.json()
        assert body["mode"] == "mock"
        assert body["demo_mock_fallback"] is True
        assert proc.poll() is None
    finally:
        _terminate_process_tree(proc)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()


def test_bootstrap_reports_missing_python_and_exits_nonzero(tmp_path: Path) -> None:
    bash = _find_usable_bash()
    if bash is None:
        pytest.skip("no usable bash found (WSL relay bash is not usable)")
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    env = os.environ.copy()
    env["PATH"] = str(empty_bin)
    env["RUNTIME_CODE_ROOT"] = FRONTEND_DIR.as_posix()
    proc = subprocess.run(
        [bash, str(BOOTSTRAP_PATH)],
        env=env,
        capture_output=True,
        timeout=10,
        check=False,
    )
    stderr = proc.stderr.decode("utf-8", errors="replace")
    assert proc.returncode == 127
    assert "python3 runtime not found" in stderr


OBSERVABILITY_CONSOLE_URL = (
    "https://console.huaweicloud.com/agentarts/?region=cn-southwest-2"
    "&locale=en-us#/home/observability/overview/business"
)
OBSERVABILITY_CONSOLE_URL_ZH = (
    "https://console.huaweicloud.com/agentarts/?region=cn-southwest-2"
    "&locale=zh-cn#/home/observability/overview/business"
)


def test_index_html_contains_trace_controls_waterfall_markdown_and_sidebar_fix(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            resp = client.get("/")

    assert resp.status_code == 200
    html = resp.text

    # (1) Trace tab: Copy Trace ID button + Observability console external link + Waterfall Gantt
    assert 'id="btn-copy-trace"' in html
    assert "copyTextToClipboard" in html
    assert OBSERVABILITY_CONSOLE_URL in html
    assert 'target="_blank" rel="noopener noreferrer"' in html
    for marker in ("gantt-list", "gantt-row", "gantt-track", "gantt-bar", "gantt-axis"):
        assert marker in html
    for node_name in (
        "recall_memory",
        "retrieve",
        "rerank",
        "grade_evidence",
        "generate_with_citations",
        "safe_refuse",
        "save_memory",
    ):
        assert node_name in html

    # (2) Markdown renderer & extended [Paper, p.X] + [Paper, KB] citation support
    assert "formatInlineMarkdown" in html
    assert "findMatchingCitationIndex" in html
    assert "p\\.\\s*\\d+|KB" in html

    # (3) Sidebar flex/overflow layout fix preventing bottom footer clipping
    assert 'class="sidebar-scroll"' in html
    assert ".sidebar-scroll" in html
    assert "flex-shrink: 0" in html
    assert "min-height: 0" in html


def test_server_reads_index_html_per_request_without_caching(
    clean_bff_env: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    temp_index = tmp_path / "index.html"
    temp_index.write_text("<html><body>version-1</body></html>", encoding="utf-8")
    clean_bff_env.setattr(server, "INDEX_PATH", temp_index)

    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            first = client.get("/")
            temp_index.write_text("<html><body>version-2</body></html>", encoding="utf-8")
            second = client.get("/")

    assert first.status_code == 200
    assert first.text == "<html><body>version-1</body></html>"
    assert first.headers.get("cache-control") == "no-store"
    assert second.status_code == 200
    assert second.text == "<html><body>version-2</body></html>"


def test_dist_zip_matches_current_frontend_sources() -> None:
    zip_path = build_fg_zip.DEFAULT_OUTPUT
    verify = build_fg_zip.verify_zip(zip_path)
    assert verify["names"] == ["bootstrap", "server.py", "index.html"]
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in ("bootstrap", "server.py", "index.html"):
            assert zf.read(name) == (FRONTEND_DIR / name).read_bytes()


def test_frontend_js_markdown_citations_and_waterfall_behavior() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not available for JS unit checks")

    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>\s*([\s\S]*?)\s*</script>", html)
    assert match is not None, "inline <script> block missing from index.html"
    script_src = match.group(1)

    harness = r"""
const vm = require('vm');
const fs = require('fs');
const scriptSrc = fs.readFileSync(0, 'utf8');
const sandbox = { window: {}, console };
vm.runInNewContext(scriptSrc, sandbox);
const ui = sandbox.window.__AGENTARTS_UI__;
if (!ui) throw new Error('__AGENTARTS_UI__ not exposed');

// 1. XSS-safe Markdown + citations
const mdInput = [
  '结论：**RAG** 结合 `dense index` 与 <script>alert(1)</script> [RAG, KB]',
  '',
  '- 第一项：**LoRA** 使用 `ΔW=BA` 和 `<img src=x onerror=alert(1)>` [LoRA, KB]',
  '- 第二项：参考 [Attention, p.2] 与 [ReAct, KB]',
  '',
  '1. 步骤一：**Recall** `**literal** [RAG, p.1]`',
  '2. 步骤二：[<img onerror=1>, KB] 验证转义',
].join('\n');

const rendered = ui.formatAnswer(mdInput, 7, '[RAG, KB]');

// 2. Citation matching (exact + paper/page + paper/doc_id fallback)
const citations = [
  { doc_id: 'rag_2020', paper_short: 'RAG', page: 10, citation: '[RAG, p.10]' },
  { doc_id: 'lora_2021', paper_short: 'LoRA', page: 1, citation: '[LoRA, KB]' },
  {
    doc_id: 'transformer_2017',
    paper_short: 'Attention Is All You Need',
    page: 2,
    citation: '[Attention Is All You Need, KB]',
  },
  { doc_id: 'react_2022', paper_short: 'ReAct', page: 2, citation: '[ReAct, KB]' },
];

const matchResults = {
  exactPage: ui.findMatchingCitationIndex(citations, '[RAG, p.10]'),
  exactKb: ui.findMatchingCitationIndex(citations, '[LoRA, KB]'),
  kbFallbackToPaper: ui.findMatchingCitationIndex(citations, '[RAG, KB]'),
  attentionAliasKb: ui.findMatchingCitationIndex(citations, '[Attention, KB]'),
  reactKb: ui.findMatchingCitationIndex(citations, '[ReAct, KB]'),
  unmatched: ui.findMatchingCitationIndex(citations, '[UnknownPaper, KB]'),
};

// 3. Waterfall Gantt ordering, offsets, min 2% width, and % share
const wfMain = ui.buildWaterfallRows({
  save_memory: 854,
  custom_audit: 200,
  generate_with_citations: 6170,
  rerank: 2,
  grade_evidence: 3830,
  retrieve: 3410,
  recall_memory: 4435,
});

const wfRefuse = ui.buildWaterfallRows({
  recall_memory: 510,
  retrieve: 2890,
  rerank: 2,
  grade_evidence: 2950,
  safe_refuse: 1,
  save_memory: 0,
});

process.stdout.write(JSON.stringify({
  consoleUrl: ui.OBSERVABILITY_CONSOLE_URL,
  rendered,
  matchResults,
  wfMain,
  wfRefuse,
}));
"""
    proc = subprocess.run(
        [node, "-e", harness],
        input=script_src,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"node harness failed: {proc.stderr}"
    out = json.loads(proc.stdout)

    assert out["consoleUrl"] == OBSERVABILITY_CONSOLE_URL

    rendered = out["rendered"]
    assert "<script" not in rendered.lower()
    assert "<img" not in rendered.lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<strong>RAG</strong>" in rendered
    assert "<strong>LoRA</strong>" in rendered
    assert "<code>dense index</code>" in rendered
    assert "<code>ΔW=BA</code>" in rendered
    assert "<code>**literal** [RAG, p.1]</code>" in rendered
    assert "<ul><li>" in rendered
    assert "<ol><li>" in rendered
    assert "<p>" in rendered
    for marker in ("[RAG, KB]", "[LoRA, KB]", "[Attention, p.2]", "[ReAct, KB]"):
        assert f'data-citation="{marker}"' in rendered
    assert 'class="cite-btn active" data-msg-id="7" data-citation="[RAG, KB]"' in rendered

    matches = out["matchResults"]
    assert matches == {
        "exactPage": 0,
        "exactKb": 1,
        "kbFallbackToPaper": 0,
        "attentionAliasKb": 2,
        "reactKb": 3,
        "unmatched": -1,
    }

    wf_main = out["wfMain"]
    assert [row["name"] for row in wf_main["rows"]] == [
        "recall_memory",
        "retrieve",
        "rerank",
        "grade_evidence",
        "generate_with_citations",
        "save_memory",
        "custom_audit",
    ]
    assert wf_main["totalMs"] == 18901
    cumulative = 0.0
    share_sum = 0.0
    for row in wf_main["rows"]:
        assert row["offsetMs"] == pytest.approx(cumulative)
        cumulative += row["ms"]
        share_sum += row["sharePct"]
        assert row["widthPct"] >= 2.0
        assert row["leftPct"] >= 0.0
        assert row["leftPct"] + row["widthPct"] <= 100.0001
    assert share_sum == pytest.approx(100.0, abs=0.01)
    rerank_row = wf_main["rows"][2]
    assert rerank_row["name"] == "rerank"
    assert rerank_row["widthPct"] == pytest.approx(2.0)

    wf_refuse = out["wfRefuse"]
    assert [row["name"] for row in wf_refuse["rows"]] == [
        "recall_memory",
        "retrieve",
        "rerank",
        "grade_evidence",
        "safe_refuse",
        "save_memory",
    ]
    for row in wf_refuse["rows"]:
        assert row["widthPct"] >= 2.0
        assert row["leftPct"] + row["widthPct"] <= 100.0001


def test_index_html_contains_langgraph_flowchart_and_role_memory_banners(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            resp = client.get("/")

    assert resp.status_code == 200
    html = resp.text

    # SVG flowchart container, title, and all 7 LangGraph node IDs + Chinese labels
    for marker in (
        'id="langgraph-flowchart-card"',
        'id="langgraph-flowchart"',
        "langgraph-flowchart-svg",
        "LangGraph 7 节点执行流程图",
        "START",
        "END",
        "recall_memory",
        "召回记忆",
        "retrieve",
        "知识检索",
        "rerank",
        "精排截断",
        "grade_evidence",
        "证据门控判断",
        "generate_with_citations",
        "带引用生成",
        "safe_refuse",
        "安全拒答",
        "save_memory",
        "写回记忆",
    ):
        assert marker in html

    # Branch labels & expand modal hooks
    for marker in (
        "sufficient",
        "insufficient",
        'id="btn-expand-flowchart"',
        "放大查看",
        'id="flowchart-modal"',
        'id="btn-close-flowchart-modal"',
        "openFlowchartModal",
        "closeFlowchartModal",
    ):
        assert marker in html

    # Actor role color contrast badges & memory status banners
    for marker in (
        "actor-role-badge",
        "actor-alex",
        "actor-sam",
        "memory-status-banner",
        "memory-applied",
        "memory-isolated",
        "renderMemoryStatusBannerHtml",
        "getActorVisualMeta",
    ):
        assert marker in html


def test_frontend_js_flowchart_and_memory_banner_behavior() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not available for JS unit checks")

    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>\s*([\s\S]*?)\s*</script>", html)
    assert match is not None, "inline <script> block missing from index.html"
    script_src = match.group(1)

    harness = r"""
const vm = require('vm');
const fs = require('fs');
const scriptSrc = fs.readFileSync(0, 'utf8');
const sandbox = { window: {}, console };
vm.runInNewContext(scriptSrc, sandbox);
const ui = sandbox.window.__AGENTARTS_UI__;
if (!ui) throw new Error('__AGENTARTS_UI__ not exposed');
ui.setLanguage('zh');

const neutralState = ui.resolveFlowchartState(null);
const neutralSvg = ui.renderFlowchartSvg(null, { idPrefix: 'fg-inline-' });

const sufficientResp = {
  evidence_status: 'sufficient',
  node_timings: {
    recall_memory: 4435,
    retrieve: 3410,
    rerank: 2,
    grade_evidence: 3830,
    generate_with_citations: 6170,
    save_memory: 854,
  },
};
const sufficientState = ui.resolveFlowchartState(sufficientResp);
const sufficientSvg = ui.renderFlowchartSvg(sufficientResp, { idPrefix: 'fg-inline-' });
const modalSvg = ui.renderFlowchartSvg(sufficientResp, { idPrefix: 'fg-modal-' });

const insufficientResp = {
  evidence_status: 'insufficient',
  node_timings: {
    recall_memory: 510,
    retrieve: 2890,
    rerank: 2,
    grade_evidence: 2950,
    safe_refuse: 1,
    save_memory: 0,
  },
};
const insufficientState = ui.resolveFlowchartState(insufficientResp);
const insufficientSvg = ui.renderFlowchartSvg(insufficientResp, { idPrefix: 'fg-inline-' });

const alexMeta = ui.getActorVisualMeta('researcher_alex');
const samMeta = ui.getActorVisualMeta('researcher_sam');
const samCleanMeta = ui.getActorVisualMeta(ui.SAM_ACTOR_ID);
const alexLiveBanner = ui.renderMemoryStatusBannerHtml(
  { actor_id: 'researcher_alex', memory_hits: 3, mode: 'live' },
  'researcher_alex',
);
const alexMockBanner = ui.renderMemoryStatusBannerHtml(
  {
    actor_id: 'researcher_alex',
    memory_hits: 3,
    mode: 'mock',
    memory_note: '已从 AgentArts 记忆库跨会话召回 3 条偏好',
  },
  'researcher_alex',
);
const samLiveBanner = ui.renderMemoryStatusBannerHtml(
  { actor_id: ui.SAM_ACTOR_ID, memory_hits: 0, mode: 'live' },
  ui.SAM_ACTOR_ID,
);
const samLegacyBanner = ui.renderMemoryStatusBannerHtml(
  { actor_id: 'researcher_sam', memory_hits: 0, mode: 'live' },
  'researcher_sam',
);

process.stdout.write(JSON.stringify({
  flowchartNodeIds: ui.FLOWCHART_NODES.map((n) => n.id),
  neutralState,
  neutralSvg,
  sufficientState,
  sufficientSvg,
  modalSvg,
  insufficientState,
  insufficientSvg,
  alexMeta,
  samMeta,
  samCleanMeta,
  alexLiveBanner,
  alexMockBanner,
  samLiveBanner,
  samLegacyBanner,
}));
"""
    proc = subprocess.run(
        [node, "-e", harness],
        input=script_src,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"node harness failed: {proc.stderr}"
    out = json.loads(proc.stdout)

    expected_nodes = [
        "recall_memory",
        "retrieve",
        "rerank",
        "grade_evidence",
        "generate_with_citations",
        "safe_refuse",
        "save_memory",
    ]
    assert out["flowchartNodeIds"] == expected_nodes

    # Empty/neutral state shows full neutral architecture
    neutral_state = out["neutralState"]
    assert neutral_state["mode"] == "neutral"
    assert neutral_state["branch"] == "none"
    for node_id in expected_nodes:
        assert neutral_state["nodes"][node_id] == {"status": "neutral", "ms": None}
        assert f'data-node-id="{node_id}"' in out["neutralSvg"]
    assert 'data-terminal="START"' in out["neutralSvg"]
    assert 'data-terminal="END"' in out["neutralSvg"]
    assert 'data-branch-label="sufficient"' in out["neutralSvg"]
    assert 'data-branch-label="insufficient"' in out["neutralSvg"]

    # Sufficient turn highlights emerald left branch and dims dashed right branch
    suf_state = out["sufficientState"]
    assert suf_state["branch"] == "sufficient"
    assert suf_state["nodes"]["generate_with_citations"]["status"] == "executed"
    assert suf_state["nodes"]["safe_refuse"]["status"] == "dimmed"
    assert suf_state["edges"]["grade_evidence->generate_with_citations"] == "emerald"
    assert suf_state["edges"]["generate_with_citations->save_memory"] == "emerald"
    assert suf_state["edges"]["grade_evidence->safe_refuse"] == "dimmed"
    assert suf_state["edges"]["safe_refuse->save_memory"] == "dimmed"
    assert "4435 ms" in out["sufficientSvg"]
    assert "6170 ms" in out["sufficientSvg"]
    assert "#10b981" in out["sufficientSvg"]
    assert 'stroke-dasharray="4 3"' in out["sufficientSvg"]
    assert "fg-modal-arrow-emerald" in out["modalSvg"]

    # Insufficient turn highlights amber orange right branch and dims dashed left branch
    insuf_state = out["insufficientState"]
    assert insuf_state["branch"] == "insufficient"
    assert insuf_state["nodes"]["safe_refuse"] == {"status": "executed", "ms": 1}
    assert insuf_state["nodes"]["generate_with_citations"]["status"] == "dimmed"
    assert insuf_state["nodes"]["save_memory"] == {"status": "executed", "ms": 0}
    assert insuf_state["edges"]["grade_evidence->safe_refuse"] == "amber"
    assert insuf_state["edges"]["safe_refuse->save_memory"] == "amber"
    assert insuf_state["edges"]["grade_evidence->generate_with_citations"] == "dimmed"
    assert insuf_state["edges"]["generate_with_citations->save_memory"] == "dimmed"
    assert "#ea580c" in out["insufficientSvg"]
    assert "1 ms" in out["insufficientSvg"]
    assert "0 ms" in out["insufficientSvg"]

    # Role colors & memory isolation contrast banners (live + mock)
    assert out["alexMeta"]["theme"] == "alex"
    assert "actor-alex" in out["alexMeta"]["badgeClass"]
    assert out["samMeta"]["theme"] == "sam"
    assert "actor-sam" in out["samMeta"]["badgeClass"]
    assert out["samCleanMeta"]["theme"] == "sam"
    assert out["samCleanMeta"]["displayName"] == "Sam"
    assert out["samCleanMeta"]["actorId"] == "researcher_sam_clean"
    assert "actor-sam" in out["samCleanMeta"]["badgeClass"]

    assert 'data-memory-state="applied"' in out["alexLiveBanner"]
    assert "memory-applied" in out["alexLiveBanner"]
    assert "researcher_alex" in out["alexLiveBanner"]
    assert "命中 3 条记忆" in out["alexLiveBanner"]
    assert "一句话结论" in out["alexLiveBanner"]

    assert "已从 AgentArts 记忆库跨会话召回 3 条偏好" in out["alexMockBanner"]

    assert 'data-memory-state="isolated"' in out["samLiveBanner"]
    assert "memory-isolated" in out["samLiveBanner"]
    assert "Sam (researcher_sam_clean)" in out["samLiveBanner"]
    assert "命中 0 条记忆" in out["samLiveBanner"]
    assert "未读取 Alex 偏好，按标准模式作答" in out["samLiveBanner"]
    assert "memory-applied" not in out["samLiveBanner"]
    assert "个性化偏好注入" not in out["samLiveBanner"]
    assert "严格" in out["samLiveBanner"]
    assert 'data-memory-state="isolated"' in out["samLegacyBanner"]
    assert "Sam (researcher_sam)" in out["samLegacyBanner"]


def test_index_html_adopts_clean_sam_actor_and_isolation_request_config(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    """The frontend must send chats as the pristine `researcher_sam_clean` actor with
    skip_save_memory, and never label non-Alex memory with Alex preference copy."""
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text

    # Clean Sam isolation actor drives the buttons, tabs, acts, and compare view
    assert 'data-actor="researcher_sam_clean"' in html
    assert 'data-actor="researcher_sam"' not in html
    assert "const SAM_ACTOR_ID = 'researcher_sam_clean'" in html
    assert "const ALEX_ACTOR_ID = 'researcher_alex'" in html
    assert "const COMPARE_ACTORS = [ALEX_ACTOR_ID, SAM_ACTOR_ID]" in html

    # Sam requests default to skip_save_memory=true; Alex keeps normal writes
    assert "buildChatRequestBody" in html
    assert "isSamIsolationActor" in html
    assert "skip_save_memory" in html
    assert "body: JSON.stringify(buildChatRequestBody(" in html
    assert "隔离演示模式：不回写长期记忆" in html

    # Truthful 4-state memory banner styles (purple only for Alex preference hits)
    assert "memory-independent" in html
    assert "memory-alex-empty" in html
    assert 'data-memory-state="independent"' in html
    assert 'data-memory-state="alex-empty"' in html
    assert "compare-mem-badge.independent" in html
    assert "compare-mem-badge.alex-empty" in html


def test_frontend_js_sam_isolation_config_and_truthful_memory_banners() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not available for JS unit checks")

    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>\s*([\s\S]*?)\s*</script>", html)
    assert match is not None, "inline <script> block missing from index.html"
    script_src = match.group(1)

    harness = r"""
const vm = require('vm');
const fs = require('fs');
const scriptSrc = fs.readFileSync(0, 'utf8');
const sandbox = { window: {}, console };
vm.runInNewContext(scriptSrc, sandbox);
const ui = sandbox.window.__AGENTARTS_UI__;
if (!ui) throw new Error('__AGENTARTS_UI__ not exposed');
ui.setLanguage('zh');

// 1. Clean Sam isolation actor identity & request envelope defaults
const samId = ui.SAM_ACTOR_ID;
const samRequest = ui.buildChatRequestBody('同题对比问题', samId, 'web_sam_01', 'live');
const alexRequest = ui.buildChatRequestBody(
  '同题对比问题', 'researcher_alex', 'web_alex_01', 'live'
);

// 2. Truthful 4-state memory banners (incl. polluted-note non-leak check)
const alexHitBanner = ui.renderMemoryStatusBannerHtml(
  { actor_id: 'researcher_alex', memory_hits: 3, mode: 'live' },
  'researcher_alex',
);
const samZeroBanner = ui.renderMemoryStatusBannerHtml(
  { actor_id: samId, memory_hits: 0, mode: 'live' },
  samId,
);
const samHitBanner = ui.renderMemoryStatusBannerHtml(
  {
    actor_id: samId,
    memory_hits: 3,
    mode: 'live',
    memory_note: '已召回 3 条自身历史偏好：一句话结论 + ≤3 要点 + 论文出处',
  },
  samId,
);
const alexZeroBanner = ui.renderMemoryStatusBannerHtml(
  { actor_id: 'researcher_alex', memory_hits: 0, mode: 'live' },
  'researcher_alex',
);

// 3. Compare board badges: Sam own-hits -> independent cyan, Alex zero -> neutral
const store = ui.createSessionStore();
const sharedQuery = '对比 RAG 与 LoRA 的私有知识落地';
const samStart = ui.appendTurnStartInStore(store, samId, sharedQuery, 'live');
ui.resolveTurnSuccessInStore(store, samId, samStart.loadingId, samStart.turn.seq, {
  answer: '标准中立结构回答 [RAG, p.10]',
  actor_id: samId,
  session_id: store.sessionsByActor[samId].sessionId,
  memory_hits: 2,
  evidence_status: 'sufficient',
  mode: 'live',
  citations: [{
    doc_id: 'rag_2020', paper_short: 'RAG', page: 10,
    citation: '[RAG, p.10]', score: 0.9,
  }],
});
const alexStart = ui.appendTurnStartInStore(store, 'researcher_alex', sharedQuery, 'live');
ui.resolveTurnSuccessInStore(store, 'researcher_alex', alexStart.loadingId, alexStart.turn.seq, {
  answer: '标准回答（Alex 本次未召回偏好） [RAG, p.10]',
  actor_id: 'researcher_alex',
  session_id: store.sessionsByActor.researcher_alex.sessionId,
  memory_hits: 0,
  evidence_status: 'sufficient',
  mode: 'live',
  citations: [{
    doc_id: 'rag_2020', paper_short: 'RAG', page: 10,
    citation: '[RAG, p.10]', score: 0.9,
  }],
});
const compareBoard = ui.renderComparisonBoardHtml(store.sessionsByActor, {
  inspectedActorId: samId,
});

process.stdout.write(JSON.stringify({
  samId,
  legacyId: ui.SAM_LEGACY_ACTOR_ID,
  compareActors: ui.COMPARE_ACTORS,
  act3Actor: ui.ACTS[2].actor,
  storeKeys: Object.keys(store.sessionsByActor),
  samFlags: {
    clean: ui.isSamIsolationActor(samId),
    legacy: ui.isSamIsolationActor('researcher_sam'),
    alex: ui.isSamIsolationActor('researcher_alex'),
    custom: ui.isSamIsolationActor('analyst_lin'),
  },
  samRequest,
  alexRequest,
  alexHitBanner,
  samZeroBanner,
  samHitBanner,
  alexZeroBanner,
  compareBoard,
}));
"""
    proc = subprocess.run(
        [node, "-e", harness],
        input=script_src,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"node harness failed: {proc.stderr}"
    out = json.loads(proc.stdout)

    # (1) Clean Sam actor identity & compare/session wiring
    assert out["samId"] == "researcher_sam_clean"
    assert out["legacyId"] == "researcher_sam"
    assert out["compareActors"] == ["researcher_alex", "researcher_sam_clean"]
    assert out["act3Actor"] == "researcher_sam_clean"
    assert out["storeKeys"] == ["researcher_alex", "researcher_sam_clean"]
    assert out["samFlags"] == {
        "clean": True,
        "legacy": True,
        "alex": False,
        "custom": False,
    }

    # (2) Sam requests default to skip_save_memory=true; Alex keeps memory writes
    assert out["samRequest"]["skip_save_memory"] is True
    assert out["samRequest"]["actor_id"] == "researcher_sam_clean"
    assert out["samRequest"]["session_id"] == "web_sam_01"
    assert out["samRequest"]["mode"] == "live"
    assert "skip_save_memory" not in out["alexRequest"]

    # (3) Alex with hits > 0: purple applied banner with personal preferences
    alex_hit = out["alexHitBanner"]
    assert 'data-memory-state="applied"' in alex_hit
    assert "memory-applied" in alex_hit
    assert "Alex (researcher_alex)" in alex_hit
    assert "命中 3 条记忆" in alex_hit
    assert "已注入个人偏好：一句话结论 + ≤3 要点 + 论文出处" in alex_hit
    assert "个性化偏好注入" in alex_hit

    # (4) Non-Alex with 0 hits: strict isolation banner, no Alex preference copy
    sam_zero = out["samZeroBanner"]
    assert 'data-memory-state="isolated"' in sam_zero
    assert "memory-isolated" in sam_zero
    assert "Sam (researcher_sam_clean)" in sam_zero
    assert "命中 0 条记忆" in sam_zero
    assert "未读取 Alex 偏好，按标准模式作答" in sam_zero
    assert "memory-applied" not in sam_zero
    assert "个性化偏好注入" not in sam_zero

    # (5) Non-Alex with own hits: cyan independent banner — never purple and
    #     never Alex's 「一句话结论 + ≤3 要点」 copy even if memory_note has it
    sam_hit = out["samHitBanner"]
    assert 'data-memory-state="independent"' in sam_hit
    assert "memory-independent" in sam_hit
    assert "Sam (researcher_sam_clean)" in sam_hit
    assert "命中 3 条自身历史记录" in sam_hit
    assert "与 Alex 偏好严格隔离" in sam_hit
    assert "未套用他人模板" in sam_hit
    assert "memory-applied" not in sam_hit
    assert "个性化偏好注入" not in sam_hit
    assert "一句话结论" not in sam_hit
    assert "≤3 要点" not in sam_hit

    # (6) Alex with 0 hits: neutral banner, not the purple applied one
    alex_zero = out["alexZeroBanner"]
    assert 'data-memory-state="alex-empty"' in alex_zero
    assert "memory-alex-empty" in alex_zero
    assert "Alex 当前暂未召回跨会话记忆" in alex_zero
    assert "memory-applied" not in alex_zero

    # (7) Compare board badges stay truthful in the same 4-state scheme
    board = out["compareBoard"]
    assert 'data-match-type="paired"' in board
    assert "compare-mem-badge independent" in board
    assert "👤 memory_hits: 2" in board
    assert 'data-memory-state="independent"' in board
    assert "compare-mem-badge alex-empty" in board
    assert "💤 memory_hits: 0" in board
    assert 'data-memory-state="alex-empty"' in board
    assert "memory-applied" not in board


def test_index_html_contains_speaker_badges_session_tabs_and_compare_mode(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            resp = client.get("/")

    assert resp.status_code == 200
    html = resp.text

    # (1) User bubble speaker badges & bottom composer speaker pill
    for marker in (
        "msg-user-wrap",
        "user-bubble-header",
        "user-role-pill",
        "user-avatar",
        "renderUserMessageHtml",
        'id="composer-speaker-pill"',
        'id="composer-session-tag"',
        "renderComposerSpeakerHtml",
        "当前发言人",
    ):
        assert marker in html

    # (2) Independent per-role persistent sessions & top session tab bar
    for marker in (
        "sessionsByActor",
        'id="session-tabs"',
        'id="tab-session-alex"',
        'id="tab-session-sam"',
        "Alex 会话",
        "Sam 会话",
        'id="btn-header-new-session"',
        "createSessionStore",
        "switchActorInStore",
        "resetActorSessionInStore",
        "session-notice-banner",
    ):
        assert marker in html

    # (3) Side-by-side comparison mode toggle & two-column board
    for marker in (
        'id="view-mode-toggle"',
        'id="btn-view-single"',
        'id="btn-view-compare"',
        "单会话视图",
        "Alex vs Sam 并排对比",
        "resolveComparisonPair",
        "renderComparisonBoardHtml",
        "compare-board",
        "compare-grid",
        "compare-card-alex",
        "compare-card-sam",
        "data-compare-ask-actor",
    ):
        assert marker in html


def test_frontend_js_speaker_badges_session_persistence_and_compare_mode() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not available for JS unit checks")

    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>\s*([\s\S]*?)\s*</script>", html)
    assert match is not None, "inline <script> block missing from index.html"
    script_src = match.group(1)

    harness = r"""
const vm = require('vm');
const fs = require('fs');
const scriptSrc = fs.readFileSync(0, 'utf8');
const sandbox = { window: {}, console };
vm.runInNewContext(scriptSrc, sandbox);
const ui = sandbox.window.__AGENTARTS_UI__;
if (!ui) throw new Error('__AGENTARTS_UI__ not exposed');
ui.setLanguage('zh');

// 1. User bubble speaker badges & composer speaker pill (Alex, Sam, custom + XSS)
const alexBubble = ui.renderUserMessageHtml({
  text: '对比 RAG 和 LoRA',
  actorId: 'researcher_alex',
});
const samBubble = ui.renderUserMessageHtml({
  text: '同题验证记忆隔离',
  actorId: 'researcher_sam_clean',
});
const customBubble = ui.renderUserMessageHtml({
  text: '<script>alert(1)</script>',
  actorId: 'analyst_<lin>',
});
const alexComposer = ui.renderComposerSpeakerHtml('researcher_alex');
const samComposer = ui.renderComposerSpeakerHtml('researcher_sam_clean');
const customComposer = ui.renderComposerSpeakerHtml('analyst_lin');

// 2. Per-actor persistent sessions across switches & single-actor reset
const store = ui.createSessionStore();
const initialAlexSid = store.sessionsByActor.researcher_alex.sessionId;
const initialSamSid = store.sessionsByActor.researcher_sam_clean.sessionId;

const sharedQuery = ui.ACTS[1].query;
const act1Query = ui.ACTS[0].query;
const act4Query = ui.ACTS[3].query;

// Alex turn 1 (Act 1)
const a1Start = ui.appendTurnStartInStore(store, 'researcher_alex', act1Query, 'mock');
ui.resolveTurnSuccessInStore(store, 'researcher_alex', a1Start.loadingId, a1Start.turn.seq, {
  answer: 'Attention 通过自注意力直接建立任意位置依赖 [Attention, p.2]',
  actor_id: 'researcher_alex',
  session_id: initialAlexSid,
  memory_hits: 0,
  evidence_status: 'sufficient',
  mode: 'mock',
  citations: [{
    doc_id: 'transformer_2017',
    paper_short: 'Attention',
    page: 2,
    citation: '[Attention, p.2]',
    score: 0.91,
  }],
});

// Alex turn 2 (Act 2 - RAG vs LoRA)
const a2Start = ui.appendTurnStartInStore(store, 'researcher_alex', sharedQuery, 'mock');
ui.resolveTurnSuccessInStore(store, 'researcher_alex', a2Start.loadingId, a2Start.turn.seq, {
  answer: [
    '**一句话结论**：RAG 解决知识更新，LoRA 解决风格适配 [RAG, p.10]',
    '- 要点 1：RAG 检索外部知识 [RAG, KB]',
    '- 要点 2：LoRA 冻结主权重 [LoRA, KB]',
  ].join('\n'),
  actor_id: 'researcher_alex',
  session_id: initialAlexSid,
  memory_hits: 3,
  evidence_status: 'sufficient',
  mode: 'mock',
  citations: [
    { doc_id: 'rag_2020', paper_short: 'RAG', page: 10, citation: '[RAG, p.10]', score: 0.94 },
    { doc_id: 'lora_2021', paper_short: 'LoRA', page: 4, citation: '[LoRA, KB]', score: 0.89 },
  ],
});

// Snapshot compare board BEFORE Sam chats (single_side with one-click Sam button)
const pairBeforeSam = ui.resolveComparisonPair(store.sessionsByActor);
const boardBeforeSam = ui.renderComparisonBoardHtml(store.sessionsByActor, {
  inspectedActorId: 'researcher_alex',
});

// Switch to Sam without erasing Alex history
ui.switchActorInStore(store, 'researcher_sam_clean');
const alexTurnsAfterSwitchToSam = store.sessionsByActor.researcher_alex.turns.length;
const alexActiveMsgBeforeSam = store.sessionsByActor.researcher_alex.activeMsgId;

// Sam turn 1 (Act 3 - same query as Alex Act 2)
const s1Start = ui.appendTurnStartInStore(store, 'researcher_sam_clean', sharedQuery, 'mock');
ui.resolveTurnSuccessInStore(store, 'researcher_sam_clean', s1Start.loadingId, s1Start.turn.seq, {
  answer:
    '从论文角度，**RAG** 引入非参数检索记忆 [RAG, p.2]，' +
    '**LoRA** 引入低秩适配器 [LoRA, p.4]。',
  actor_id: 'researcher_sam_clean',
  session_id: initialSamSid,
  memory_hits: 0,
  evidence_status: 'sufficient',
  mode: 'mock',
  citations: [
    { doc_id: 'rag_2020', paper_short: 'RAG', page: 2, citation: '[RAG, p.2]', score: 0.92 },
    { doc_id: 'lora_2021', paper_short: 'LoRA', page: 4, citation: '[LoRA, p.4]', score: 0.88 },
  ],
});

// Switch back to Alex and add Act 4; paired matcher should still pair Act 2 & Act 3
ui.switchActorInStore(store, 'researcher_alex');
const a3Start = ui.appendTurnStartInStore(store, 'researcher_alex', act4Query, 'mock');
ui.resolveTurnSuccessInStore(store, 'researcher_alex', a3Start.loadingId, a3Start.turn.seq, {
  answer: '论文未包含 2026 报价，触发安全拒答。',
  actor_id: 'researcher_alex',
  session_id: initialAlexSid,
  memory_hits: 0,
  evidence_status: 'insufficient',
  mode: 'mock',
  citations: [],
});

const alexTurnsAfterReturn = store.sessionsByActor.researcher_alex.turns.length;
const samTurnsAfterAlexAct4 = store.sessionsByActor.researcher_sam_clean.turns.length;

// Paired comparison snapshot (should pair Alex Act 2 with Sam Act 3)
const pairBoth = ui.resolveComparisonPair(store.sessionsByActor);
const boardBothInspectSam = ui.renderComparisonBoardHtml(store.sessionsByActor, {
  inspectedActorId: 'researcher_sam_clean',
});

// Reset ONLY Alex -> fresh session_id + inline notice, Sam completely untouched
const resetResult = ui.resetActorSessionInStore(store, 'researcher_alex');
const resetNoticeHtml = ui.renderSessionNoticeHtml(resetResult.notice);

// Reverse single-side compare after Alex reset (Sam has 1 turn -> one-click Alex button)
const pairAfterAlexReset = ui.resolveComparisonPair(store.sessionsByActor);
const boardAfterAlexReset = ui.renderComparisonBoardHtml(store.sessionsByActor, {
  inspectedActorId: 'researcher_alex',
});

process.stdout.write(JSON.stringify({
  alexBubble,
  samBubble,
  customBubble,
  alexComposer,
  samComposer,
  customComposer,
  initialAlexSid,
  initialSamSid,
  alexTurnsAfterSwitchToSam,
  alexActiveMsgBeforeSam,
  alexTurnsAfterReturn,
  samTurnsAfterAlexAct4,
  pairBeforeSam: {
    matchType: pairBeforeSam.matchType,
    missingActor: pairBeforeSam.missingActor,
    suggestedQuery: pairBeforeSam.suggestedQuery,
    hasAlex: Boolean(pairBeforeSam.alexTurn),
    hasSam: Boolean(pairBeforeSam.samTurn),
  },
  boardBeforeSam,
  pairBoth: {
    matchType: pairBoth.matchType,
    sharedQuery: pairBoth.sharedQuery,
    alexMemHits: pairBoth.alexTurn && pairBoth.alexTurn.response.memory_hits,
    samMemHits: pairBoth.samTurn && pairBoth.samTurn.response.memory_hits,
  },
  boardBothInspectSam,
  resetCheck: {
    oldSid: resetResult.oldSessionId,
    newSid: resetResult.newSessionId,
    alexTurnsAfterReset: store.sessionsByActor.researcher_alex.turns.length,
    alexMessagesCount: store.sessionsByActor.researcher_alex.messages.length,
    alexFirstMsgRole: store.sessionsByActor.researcher_alex.messages[0].role,
    samSidAfterAlexReset: store.sessionsByActor.researcher_sam_clean.sessionId,
    samTurnsAfterAlexReset: store.sessionsByActor.researcher_sam_clean.turns.length,
  },
  resetNoticeHtml,
  pairAfterAlexReset: {
    matchType: pairAfterAlexReset.matchType,
    missingActor: pairAfterAlexReset.missingActor,
    suggestedQuery: pairAfterAlexReset.suggestedQuery,
  },
  boardAfterAlexReset,
}));
"""
    proc = subprocess.run(
        [node, "-e", harness],
        input=script_src,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"node harness failed: {proc.stderr}"
    out = json.loads(proc.stdout)

    # (1) User bubble speaker badges & composer speaker pill
    assert 'data-actor-theme="alex"' in out["alexBubble"]
    assert "user-role-pill actor-alex" in out["alexBubble"]
    assert "Alex" in out["alexBubble"] and "researcher_alex" in out["alexBubble"]
    assert 'data-actor-theme="sam"' in out["samBubble"]
    assert "user-role-pill actor-sam" in out["samBubble"]
    assert "Sam" in out["samBubble"] and "researcher_sam_clean" in out["samBubble"]
    assert 'data-actor-theme="neutral"' in out["customBubble"]
    assert "<script>" not in out["customBubble"].lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out["customBubble"]
    assert "当前发言人" in out["alexComposer"] and "Alex" in out["alexComposer"]
    assert "当前发言人" in out["samComposer"] and "Sam" in out["samComposer"]
    assert "当前发言人" in out["customComposer"] and "analyst_lin" in out["customComposer"]

    # (2) Independent per-actor persistent sessions across switches
    assert out["initialAlexSid"] != out["initialSamSid"]
    assert out["alexTurnsAfterSwitchToSam"] == 2
    assert out["alexActiveMsgBeforeSam"] is not None
    assert out["alexTurnsAfterReturn"] == 3
    assert out["samTurnsAfterAlexAct4"] == 1

    # Single-actor reset creates a brand-new session_id for Alex only, leaving Sam untouched
    reset = out["resetCheck"]
    assert reset["oldSid"] == out["initialAlexSid"]
    assert reset["newSid"] != reset["oldSid"]
    assert reset["alexTurnsAfterReset"] == 0
    assert reset["alexMessagesCount"] == 1
    assert reset["alexFirstMsgRole"] == "session_notice"
    assert reset["samSidAfterAlexReset"] == out["initialSamSid"]
    assert reset["samTurnsAfterAlexReset"] == 1
    assert 'data-session-notice="true"' in out["resetNoticeHtml"]
    assert reset["newSid"] in out["resetNoticeHtml"]

    # (3) Side-by-side comparison mode: single side -> one-click Sam button
    assert out["pairBeforeSam"] == {
        "matchType": "single_side",
        "missingActor": "researcher_sam_clean",
        "suggestedQuery": FIVE_ACTS[1][3],
        "hasAlex": True,
        "hasSam": False,
    }
    assert 'data-match-type="single_side"' in out["boardBeforeSam"]
    assert 'data-compare-ask-actor="researcher_sam_clean"' in out["boardBeforeSam"]
    assert "一键用 Sam 问相同问题" in out["boardBeforeSam"]
    assert "memory_hits: 3" in out["boardBeforeSam"]
    assert "<strong>一句话结论</strong>" in out["boardBeforeSam"]
    assert 'data-citation="[RAG, p.10]"' in out["boardBeforeSam"]

    # Paired mode: matches Act 2 (Alex) & Act 3 (Sam) even after Alex asked Act 4
    assert out["pairBoth"] == {
        "matchType": "paired",
        "sharedQuery": FIVE_ACTS[1][3],
        "alexMemHits": 3,
        "samMemHits": 0,
    }
    assert 'data-match-type="paired"' in out["boardBothInspectSam"]
    assert "compare-card-alex" in out["boardBothInspectSam"]
    assert "compare-card-sam compare-card-selected" in out["boardBothInspectSam"]
    assert (
        'data-compare-actor="researcher_sam_clean" data-inspected="true"'
        in out["boardBothInspectSam"]
    )
    assert "memory_hits: 3" in out["boardBothInspectSam"]
    assert "memory_hits: 0" in out["boardBothInspectSam"]
    assert 'data-actor-id="researcher_alex"' in out["boardBothInspectSam"]
    assert 'data-actor-id="researcher_sam_clean"' in out["boardBothInspectSam"]

    # Reverse single-side after Alex reset -> one-click Alex button inside empty left column
    assert out["pairAfterAlexReset"] == {
        "matchType": "single_side",
        "missingActor": "researcher_alex",
        "suggestedQuery": FIVE_ACTS[1][3],
    }
    assert 'data-compare-ask-actor="researcher_alex"' in out["boardAfterAlexReset"]
    assert "一键用 Alex 问相同问题" in out["boardAfterAlexReset"]


CJK_RE = re.compile(r"[\u4e00-\u9fff]")

EN_ACT_QUERIES: tuple[str, ...] = (
    "How does the Self-Attention mechanism solve the long-range dependency problem "
    "compared to recurrent networks (RNNs)?",
    "When an enterprise wants an LLM to master proprietary knowledge, what problems do "
    "RAG and LoRA solve from the papers' perspective, and what are their pros and cons "
    "in production?",
    "When an enterprise wants an LLM to master proprietary knowledge, what problems do "
    "RAG and LoRA solve from the papers' perspective, and what are their pros and cons "
    "in production?",
    "Please list the 2026 commercial licensing and pricing plans from the Transformer paper.",
    "Following my preferred format, summarize the engineering division of labor across "
    "Attention, RAG, and LoRA in one sentence plus three bullet points.",
)

EN_FIVE_ACTS: list[tuple[str, str, str, str, int, str]] = [
    ("act1", "researcher_alex", "alex_session_act1", EN_ACT_QUERIES[0], 0, "sufficient"),
    ("act2", "researcher_alex", "alex_session_act2", EN_ACT_QUERIES[1], 3, "sufficient"),
    ("act3", "researcher_sam_clean", "sam_session_act3", EN_ACT_QUERIES[2], 0, "sufficient"),
    ("act4", "researcher_alex", "alex_session_act4", EN_ACT_QUERIES[3], 0, "insufficient"),
    ("act5", "researcher_alex", "alex_session_act5", EN_ACT_QUERIES[4], 3, "sufficient"),
]

ZH_ACT_QUERIES: tuple[str, ...] = tuple(row[3] for row in FIVE_ACTS)


def test_chat_lang_en_mock_returns_english_five_acts_with_citations(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    """`lang: "en"` must return the fully English five-act mock with clickable markers."""
    expected_markers = {
        "act1": ("Self-Attention", "[Attention, p.2 #1]"),
        "act2": ("[RAG, p.10 #1]", "[LoRA, p.1 #2]"),
        "act3": ("[RAG, p.10 #1]", "[LoRA, p.1 #2]"),
        "act4": ("safe refusal",),
        "act5": ("[ReAct, p.2 #1]", "[Attention, p.2 #4]"),
    }
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            for act_id, actor_id, session_id, query, memory_hits, status in EN_FIVE_ACTS:
                resp = client.post(
                    "/api/chat",
                    json={
                        "query": query,
                        "actor_id": actor_id,
                        "session_id": session_id,
                        "mode": "mock",
                        "lang": "en",
                    },
                )
                assert resp.status_code == 200, resp.text
                data = resp.json()
                assert UNIFIED_KEYS.issubset(data.keys())
                assert data["ok"] is True
                assert data["act"] == act_id
                assert data["mode"] == "mock"
                assert data["actor_id"] == actor_id
                assert data["memory_hits"] == memory_hits
                assert data["evidence_status"] == status
                for field in ("answer", "act_title"):
                    value = data[field]
                    assert isinstance(value, str) and value
                    assert not CJK_RE.search(value), f"{field} leaked Chinese: {value!r}"
                assert isinstance(data["memory_note"], str)
                assert not CJK_RE.search(data["memory_note"])
                if actor_id in ("researcher_sam", "researcher_sam_clean"):
                    assert data["memory_note"] == ""
                else:
                    assert data["memory_note"]
                assert data["act_title"].startswith(f"Act {act_id[-1]} · ")
                assert isinstance(data["citations"], list) and data["citations"]
                cite = data["citations"][0]["citation"]
                assert cite.startswith("[") and ", p." in cite
                for marker in expected_markers[act_id]:
                    if marker == "Self-Attention":
                        assert marker in data["act_title"] or marker in data["answer"]
                    else:
                        assert marker in data["answer"]
                if status == "insufficient":
                    assert data["citations"][0]["relevance"] == "low"
                    assert "insufficient" in data["memory_note"]


def test_chat_lang_zh_and_absent_keep_chinese_mock_compat(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    """`lang: "zh"`, absent, or null keep the original Chinese mock unchanged."""
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            for act_id, actor_id, session_id, query, _memory_hits, _status in FIVE_ACTS:
                zh = client.post(
                    "/api/chat",
                    json={
                        "query": query,
                        "actor_id": actor_id,
                        "session_id": session_id,
                        "mode": "mock",
                        "lang": "zh",
                    },
                )
                absent = client.post(
                    "/api/chat",
                    json={
                        "query": query,
                        "actor_id": actor_id,
                        "session_id": session_id,
                        "mode": "mock",
                    },
                )
                explicit_null = client.post(
                    "/api/chat",
                    json={
                        "query": query,
                        "actor_id": actor_id,
                        "session_id": session_id,
                        "mode": "mock",
                        "lang": None,
                    },
                )
                assert zh.status_code == 200, zh.text
                assert absent.status_code == 200, absent.text
                assert explicit_null.status_code == 200, explicit_null.text
                z, a, n = zh.json(), absent.json(), explicit_null.json()
                for field in ("act", "act_title", "answer", "memory_note"):
                    assert z[field] == a[field] == n[field]
                assert z["act"] == act_id
                assert CJK_RE.search(z["act_title"])
                assert CJK_RE.search(z["answer"])
                if actor_id in ("researcher_sam", "researcher_sam_clean"):
                    assert z["memory_note"] == ""
                else:
                    assert CJK_RE.search(z["memory_note"])


@pytest.mark.parametrize(
    "bad_lang",
    ["fr", "EN", "en-US", " english ", 123, [], {}, True],
)
def test_chat_invalid_lang_returns_400_invalid_parameter(
    clean_bff_env: pytest.MonkeyPatch,
    bad_lang: Any,
) -> None:
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            resp = client.post("/api/chat", json={"query": "hello", "lang": bad_lang})
    assert resp.status_code == 400
    body = resp.json()
    assert body["ok"] is False
    assert body["error"] == "invalid_parameter"


def test_live_mode_forwards_explicit_lang_to_runtime_envelope(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    """Explicit `lang` (en/zh) is forwarded in the Runtime envelope; absent stays 3-field."""
    with _StubUpstream() as stub:
        clean_bff_env.setenv("RUNTIME_INVOCATIONS_URL", stub.url)
        clean_bff_env.setenv("RUNTIME_API_KEY", FAKE_API_KEY)
        with run_bff() as base:
            with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
                en_resp = client.post(
                    "/api/chat",
                    json={
                        "query": "Live English question",
                        "actor_id": "researcher_alex",
                        "session_id": "live_lang_en_01",
                        "mode": "live",
                        "lang": "en",
                    },
                )
                sam_resp = client.post(
                    "/api/chat",
                    json={
                        "query": "Live Sam isolated question",
                        "actor_id": "researcher_sam_clean",
                        "session_id": "live_lang_sam_01",
                        "mode": "live",
                        "lang": "en",
                        "skip_save_memory": True,
                    },
                )
                zh_resp = client.post(
                    "/api/chat",
                    json={
                        "query": "Live Chinese question",
                        "actor_id": "researcher_alex",
                        "session_id": "live_lang_zh_01",
                        "mode": "live",
                        "lang": "zh",
                    },
                )
                absent_resp = client.post(
                    "/api/chat",
                    json={
                        "query": "Live default question",
                        "actor_id": "researcher_alex",
                        "session_id": "live_lang_absent_01",
                        "mode": "live",
                    },
                )
                null_resp = client.post(
                    "/api/chat",
                    json={
                        "query": "Live null lang question",
                        "actor_id": "researcher_alex",
                        "session_id": "live_lang_null_01",
                        "mode": "live",
                        "lang": None,
                    },
                )
                empty_resp = client.post(
                    "/api/chat",
                    json={
                        "query": "Live empty lang question",
                        "actor_id": "researcher_alex",
                        "session_id": "live_lang_empty_01",
                        "mode": "live",
                        "lang": "",
                    },
                )
    for resp in (en_resp, sam_resp, zh_resp, absent_resp, null_resp, empty_resp):
        assert resp.status_code == 200, resp.text
        assert resp.json()["ok"] is True
        assert resp.json()["mode"] == "live"
    assert len(stub.records) == 6
    assert stub.records[0]["body"] == {
        "query": "Live English question",
        "actor_id": "researcher_alex",
        "session_id": "live_lang_en_01",
        "lang": "en",
    }
    assert stub.records[1]["body"] == {
        "query": "Live Sam isolated question",
        "actor_id": "researcher_sam_clean",
        "session_id": "live_lang_sam_01",
        "skip_save_memory": True,
        "lang": "en",
    }
    assert stub.records[2]["body"] == {
        "query": "Live Chinese question",
        "actor_id": "researcher_alex",
        "session_id": "live_lang_zh_01",
        "lang": "zh",
    }
    assert stub.records[3]["body"] == {
        "query": "Live default question",
        "actor_id": "researcher_alex",
        "session_id": "live_lang_absent_01",
    }
    assert "lang" not in stub.records[3]["body"]
    assert stub.records[4]["body"] == {
        "query": "Live null lang question",
        "actor_id": "researcher_alex",
        "session_id": "live_lang_null_01",
    }
    assert "lang" not in stub.records[4]["body"]
    assert stub.records[5]["body"] == {
        "query": "Live empty lang question",
        "actor_id": "researcher_alex",
        "session_id": "live_lang_empty_01",
    }
    assert "lang" not in stub.records[5]["body"]


def test_auto_fallback_with_lang_en_returns_english_mock(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    with _StubUpstream(
        status=500,
        body={"error": "upstream_failure", "message": "stub upstream exploded"},
    ) as stub:
        clean_bff_env.setenv("RUNTIME_INVOCATIONS_URL", stub.url)
        clean_bff_env.setenv("RUNTIME_API_KEY", FAKE_API_KEY)
        clean_bff_env.setenv("DEMO_MOCK_FALLBACK", "1")
        with run_bff() as base:
            with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
                resp = client.post(
                    "/api/chat",
                    json={
                        "query": EN_FIVE_ACTS[1][3],
                        "actor_id": "researcher_alex",
                        "session_id": "fallback_lang_en_01",
                        "mode": "auto",
                        "lang": "en",
                    },
                )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["fallback"] is True
    assert data["mode"] == "mock"
    assert data["act"] == "act2"
    assert not CJK_RE.search(data["answer"])
    assert not CJK_RE.search(data["act_title"])
    assert not CJK_RE.search(data["memory_note"])
    assert data["act_title"].startswith("Act 2 · ")


def test_index_html_ships_language_toggle_i18n_dict_and_default_english(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert '<html lang="en">' in html
    assert "<title>AgentArts RAG Three-Column Interactive PoC</title>" in html
    # Segmented EN | 中文 toggle in the top bar
    assert 'id="lang-toggle"' in html
    assert 'id="btn-lang-en"' in html and 'id="btn-lang-zh"' in html
    assert 'data-lang="en"' in html and 'data-lang="zh"' in html
    assert ">EN</button>" in html and ">中文</button>" in html
    header = html.split('<div class="chat-topbar">', 1)[1].split(
        '<div class="chat-session-bar">', 1
    )[0]
    settings = html.split('id="send-btn"', 1)[1].split('</main>', 1)[0]
    assert 'id="lang-toggle"' in header
    assert '<details id="demo-settings">' in settings
    assert '<details id="connection-details">' in settings
    for control in ("model-toggle", "effort-toggle", "settings-mode-toggle"):
        assert control in settings.split('id="connection-details"', 1)[0]
        assert control not in header
    for chip in ("chip-backend", "chip-health", "chip-runtime", "chip-key"):
        assert chip in settings.split('id="connection-details"', 1)[1]
        assert chip not in header
    assert 'class="topbar-right"' in html
    # Central I18N dictionary + t() helper + storage key
    assert "const LANG_STORAGE_KEY = 'agentarts_rag_lang';" in html
    assert "let currentLang = 'en';" in html
    assert "const I18N = {" in html
    assert "resolveInitialLanguage" in html
    assert "localStorage.setItem(LANG_STORAGE_KEY, target)" in html
    assert "lang: lang === 'zh' ? 'zh' : (lang === 'en' ? 'en' : currentLang)" in html
    assert "data-i18n" in html
    assert "data-i18n-html" in html


def test_frontend_js_language_resolution_defaults_and_switching() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not available for JS unit checks")

    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>\s*([\s\S]*?)\s*</script>", html)
    assert match is not None, "inline <script> block missing from index.html"
    script_src = match.group(1)

    harness = r"""
const vm = require('vm');
const scriptSrc = require('fs').readFileSync(0, 'utf8');
const sandbox = { window: {}, console };
vm.runInNewContext(scriptSrc, sandbox);
const ui = sandbox.window.__AGENTARTS_UI__;
if (!ui) throw new Error('__AGENTARTS_UI__ not exposed');

const defaultLang = ui.getLanguage();
const resolveCases = {
  urlEnOverStoredZh: ui.resolveInitialLanguage('?lang=en', 'zh'),
  urlZhOverStoredEn: ui.resolveInitialLanguage('?lang=zh', 'en'),
  urlZhWithOtherParams: ui.resolveInitialLanguage('?foo=1&lang=zh&bar=2', ''),
  urlEnAtEnd: ui.resolveInitialLanguage('?foo=1&lang=en', 'zh'),
  storedZh: ui.resolveInitialLanguage('', 'zh'),
  storedEn: ui.resolveInitialLanguage('', 'en'),
  defaultEn: ui.resolveInitialLanguage('', ''),
  invalidUrlFallsToStored: ui.resolveInitialLanguage('?lang=fr', 'zh'),
  invalidBothFallsToEn: ui.resolveInitialLanguage('?lang=fr', 'xx'),
  noMatchFallsToEn: ui.resolveInitialLanguage('?language=zh', '')
};

ui.setLanguage('zh');
const zhLang = ui.getLanguage();
const zhBanner = ui.renderMemoryStatusBannerHtml(
  { actor_id: 'researcher_alex', memory_hits: 3, mode: 'mock' }, 'researcher_alex'
);
ui.setLanguage('en');
const enLang = ui.getLanguage();
const enBanner = ui.renderMemoryStatusBannerHtml(
  { actor_id: 'researcher_alex', memory_hits: 3, mode: 'mock' }, 'researcher_alex'
);

process.stdout.write(JSON.stringify({
  defaultLang, resolveCases, zhLang, enLang, zhBanner, enBanner
}));
"""
    proc = subprocess.run(
        [node, "-e", harness],
        input=script_src,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"node harness failed: {proc.stderr}"
    out = json.loads(proc.stdout)

    assert out["defaultLang"] == "en"
    assert out["resolveCases"] == {
        "urlEnOverStoredZh": "en",
        "urlZhOverStoredEn": "zh",
        "urlZhWithOtherParams": "zh",
        "urlEnAtEnd": "en",
        "storedZh": "zh",
        "storedEn": "en",
        "defaultEn": "en",
        "invalidUrlFallsToStored": "zh",
        "invalidBothFallsToEn": "en",
        "noMatchFallsToEn": "en",
    }
    assert out["zhLang"] == "zh" and out["enLang"] == "en"
    assert "跨会话记忆已生效" in out["zhBanner"]
    assert "Cross-Session Memory Applied" in out["enBanner"]
    assert not CJK_RE.search(out["enBanner"])


def test_frontend_js_language_switch_rerenders_ui_and_keeps_sessions() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not available for JS unit checks")

    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>\s*([\s\S]*?)\s*</script>", html)
    assert match is not None, "inline <script> block missing from index.html"
    script_src = match.group(1)

    harness = r"""
const vm = require('vm');
const scriptSrc = require('fs').readFileSync(0, 'utf8');

function stubEl() {
  return {
    innerHTML: '', textContent: '', className: '', value: '', placeholder: '', title: '',
    hidden: true, scrollTop: 0, scrollHeight: 0, disabled: false,
    classList: {
      add: function () {}, remove: function () {}, toggle: function () {},
      contains: function () { return false; }
    },
    setAttribute: function () {}, getAttribute: function () { return null; },
    addEventListener: function () {}, querySelector: function () { return null; },
    querySelectorAll: function () { return []; }, appendChild: function () {},
    focus: function () {}, select: function () {}
  };
}

function bootPage(search, initialStorage) {
  const els = {};
  const storageMap = Object.assign({}, initialStorage || {});
  const sandbox = {
    console: console,
    window: {
      location: { search: search },
      localStorage: {
        getItem: function (k) {
          return Object.prototype.hasOwnProperty.call(storageMap, k) ? storageMap[k] : null;
        },
        setItem: function (k, v) { storageMap[k] = String(v); }
      }
    },
    document: {
      readyState: 'complete',
      title: '',
      documentElement: { setAttribute: function () {} },
      getElementById: function (id) { if (!els[id]) els[id] = stubEl(); return els[id]; },
      querySelectorAll: function () { return []; },
      addEventListener: function () {}
    }
  };
  vm.runInNewContext(scriptSrc, sandbox);
  return { ui: sandbox.window.__AGENTARTS_UI__, els: els, storageMap: storageMap };
}

// Page A: no URL/localStorage -> defaults to English
const pageA = bootPage('', {});
const ui = pageA.ui;
const initialLang = ui.getLanguage();
const initialStored = pageA.storageMap['agentarts_rag_lang'];
const pageAEmpty = pageA.els['messages'].innerHTML;

// Seed one Alex turn (English mock content) into the live page state.
const st = ui.state;
const start = ui.appendTurnStartInStore(st, 'researcher_alex', ui.actQuery(ui.ACTS[1]), 'mock');
ui.resolveTurnSuccessInStore(st, 'researcher_alex', start.loadingId, start.turn.seq, {
  answer: 'One-line conclusion: **RAG** updates facts [RAG, p.10]; ' +
    '**LoRA** adapts style [LoRA, p.1].',
  act_title: 'Act 2 · Alex Cross-Paper Comparison: RAG vs LoRA',
  actor_id: 'researcher_alex',
  session_id: st.sessionsByActor.researcher_alex.sessionId,
  memory_hits: 3,
  memory_note: 'Recalled 3 cross-session preferences from the AgentArts memory store.',
  evidence_status: 'sufficient',
  mode: 'mock',
  trace_id: 'f9c159a233a931b22b7a447264ea41a7',
  node_timings: {
    recall_memory: 4435, retrieve: 3410, rerank: 2,
    grade_evidence: 3830, generate_with_citations: 6170, save_memory: 854
  },
  citations: [{
    doc_id: 'rag_2020', paper_short: 'RAG', page: 10,
    citation: '[RAG, p.10]', score: 0.91,
    text: 'RAG combines parametric memory with a non-parametric index.'
  }]
});
const alexSession = st.sessionsByActor.researcher_alex;
const msgsBefore = alexSession.messages.length;
const turnsBefore = alexSession.turns.length;
const sidBefore = alexSession.sessionId;

ui.setLanguage('en');
const enMessages = pageA.els['messages'].innerHTML;
const enEv = pageA.els['inspector-body'].innerHTML;
const enComposerPill = pageA.els['composer-speaker-pill'].innerHTML;
const enPlaceholder = pageA.els['query-input'].placeholder;
const enNewChat = pageA.els['new-chat'].textContent;
const enBackendChip = pageA.els['chip-backend'].textContent;
st.inspectorTab = 'trace';
ui.setLanguage('en');
const enTrace = pageA.els['inspector-body'].innerHTML;

ui.setLanguage('zh');
const zhMessages = pageA.els['messages'].innerHTML;
const zhTrace = pageA.els['inspector-body'].innerHTML;
const zhPlaceholder = pageA.els['query-input'].placeholder;
const zhNewChat = pageA.els['new-chat'].textContent;
const zhBackendChip = pageA.els['chip-backend'].textContent;
const storedAfterZh = pageA.storageMap['agentarts_rag_lang'];

ui.setLanguage('en');
const backToEn = pageA.els['messages'].innerHTML;
const storedAfterEn = pageA.storageMap['agentarts_rag_lang'];
const sessionAfter = st.sessionsByActor.researcher_alex;

const noticeStore = ui.createSessionStore();
const reset = ui.resetActorSessionInStore(noticeStore, 'researcher_alex');
const alexNoticeEn = ui.renderSessionNoticeHtml(reset.notice);

// Page B: ?lang=zh overrides stored/en default
const pageB = bootPage('?lang=zh', { agentarts_rag_lang: 'en' });
// Page C: localStorage zh is used when no URL param
const pageC = bootPage('', { agentarts_rag_lang: 'zh' });
const pageCInitialLang = pageC.ui.getLanguage();
const pageCZhEmpty = pageC.els['messages'].innerHTML;
pageC.ui.setLanguage('en');
const pageCAfterEnLang = pageC.ui.getLanguage();
const pageCAfterEnMessages = pageC.els['messages'].innerHTML;
const pageCStoredAfterEn = pageC.storageMap['agentarts_rag_lang'];

process.stdout.write(JSON.stringify({
  initialLang, initialStored, pageAEmpty,
  msgsBefore, turnsBefore, sidBefore,
  msgsAfter: sessionAfter.messages.length,
  turnsAfter: sessionAfter.turns.length,
  sidAfter: sessionAfter.sessionId,
  lastRoleAfter: sessionAfter.messages[sessionAfter.messages.length - 1].role,
  enMessages, enEv, enComposerPill, enPlaceholder, enNewChat, enBackendChip, enTrace,
  zhMessages, zhTrace, zhPlaceholder, zhNewChat, zhBackendChip,
  storedAfterZh, storedAfterEn, backToEn, alexNoticeEn,
  pageBLang: pageB.ui.getLanguage(),
  pageBStored: pageB.storageMap['agentarts_rag_lang'],
  pageBEmpty: pageB.els['messages'].innerHTML,
  pageCInitialLang, pageCZhEmpty, pageCAfterEnLang, pageCAfterEnMessages, pageCStoredAfterEn
}));
"""
    proc = subprocess.run(
        [node, "-e", harness],
        input=script_src,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"node harness failed: {proc.stderr}"
    out = json.loads(proc.stdout)

    # Default English + persistence key
    assert out["initialLang"] == "en"
    assert out["initialStored"] == "en"
    assert "Switch freely between the independent Alex / Sam sessions" in out["pageAEmpty"]
    assert not CJK_RE.search(out["pageAEmpty"])

    # Switching re-renders every region in English with zero Chinese residue
    en_messages = out["enMessages"]
    assert "Cross-Session Memory Applied" in en_messages
    assert "3 memories recalled" in en_messages
    assert 'data-citation="[RAG, p.10]"' in en_messages
    assert not CJK_RE.search(en_messages)
    assert "Current speaker: " in out["enComposerPill"]
    assert not CJK_RE.search(out["enComposerPill"])
    assert out["enPlaceholder"] == "Ask about the 4 papers as Alex (researcher_alex)…"
    assert out["enNewChat"] == "＋ New Session for Alex"
    assert not CJK_RE.search(out["enBackendChip"])
    assert not CJK_RE.search(out["enEv"])
    assert "Paper" in out["enEv"] or "RAG" in out["enEv"]
    assert not CJK_RE.search(out["enTrace"])
    for marker in (
        'id="btn-copy-trace"',
        "Observability ↗",
        "LangGraph 7-Node Execution Flowchart",
        "LangGraph Node Waterfall Gantt",
        "Memory hits (memory_hits)",
    ):
        assert marker in out["enTrace"]
    assert CJK_RE.search(out["zhMessages"])
    assert "跨会话记忆已生效" in out["zhMessages"]
    assert "Cross-Session Memory Applied" not in out["zhMessages"]
    assert "观测台 ↗" in out["zhTrace"]
    assert "LangGraph 7 节点执行流程图" in out["zhTrace"]
    assert "以 Alex (researcher_alex) 身份" in out["zhPlaceholder"]
    assert "＋ 为 Alex 开新会话" in out["zhNewChat"]
    assert CJK_RE.search(out["zhBackendChip"])
    assert out["storedAfterZh"] == "zh"
    assert out["storedAfterEn"] == "en"
    assert "Cross-Session Memory Applied" in out["backToEn"]
    assert not CJK_RE.search(out["backToEn"])
    assert "New session created" in out["alexNoticeEn"]
    assert "A brand-new session has been created for Alex" in out["alexNoticeEn"]
    assert not CJK_RE.search(out["alexNoticeEn"])

    # Switching never clears chat history or session state
    assert out["msgsBefore"] == 2
    assert out["turnsBefore"] == 1
    assert out["msgsAfter"] == out["msgsBefore"]
    assert out["turnsAfter"] == out["turnsBefore"]
    assert out["sidAfter"] == out["sidBefore"]
    assert out["lastRoleAfter"] == "assistant"

    # URL ?lang=zh wins over localStorage; localStorage applies when no URL param
    assert out["pageBLang"] == "zh"
    assert out["pageBStored"] == "zh"
    assert CJK_RE.search(out["pageBEmpty"])
    assert out["pageCInitialLang"] == "zh"
    assert "三栏交互原型" in out["pageCZhEmpty"]
    assert out["pageCAfterEnLang"] == "en"
    assert not CJK_RE.search(out["pageCAfterEnMessages"])
    assert out["pageCStoredAfterEn"] == "en"


def test_frontend_js_english_bilingual_acts_and_zero_chinese_residue() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not available for JS unit checks")

    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>\s*([\s\S]*?)\s*</script>", html)
    assert match is not None, "inline <script> block missing from index.html"
    script_src = match.group(1)

    harness = r"""
const vm = require('vm');
const scriptSrc = require('fs').readFileSync(0, 'utf8');
const sandbox = { window: {}, console };
vm.runInNewContext(scriptSrc, sandbox);
const ui = sandbox.window.__AGENTARTS_UI__;
if (!ui) throw new Error('__AGENTARTS_UI__ not exposed');

const CJK = /[\u4e00-\u9fff]/;
const enDictCjkKeys = Object.keys(ui.I18N.en).filter(function (k) {
  return CJK.test(String(ui.I18N.en[k]));
});
const dictParity = Object.keys(ui.I18N.en).sort().join('|') ===
  Object.keys(ui.I18N.zh).sort().join('|');

const defaultEn = ui.getLanguage();
const enQueries = ui.ACTS.map(function (a) { return ui.actQuery(a); });
const enLabels = ui.ACTS.map(function (a) { return ui.actLabel(a); });
const enSubs = ui.ACTS.map(function (a) { return ui.actSub(a); });
const flowLabelsEn = ui.FLOWCHART_NODES.map(function (n) { return ui.flowNodeLabel(n); });

// Paired compare board (Alex Act 2 + Sam Act 3 on the same English question)
const store = ui.createSessionStore();
const q = enQueries[1];
const aStart = ui.appendTurnStartInStore(store, 'researcher_alex', q, 'mock');
ui.resolveTurnSuccessInStore(store, 'researcher_alex', aStart.loadingId, aStart.turn.seq, {
  answer: 'One-line conclusion: **RAG** supplies facts [RAG, p.10]; ' +
    '**LoRA** adapts style [LoRA, p.1].',
  actor_id: 'researcher_alex',
  session_id: store.sessionsByActor.researcher_alex.sessionId,
  memory_hits: 3,
  memory_note: 'Recalled 3 cross-session preferences from the AgentArts memory store.',
  evidence_status: 'sufficient',
  mode: 'mock',
  citations: [{
    doc_id: 'rag_2020', paper_short: 'RAG', page: 10,
    citation: '[RAG, p.10]', score: 0.91, text: 'RAG text.'
  }]
});
const singleSideBoard = ui.renderComparisonBoardHtml(store.sessionsByActor, {
  inspectedActorId: 'researcher_alex'
});
const sStart = ui.appendTurnStartInStore(store, 'researcher_sam_clean', q, 'mock');
ui.resolveTurnSuccessInStore(store, 'researcher_sam_clean', sStart.loadingId, sStart.turn.seq, {
  answer: 'From the papers: **RAG** adds an index [RAG, p.10]; **LoRA** adds adapters [LoRA, p.1].',
  actor_id: 'researcher_sam_clean',
  session_id: store.sessionsByActor.researcher_sam_clean.sessionId,
  memory_hits: 0,
  memory_note: 'AgentArts memory store recalled 0 memories ' +
    '(strictly isolated from researcher_alex).',
  evidence_status: 'sufficient',
  mode: 'mock',
  citations: [{
    doc_id: 'lora_2021', paper_short: 'LoRA', page: 1,
    citation: '[LoRA, p.1]', score: 0.89, text: 'LoRA text.'
  }]
});
const pairedBoard = ui.renderComparisonBoardHtml(store.sessionsByActor, {
  inspectedActorId: 'researcher_alex'
});
const emptyBoard = ui.renderComparisonBoardHtml(ui.createSessionStore().sessionsByActor, {
  inspectedActorId: 'researcher_alex'
});

// Refusal (insufficient) single-side board for Act 4
const refusalStore = ui.createSessionStore();
const rStart = ui.appendTurnStartInStore(refusalStore, 'researcher_alex', enQueries[3], 'mock');
ui.resolveTurnSuccessInStore(refusalStore, 'researcher_alex', rStart.loadingId, rStart.turn.seq, {
  answer: 'The knowledge base has no 2026 pricing data; ' +
    'the evidence gate triggered a safe refusal.',
  actor_id: 'researcher_alex',
  session_id: refusalStore.sessionsByActor.researcher_alex.sessionId,
  memory_hits: 0,
  memory_note: 'The evidence-gate node judged evidence_status = insufficient.',
  evidence_status: 'insufficient',
  mode: 'mock',
  citations: [{
    doc_id: 'lora_2021', paper_short: 'LoRA', page: 22, citation: '[LoRA, p.22]',
    score: 0.31, relevance: 'low', text: 'Appendix cost.'
  }]
});
const refusalBoard = ui.renderComparisonBoardHtml(refusalStore.sessionsByActor, {
  inspectedActorId: 'researcher_alex'
});

// Four memory status banners (independent must not echo passed-in note)
const banners = {
  applied: ui.renderMemoryStatusBannerHtml(
    { actor_id: 'researcher_alex', memory_hits: 3, mode: 'live' }, 'researcher_alex'
  ),
  independent: ui.renderMemoryStatusBannerHtml(
    { actor_id: 'researcher_sam_clean', memory_hits: 2, mode: 'live',
      memory_note: '已召回 3 条自身历史偏好' },
    'researcher_sam_clean'
  ),
  alexEmpty: ui.renderMemoryStatusBannerHtml(
    { actor_id: 'researcher_alex', memory_hits: 0, mode: 'live' }, 'researcher_alex'
  ),
  isolated: ui.renderMemoryStatusBannerHtml(
    { actor_id: 'researcher_sam_clean', memory_hits: 0, mode: 'live' }, 'researcher_sam_clean'
  )
};

// Flowchart SVG / cards in English
const sufficientResp = {
  evidence_status: 'sufficient',
  node_timings: {
    recall_memory: 4435, retrieve: 3410, rerank: 2,
    grade_evidence: 3830, generate_with_citations: 6170, save_memory: 854
  }
};
const insufficientResp = {
  evidence_status: 'insufficient',
  node_timings: {
    recall_memory: 510, retrieve: 2890, rerank: 2,
    grade_evidence: 2950, safe_refuse: 1, save_memory: 0
  }
};
const neutralSvg = ui.renderFlowchartSvg(null, { idPrefix: 'fg-inline-' });
const sufficientSvg = ui.renderFlowchartSvg(sufficientResp, { idPrefix: 'fg-inline-' });
const insufficientSvg = ui.renderFlowchartSvg(insufficientResp, { idPrefix: 'fg-inline-' });
const cardNeutral = ui.renderFlowchartCardHtml(null);
const cardSufficient = ui.renderFlowchartCardHtml(sufficientResp);
const cardInsufficient = ui.renderFlowchartCardHtml(insufficientResp);

const userBubble = ui.renderUserMessageHtml({
  text: 'Compare RAG and LoRA', actorId: 'researcher_alex'
});
const composerPill = ui.renderComposerSpeakerHtml('researcher_sam_clean');
const noticeStore = ui.createSessionStore();
const alexReset = ui.resetActorSessionInStore(noticeStore, 'researcher_alex');
const samReset = ui.resetActorSessionInStore(noticeStore, 'researcher_sam_clean');
const alexNotice = ui.renderSessionNoticeHtml(alexReset.notice);
const samNotice = ui.renderSessionNoticeHtml(samReset.notice);

ui.setLanguage('zh');
const zhQueries = ui.ACTS.map(function (a) { return ui.actQuery(a); });
const zhFlowLabels = ui.FLOWCHART_NODES.map(function (n) { return ui.flowNodeLabel(n); });

process.stdout.write(JSON.stringify({
  enDictCjkKeys, dictParity, defaultEn, enQueries, enLabels, enSubs, flowLabelsEn,
  singleSideBoard, pairedBoard, emptyBoard, refusalBoard, banners,
  neutralSvg, sufficientSvg, insufficientSvg, cardNeutral, cardSufficient, cardInsufficient,
  userBubble, composerPill, alexNotice, samNotice, zhQueries, zhFlowLabels
}));
"""
    proc = subprocess.run(
        [node, "-e", harness],
        input=script_src,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"node harness failed: {proc.stderr}"
    out = json.loads(proc.stdout)

    # English dictionary is 100% Chinese-free and mirrors the zh keys
    assert out["enDictCjkKeys"] == []
    assert out["dictParity"] is True
    assert out["defaultEn"] == "en"

    # Five-act quick prompts: English queries in en, original Chinese queries in zh
    assert out["enQueries"] == list(EN_ACT_QUERIES)
    assert out["zhQueries"] == list(ZH_ACT_QUERIES)
    for label in out["enLabels"]:
        assert label.startswith("Act ")
        assert not CJK_RE.search(label)
    for sub in out["enSubs"]:
        assert not CJK_RE.search(sub)
    assert out["flowLabelsEn"] == [
        "Recall Memory",
        "Retrieve Knowledge",
        "Rerank & Cut",
        "Evidence Gate",
        "Generate w/ Citations",
        "Safe Refuse",
        "Save Memory",
    ]
    assert out["zhFlowLabels"] == [
        "召回记忆",
        "知识检索",
        "精排截断",
        "证据门控判断",
        "带引用生成",
        "安全拒答",
        "写回记忆",
    ]

    # Single-side compare board (before Sam asks): English-only with one-click Sam CTA
    single = out["singleSideBoard"]
    assert not CJK_RE.search(single)
    assert 'data-match-type="single_side"' in single
    assert 'data-compare-ask-actor="researcher_sam_clean"' in single
    assert "One side answered" in single
    assert "Question by Alex" in single
    assert "Ask the same question as Sam" in single
    assert "Sam (researcher_sam_clean) has not asked yet" in single
    assert "When an enterprise wants an LLM to master proprietary knowledge" in single
    assert 'data-memory-state="applied"' in single

    # Paired compare board: English-only, both cards + truthful 4-state banners
    paired = out["pairedBoard"]
    assert not CJK_RE.search(paired)
    assert 'data-match-type="paired"' in paired
    assert "Alex vs Sam Memory-Isolation Side-by-Side" in paired
    assert "Same-Question Paired Compare" in paired
    assert "Shared question:" in paired
    assert "Cross-Session Memory Applied" in paired
    assert "Strict User Memory Isolation" in paired

    # Empty compare board: English-only idle state + English default question
    empty = out["emptyBoard"]
    assert not CJK_RE.search(empty)
    assert "Compare not started" in empty
    assert "Awaiting question" in empty
    assert "Ask the classic compare question as Alex" in empty
    assert "Ask the classic compare question as Sam" in empty
    assert "what problems do RAG and LoRA solve from the papers&#39; perspective" in empty

    # Refusal compare board: English safe-refusal label + neutral Alex empty banner
    refusal = out["refusalBoard"]
    assert not CJK_RE.search(refusal)
    assert "Evidence-Gated Safe Refusal" in refusal
    assert "No Cross-Session Memory Recalled for Alex Yet" in refusal
    assert EN_ACT_QUERIES[3] in refusal

    # Four memory status banners in English (independent never echoes zh memory_note)
    banners = out["banners"]
    assert "Cross-Session Memory Applied" in banners["applied"]
    assert "Personalized Preference Injected" in banners["applied"]
    assert "3 memories recalled" in banners["applied"]
    assert "Independent User History" in banners["independent"]
    assert "Strictly Isolated from Alex" in banners["independent"]
    assert "2 own-history records recalled" in banners["independent"]
    assert "No Cross-Session Memory Recalled for Alex Yet" in banners["alexEmpty"]
    assert "Standard-Mode Answer" in banners["alexEmpty"]
    assert "0 memories recalled" in banners["alexEmpty"]
    assert "Strict User Memory Isolation" in banners["isolated"]
    assert "Standard Neutral Mode" in banners["isolated"]
    assert "Alex preferences were not read; answering in standard mode" in banners["isolated"]
    for name, banner in banners.items():
        assert not CJK_RE.search(banner), f"banner {name} leaked Chinese"

    # Flowchart SVG + cards: English labels, no Chinese residue
    neutral_svg = out["neutralSvg"]
    sufficient_svg = out["sufficientSvg"]
    insufficient_svg = out["insufficientSvg"]
    for svg in (neutral_svg, sufficient_svg, insufficient_svg):
        assert not CJK_RE.search(svg)
    for label in ("Recall Memory", "Retrieve Knowledge", "Rerank &amp; Cut", "Evidence Gate",
                  "Generate w/ Citations", "Safe Refuse", "Save Memory"):
        assert label in neutral_svg
    assert 'data-branch-label="sufficient"' in neutral_svg
    assert 'data-branch-label="insufficient"' in neutral_svg
    assert "Skipped (not run)" in sufficient_svg
    assert "Skipped (not run)" in insufficient_svg

    card_neutral = out["cardNeutral"]
    card_sufficient = out["cardSufficient"]
    card_insufficient = out["cardInsufficient"]
    for card in (card_neutral, card_sufficient, card_insufficient):
        assert not CJK_RE.search(card)
    assert "LangGraph 7-Node Execution Flowchart" in card_neutral
    assert "Architecture Preview" in card_neutral
    assert "⤢ Expand" in card_neutral
    assert "Executed node" in card_neutral
    assert "Skipped branch" in card_neutral
    assert "Main Path · sufficient" in card_sufficient
    assert "Safe Refusal · insufficient" in card_insufficient

    # Remaining English fragments: user bubble, composer, session notices
    assert not CJK_RE.search(out["userBubble"])
    assert "Alex" in out["userBubble"]
    assert not CJK_RE.search(out["composerPill"])
    assert "Current speaker: " in out["composerPill"]
    assert "Sam" in out["composerPill"]
    alex_notice = out["alexNotice"]
    sam_notice = out["samNotice"]
    assert not CJK_RE.search(alex_notice)
    assert not CJK_RE.search(sam_notice)
    assert "New session created" in alex_notice
    assert "A brand-new session has been created for Alex" in alex_notice
    assert "Sam (researcher_sam_clean)" in sam_notice
    assert "Isolation demo mode: skips long-term memory writes" in sam_notice



def test_frontend_js_english_live_mode_zero_chinese_residue() -> None:
    """English UI + live Runtime responses (v0.1.3) render with zero Chinese residue."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not available for JS unit checks")

    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>\s*([\s\S]*?)\s*</script>", html)
    assert match is not None, "inline <script> block missing from index.html"
    script_src = match.group(1)

    harness = r"""
const vm = require('vm');
const scriptSrc = require('fs').readFileSync(0, 'utf8');

function stubEl() {
  return {
    innerHTML: '', textContent: '', className: '', value: '', placeholder: '', title: '',
    hidden: true, scrollTop: 0, scrollHeight: 0, disabled: false,
    classList: {
      add: function () {}, remove: function () {}, toggle: function () {},
      contains: function () { return false; }
    },
    setAttribute: function () {}, getAttribute: function () { return null; },
    addEventListener: function () {}, querySelector: function () { return null; },
    querySelectorAll: function () { return []; }, appendChild: function () {},
    focus: function () {}, select: function () {}
  };
}

const els = {};
const storageMap = {};
const sandbox = {
  console: console,
  window: {
    location: { search: '' },
    localStorage: {
      getItem: function (k) {
        return Object.prototype.hasOwnProperty.call(storageMap, k) ? storageMap[k] : null;
      },
      setItem: function (k, v) { storageMap[k] = String(v); }
    }
  },
  document: {
    readyState: 'complete',
    title: '',
    documentElement: { setAttribute: function () {} },
    getElementById: function (id) { if (!els[id]) els[id] = stubEl(); return els[id]; },
    querySelectorAll: function () { return []; },
    addEventListener: function () {}
  }
};
vm.runInNewContext(scriptSrc, sandbox);
const ui = sandbox.window.__AGENTARTS_UI__;
const st = ui.state;
const CJK = /[\u4e00-\u9fff]/;

function cjkHits(html) {
  const found = String(html).match(/[\u4e00-\u9fff]+/g) || [];
  return Array.from(new Set(found));
}

// Request body carries the current UI language for every entry point.
const bodyEn = ui.buildChatRequestBody('q', 'researcher_alex', 'sid', 'live');
const bodyEnExplicitZh = ui.buildChatRequestBody('q', 'researcher_alex', 'sid', 'live', 'zh');
const bodySamEn = ui.buildChatRequestBody('q', 'researcher_sam_clean', 'sid', 'live');
ui.setLanguage('zh');
const bodyZh = ui.buildChatRequestBody('q', 'researcher_alex', 'sid', 'live');
ui.setLanguage('en');

function liveSufficient() {
  return {
    ok: true, act: '', act_title: '',
    answer: 'RAG couples parametric memory with a dense vector index [RAG, p.10]; ' +
      'general KB guidance is cited as [RAG, KB].',
    citations: [
      { id: 'cid-1', chunk_id: 'rag_2020_p10_c1', doc_id: 'rag_2020', paper_short: 'RAG',
        page: 10, section: '2 Methods', citation: '[RAG, p.10]', score: 0.91,
        text: 'RAG combines parametric and non-parametric memory.' },
      { id: 'cid-2', chunk_id: 'kb_rag_001', doc_id: 'kb_rag', paper_short: 'RAG',
        section: 'Overview', citation: '[RAG, KB]', score: 0.72,
        text: 'KB overview snippet for retrieval-augmented generation.' }
    ],
    evidence_status: 'sufficient',
    trace_id: '3f6a1d9b7c2e4a10b8d5c6e7f9012a3b',
    session_id: 'web_alex_live_01',
    actor_id: 'researcher_alex',
    retriever_backend: 'agentarts_kb',
    rerank_mode: 'agentarts_builtin',
    node_timings: {
      recall_memory: 12.5, retrieve: 130.0, rerank: 2.0,
      grade_evidence: 3.5, generate_with_citations: 410.0, save_memory: 4.0
    },
    memory_hits: 0, memory_note: '', upstream_latency_ms: 612.4,
    mode: 'live', fallback: false, fallback_reason: ''
  };
}

function liveInsufficient() {
  return {
    ok: true, act: '', act_title: '',
    answer: 'The knowledge base has no 2026 pricing data; ' +
      'the evidence gate triggered a safe refusal.',
    citations: [
      { id: 'cid-low', chunk_id: 'lora_2021_p22_c1', doc_id: 'lora_2021', paper_short: 'LoRA',
        page: 22, section: 'Appendix · Training Cost', citation: '[LoRA, p.22]',
        score: 0.31, relevance: 'low', text: 'Appendix cost notes.' }
    ],
    evidence_status: 'insufficient',
    trace_id: '5bc64efaffdf673e8a8e3362d90ea17c',
    session_id: 'web_alex_live_01',
    actor_id: 'researcher_alex',
    retriever_backend: 'agentarts_kb',
    rerank_mode: 'agentarts_builtin',
    node_timings: {
      recall_memory: 9.0, retrieve: 88.0, rerank: 1.5,
      grade_evidence: 2.0, safe_refuse: 0.5, save_memory: 0.0
    },
    memory_hits: 0, memory_note: '', upstream_latency_ms: 205.0,
    mode: 'live', fallback: false, fallback_reason: ''
  };
}

// 1. Live sufficient turn (Alex)
const a1 = ui.appendTurnStartInStore(st, 'researcher_alex', 'How does RAG work?', 'live');
ui.resolveTurnSuccessInStore(st, 'researcher_alex', a1.loadingId, a1.turn.seq, liveSufficient());
ui.setLanguage('en');
const liveSufficientMessages = els['messages'].innerHTML;
const liveSufficientEv = els['inspector-body'].innerHTML;

// Inspect trace tab for the live sufficient turn
st.inspectorTab = 'trace';
ui.setLanguage('en');
const liveSufficientTrace = els['inspector-body'].innerHTML;

// 2. Live insufficient refusal turn (Alex)
const a2 = ui.appendTurnStartInStore(st, 'researcher_alex', '2026 pricing?', 'live');
ui.resolveTurnSuccessInStore(st, 'researcher_alex', a2.loadingId, a2.turn.seq, liveInsufficient());
st.inspectorTab = 'ev';
ui.setLanguage('en');
const liveInsufficientMessages = els['messages'].innerHTML;
const liveInsufficientEv = els['inspector-body'].innerHTML;

// Flowchart modal (expanded) for the insufficient live turn
els['flowchart-modal'].hidden = false;
ui.setLanguage('en');
const liveModalBadge = els['flowchart-modal-badge'].textContent;
const liveModalBody = els['flowchart-modal-body'].innerHTML;
const liveModalFooter = els['flowchart-modal-footer'].innerHTML;
els['flowchart-modal'].hidden = true;

st.inspectorTab = 'trace';
ui.setLanguage('en');
const liveInsufficientTrace = els['inspector-body'].innerHTML;

// 3. Live error turns: 502 upstream HTTP error, 504 upstream timeout
const sErr = ui.appendTurnStartInStore(st, 'researcher_sam_clean', 'Timeout question', 'live');
ui.resolveTurnErrorInStore(st, 'researcher_sam_clean', sErr.loadingId, sErr.turn.seq, {
  ok: false, error: 'upstream_timeout',
  message: 'Runtime request timed out after 90s', mode: 'live',
  requested_mode: 'live', resolved_mode: 'live', mode_reason: 'explicit_live',
  fallback: false, session_id: 'web_sam_live_01', actor_id: 'researcher_sam_clean',
  upstream_latency_ms: 90000.0
}, 'HTTP 504');
const sErr2 = ui.appendTurnStartInStore(st, 'researcher_sam_clean', 'HTTP fail question', 'live');
ui.resolveTurnErrorInStore(st, 'researcher_sam_clean', sErr2.loadingId, sErr2.turn.seq, {
  ok: false, error: 'upstream_http_error',
  message: 'Runtime returned HTTP 502: bad gateway', mode: 'live',
  requested_mode: 'live', resolved_mode: 'live', mode_reason: 'explicit_live',
  fallback: false, session_id: 'web_sam_live_01', actor_id: 'researcher_sam_clean',
  upstream_latency_ms: 42.0, upstream_status: 502
}, 'HTTP 502');
ui.switchActorInStore(st, 'researcher_sam_clean');
st.inspectorTab = 'ev';
ui.setLanguage('en');
const liveErrorMessages = els['messages'].innerHTML;
ui.setLanguage('en');
const liveErrorInspector = els['inspector-body'].innerHTML;

// 4. Live fallback to offline demo (auto + DEMO_MOCK_FALLBACK) in English
const a3 = ui.appendTurnStartInStore(st, 'researcher_alex',
  'How does RAG combine parametric memory with a non-parametric knowledge index?', 'auto');
ui.resolveTurnSuccessInStore(st, 'researcher_alex', a3.loadingId, a3.turn.seq, {
  ok: true, act: 'act2', act_title: 'Act 2 · Alex Cross-Paper Comparison: RAG vs LoRA',
  answer: 'One-line conclusion: RAG supplies traceable facts [RAG, p.10].',
  citations: [], evidence_status: 'sufficient', trace_id: 'fb001',
  session_id: 'web_alex_live_01', actor_id: 'researcher_alex',
  retriever_backend: 'mock_demo_kb', rerank_mode: 'mock',
  node_timings: { recall_memory: 1.0, retrieve: 834.0, rerank: 2.0,
    grade_evidence: 3.0, generate_with_citations: 930.0, save_memory: 1010.0 },
  memory_hits: 3,
  memory_note: 'Recalled 3 cross-session preferences from the AgentArts memory store: ' +
    'one-line conclusion + ≤3 key points + paper citations + engineering caveats.',
  upstream_latency_ms: 18.0, mode: 'mock', fallback: true,
  fallback_reason: 'upstream_timeout: Runtime request timed out after 90s'
});
ui.switchActorInStore(st, 'researcher_alex');
st.inspectorTab = 'ev';
ui.setLanguage('en');
const liveFallbackMessages = els['messages'].innerHTML;
st.inspectorTab = 'trace';
ui.setLanguage('en');
const liveFallbackTrace = els['inspector-body'].innerHTML;

// 5. Live comparison board (Alex sufficient + Sam isolated empty; and live error side)
const cmpStore = ui.createSessionStore();
const cq = 'Compare RAG and LoRA';
const cs = ui.appendTurnStartInStore(cmpStore, 'researcher_alex', cq, 'live');
ui.resolveTurnSuccessInStore(
  cmpStore, 'researcher_alex', cs.loadingId, cs.turn.seq, liveSufficient());
const singleLiveBoard = ui.renderComparisonBoardHtml(cmpStore.sessionsByActor, {
  inspectedActorId: 'researcher_alex'
});
const cs2 = ui.appendTurnStartInStore(cmpStore, 'researcher_sam_clean', cq, 'live');
ui.resolveTurnErrorInStore(cmpStore, 'researcher_sam_clean', cs2.loadingId, cs2.turn.seq, {
  ok: false, error: 'upstream_http_error',
  message: 'Runtime returned HTTP 502: bad gateway', mode: 'live',
  upstream_latency_ms: 10.0, upstream_status: 502
}, 'HTTP 502');
const errorLiveBoard = ui.renderComparisonBoardHtml(cmpStore.sessionsByActor, {
  inspectedActorId: 'researcher_sam_clean'
});

process.stdout.write(JSON.stringify({
  bodyEn, bodyEnExplicitZh, bodySamEn, bodyZh,
  liveSufficientMessages, liveSufficientEv, liveSufficientTrace,
  liveInsufficientMessages, liveInsufficientEv, liveInsufficientTrace,
  liveModalBadge, liveModalBody, liveModalFooter,
  liveErrorMessages, liveErrorInspector,
  liveFallbackMessages, liveFallbackTrace,
  singleLiveBoard, errorLiveBoard,
  cjk: {
    liveSufficientMessages: cjkHits(liveSufficientMessages),
    liveSufficientEv: cjkHits(liveSufficientEv),
    liveSufficientTrace: cjkHits(liveSufficientTrace),
    liveInsufficientMessages: cjkHits(liveInsufficientMessages),
    liveInsufficientEv: cjkHits(liveInsufficientEv),
    liveInsufficientTrace: cjkHits(liveInsufficientTrace),
    liveModalBody: cjkHits(liveModalBody),
    liveModalFooter: cjkHits(liveModalFooter),
    liveErrorMessages: cjkHits(liveErrorMessages),
    liveErrorInspector: cjkHits(liveErrorInspector),
    liveFallbackMessages: cjkHits(liveFallbackMessages),
    liveFallbackTrace: cjkHits(liveFallbackTrace),
    singleLiveBoard: cjkHits(singleLiveBoard),
    errorLiveBoard: cjkHits(errorLiveBoard)
  }
}));
"""
    proc = subprocess.run(
        [node, "-e", harness],
        input=script_src,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"node harness failed: {proc.stderr}"
    out = json.loads(proc.stdout)

    # Every /api/chat request body built for the live UI carries the current lang
    assert out["bodyEn"]["lang"] == "en"
    assert out["bodySamEn"]["lang"] == "en"
    assert out["bodySamEn"]["skip_save_memory"] is True
    assert out["bodyZh"]["lang"] == "zh"
    assert out["bodyEnExplicitZh"]["lang"] == "zh"

    # Zero Chinese residue across every rendered live branch in English UI
    for name, hits in out["cjk"].items():
        assert hits == [], f"English live render `{name}` leaked Chinese: {hits}"

    # Sufficient live turn: [RAG, p.10] + [RAG, KB] citations, trace metadata, waterfall
    suff_msgs = out["liveSufficientMessages"]
    assert 'data-citation="[RAG, p.10]"' in suff_msgs
    assert 'data-citation="[RAG, KB]"' in suff_msgs
    assert "Evidence-Gated Safe Refusal" not in suff_msgs
    assert "RAG couples parametric memory with a dense vector index" in suff_msgs
    suff_ev = out["liveSufficientEv"]
    assert "[RAG, p.10]" in suff_ev and "[RAG, KB]" in suff_ev
    assert "agentarts_kb" not in suff_ev  # citation tab only shows evidence metadata
    assert "2 citations" in suff_ev
    suff_trace = out["liveSufficientTrace"]
    for marker in (
        'id="btn-copy-trace"',
        "Observability ↗",
        "3f6a1d9b7c2e4a10b8d5c6e7f9012a3b",
        "agentarts_kb",
        "agentarts_builtin",
        "Upstream latency (measured)",
        "612.4 ms",
        "LangGraph 7-Node Execution Flowchart",
        "LangGraph Node Waterfall Gantt",
        "Recall Memory",
        "Save Memory",
        "Total ",
    ):
        assert marker in suff_trace, f"missing live trace marker: {marker}"

    # Insufficient live turn: safe-refusal card + low-relevance hint + flowchart refusal path
    ins_msgs = out["liveInsufficientMessages"]
    assert "Evidence-Gated Safe Refusal" in ins_msgs
    assert "refusal-banner" in ins_msgs
    ins_ev = out["liveInsufficientEv"]
    assert "Evidence status is insufficient" in ins_ev
    assert "1 citations" in ins_ev
    ins_trace = out["liveInsufficientTrace"]
    assert "Safe Refusal · insufficient" in ins_trace
    assert out["liveModalBadge"] == "Safe Refusal · insufficient"
    assert "Safe Refuse" in out["liveModalBody"]
    assert "this turn: grade_evidence → safe_refuse".lower() in out["liveModalFooter"].lower()
    assert "nodes total" in out["liveModalFooter"]

    # Live error turns (504 timeout + 502 upstream HTTP error)
    err_msgs = out["liveErrorMessages"]
    assert "❌ Request failed: upstream_timeout" in err_msgs
    assert "Runtime request timed out after 90s" in err_msgs
    assert "❌ Request failed: upstream_http_error" in err_msgs
    assert "Runtime returned HTTP 502: bad gateway" in err_msgs
    assert "upstream_status: 502" in err_msgs
    assert "latency 90000 ms" in err_msgs
    # 504 shows the server message, not the client-side abort wording
    assert "Request timed out (130 s)" not in err_msgs
    err_insp = out["liveErrorInspector"]
    assert 'data-inspector-empty-guide="true"' in err_insp
    assert "Paper Citation Evidence" in err_insp

    # Live fallback to offline demo in English
    fb_msgs = out["liveFallbackMessages"]
    assert "degraded to the offline demo per DEMO_MOCK_FALLBACK" in fb_msgs
    assert "upstream_timeout: Runtime request timed out after 90s" in fb_msgs
    assert "Cross-Session Memory Applied" in fb_msgs
    assert "3 memories recalled" in fb_msgs
    fb_trace = out["liveFallbackTrace"]
    assert "Fallback reason:" in fb_trace

    # Live comparison board (single side + error side)
    single_board = out["singleLiveBoard"]
    assert "One side answered · one click to complete" in single_board
    assert "Ask the same question as Sam" in single_board
    assert "[RAG, KB]" in single_board
    error_board = out["errorLiveBoard"]
    assert "❌ Request failed" in error_board
    assert "Runtime returned HTTP 502: bad gateway" in error_board


JS_HARNESS_PRELUDE = r"""
const vm = require('vm');
const scriptSrc = require('fs').readFileSync(0, 'utf8');

function makeNode(tag, attrs) {
  const listeners = {};
  const attrMap = Object.assign({}, attrs || {});
  const node = {
    tagName: String(tag || 'div').toUpperCase(),
    innerHTML: '',
    textContent: '',
    className: '',
    value: '',
    placeholder: '',
    title: '',
    hidden: false,
    scrollTop: 0,
    scrollHeight: 0,
    disabled: false,
    style: {},
    attrs: attrMap,
    listeners: listeners,
    children: [],
    classList: {
      _set: {},
      add: function (c) { this._set[c] = true; },
      remove: function (c) { delete this._set[c]; },
      toggle: function (c, force) {
        if (force === undefined) {
          if (this._set[c]) delete this._set[c]; else this._set[c] = true;
        } else if (force) {
          this._set[c] = true;
        } else {
          delete this._set[c];
        }
      },
      contains: function (c) { return Boolean(this._set[c]); }
    },
    setAttribute: function (k, v) { attrMap[k] = String(v); },
    getAttribute: function (k) {
      return Object.prototype.hasOwnProperty.call(attrMap, k) ? attrMap[k] : null;
    },
    addEventListener: function (ev, fn) {
      (listeners[ev] = listeners[ev] || []).push(fn);
    },
    dispatch: function (ev, payload) {
      (listeners[ev] || []).forEach(function (fn) { fn(payload || {}); });
    },
    querySelector: function () { return null; },
    querySelectorAll: function () { return []; },
    appendChild: function (child) { this.children.push(child); return child; },
    removeChild: function (child) {
      this.children = this.children.filter(function (c) { return c !== child; });
    },
    focus: function () {},
    select: function () {},
    scrollIntoView: function () {},
    closest: function () { return null; }
  };
  return node;
}

function bootPage(options) {
  const opts = options || {};
  const els = {};
  const storageMap = Object.assign({}, opts.storage || {});
  const selectorNodes = Object.assign({}, opts.selectorNodes || {});
  const docListeners = {};
  const healthPayload = Object.assign(
    {
      resolved_mode: 'mock',
      runtime_url: { configured: false },
      runtime_api_key_configured: false,
      demo_mock_fallback: false,
      memory_space_id: '',
      agentarts_region: 'cn-southwest-2'
    },
    opts.health || {}
  );

  function getEl(id) {
    if (!els[id]) els[id] = makeNode('div', { id: id });
    return els[id];
  }

  const documentObj = {
    readyState: 'complete',
    title: '',
    documentElement: { setAttribute: function () {} },
    listeners: docListeners,
    getElementById: getEl,
    createElement: function (tag) { return makeNode(tag); },
    querySelector: function () { return null; },
    querySelectorAll: function (sel) {
      const v = selectorNodes[sel];
      if (typeof v === 'function') return v();
      return Array.isArray(v) ? v : [];
    },
    addEventListener: function (ev, fn) {
      (docListeners[ev] = docListeners[ev] || []).push(fn);
    }
  };

  function fetchFn(url, init) {
    if (url === '/healthz') {
      return Promise.resolve({
        status: 200,
        text: function () { return Promise.resolve(JSON.stringify(healthPayload)); }
      });
    }
    if (typeof opts.fetch === 'function') return opts.fetch(url, init);
    return Promise.resolve({
      status: 200,
      text: function () { return Promise.resolve(JSON.stringify({ ok: true })); }
    });
  }

  const sandbox = {
    console: console,
    window: {
      location: { search: opts.search || '' },
      localStorage: {
        getItem: function (k) {
          return Object.prototype.hasOwnProperty.call(storageMap, k) ? storageMap[k] : null;
        },
        setItem: function (k, v) { storageMap[k] = String(v); }
      }
    },
    document: documentObj,
    fetch: fetchFn,
    AbortController: AbortController,
    setTimeout: setTimeout,
    clearTimeout: clearTimeout,
    setInterval: setInterval,
    clearInterval: clearInterval,
    navigator: { clipboard: { writeText: function () { return Promise.resolve(); } } }
  };

  vm.runInNewContext(scriptSrc, sandbox);
  return {
    ui: sandbox.window.__AGENTARTS_UI__,
    els: els,
    selectorNodes: selectorNodes,
    docListeners: docListeners,
    storageMap: storageMap,
    sandbox: sandbox
  };
}

function jsonResponse(data, status) {
  return {
    status: status || 200,
    text: function () { return Promise.resolve(JSON.stringify(data)); }
  };
}

function makeChatRequestTracker() {
  const calls = [];
  const pending = [];
  return {
    calls: calls,
    pending: pending,
    fetch: function (url, init) {
      const raw = init && init.body ? String(init.body) : '';
      let parsed = null;
      try { parsed = raw ? JSON.parse(raw) : null; } catch (err) { parsed = null; }
      calls.push({
        url: url,
        method: init && init.method,
        headers: init && init.headers,
        body: parsed
      });
      return new Promise(function (resolve) { pending.push(resolve); });
    },
    resolveNext: function (data, status) {
      const fn = pending.shift();
      if (!fn) throw new Error('no pending fetch');
      fn(jsonResponse(data, status));
    }
  };
}

function sleep(ms) {
  return new Promise(function (resolve) { setTimeout(resolve, ms); });
}
"""


def _run_node_harness(body: str) -> dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not available for JS unit checks")
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>\s*([\s\S]*?)\s*</script>", html)
    assert match is not None, "inline <script> block missing from index.html"
    harness = JS_HARNESS_PRELUDE + "\n" + body
    proc = subprocess.run(
        [node, "-e", harness],
        input=match.group(1),
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"node harness failed: {proc.stderr}"
    return json.loads(proc.stdout)


def test_frontend_js_quick_chip_keeps_sam_speaker_and_posts_skip_save_memory() -> None:
    out = _run_node_harness(r"""
(async function () {
  const tracker = makeChatRequestTracker();
  const page = bootPage({ fetch: tracker.fetch });
  const ui = page.ui;
  const state = ui.state;
  ui.setLanguage('en');
  ui.setRuntimeMode('mock');
  await sleep(0);
  ui.selectActor('researcher_sam_clean');
  const beforeActor = state.actorId;
  const beforeView = state.viewMode;

  const promise = ui.handleQuickPromptClick(ui.ACTS[4]);
  const samSession = ui.getOrCreateSession(state, 'researcher_sam_clean');
  const alexSession = ui.getOrCreateSession(state, 'researcher_alex');
  const immediate = {
    actorId: state.actorId,
    viewMode: state.viewMode,
    requestCount: tracker.calls.length,
    body: tracker.calls[0] && tracker.calls[0].body,
    samLoading: samSession.loading,
    samMessages: samSession.messages.map(function (m) { return m.role; }),
    alexTurns: alexSession.turns.length,
    timerCount: ui.getActiveLoadingTimerCount(),
    messagesHtml: page.els['messages'].innerHTML,
    sendDisabled: page.els['send-btn'].disabled,
    sendHtml: page.els['send-btn'].innerHTML
  };

  const duplicatePromise = ui.handleQuickPromptClick(ui.ACTS[0]);
  const duplicateBlocked = tracker.calls.length === 1 && samSession.turns.length === 1;

  tracker.resolveNext({
    ok: true,
    answer: 'Sam isolated answer [RAG, p.2]',
    citations: [{
      doc_id: 'rag_2020', paper_short: 'RAG', page: 2,
      citation: '[RAG, p.2]', score: 0.9
    }],
    evidence_status: 'sufficient',
    trace_id: 'samtrace0001',
    actor_id: 'researcher_sam_clean',
    session_id: samSession.sessionId,
    memory_hits: 0,
    mode: 'mock'
  });
  await promise;
  await duplicatePromise;

  const after = {
    actorId: state.actorId,
    viewMode: state.viewMode,
    samLoading: samSession.loading,
    samTurns: samSession.turns.length,
    samMessages: samSession.messages.map(function (m) { return m.role; }),
    alexTurns: alexSession.turns.length,
    timerCount: ui.getActiveLoadingTimerCount(),
    sendDisabled: page.els['send-btn'].disabled,
    messagesHtml: page.els['messages'].innerHTML
  };

  process.stdout.write(JSON.stringify({
    beforeActor: beforeActor,
    beforeView: beforeView,
    immediate: immediate,
    duplicateBlocked: duplicateBlocked,
    after: after
  }));
})().catch(function (err) { console.error(err && err.stack || err); process.exit(1); });
""")
    assert out["beforeActor"] == "researcher_sam_clean"
    assert out["beforeView"] == "single"

    immediate = out["immediate"]
    assert immediate["actorId"] == "researcher_sam_clean"
    assert immediate["viewMode"] == "single"
    assert immediate["requestCount"] == 1
    assert immediate["body"]["actor_id"] == "researcher_sam_clean"
    assert immediate["body"]["skip_save_memory"] is True
    assert immediate["body"]["query"] == EN_ACT_QUERIES[4]
    assert immediate["samLoading"] is True
    assert immediate["samMessages"] == ["user", "loading"]
    assert immediate["alexTurns"] == 0
    assert immediate["timerCount"] == 1
    html_now = immediate["messagesHtml"]
    assert 'data-loading-card="true"' in html_now
    assert 'class="spinner spinner-lg"' in html_now
    assert 'data-loading-elapsed="true"' in html_now
    assert "Connecting to AgentArts Runtime..." in html_now
    assert 'data-actor-id="researcher_sam_clean"' in html_now
    assert "Sending " in immediate["sendHtml"]
    assert "spinner-sm" in immediate["sendHtml"]
    assert immediate["sendDisabled"] is True
    assert out["duplicateBlocked"] is True

    after = out["after"]
    assert after["actorId"] == "researcher_sam_clean"
    assert after["viewMode"] == "single"
    assert after["samLoading"] is False
    assert after["samTurns"] == 1
    assert after["samMessages"] == ["user", "assistant"]
    assert after["alexTurns"] == 0
    assert after["timerCount"] == 0
    assert after["sendDisabled"] is False
    assert "Sam isolated answer" in after["messagesHtml"]


def test_frontend_js_script_badges_toast_compare_and_paper_keep_view() -> None:
    out = _run_node_harness(r"""
(async function () {
  const tracker = makeChatRequestTracker();
  const page = bootPage({ fetch: tracker.fetch });
  const ui = page.ui;
  const state = ui.state;
  ui.setLanguage('en');
  ui.setRuntimeMode('mock');
  await sleep(0);

  const actListHtml = page.els['act-list'].innerHTML;
  const quickChipsHtml = page.els['quick-prompts'].innerHTML;

  ui.setViewMode('compare');
  ui.selectActor('researcher_sam_clean');
  const before = { actorId: state.actorId, viewMode: state.viewMode };

  const p1 = ui.triggerAct(ui.ACTS[4]);
  const afterScript = {
    actorId: state.actorId,
    viewMode: state.viewMode,
    toastText: state.lastToast && state.lastToast.message,
    toastHtml: page.els['toast-area'].innerHTML,
    requestBody: tracker.calls[0] && tracker.calls[0].body,
    messagesHtml: page.els['messages'].innerHTML,
    messagesCompareClass: page.els['messages'].classList.contains('compare-mode')
  };
  tracker.resolveNext({
    ok: true,
    answer: 'Alex Act 5 answer [RAG, p.10]',
    citations: [{
      doc_id: 'rag_2020', paper_short: 'RAG', page: 10,
      citation: '[RAG, p.10]', score: 0.9
    }],
    evidence_status: 'sufficient',
    trace_id: 'alextrace0001',
    actor_id: 'researcher_alex',
    session_id: ui.getOrCreateSession(state, 'researcher_alex').sessionId,
    memory_hits: 3,
    mode: 'mock'
  });
  await p1;
  const afterScriptResolved = {
    viewMode: state.viewMode,
    actorId: state.actorId,
    alexTurns: ui.getOrCreateSession(state, 'researcher_alex').turns.length,
    samTurns: ui.getOrCreateSession(state, 'researcher_sam_clean').turns.length,
    messagesHtml: page.els['messages'].innerHTML
  };

  ui.selectActor('researcher_sam_clean');
  const quickPromise = ui.handleQuickPromptClick(ui.ACTS[0]);
  const afterQuickCompare = {
    actorId: state.actorId,
    viewMode: state.viewMode,
    requestBody: tracker.calls[1] && tracker.calls[1].body,
    messagesHtml: page.els['messages'].innerHTML
  };
  tracker.resolveNext({
    ok: true,
    answer: 'Sam Act 1 answer [Attention, p.2]',
    citations: [{
      doc_id: 'transformer_2017', paper_short: 'Attention', page: 2,
      citation: '[Attention, p.2]', score: 0.88
    }],
    evidence_status: 'sufficient',
    trace_id: 'samtrace0002',
    actor_id: 'researcher_sam_clean',
    session_id: ui.getOrCreateSession(state, 'researcher_sam_clean').sessionId,
    memory_hits: 0,
    mode: 'mock'
  });
  await quickPromise;

  ui.selectActor('researcher_sam_clean');
  const paperPromise = ui.handlePaperClick(ui.PAPERS[1]);
  const paperBody = tracker.calls[2] && tracker.calls[2].body;
  const paperImmediateHtml = page.els['messages'].innerHTML;
  tracker.resolveNext({
    ok: true,
    answer: 'Sam RAG paper answer [RAG, p.10]',
    citations: [{
      doc_id: 'rag_2020', paper_short: 'RAG', page: 10,
      citation: '[RAG, p.10]', score: 0.9
    }],
    evidence_status: 'sufficient',
    trace_id: 'samtrace0003',
    actor_id: 'researcher_sam_clean',
    session_id: ui.getOrCreateSession(state, 'researcher_sam_clean').sessionId,
    memory_hits: 0,
    mode: 'mock'
  });
  await paperPromise;

  const afterPaper = {
    actorId: state.actorId,
    viewMode: state.viewMode,
    paperQuery: ui.paperQuery(ui.PAPERS[1])
  };

  ui.setLanguage('zh');
  const zhToastBefore = state.lastToast && state.lastToast.message;
  ui.selectActor('researcher_sam_clean');
  const zhPromise = ui.triggerAct(ui.ACTS[3]);
  const zhToast = state.lastToast && state.lastToast.message;
  tracker.resolveNext({
    ok: true,
    answer: 'Alex 拒答示例',
    citations: [],
    evidence_status: 'insufficient',
    trace_id: 'alextrace0004',
    actor_id: 'researcher_alex',
    session_id: ui.getOrCreateSession(state, 'researcher_alex').sessionId,
    memory_hits: 0,
    mode: 'mock'
  });
  await zhPromise;

  process.stdout.write(JSON.stringify({
    actListHtml: actListHtml,
    quickChipsHtml: quickChipsHtml,
    before: before,
    afterScript: afterScript,
    afterScriptResolved: afterScriptResolved,
    afterQuickCompare: afterQuickCompare,
    paperBody: paperBody,
    paperImmediateHtml: paperImmediateHtml,
    afterPaper: afterPaper,
    zhToastBefore: zhToastBefore,
    zhToast: zhToast
  }));
})().catch(function (err) { console.error(err && err.stack || err); process.exit(1); });
""")
    assert "actor-role-badge actor-alex act-actor-badge" in out["actListHtml"]
    assert "actor-role-badge actor-sam act-actor-badge" in out["actListHtml"]
    assert 'data-act-actor="researcher_sam_clean"' in out["actListHtml"]
    assert "quick-chip" in out["quickChipsHtml"]
    assert not CJK_RE.search(out["actListHtml"])
    assert not CJK_RE.search(out["quickChipsHtml"])

    assert out["before"] == {"actorId": "researcher_sam_clean", "viewMode": "compare"}
    script = out["afterScript"]
    assert script["actorId"] == "researcher_alex"
    assert script["viewMode"] == "compare"
    assert script["toastText"] == "Switched to Alex Session for scripted Act 5"
    assert "Switched to Alex Session for scripted Act 5" in script["toastHtml"]
    assert not CJK_RE.search(script["toastHtml"])
    assert script["requestBody"]["actor_id"] == "researcher_alex"
    assert "skip_save_memory" not in script["requestBody"]
    assert script["messagesCompareClass"] is True
    assert 'data-loading-card="true"' in script["messagesHtml"]
    assert 'data-actor-id="researcher_alex"' in script["messagesHtml"]
    assert "compare-card-alex" in script["messagesHtml"]

    resolved = out["afterScriptResolved"]
    assert resolved["viewMode"] == "compare"
    assert resolved["alexTurns"] == 1
    assert resolved["samTurns"] == 0
    assert "Alex Act 5 answer" in resolved["messagesHtml"]

    quick = out["afterQuickCompare"]
    assert quick["actorId"] == "researcher_sam_clean"
    assert quick["viewMode"] == "compare"
    assert quick["requestBody"]["actor_id"] == "researcher_sam_clean"
    assert quick["requestBody"]["skip_save_memory"] is True
    assert quick["requestBody"]["query"] == EN_ACT_QUERIES[0]
    assert 'data-loading-card="true"' in quick["messagesHtml"]
    assert "compare-card-sam" in quick["messagesHtml"]
    assert 'data-actor-id="researcher_sam_clean"' in quick["messagesHtml"]

    assert out["paperBody"]["actor_id"] == "researcher_sam_clean"
    assert out["paperBody"]["skip_save_memory"] is True
    assert out["paperBody"]["query"] == out["afterPaper"]["paperQuery"]
    assert 'data-loading-card="true"' in out["paperImmediateHtml"]
    assert "compare-card-sam" in out["paperImmediateHtml"]
    assert out["afterPaper"]["actorId"] == "researcher_sam_clean"
    assert out["afterPaper"]["viewMode"] == "compare"
    assert out["zhToast"] == "已按五幕剧本切换至 Alex 会话并发送 Act 4"


def test_frontend_js_loading_phases_spinner_and_timer_cleanup() -> None:
    out = _run_node_harness(r"""
(async function () {
  const tracker = makeChatRequestTracker();
  const page = bootPage({ fetch: tracker.fetch });
  const ui = page.ui;
  const state = ui.state;
  ui.setLanguage('en');
  ui.setRuntimeMode('mock');
  await sleep(0);

  const formats = [
    ui.formatElapsedSeconds(400),
    ui.formatElapsedSeconds(3800),
    ui.formatElapsedSeconds(12100),
    ui.formatElapsedSeconds(-120)
  ];
  const enPhaseConnecting = ui.t('loading_phase_connecting');
  const enPhaseRecall = ui.t('loading_phase_recall');
  const enPhaseGenerate = ui.t('loading_phase_generate');
  const phases = [
    ui.loadingPhaseKey(0),
    ui.loadingPhaseKey(2499),
    ui.loadingPhaseKey(2500),
    ui.loadingPhaseKey(7999),
    ui.loadingPhaseKey(8000),
    ui.loadingPhaseKey(15000)
  ];
  const cardEn = ui.renderLoadingCardHtml('researcher_sam_clean', {
    loadingId: 99,
    startedAt: Date.now() - 9000,
    mode: 'live',
    query: 'Test question'
  });
  ui.setLanguage('zh');
  const cardZh = ui.renderLoadingCardHtml('researcher_sam_clean', {
    loadingId: 99,
    startedAt: Date.now() - 9000,
    mode: 'live',
    query: '测试问题'
  });
  ui.setLanguage('en');

  const fakeElapsed = { textContent: '' };
  const fakePhase = { textContent: '' };
  let startedAt = 0;
  const fakeCard = {
    getAttribute: function (name) {
      if (name === 'data-started-at') return String(startedAt);
      return null;
    },
    querySelector: function (sel) {
      if (sel === '[data-loading-elapsed]') return fakeElapsed;
      if (sel === '[data-loading-phase]') return fakePhase;
      return null;
    }
  };
  page.selectorNodes['[data-loading-card]'] = [fakeCard];

  const promise = ui.sendQuery('Timer question', {
    actorId: 'researcher_alex',
    keepViewMode: true
  });
  const messagesHtml = page.els['messages'].innerHTML;
  const startMatch = messagesHtml.match(/data-started-at="(\d+)"/);
  startedAt = startMatch ? Number(startMatch[1]) : Date.now();
  const timerAtStart = ui.getActiveLoadingTimerCount();
  await sleep(240);
  const midEn = {
    elapsed: fakeElapsed.textContent,
    phase: fakePhase.textContent,
    sendHtml: page.els['send-btn'].innerHTML,
    timerCount: ui.getActiveLoadingTimerCount()
  };

  ui.setLanguage('zh');
  const timerAfterLangSwitch = ui.getActiveLoadingTimerCount();
  await sleep(160);
  const midZh = {
    elapsed: fakeElapsed.textContent,
    phase: fakePhase.textContent,
    sendHtml: page.els['send-btn'].innerHTML,
    timerCount: ui.getActiveLoadingTimerCount()
  };

  tracker.resolveNext({
    ok: true,
    answer: 'Timer resolved answer',
    citations: [],
    evidence_status: 'sufficient',
    trace_id: 'timertrace0001',
    actor_id: 'researcher_alex',
    session_id: ui.getOrCreateSession(state, 'researcher_alex').sessionId,
    memory_hits: 0,
    mode: 'mock'
  });
  await promise;
  const afterResolve = {
    timerCount: ui.getActiveLoadingTimerCount(),
    loading: ui.getOrCreateSession(state, 'researcher_alex').loading,
    elapsed: fakeElapsed.textContent,
    phase: fakePhase.textContent,
    sendDisabled: page.els['send-btn'].disabled
  };
  await sleep(220);
  const afterWaitNoTick = {
    elapsed: fakeElapsed.textContent,
    phase: fakePhase.textContent,
    timerCount: ui.getActiveLoadingTimerCount()
  };

  process.stdout.write(JSON.stringify({
    formats: formats,
    phases: phases,
    enPhaseConnecting: enPhaseConnecting,
    enPhaseRecall: enPhaseRecall,
    enPhaseGenerate: enPhaseGenerate,
    cardEn: cardEn,
    cardZh: cardZh,
    messagesHtml: messagesHtml,
    timerAtStart: timerAtStart,
    midEn: midEn,
    timerAfterLangSwitch: timerAfterLangSwitch,
    midZh: midZh,
    afterResolve: afterResolve,
    afterWaitNoTick: afterWaitNoTick
  }));
})().catch(function (err) { console.error(err && err.stack || err); process.exit(1); });
""")
    assert out["formats"] == ["0.4s", "3.8s", "12.1s", "0.0s"]
    assert out["phases"] == [
        "loading_phase_connecting",
        "loading_phase_connecting",
        "loading_phase_recall",
        "loading_phase_recall",
        "loading_phase_generate",
        "loading_phase_generate",
    ]
    assert out["enPhaseConnecting"] == "Connecting to AgentArts Runtime..."
    assert out["enPhaseRecall"] == "Recalling Memory & Retrieving KB..."
    assert out["enPhaseGenerate"] == "Grading Evidence & Generating Cited Answer..."
    card_en = out["cardEn"]
    assert 'class="spinner spinner-lg"' in card_en
    assert 'data-loading-elapsed="true"' in card_en
    assert 'data-loading-phase="true"' in card_en
    assert "Grading Evidence &amp; Generating Cited Answer..." in card_en
    assert "loading-question-preview" in card_en
    assert "Test question" in card_en
    assert "actor-role-badge actor-sam" in card_en
    assert not CJK_RE.search(card_en)
    assert "正在证据门控并生成带引用回答..." in out["cardZh"]

    assert 'data-loading-card="true"' in out["messagesHtml"]
    assert out["timerAtStart"] == 1
    mid_en = out["midEn"]
    assert mid_en["elapsed"] != "0.0s"
    assert mid_en["elapsed"].endswith("s")
    assert mid_en["phase"] == "Connecting to AgentArts Runtime..."
    assert "Sending " in mid_en["sendHtml"]
    assert "spinner-sm" in mid_en["sendHtml"]
    assert not CJK_RE.search(mid_en["sendHtml"])
    assert mid_en["timerCount"] == 1
    assert out["timerAfterLangSwitch"] == 1

    mid_zh = out["midZh"]
    assert CJK_RE.search(mid_zh["phase"])
    assert mid_zh["timerCount"] == 1
    assert "发送中" in mid_zh["sendHtml"]
    assert "spinner-sm" in mid_zh["sendHtml"]

    assert out["afterResolve"]["timerCount"] == 0
    assert out["afterResolve"]["loading"] is False
    assert out["afterResolve"]["sendDisabled"] is False
    assert out["afterWaitNoTick"]["elapsed"] == out["afterResolve"]["elapsed"]
    assert out["afterWaitNoTick"]["phase"] == out["afterResolve"]["phase"]
    assert out["afterWaitNoTick"]["timerCount"] == 0


def test_frontend_js_clear_chat_clear_both_clear_side_and_rerun() -> None:
    out = _run_node_harness(r"""
(async function () {
  const tracker = makeChatRequestTracker();
  const page = bootPage({ fetch: tracker.fetch });
  const ui = page.ui;
  const state = ui.state;
  ui.setLanguage('en');
  ui.setRuntimeMode('mock');
  await sleep(0);

  function seed(actorId, query, answer, traceId, memoryHits) {
    const start = ui.appendTurnStartInStore(state, actorId, query, 'mock');
    const session = ui.getOrCreateSession(state, actorId);
    ui.resolveTurnSuccessInStore(state, actorId, start.loadingId, start.turn.seq, {
      ok: true,
      answer: answer,
      citations: [{
        doc_id: 'rag_2020', paper_short: 'RAG', page: 10,
        citation: '[RAG, p.10]', score: 0.9
      }],
      evidence_status: 'sufficient',
      trace_id: traceId,
      actor_id: actorId,
      session_id: session.sessionId,
      memory_hits: memoryHits,
      node_timings: {
        recall_memory: 10, retrieve: 20, rerank: 2, grade_evidence: 5,
        generate_with_citations: 50, save_memory: 1
      },
      mode: 'mock'
    });
  }

  seed(
    'researcher_alex', 'Alex first question', 'Alex first answer [RAG, p.10]',
    'alexoldtrace001', 3
  );
  seed(
    'researcher_sam_clean', 'Alex first question', 'Sam first answer [RAG, p.10]',
    'samoldtrace001', 0
  );
  ui.setViewMode('compare');
  const compareBefore = {
    boardHtml: page.els['messages'].innerHTML,
    alexCount: page.els['tab-count-alex'].textContent,
    samCount: page.els['tab-count-sam'].textContent
  };

  // Single-view Clear Chat
  ui.setViewMode('single');
  ui.selectActor('researcher_alex');
  state.inspectorTab = 'trace';
  ui.renderInspector();
  const traceBeforeClear = page.els['inspector-body'].innerHTML;
  const alexSession = ui.getOrCreateSession(state, 'researcher_alex');
  const samSession = ui.getOrCreateSession(state, 'researcher_sam_clean');
  const alexSidBeforeClear = alexSession.sessionId;
  const samSidBefore = samSession.sessionId;
  const clearedSingle = ui.clearActiveChat();
  const singleAfter = {
    cleared: clearedSingle,
    alexTurns: alexSession.turns.length,
    alexMessages: alexSession.messages.length,
    alexSessionChanged: alexSession.sessionId !== alexSidBeforeClear,
    alexLoading: alexSession.loading,
    alexActiveMsgId: alexSession.activeMsgId,
    samTurns: samSession.turns.length,
    samSidUnchanged: samSession.sessionId === samSidBefore,
    alexCount: page.els['tab-count-alex'].textContent,
    samCount: page.els['tab-count-sam'].textContent,
    messagesHtml: page.els['messages'].innerHTML,
    inspectorHtml: page.els['inspector-body'].innerHTML,
    toast: state.lastToast && state.lastToast.message,
    toastHtml: page.els['toast-area'].innerHTML
  };

  // Clear blocked while request is in flight, released afterwards
  const pendingClear = ui.sendQuery('Blocked clear question', {
    actorId: 'researcher_alex',
    keepViewMode: true
  });
  const blockedClear = ui.clearActiveChat();
  const whileLoading = {
    blockedClear: blockedClear,
    alexLoading: alexSession.loading,
    messagesLen: alexSession.messages.length,
    timerCount: ui.getActiveLoadingTimerCount()
  };
  tracker.resolveNext({
    ok: true,
    answer: 'Blocked clear answer',
    citations: [],
    evidence_status: 'sufficient',
    trace_id: 'blockclear001',
    actor_id: 'researcher_alex',
    session_id: alexSession.sessionId,
    memory_hits: 0,
    mode: 'mock'
  });
  await pendingClear;
  const clearAfterResolve = ui.clearActiveChat();

  // Clear Both resets both sides and right inspector cleanly
  seed('researcher_alex', 'Alex again', 'Alex answer again [RAG, p.10]', 'alexsecondtrace', 3);
  seed('researcher_sam_clean', 'Alex again', 'Sam answer again [RAG, p.10]', 'samsecondtrace', 0);
  ui.setViewMode('compare');
  state.inspectorTab = 'trace';
  ui.renderInspector();
  const bothTraceBefore = page.els['inspector-body'].innerHTML;
  const alexSidBeforeBoth = alexSession.sessionId;
  const samSidBeforeBoth = samSession.sessionId;
  const clearedBoth = ui.clearCompareBoth();
  const bothAfter = {
    cleared: clearedBoth,
    alexTurns: alexSession.turns.length,
    samTurns: samSession.turns.length,
    alexMessages: alexSession.messages.length,
    samMessages: samSession.messages.length,
    alexChanged: alexSession.sessionId !== alexSidBeforeBoth,
    samChanged: samSession.sessionId !== samSidBeforeBoth,
    alexCount: page.els['tab-count-alex'].textContent,
    samCount: page.els['tab-count-sam'].textContent,
    boardHtml: page.els['messages'].innerHTML,
    inspectorHtml: page.els['inspector-body'].innerHTML,
    toast: state.lastToast && state.lastToast.message
  };

  // Clear one side keeps the other side and follows it in inspector
  seed(
    'researcher_alex', 'Keep Alex question', 'Keep Alex answer [RAG, p.10]',
    'alexkeeptrace001', 3
  );
  seed(
    'researcher_sam_clean', 'Remove Sam question', 'Remove Sam answer [RAG, p.10]',
    'samremovetrace001', 0
  );
  ui.setViewMode('compare');
  state.compareInspectActor = 'researcher_sam_clean';
  state.inspectorTab = 'trace';
  ui.renderInspector();
  const samSidBeforeSide = samSession.sessionId;
  const clearedSide = ui.clearCompareSide('researcher_sam_clean');
  const sideAfter = {
    cleared: clearedSide,
    alexTurns: alexSession.turns.length,
    samTurns: samSession.turns.length,
    samMessages: samSession.messages.length,
    samChanged: samSession.sessionId !== samSidBeforeSide,
    samLoading: samSession.loading,
    alexCount: page.els['tab-count-alex'].textContent,
    samCount: page.els['tab-count-sam'].textContent,
    boardHtml: page.els['messages'].innerHTML,
    inspectorHtml: page.els['inspector-body'].innerHTML,
    inspectActor: state.compareInspectActor,
    toast: state.lastToast && state.lastToast.message
  };

  // Re-run Sam side keeps compare view, posts skip_save_memory, shows spinner
  seed(
    'researcher_sam_clean', 'Sam rerun question', 'Sam original rerun answer [RAG, p.10]',
    'samrerunold001', 0
  );
  ui.setViewMode('compare');
  ui.selectActor('researcher_alex');
  const actorBeforeRerun = state.actorId;
  const rerunPromise = ui.rerunCompareSide('researcher_sam_clean');
  const rerunImmediate = {
    actorId: state.actorId,
    actorBeforeRerun: actorBeforeRerun,
    viewMode: state.viewMode,
    requestBody: (function () {
      const lastCall = tracker.calls[tracker.calls.length - 1];
      return lastCall && lastCall.body;
    })(),
    samLoading: samSession.loading,
    timerCount: ui.getActiveLoadingTimerCount(),
    boardHtml: page.els['messages'].innerHTML,
    samTurns: samSession.turns.length,
    alexTurns: alexSession.turns.length
  };
  tracker.resolveNext({
    ok: true,
    answer: 'Sam rerun answer [RAG, p.10]',
    citations: [{
      doc_id: 'rag_2020', paper_short: 'RAG', page: 10,
      citation: '[RAG, p.10]', score: 0.9
    }],
    evidence_status: 'sufficient',
    trace_id: 'samrerunnew001',
    actor_id: 'researcher_sam_clean',
    session_id: samSession.sessionId,
    memory_hits: 0,
    mode: 'mock'
  });
  await rerunPromise;
  const rerunAfter = {
    actorId: state.actorId,
    viewMode: state.viewMode,
    samLoading: samSession.loading,
    timerCount: ui.getActiveLoadingTimerCount(),
    samTurns: samSession.turns.length,
    boardHtml: page.els['messages'].innerHTML
  };

  process.stdout.write(JSON.stringify({
    compareBefore: compareBefore,
    traceBeforeClear: traceBeforeClear,
    singleAfter: singleAfter,
    whileLoading: whileLoading,
    clearAfterResolve: clearAfterResolve,
    bothTraceBefore: bothTraceBefore,
    bothAfter: bothAfter,
    sideAfter: sideAfter,
    rerunImmediate: rerunImmediate,
    rerunAfter: rerunAfter
  }));
})().catch(function (err) { console.error(err && err.stack || err); process.exit(1); });
""")
    board = out["compareBefore"]["boardHtml"]
    assert 'id="btn-clear-compare"' in board
    assert "Clear Both" in board
    assert 'data-compare-rerun-actor="researcher_alex"' in board
    assert 'data-compare-rerun-actor="researcher_sam_clean"' in board
    assert 'data-compare-clear-actor="researcher_alex"' in board
    assert 'data-compare-clear-actor="researcher_sam_clean"' in board
    assert "Re-run" in board and "Clear" in board
    assert out["compareBefore"]["alexCount"] == "(1 turns)"
    assert out["compareBefore"]["samCount"] == "(1 turns)"
    assert not CJK_RE.search(board)
    assert "alexoldtrace001" in out["traceBeforeClear"]

    single = out["singleAfter"]
    assert single["cleared"] is True
    assert single["alexTurns"] == 0
    assert single["alexMessages"] == 0
    assert single["alexSessionChanged"] is True
    assert single["alexLoading"] is False
    assert single["alexActiveMsgId"] is None
    assert single["samTurns"] == 1
    assert single["samSidUnchanged"] is True
    assert single["alexCount"] == "(0 turns)"
    assert single["samCount"] == "(1 turns)"
    assert "alexoldtrace001" not in single["inspectorHtml"]
    assert "No question asked yet" in single["inspectorHtml"]
    assert 'id="langgraph-flowchart"' in single["inspectorHtml"]
    assert "Chat cleared" in single["toast"]
    assert "Chat cleared" in single["toastHtml"]
    assert not CJK_RE.search(single["toastHtml"])
    assert "Alex" in single["messagesHtml"]

    while_loading = out["whileLoading"]
    assert while_loading["blockedClear"] is False
    assert while_loading["alexLoading"] is True
    assert while_loading["messagesLen"] == 2
    assert while_loading["timerCount"] == 1
    assert out["clearAfterResolve"] is True

    both = out["bothAfter"]
    assert both["cleared"] is True
    assert both["alexTurns"] == 0 and both["samTurns"] == 0
    assert both["alexMessages"] == 0 and both["samMessages"] == 0
    assert both["alexChanged"] is True and both["samChanged"] is True
    assert both["alexCount"] == "(0 turns)"
    assert both["samCount"] == "(0 turns)"
    assert 'data-match-type="empty"' in both["boardHtml"]
    assert "Clear Both" in both["boardHtml"]
    assert "alexsecondtrace" not in both["inspectorHtml"]
    assert "samsecondtrace" not in both["inspectorHtml"]
    assert "gantt-list" not in both["inspectorHtml"]
    assert "No question asked yet" in both["inspectorHtml"]
    assert "Both sides cleared" in both["toast"]

    side = out["sideAfter"]
    assert side["cleared"] is True
    assert side["alexTurns"] == 1
    assert side["samTurns"] == 0
    assert side["samMessages"] == 0
    assert side["samChanged"] is True
    assert side["samLoading"] is False
    assert side["alexCount"] == "(1 turns)"
    assert side["samCount"] == "(0 turns)"
    assert 'data-match-type="single_side"' in side["boardHtml"]
    assert 'data-compare-ask-actor="researcher_sam_clean"' in side["boardHtml"]
    assert "alexkeeptrace001" in side["inspectorHtml"]
    assert "samremovetrace001" not in side["inspectorHtml"]
    assert side["inspectActor"] == "researcher_alex"
    assert "Cleared Sam" in side["toast"]

    rerun_imm = out["rerunImmediate"]
    assert rerun_imm["actorId"] == "researcher_alex"
    assert rerun_imm["actorBeforeRerun"] == "researcher_alex"
    assert rerun_imm["viewMode"] == "compare"
    assert rerun_imm["requestBody"]["actor_id"] == "researcher_sam_clean"
    assert rerun_imm["requestBody"]["skip_save_memory"] is True
    assert rerun_imm["requestBody"]["query"] == "Sam rerun question"
    assert rerun_imm["samLoading"] is True
    assert rerun_imm["timerCount"] == 1
    assert 'data-loading-card="true"' in rerun_imm["boardHtml"]
    assert "spinner-lg" in rerun_imm["boardHtml"]
    assert "Sam rerun question" in rerun_imm["boardHtml"]
    assert rerun_imm["samTurns"] == 2
    assert rerun_imm["alexTurns"] == 1

    rerun_after = out["rerunAfter"]
    assert rerun_after["actorId"] == "researcher_alex"
    assert rerun_after["viewMode"] == "compare"
    assert rerun_after["samLoading"] is False
    assert rerun_after["timerCount"] == 0
    assert rerun_after["samTurns"] == 2
    assert "Sam rerun answer" in rerun_after["boardHtml"]


def test_frontend_js_mode_switch_and_modal_close_paths() -> None:
    out = _run_node_harness(r"""
(async function () {
  const tracker = makeChatRequestTracker();
  const settingsLive = makeNode('button', { 'data-mode': 'live' });
  const settingsMock = makeNode('button', { 'data-mode': 'mock' });
  const liveBtn = makeNode('button', { 'data-mode': 'live' });
  const mockBtn = makeNode('button', { 'data-mode': 'mock' });
  const page = bootPage({
    fetch: tracker.fetch,
    selectorNodes: { '.mode-toggle button': [liveBtn, mockBtn, settingsLive, settingsMock] }
  });
  const ui = page.ui;
  const state = ui.state;
  ui.setLanguage('en');
  await sleep(0);

  liveBtn.dispatch('click', {});
  const liveState = {
    mode: state.mode,
    chip: page.els['chip-backend'].textContent,
    chipClass: page.els['chip-backend'].className
  };
  const livePromise = ui.sendQuery('Live mode question', {
    actorId: 'researcher_alex',
    keepViewMode: true
  });
  const liveBody = tracker.calls[0] && tracker.calls[0].body;
  tracker.resolveNext({
    ok: true,
    answer: 'Live mode answer',
    citations: [],
    evidence_status: 'sufficient',
    trace_id: 'livemode0001',
    actor_id: 'researcher_alex',
    session_id: ui.getOrCreateSession(state, 'researcher_alex').sessionId,
    memory_hits: 0,
    mode: 'live'
  });
  await livePromise;

  if (settingsLive.getAttribute('aria-pressed') !== 'true') throw Error('live sync');
  settingsMock.dispatch('click', {});
  if (mockBtn.getAttribute('aria-pressed') !== 'true') throw Error('mock sync');
  const mockState = {
    mode: state.mode,
    chip: page.els['chip-backend'].textContent,
    chipClass: page.els['chip-backend'].className
  };
  const mockPromise = ui.sendQuery('Mock mode question', {
    actorId: 'researcher_alex',
    keepViewMode: true
  });
  const mockBody = tracker.calls[1] && tracker.calls[1].body;
  tracker.resolveNext({
    ok: true,
    answer: 'Mock mode answer',
    citations: [],
    evidence_status: 'sufficient',
    trace_id: 'mockmode0001',
    actor_id: 'researcher_alex',
    session_id: ui.getOrCreateSession(state, 'researcher_alex').sessionId,
    memory_hits: 0,
    mode: 'mock'
  });
  await mockPromise;

  const modal = page.els['flowchart-modal'];
  modal.hidden = false;
  page.els['btn-close-flowchart-modal'].dispatch('click', {});
  const closedByButton = modal.hidden === true;

  modal.hidden = false;
  const backdrop = makeNode('div', { 'data-modal-close': 'true' });
  modal.dispatch('click', { target: backdrop });
  const closedByBackdrop = modal.hidden === true;

  modal.hidden = false;
  (page.docListeners['keydown'] || []).forEach(function (fn) { fn({ key: 'Escape' }); });
  const closedByEsc = modal.hidden === true;

  process.stdout.write(JSON.stringify({
    liveState: liveState,
    liveBody: liveBody,
    mockState: mockState,
    mockBody: mockBody,
    closedByButton: closedByButton,
    closedByBackdrop: closedByBackdrop,
    closedByEsc: closedByEsc
  }));
})().catch(function (err) { console.error(err && err.stack || err); process.exit(1); });
""")
    assert out["liveState"]["mode"] == "live"
    assert "Live Backend" in out["liveState"]["chip"]
    assert not CJK_RE.search(out["liveState"]["chip"])
    assert "blue" in out["liveState"]["chipClass"]
    assert out["liveBody"]["mode"] == "live"
    assert out["mockState"]["mode"] == "mock"
    assert "Offline Demo" in out["mockState"]["chip"]
    assert not CJK_RE.search(out["mockState"]["chip"])
    assert "orange" in out["mockState"]["chipClass"]
    assert out["mockBody"]["mode"] == "mock"
    assert out["closedByButton"] is True
    assert out["closedByBackdrop"] is True
    assert out["closedByEsc"] is True


def test_frontend_js_english_new_controls_and_sam_empty_state_zero_chinese() -> None:
    out = _run_node_harness(r"""
(async function () {
  const tracker = makeChatRequestTracker();
  const page = bootPage({ fetch: tracker.fetch });
  const ui = page.ui;
  const state = ui.state;
  ui.setLanguage('en');
  ui.setRuntimeMode('mock');
  await sleep(0);

  const newKeys = [
    'sending_elapsed', 'busy_tooltip', 'quick_chip_title', 'script_actor_title',
    'toast_script_switch', 'loading_phase_connecting', 'loading_phase_recall',
    'loading_phase_generate', 'loading_question_label', 'clear_chat', 'clear_chat_title',
    'clear_chat_busy_tooltip', 'clear_chat_toast', 'clear_both', 'clear_both_title',
    'clear_both_busy_tooltip', 'clear_both_toast', 'clear_side', 'clear_side_title',
    'clear_side_toast', 'rerun_side', 'rerun_side_title', 'empty_state_body_sam',
    'empty_state_ready_body_sam'
  ];
  const enNew = {};
  const zhNew = {};
  newKeys.forEach(function (k) {
    enNew[k] = ui.I18N.en[k];
    zhNew[k] = ui.I18N.zh[k];
  });
  const keysMissingEn = newKeys.filter(function (k) { return ui.I18N.en[k] == null; });
  const keysMissingZh = newKeys.filter(function (k) { return ui.I18N.zh[k] == null; });
  const dictParity = Object.keys(ui.I18N.en).sort().join('|') ===
    Object.keys(ui.I18N.zh).sort().join('|');

  ui.selectActor('researcher_sam_clean');
  const samEmptyHtml = page.els['messages'].innerHTML;
  ui.resetActorSessionInStore(state, 'researcher_sam_clean');
  ui.setLanguage('en');
  const samReadyEnHtml = page.els['messages'].innerHTML;
  ui.setLanguage('zh');
  const samReadyZhHtml = page.els['messages'].innerHTML;
  ui.resetActorSessionInStore(state, 'researcher_alex');
  ui.selectActor('researcher_alex');
  ui.setLanguage('en');
  const alexReadyEnHtml = page.els['messages'].innerHTML;

  const scriptToastEn = (function () {
    ui.selectActor('researcher_sam_clean');
    return ui.t('toast_script_switch', { name: 'Alex', act: 5 });
  })();
  const clearToastEn = ui.t('clear_chat_toast');
  const clearBothToastEn = ui.t('clear_both_toast');
  const clearSideToastEn = ui.t('clear_side_toast', { name: 'Sam' });
  const sendingEn = ui.t('sending_elapsed', { elapsed: '3.2s' });
  const cardEn = ui.renderLoadingCardHtml('researcher_alex', {
    loadingId: 1,
    startedAt: Date.now(),
    mode: 'mock',
    query: 'Test query'
  });

  process.stdout.write(JSON.stringify({
    enNew: enNew,
    zhNew: zhNew,
    keysMissingEn: keysMissingEn,
    keysMissingZh: keysMissingZh,
    dictParity: dictParity,
    samEmptyHtml: samEmptyHtml,
    samReadyEnHtml: samReadyEnHtml,
    samReadyZhHtml: samReadyZhHtml,
    alexReadyEnHtml: alexReadyEnHtml,
    scriptToastEn: scriptToastEn,
    clearToastEn: clearToastEn,
    clearBothToastEn: clearBothToastEn,
    clearSideToastEn: clearSideToastEn,
    sendingEn: sendingEn,
    cardEn: cardEn
  }));
})().catch(function (err) { console.error(err && err.stack || err); process.exit(1); });
""")
    assert out["keysMissingEn"] == []
    assert out["keysMissingZh"] == []
    assert out["dictParity"] is True
    for key, value in out["enNew"].items():
        assert value, f"empty EN value for {key}"
        assert not CJK_RE.search(value), f"EN key {key} leaked Chinese: {value}"
    for key, value in out["zhNew"].items():
        assert value, f"empty ZH value for {key}"
    assert not CJK_RE.search(out["scriptToastEn"])
    assert out["scriptToastEn"] == "Switched to Alex Session for scripted Act 5"
    assert "3.2s" in out["sendingEn"] and "Sending" in out["sendingEn"]
    assert not CJK_RE.search(out["sendingEn"])
    assert not CJK_RE.search(out["clearToastEn"])
    assert not CJK_RE.search(out["clearBothToastEn"])
    assert not CJK_RE.search(out["clearSideToastEn"])
    assert not CJK_RE.search(out["cardEn"])

    sam_empty = out["samEmptyHtml"]
    assert not CJK_RE.search(sam_empty)
    assert "Act 5" not in sam_empty
    assert "0-memory isolation" in sam_empty
    assert 'data-actor-id="researcher_sam_clean"' in sam_empty

    sam_ready_en = out["samReadyEnHtml"]
    assert not CJK_RE.search(sam_ready_en)
    assert "Act 5" not in sam_ready_en
    assert "Act 2 / Act 3" in sam_ready_en
    assert "strict 0-memory isolation" in sam_ready_en
    assert "never inherits Alex" in sam_ready_en

    sam_ready_zh = out["samReadyZhHtml"]
    assert "Act 5" not in sam_ready_zh
    assert "Act 2 / Act 3" in sam_ready_zh
    assert "0 记忆隔离" in sam_ready_zh

    alex_ready_en = out["alexReadyEnHtml"]
    assert not CJK_RE.search(alex_ready_en)
    assert "Act 5" in alex_ready_en
    assert "cross-session long-term memory recall" in alex_ready_en


EVALUATION_CONSOLE_URL = (
    "https://console.huaweicloud.com/agentarts/?region=cn-southwest-2"
    "&locale=en-us#/home/evaluation/evaluation-task"
)
EVALUATION_CONSOLE_URL_ZH = (
    "https://console.huaweicloud.com/agentarts/?region=cn-southwest-2"
    "&locale=zh-cn#/home/evaluation/evaluation-task"
)


def test_index_html_contains_three_inspector_tabs_and_evaluation_overview(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            resp = client.get("/")

    assert resp.status_code == 200
    html = resp.text

    for marker in (
        'id="inspector-tabs"',
        'role="tablist"',
        'id="tab-ev"',
        'id="tab-trace"',
        'id="tab-eval"',
        'data-tab="ev"',
        'data-tab="trace"',
        'data-tab="eval"',
        'role="tab"',
        'aria-selected="true"',
        'aria-selected="false"',
        'class="tab-score-badge">0.83</span>',
        'data-i18n="inspector_tab_eval"',
        EVALUATION_CONSOLE_URL,
        "EVALUATION_CONSOLE_URL",
        "getObservabilityConsoleUrl",
        "getEvaluationConsoleUrl",
        "EVALUATION_DATA",
        "renderEvaluationRadarSvg",
        "renderEvaluationPanelHtml",
        'data-eval-card="hero"',
        'data-eval-card="radar"',
        'data-eval-card="rerank-ab"',
        'data-eval-card="coverage"',
        'data-eval-radar="true"',
        'id="btn-eval-console"',
    ):
        assert marker in html, f"missing marker in index.html: {marker}"


def test_frontend_js_three_tabs_evaluation_radar_i18n_and_clear_resilience() -> None:
    out = _run_node_harness(r"""
(async function () {
  const tracker = makeChatRequestTracker();
  const tabEv = makeNode('button', { id: 'tab-ev', 'data-tab': 'ev', 'aria-selected': 'true' });
  const tabTrace = makeNode('button', {
    id: 'tab-trace', 'data-tab': 'trace', 'aria-selected': 'false'
  });
  const tabEval = makeNode('button', {
    id: 'tab-eval', 'data-tab': 'eval', 'aria-selected': 'false'
  });
  const page = bootPage({
    fetch: tracker.fetch,
    selectorNodes: { '.inspector-tabs button': [tabEv, tabTrace, tabEval] }
  });
  const ui = page.ui;
  const state = ui.state;
  ui.setLanguage('en');
  ui.setRuntimeMode('mock');
  await sleep(0);

  function tabSnapshot() {
    return {
      activeTab: state.inspectorTab,
      ev: {
        active: tabEv.classList.contains('active'),
        aria: tabEv.getAttribute('aria-selected')
      },
      trace: {
        active: tabTrace.classList.contains('active'),
        aria: tabTrace.getAttribute('aria-selected')
      },
      evalTab: {
        active: tabEval.classList.contains('active'),
        aria: tabEval.getAttribute('aria-selected')
      }
    };
  }

  // 1. Switch across all 3 tabs and check aria-selected + active class
  const snapInit = tabSnapshot();
  tabTrace.dispatch('click', {});
  const snapTrace = tabSnapshot();
  const traceEmptyHtml = page.els['inspector-body'].innerHTML;

  tabEval.dispatch('click', {});
  const snapEval = tabSnapshot();
  const evalEnHtml = page.els['inspector-body'].innerHTML;
  const radarEnSvg = ui.renderEvaluationRadarSvg();

  // 2. Bilingual toggle EN -> ZH -> EN immediately re-renders Evaluation & SVG labels
  ui.setLanguage('zh');
  const evalZhHtml = page.els['inspector-body'].innerHTML;
  const radarZhSvg = ui.renderEvaluationRadarSvg();

  ui.setLanguage('en');
  const evalBackToEnHtml = page.els['inspector-body'].innerHTML;

  // 3. Seed Alex & Sam turns, then verify Trace console URL switches EN <-> ZH
  //    and Clear Chat & Clear Both preserve Evaluation tab
  function seed(actorId, query, answer, traceId, memoryHits) {
    const start = ui.appendTurnStartInStore(state, actorId, query, 'mock');
    const session = ui.getOrCreateSession(state, actorId);
    ui.resolveTurnSuccessInStore(state, actorId, start.loadingId, start.turn.seq, {
      ok: true,
      answer: answer,
      citations: [{
        doc_id: 'rag_2020', paper_short: 'RAG', page: 10,
        citation: '[RAG, p.10]', score: 0.9
      }],
      evidence_status: 'sufficient',
      trace_id: traceId,
      actor_id: actorId,
      session_id: session.sessionId,
      memory_hits: memoryHits,
      node_timings: {
        recall_memory: 10, retrieve: 20, rerank: 2, grade_evidence: 5,
        generate_with_citations: 50, save_memory: 1
      },
      mode: 'mock'
    });
  }

  seed('researcher_alex', 'Compare RAG and LoRA', 'Alex answer [RAG, p.10]', 'evalclear01', 3);
  seed('researcher_sam_clean', 'Compare RAG and LoRA', 'Sam answer [RAG, p.10]', 'evalclear02', 0);

  // Verify Trace tab Observability link switches locale dynamically on EN | ZH toggle
  ui.setViewMode('single');
  ui.selectActor('researcher_alex');
  ui.setInspectorTab('trace');
  ui.setLanguage('en');
  const traceConsoleEnHtml = page.els['inspector-body'].innerHTML;
  ui.setLanguage('zh');
  const traceConsoleZhHtml = page.els['inspector-body'].innerHTML;
  ui.setLanguage('en');

  const urlHelpers = {
    obsEn: ui.getObservabilityConsoleUrl('en'),
    obsZh: ui.getObservabilityConsoleUrl('zh'),
    obsDefaultEn: ui.getObservabilityConsoleUrl(),
    evalEn: ui.getEvaluationConsoleUrl('en'),
    evalZh: ui.getEvaluationConsoleUrl('zh'),
    evalDefaultEn: ui.getEvaluationConsoleUrl()
  };
  ui.setLanguage('zh');
  urlHelpers.obsDefaultZh = ui.getObservabilityConsoleUrl();
  urlHelpers.evalDefaultZh = ui.getEvaluationConsoleUrl();
  ui.setLanguage('en');

  // Stay on Evaluation tab during single-view Clear Chat
  ui.setViewMode('single');
  ui.selectActor('researcher_alex');
  ui.setInspectorTab('eval');
  const clearedSingle = ui.clearActiveChat();
  const afterSingleClear = {
    cleared: clearedSingle,
    tab: state.inspectorTab,
    evalHtml: page.els['inspector-body'].innerHTML,
    alexTurns: ui.getOrCreateSession(state, 'researcher_alex').turns.length
  };
  // Verify Citations & Trace were still reset properly
  ui.setInspectorTab('ev');
  const evAfterSingleClear = page.els['inspector-body'].innerHTML;
  ui.setInspectorTab('trace');
  const traceAfterSingleClear = page.els['inspector-body'].innerHTML;

  // Re-seed both and stay on Evaluation tab during Compare Clear Both
  seed('researcher_alex', 'Compare RAG and LoRA', 'Alex answer 2 [RAG, p.10]', 'evalclear03', 3);
  seed(
    'researcher_sam_clean', 'Compare RAG and LoRA', 'Sam answer 2 [RAG, p.10]',
    'evalclear04', 0
  );
  ui.setViewMode('compare');
  ui.setInspectorTab('eval');
  const clearedBoth = ui.clearCompareBoth();
  const afterBothClear = {
    cleared: clearedBoth,
    tab: state.inspectorTab,
    evalHtml: page.els['inspector-body'].innerHTML,
    alexTurns: ui.getOrCreateSession(state, 'researcher_alex').turns.length,
    samTurns: ui.getOrCreateSession(state, 'researcher_sam_clean').turns.length
  };
  ui.setInspectorTab('ev');
  const evAfterBothClear = page.els['inspector-body'].innerHTML;

  // Check I18N parity and zero CJK in EN dictionary
  const enCjkKeys = Object.keys(ui.I18N.en).filter(function (k) {
    return /[\u4e00-\u9fff]/.test(String(ui.I18N.en[k]));
  });
  const dictParity = Object.keys(ui.I18N.en).sort().join('|') ===
    Object.keys(ui.I18N.zh).sort().join('|');

  process.stdout.write(JSON.stringify({
    evalConsoleUrl: ui.EVALUATION_CONSOLE_URL,
    obsConsoleUrl: ui.OBSERVABILITY_CONSOLE_URL,
    urlHelpers: urlHelpers,
    traceConsoleEnHtml: traceConsoleEnHtml,
    traceConsoleZhHtml: traceConsoleZhHtml,
    evalData: ui.EVALUATION_DATA,
    snapInit: snapInit,
    snapTrace: snapTrace,
    traceEmptyHtml: traceEmptyHtml,
    snapEval: snapEval,
    evalEnHtml: evalEnHtml,
    radarEnSvg: radarEnSvg,
    evalZhHtml: evalZhHtml,
    radarZhSvg: radarZhSvg,
    evalBackToEnHtml: evalBackToEnHtml,
    afterSingleClear: afterSingleClear,
    evAfterSingleClear: evAfterSingleClear,
    traceAfterSingleClear: traceAfterSingleClear,
    afterBothClear: afterBothClear,
    evAfterBothClear: evAfterBothClear,
    enCjkKeys: enCjkKeys,
    dictParity: dictParity
  }));
})().catch(function (err) { console.error(err && err.stack || err); process.exit(1); });
""")
    # Verified console link & dataset metadata
    assert out["evalConsoleUrl"] == EVALUATION_CONSOLE_URL
    assert out["obsConsoleUrl"] == OBSERVABILITY_CONSOLE_URL
    assert out["urlHelpers"] == {
        "obsEn": OBSERVABILITY_CONSOLE_URL,
        "obsZh": OBSERVABILITY_CONSOLE_URL_ZH,
        "obsDefaultEn": OBSERVABILITY_CONSOLE_URL,
        "obsDefaultZh": OBSERVABILITY_CONSOLE_URL_ZH,
        "evalEn": EVALUATION_CONSOLE_URL,
        "evalZh": EVALUATION_CONSOLE_URL_ZH,
        "evalDefaultEn": EVALUATION_CONSOLE_URL,
        "evalDefaultZh": EVALUATION_CONSOLE_URL_ZH,
    }
    assert f'href="{OBSERVABILITY_CONSOLE_URL}"' in out["traceConsoleEnHtml"]
    assert f'href="{OBSERVABILITY_CONSOLE_URL_ZH}"' in out["traceConsoleZhHtml"]
    assert out["enCjkKeys"] == []
    assert out["dictParity"] is True

    eval_data = out["evalData"]
    assert eval_data["compositeScore"] == 0.83
    assert eval_data["totalQuestions"] == 12
    assert eval_data["succeededQuestions"] == 11
    assert eval_data["failedQuestions"] == 1
    assert eval_data["totalTokens"] == 209941
    assert [e["score"] for e in eval_data["evaluators"]] == [1.0, 0.96, 0.92, 0.83, 0.42]
    assert sum(c["count"] for c in eval_data["coverage"]) == 12

    # 3-tab switching & aria-selected accuracy
    assert out["snapInit"] == {
        "activeTab": "ev",
        "ev": {"active": True, "aria": "true"},
        "trace": {"active": False, "aria": "false"},
        "evalTab": {"active": False, "aria": "false"},
    }
    assert out["snapTrace"] == {
        "activeTab": "trace",
        "ev": {"active": False, "aria": "false"},
        "trace": {"active": True, "aria": "true"},
        "evalTab": {"active": False, "aria": "false"},
    }
    assert 'id="langgraph-flowchart"' in out["traceEmptyHtml"]
    assert out["snapEval"] == {
        "activeTab": "eval",
        "ev": {"active": False, "aria": "false"},
        "trace": {"active": False, "aria": "false"},
        "evalTab": {"active": True, "aria": "true"},
    }

    # Evaluation panel in EN mode: zero CJK, radar SVG, 5 verified scores, A/B gate, console URL
    eval_en = out["evalEnHtml"]
    assert not CJK_RE.search(eval_en)
    assert not CJK_RE.search(out["radarEnSvg"])
    assert not CJK_RE.search(out["evalBackToEnHtml"])
    assert eval_en == out["evalBackToEnHtml"]

    for marker in (
        'id="eval-overview-panel"',
        'data-eval-card="hero"',
        'data-eval-card="radar"',
        'data-eval-card="rerank-ab"',
        'data-eval-card="coverage"',
        'data-eval-radar="true"',
        'viewBox="0 0 340 248"',
        f'href="{EVALUATION_CONSOLE_URL}"',
        'target="_blank" rel="noopener noreferrer"',
        "Huawei Cloud Eval · ai-papers-rag-eval-12",
        "Console ↗",
        "AgentArts Console → Evaluation → Evaluation Tasks → Report",
        "0.83",
        "11/12 succeeded",
        "209,941 tokens",
        "Correctness",
        "1.00",
        "Answer Relevance",
        "0.96",
        "Reliability",
        "0.92",
        "Citation Relevance",
        "0.83",
        "Hallucination",
        "0.42",
        "76.8%",
        "Precision@4",
        "0.50",
        "0.61",
        "+0.11",
        "Recall@4",
        "0.59",
        "0.73",
        "+0.14",
        "Hit@4",
        "Refusal Accuracy",
        "3/3 Pass",
        "Memory Isolation",
        "Alex ✓ / Sam 0",
        "Single-Paper Factual",
        "Cross-Paper Comparison",
        "Out-of-Corpus Refusal",
        "Memory &amp; User Isolation",
        "agentarts-rag-runtime",
    ):
        assert marker in eval_en, f"missing EN Evaluation marker: {marker}"

    for axis_id in (
        "correctness",
        "answer_relevance",
        "reliability",
        "citation_relevance",
        "hallucination",
    ):
        assert f'data-eval-dot="{axis_id}"' in out["radarEnSvg"]
        assert f'data-eval-axis="{axis_id}"' in out["radarEnSvg"]

    # Evaluation panel in ZH mode: localized SVG labels, CTA, A/B table, coverage, ZH console URL
    eval_zh = out["evalZhHtml"]
    assert f'href="{EVALUATION_CONSOLE_URL_ZH}"' in eval_zh
    assert f'href="{EVALUATION_CONSOLE_URL}"' not in eval_zh
    for zh_marker in (
        "华为云评估中心 · ai-papers-rag-eval-12",
        "控制台 ↗",
        "AgentArts 控制台 → 评估 → 评估任务 → 评估报告",
        "正确性",
        "答案相关性",
        "可靠性",
        "引用相关性",
        "幻觉现象",
        "本地重排 A/B 质量门禁",
        "拒答准确率",
        "记忆隔离",
        "12 题黄金评测集覆盖",
        "单文档事实",
        "跨文档对比",
        "库外安全拒答",
    ):
        assert zh_marker in eval_zh, f"missing ZH Evaluation marker: {zh_marker}"
    for zh_axis in ("正确性", "答案相关性", "可靠性", "引用相关性", "幻觉现象"):
        assert zh_axis in out["radarZhSvg"]

    # Clear Chat & Clear Both preserve Evaluation tab while resetting Citations & Trace
    single_clear = out["afterSingleClear"]
    assert single_clear["cleared"] is True
    assert single_clear["tab"] == "eval"
    assert single_clear["alexTurns"] == 0
    assert 'data-eval-radar="true"' in single_clear["evalHtml"]
    assert EVALUATION_CONSOLE_URL in single_clear["evalHtml"]
    assert "0.83" in single_clear["evalHtml"]
    assert 'data-inspector-empty-guide="true"' in out["evAfterSingleClear"]
    assert "No question asked yet" in out["traceAfterSingleClear"]

    both_clear = out["afterBothClear"]
    assert both_clear["cleared"] is True
    assert both_clear["tab"] == "eval"
    assert both_clear["alexTurns"] == 0 and both_clear["samTurns"] == 0
    assert 'data-eval-radar="true"' in both_clear["evalHtml"]
    assert EVALUATION_CONSOLE_URL in both_clear["evalHtml"]
    assert 'data-inspector-empty-guide="true"' in out["evAfterBothClear"]


def test_bff_live_proxy_llm_model_reasoning_effort_forwarding_and_validation(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    """Explicit llm_model & reasoning_effort forward cleanly; omitted stays 3-field; invalid=400."""
    upstream_payload = {
        **_default_runtime_body(),
        "llm_model": "MiniMax-M4",
        "reasoning_effort": "high",
        "reasoning_chars": 1234,
    }
    with _StubUpstream(body=upstream_payload) as stub:
        clean_bff_env.setenv("RUNTIME_INVOCATIONS_URL", stub.url)
        clean_bff_env.setenv("RUNTIME_API_KEY", FAKE_API_KEY)
        with run_bff() as base:
            with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
                # 1. Explicit model & effort (case-insensitive normalization)
                r_explicit = client.post(
                    "/api/chat",
                    json={
                        "query": "Compare RAG and LoRA",
                        "actor_id": "researcher_alex",
                        "session_id": "sess_m4_high",
                        "mode": "live",
                        "llm_model": "  minimax-m4  ",
                        "reasoning_effort": " HIGH ",
                    },
                )
                # 2. Omitted / null / blank keeps original 3-field envelope
                r_omitted = client.post(
                    "/api/chat",
                    json={
                        "query": "Compare RAG and LoRA",
                        "actor_id": "researcher_alex",
                        "session_id": "sess_default",
                        "mode": "live",
                        "llm_model": None,
                        "reasoning_effort": "",
                    },
                )
                # 3. Invalid parameters return 400 invalid_parameter without hitting upstream
                invalid_cases = [
                    {"query": "ok", "llm_model": "MiniMax-M2.7"},
                    {"query": "ok", "llm_model": "gpt-5"},
                    {"query": "ok", "llm_model": 123},
                    {"query": "ok", "reasoning_effort": "none"},
                    {"query": "ok", "reasoning_effort": "disabled"},
                    {"query": "ok", "reasoning_effort": "off"},
                    {"query": "ok", "reasoning_effort": False},
                ]
                invalid_resps = [
                    client.post("/api/chat", json=bad_body) for bad_body in invalid_cases
                ]

    assert r_explicit.status_code == 200
    d_exp = r_explicit.json()
    assert d_exp["llm_model"] == "MiniMax-M4"
    assert d_exp["reasoning_effort"] == "high"
    assert d_exp["reasoning_chars"] == 1234

    assert r_omitted.status_code == 200
    assert len(stub.records) == 2
    assert stub.records[0]["body"] == {
        "query": "Compare RAG and LoRA",
        "actor_id": "researcher_alex",
        "session_id": "sess_m4_high",
        "llm_model": "MiniMax-M4",
        "reasoning_effort": "high",
    }
    assert stub.records[1]["body"] == {
        "query": "Compare RAG and LoRA",
        "actor_id": "researcher_alex",
        "session_id": "sess_default",
    }

    for resp in invalid_resps:
        assert resp.status_code == 400
        err = resp.json()
        assert err["ok"] is False
        assert err["error"] == "invalid_parameter"


def test_bff_mock_mode_scales_timings_and_reasoning_chars_without_mutating_acts(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    """Offline mock mode reflects model + effort selection cleanly across runs."""
    base_act2_gen = float(server.ACT2["node_timings"]["generate_with_citations"])
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            r_default = client.post(
                "/api/chat",
                json={
                    "query": "Compare RAG and LoRA for enterprise proprietary knowledge",
                    "actor_id": "researcher_alex",
                    "mode": "mock",
                    "lang": "en",
                },
            )
            r_flash_low = client.post(
                "/api/chat",
                json={
                    "query": "Compare RAG and LoRA for enterprise proprietary knowledge",
                    "actor_id": "researcher_alex",
                    "mode": "mock",
                    "lang": "en",
                    "llm_model": "MiniMax-M3.1-Flash",
                    "reasoning_effort": "low",
                },
            )
            r_m4_high = client.post(
                "/api/chat",
                json={
                    "query": "Compare RAG and LoRA for enterprise proprietary knowledge",
                    "actor_id": "researcher_alex",
                    "mode": "mock",
                    "lang": "en",
                    "llm_model": "MiniMax-M4",
                    "reasoning_effort": "high",
                },
            )

    d_def = r_default.json()
    d_low = r_flash_low.json()
    d_high = r_m4_high.json()

    assert d_def["llm_model"] == "MiniMax-M3.1-Flash"
    assert d_def["reasoning_effort"] == "medium"
    assert d_def["reasoning_chars"] > 0

    assert d_low["llm_model"] == "MiniMax-M3.1-Flash"
    assert d_low["reasoning_effort"] == "low"
    assert d_high["llm_model"] == "MiniMax-M4"
    assert d_high["reasoning_effort"] == "high"
    assert d_high["reasoning_chars"] > d_def["reasoning_chars"] > d_low["reasoning_chars"] > 0
    assert (
        d_high["node_timings"]["generate_with_citations"]
        > d_def["node_timings"]["generate_with_citations"]
        > d_low["node_timings"]["generate_with_citations"]
    )
    assert (
        d_high["node_timings"]["grade_evidence"]
        > d_def["node_timings"]["grade_evidence"]
        > d_low["node_timings"]["grade_evidence"]
    )
    # Global ACT2 constant must never be mutated
    assert float(server.ACT2["node_timings"]["generate_with_citations"]) == base_act2_gen


def test_frontend_html_and_js_llm_model_and_thinking_effort_controls() -> None:
    """UI ships strictly 2 models + 3 efforts, persists to localStorage, renders badges & Trace."""
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="model-toggle"' in html
    assert 'id="effort-toggle"' in html
    assert 'data-llm-model="MiniMax-M3.1-Flash"' in html
    assert 'data-llm-model="MiniMax-M4"' in html
    assert "MiniMax-M2.7" not in html
    assert 'data-reasoning-effort="low"' in html
    assert 'data-reasoning-effort="medium"' in html
    assert 'data-reasoning-effort="high"' in html
    assert 'data-reasoning-effort="none"' not in html
    assert 'data-reasoning-effort="disabled"' not in html
    assert "agentarts_rag_llm_model" in html
    assert "agentarts_rag_reasoning_effort" in html

    out = _run_node_harness(r"""
(async function () {
  const tracker = makeChatRequestTracker();
  const btnFlash = makeNode('button', {
    id: 'btn-model-flash', 'data-llm-model': 'MiniMax-M3.1-Flash'
  });
  const btnM4 = makeNode('button', {
    id: 'btn-model-m4', 'data-llm-model': 'MiniMax-M4'
  });
  const btnLow = makeNode('button', {
    id: 'btn-effort-low', 'data-reasoning-effort': 'low'
  });
  const btnMed = makeNode('button', {
    id: 'btn-effort-medium', 'data-reasoning-effort': 'medium'
  });
  const btnHigh = makeNode('button', {
    id: 'btn-effort-high', 'data-reasoning-effort': 'high'
  });
  const page = bootPage({
    fetch: tracker.fetch,
    selectorNodes: {
      '#model-toggle .llm-btn': [btnFlash, btnM4],
      '#effort-toggle .llm-btn': [btnLow, btnMed, btnHigh],
      '#model-toggle .llm-btn, #effort-toggle .llm-btn': [
        btnFlash, btnM4, btnLow, btnMed, btnHigh
      ]
    }
  });
  const ui = page.ui;
  const state = ui.state;
  ui.setLanguage('en');
  ui.setRuntimeMode('live');
  await sleep(0);

  // 1. Defaults & initial validation
  const defaults = {
    model: state.llmModel,
    effort: state.reasoningEffort,
    badModelFallback: ui.resolveInitialLlmModel('MiniMax-M2.7'),
    badEffortFallback: ui.resolveInitialReasoningEffort('none'),
    disabledEffortFallback: ui.resolveInitialReasoningEffort('disabled'),
    bodyDefault: ui.buildChatRequestBody('q', 'researcher_alex', 'sid', 'live')
  };

  // 2. Seed a turn so we verify switching model/effort NEVER clears history
  const t1 = ui.appendTurnStartInStore(state, 'researcher_alex', 'Compare RAG and LoRA', 'live');
  ui.resolveTurnSuccessInStore(state, 'researcher_alex', t1.loadingId, t1.turn.seq, {
    ok: true,
    answer: 'Grounded answer [RAG, KB].',
    citations: [{ doc_id: 'rag_2020', paper_short: 'RAG', page: 1, citation: '[RAG, KB]' }],
    evidence_status: 'sufficient',
    trace_id: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
    session_id: 'sid1',
    actor_id: 'researcher_alex',
    llm_model: 'MiniMax-M3.1-Flash',
    reasoning_effort: 'low',
    reasoning_chars: 666,
    upstream_latency_ms: 1420,
    mode: 'live',
    memory_hits: 3,
    node_timings: { grade_evidence: 400, generate_with_citations: 900 }
  });
  ui.renderMessages();
  const singleFooterEn = page.els['messages'].innerHTML;

  // Switch to M4 + High via UI clicks -> persists to localStorage, keeps history intact
  btnM4.dispatch('click', {});
  btnHigh.dispatch('click', {});
  const afterToggle = {
    model: state.llmModel,
    effort: state.reasoningEffort,
    storedModel: page.storageMap[ui.LLM_MODEL_STORAGE_KEY],
    storedEffort: page.storageMap[ui.REASONING_EFFORT_STORAGE_KEY],
    alexTurnsStillIntact: ui.getOrCreateSession(state, 'researcher_alex').turns.length,
    m4Active: btnM4.classList.contains('active'),
    flashActive: btnFlash.classList.contains('active'),
    highActive: btnHigh.classList.contains('active'),
    bodyAfterToggle: ui.buildChatRequestBody('q2', 'researcher_alex', 'sid2', 'live')
  };

  // 3. Fire a request via sendQuery and verify payload carries M4 + high and disables toggles
  const sendPromise = ui.sendQuery('Follow-up with M4 High');
  await sleep(0);
  const inFlight = {
    m4Disabled: btnM4.disabled,
    highDisabled: btnHigh.disabled,
    sentBody: tracker.calls[0] && tracker.calls[0].body
  };
  tracker.resolveNext({
    ok: true,
    answer: 'Deeper M4 answer [LoRA, KB].',
    citations: [{ doc_id: 'lora_2021', paper_short: 'LoRA', page: 5, citation: '[LoRA, KB]' }],
    evidence_status: 'sufficient',
    trace_id: 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
    session_id: 'sid2',
    actor_id: 'researcher_alex',
    llm_model: 'MiniMax-M4',
    reasoning_effort: 'high',
    reasoning_chars: 1450,
    upstream_latency_ms: 4820,
    mode: 'live',
    memory_hits: 3,
    node_timings: { grade_evidence: 1100, generate_with_citations: 3100 }
  });
  await sendPromise;

  // 4. Inspect Trace panel in EN & ZH + Compare view badges
  ui.setInspectorTab('trace');
  const traceEnHtml = page.els['inspector-body'].innerHTML;
  const singleM4EnHtml = page.els['messages'].innerHTML;

  ui.setViewMode('compare');
  const compareEnHtml = page.els['messages'].innerHTML;

  ui.setLanguage('zh');
  const compareZhHtml = page.els['messages'].innerHTML;
  const traceZhHtml = page.els['inspector-body'].innerHTML;

  // I18N parity & zero CJK in EN mode
  const enKeys = Object.keys(ui.I18N.en).sort();
  const zhKeys = Object.keys(ui.I18N.zh).sort();
  const enCjkKeys = enKeys.filter(function (k) {
    return /[\u4e00-\u9fff]/.test(String(ui.I18N.en[k]));
  });

  process.stdout.write(JSON.stringify({
    defaults,
    singleFooterEn,
    afterToggle,
    inFlight,
    singleM4EnHtml,
    traceEnHtml,
    compareEnHtml,
    compareZhHtml,
    traceZhHtml,
    dictParity: enKeys.join('|') === zhKeys.join('|'),
    enCjkKeys
  }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
""")

    assert out["dictParity"] is True
    assert out["enCjkKeys"] == []

    # Defaults & fallback guards
    assert out["defaults"]["model"] == "MiniMax-M3.1-Flash"
    assert out["defaults"]["effort"] == "medium"
    assert out["defaults"]["badModelFallback"] == "MiniMax-M3.1-Flash"
    assert out["defaults"]["badEffortFallback"] == "medium"
    assert out["defaults"]["disabledEffortFallback"] == "medium"
    assert out["defaults"]["bodyDefault"]["llm_model"] == "MiniMax-M3.1-Flash"
    assert out["defaults"]["bodyDefault"]["reasoning_effort"] == "medium"

    # Toggle persistence & zero history loss
    assert out["afterToggle"]["model"] == "MiniMax-M4"
    assert out["afterToggle"]["effort"] == "high"
    assert out["afterToggle"]["storedModel"] == "MiniMax-M4"
    assert out["afterToggle"]["storedEffort"] == "high"
    assert out["afterToggle"]["alexTurnsStillIntact"] == 1
    assert out["afterToggle"]["m4Active"] is True
    assert out["afterToggle"]["flashActive"] is False
    assert out["afterToggle"]["highActive"] is True
    assert out["afterToggle"]["bodyAfterToggle"]["llm_model"] == "MiniMax-M4"
    assert out["afterToggle"]["bodyAfterToggle"]["reasoning_effort"] == "high"

    # Request payload & in-flight lock
    assert out["inFlight"]["m4Disabled"] is True
    assert out["inFlight"]["highDisabled"] is True
    assert out["inFlight"]["sentBody"]["llm_model"] == "MiniMax-M4"
    assert out["inFlight"]["sentBody"]["reasoning_effort"] == "high"

    # Footer badges & Trace metadata (EN zero CJK + localized ZH)
    assert not CJK_RE.search(out["singleFooterEn"])
    assert not CJK_RE.search(out["singleM4EnHtml"])
    assert not CJK_RE.search(out["traceEnHtml"])
    assert not CJK_RE.search(out["compareEnHtml"])

    assert "M3.1-Flash · Low · 1420 ms" in out["singleFooterEn"]
    assert "🧠 666 chars" in out["singleFooterEn"]
    assert "M4 · High · 4820 ms" in out["singleM4EnHtml"]
    assert "🧠 1450 chars" in out["singleM4EnHtml"]
    assert "M4 · High · 4820 ms" in out["compareEnHtml"]
    assert "🧠 1450 chars" in out["compareEnHtml"]

    assert "LLM Model" in out["traceEnHtml"]
    assert "MiniMax-M4" in out["traceEnHtml"]
    assert "Thinking Effort" in out["traceEnHtml"]
    assert "High" in out["traceEnHtml"]
    assert "Reasoning Output" in out["traceEnHtml"]
    assert "1450 chars" in out["traceEnHtml"]

    assert "M4 · 深思 · 4820 ms" in out["compareZhHtml"]
    assert "🧠 1450 字" in out["compareZhHtml"]
    assert "调用模型" in out["traceZhHtml"]
    assert "思考强度" in out["traceZhHtml"]
    assert "深思" in out["traceZhHtml"]
    assert "后台思考链" in out["traceZhHtml"]
    assert "1450 字符" in out["traceZhHtml"]


@pytest.mark.parametrize("sam_actor_id", ["researcher_sam", "researcher_sam_clean"])
def test_mock_mode_sam_never_recalls_or_leaks_alex_memory_note(
    clean_bff_env: pytest.MonkeyPatch,
    sam_actor_id: str,
) -> None:
    """P1-1: Sam isolation control stays 0 hits / empty note for every act."""
    import base64

    queries = [
        (FIVE_ACTS[0][3], "zh"),
        (FIVE_ACTS[1][3], "zh"),
        (FIVE_ACTS[2][3], "zh"),
        (FIVE_ACTS[3][3], "zh"),
        (FIVE_ACTS[4][3], "zh"),
        (EN_ACT_QUERIES[0], "en"),
        (EN_ACT_QUERIES[1], "en"),
        (EN_ACT_QUERIES[2], "en"),
        (EN_ACT_QUERIES[3], "en"),
        (EN_ACT_QUERIES[4], "en"),
    ]
    responses: list[dict[str, Any]] = []
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            for idx, (query, lang) in enumerate(queries):
                resp = client.post(
                    "/api/chat",
                    json={
                        "query": query,
                        "actor_id": sam_actor_id,
                        "session_id": f"{sam_actor_id}_mock_{idx}",
                        "mode": "mock",
                        "lang": lang,
                        "skip_save_memory": True,
                    },
                )
                assert resp.status_code == 200, resp.text
                data = resp.json()
                assert data["ok"] is True
                assert data["actor_id"] == sam_actor_id
                assert data["memory_hits"] == 0
                assert data["memory_note"] == ""
                assert isinstance(data["answer"], str) and data["answer"]
                assert data["evidence_status"] in ("sufficient", "insufficient")
                assert data["act"] in ("act1", "act2", "act3", "act4", "act5")
                responses.append(data)

            # Regression guard: Alex's own Act 5 response still recalls 3 prefs.
            alex_resp = client.post(
                "/api/chat",
                json={
                    "query": FIVE_ACTS[4][3],
                    "actor_id": "researcher_alex",
                    "session_id": "alex_mock_act5_guard",
                    "mode": "mock",
                    "lang": "zh",
                },
            )
    assert alex_resp.status_code == 200, alex_resp.text
    alex_data = alex_resp.json()
    assert alex_data["act"] == "act5"
    assert alex_data["memory_hits"] == 3
    assert alex_data["memory_note"]

    zh_act5 = responses[4]
    en_act5 = responses[9]
    assert zh_act5["act"] == "act5" and en_act5["act"] == "act5"
    assert zh_act5["evidence_status"] == "sufficient"
    assert en_act5["evidence_status"] == "sufficient"

    encoded = base64.b64encode(
        json.dumps(
            [
                {
                    "actor_id": r["actor_id"],
                    "memory_hits": r["memory_hits"],
                    "memory_note": r["memory_note"],
                    "mode": r["mode"],
                }
                for r in responses
            ],
            ensure_ascii=False,
        ).encode("utf-8")
    ).decode("ascii")
    out = _run_node_harness(
        "const responses = JSON.parse(Buffer.from('"
        + encoded
        + "', 'base64').toString('utf8'));\n"
        + r"""
(async function () {
  const page = bootPage();
  const ui = page.ui;
  await sleep(0);
  ui.setLanguage('zh');
  const zhBanners = responses.map(function (r) {
    return ui.renderMemoryStatusBannerHtml(r, r.actor_id);
  });
  ui.setLanguage('en');
  const enBanners = responses.map(function (r) {
    return ui.renderMemoryStatusBannerHtml(r, r.actor_id);
  });
  process.stdout.write(JSON.stringify({ zhBanners: zhBanners, enBanners: enBanners }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )
    for banner in out["zhBanners"] + out["enBanners"]:
        assert 'data-memory-state="isolated"' in banner
        assert 'data-memory-hits="0"' in banner
        assert "memory-isolated" in banner
        assert "memory-applied" not in banner
        for forbidden in (
            "AgentArts",
            "3 条偏好",
            "一句话结论",
            "recalled 3 preferences",
            "one-line conclusion",
            "key points",
        ):
            assert forbidden not in banner


def test_frontend_js_markdown_table_rendering_and_xss_safety() -> None:
    """P2-1: GFM pipe tables render with wrapped scroll container and XSS safety."""
    out = _run_node_harness(
        r"""
(async function () {
  const page = bootPage();
  const ui = page.ui;
  await sleep(0);
  const md = [
    'Lead paragraph with [RAG, KB]',
    '',
    '| Dimension | RAG | LoRA |',
    '| :--- | :---: | ---: |',
    '| Mechanism | **retrieval index** `dense` [RAG, p.10] | **low-rank** [LoRA, KB] |',
    '| XSS | <script>alert(1)</script> | <img src=x onerror=alert(1)> |',
    '',
    'Trailing paragraph.'
  ].join('\n');
  const html = ui.formatAnswer(md, 42, '[LoRA, KB]');
  process.stdout.write(JSON.stringify({ html: html }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )
    html = out["html"]
    assert '<div class="md-table-wrap"><table class="md-table">' in html
    assert "<thead><tr>" in html
    assert "</thead><tbody>" in html
    assert "</tbody></table></div>" in html
    assert "<p>Lead paragraph with" in html
    assert "<p>Trailing paragraph.</p>" in html
    assert 'style="text-align: left;"' in html
    assert 'style="text-align: center;"' in html
    assert 'style="text-align: right;"' in html
    assert "<strong>retrieval index</strong>" in html
    assert "<strong>low-rank</strong>" in html
    assert "<code>dense</code>" in html
    assert 'data-citation="[RAG, p.10]"' in html
    assert 'data-citation="[LoRA, KB]"' in html
    assert 'class="cite-btn active" data-msg-id="42" data-citation="[LoRA, KB]"' in html
    assert "<script" not in html.lower()
    assert "<img" not in html.lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html


def test_frontend_js_ime_composition_enter_does_not_send() -> None:
    """P2-3: Enter during Chinese IME composition must not trigger send."""
    out = _run_node_harness(
        r"""
(async function () {
  const tracker = makeChatRequestTracker();
  const page = bootPage({ fetch: tracker.fetch });
  const ui = page.ui;
  ui.setLanguage('zh');
  ui.setRuntimeMode('mock');
  await sleep(0);
  const input = page.els['query-input'];
  input.value = 'composition text';
  let prevented = 0;
  function preventDefault() { prevented += 1; }
  input.dispatch('keydown', {
    key: 'Enter', shiftKey: false, isComposing: true, keyCode: 13, preventDefault: preventDefault
  });
  input.dispatch('keydown', {
    key: 'Enter', shiftKey: false, isComposing: false, keyCode: 229, preventDefault: preventDefault
  });
  const afterIme = {
    calls: tracker.calls.length,
    prevented: prevented
  };
  input.dispatch('keydown', {
    key: 'Enter', shiftKey: false, isComposing: false, keyCode: 13, preventDefault: preventDefault
  });
  const afterEnter = {
    calls: tracker.calls.length,
    prevented: prevented,
    body: tracker.calls[0] && tracker.calls[0].body
  };
  if (tracker.pending.length) {
    tracker.resolveNext({
      ok: true,
      answer: 'answer [RAG, p.10]',
      citations: [{
        doc_id: 'rag_2020', paper_short: 'RAG', page: 10,
        citation: '[RAG, p.10]', score: 0.9
      }],
      evidence_status: 'sufficient',
      trace_id: 'tttttttttttttttttttttttttttttttt',
      actor_id: 'researcher_alex',
      session_id: 'ime_sid',
      memory_hits: 0,
      mode: 'mock'
    });
  }
  await sleep(30);
  process.stdout.write(JSON.stringify({ afterIme: afterIme, afterEnter: afterEnter }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )
    assert out["afterIme"] == {"calls": 0, "prevented": 0}
    assert out["afterEnter"]["calls"] == 1
    assert out["afterEnter"]["prevented"] == 1
    assert out["afterEnter"]["body"]["query"] == "composition text"


def test_index_html_long_token_wrap_and_narrow_topbar_overflow_guards() -> None:
    """P2-2/P2-4: overlong tokens wrap and 1024px status chips cannot overflow."""
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")

    def rule(selector: str) -> str:
        match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", html)
        assert match is not None, f"missing CSS rule: {selector}"
        return match.group(1)

    status_chips = rule(".status-chips")
    assert "min-width: 0" in status_chips
    assert "max-width: 100%" in status_chips
    chip_rule = rule(".status-chips .chip")
    assert "max-width: 100%" in chip_rule
    assert "overflow: hidden" in chip_rule
    assert "text-overflow: ellipsis" in chip_rule
    runtime_chip = rule("#chip-runtime")
    assert "max-width: 100%" in runtime_chip
    assert "overflow: hidden" in runtime_chip
    assert "text-overflow: ellipsis" in runtime_chip

    body = rule(".assistant-body")
    assert "overflow-wrap: anywhere" in body
    assert "word-break: break-word" in body
    code = rule(".assistant-body code")
    assert "white-space: pre-wrap" in code
    assert "overflow-wrap: anywhere" in code
    wrapper = rule(".md-table-wrap")
    assert "overflow-x: auto" in wrapper
    table_cell = rule(".md-table th,\n  .md-table td")
    assert "overflow-wrap: anywhere" in table_cell
    assert "word-break: break-word" in table_cell


def _basic_auth_headers(username: str, password: str) -> dict[str, str]:
    token = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def test_demo_auth_disabled_by_default_keeps_open_access(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            health = client.get("/healthz")
            root = client.get("/")
            chat = client.post("/api/chat", json={"query": "hello", "mode": "mock"})

    assert health.status_code == 200
    assert health.json()["demo_auth_enabled"] is False
    assert root.status_code == 200
    assert chat.status_code == 200


def test_demo_auth_protects_routes_without_calling_upstream(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    password = "demo-secret-pw-8472"
    username = "demo-user-8472"
    with _StubUpstream() as stub:
        clean_bff_env.setenv("RUNTIME_INVOCATIONS_URL", stub.url)
        clean_bff_env.setenv("RUNTIME_API_KEY", FAKE_API_KEY)
        clean_bff_env.setenv("DEMO_ACCESS_PASSWORD", password)
        clean_bff_env.setenv("DEMO_ACCESS_USERNAME", username)
        with run_bff() as base:
            with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
                health = client.get("/healthz")
                unauth_root = client.get("/")
                unauth_chat = client.post(
                    "/api/chat", json={"query": "ping", "mode": "live"}
                )
                wrong_password = client.get(
                    "/", headers=_basic_auth_headers(username, "wrong-password")
                )
                wrong_username = client.get(
                    "/", headers=_basic_auth_headers("other-user", password)
                )
                empty_username = client.get(
                    "/", headers=_basic_auth_headers("", password)
                )
                malformed = client.get("/", headers={"Authorization": "Basic !!!"})
                bearer = client.get("/", headers={"Authorization": "Bearer token"})
                blocked_upstream_calls = len(stub.records)
                ok_root = client.get("/", headers=_basic_auth_headers(username, password))
                ok_chat = client.post(
                    "/api/chat",
                    json={"query": "ping", "mode": "live"},
                    headers=_basic_auth_headers(username, password),
                )

    assert health.status_code == 200
    health_json = health.json()
    assert health_json["demo_auth_enabled"] is True
    assert health_json["runtime_api_key_configured"] is True
    assert password not in health.text
    assert username not in health.text
    assert FAKE_API_KEY not in health.text

    expected_header = 'Basic realm="AgentArts RAG Demo", charset="UTF-8"'
    blocked = (
        unauth_root,
        unauth_chat,
        wrong_password,
        wrong_username,
        empty_username,
        malformed,
        bearer,
    )
    for response in blocked:
        assert response.status_code == 401
        assert response.headers.get("www-authenticate") == expected_header
        assert response.json()["error"] == "unauthorized"
        assert password not in response.text
        assert username not in response.text

    assert blocked_upstream_calls == 0
    assert ok_root.status_code == 200
    assert "<html" in ok_root.text.lower()
    assert ok_chat.status_code == 200
    assert ok_chat.json()["ok"] is True
    assert len(stub.records) == 1


def test_demo_auth_password_only_accepts_any_nonempty_username(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    password = "only-password-9931"
    clean_bff_env.setenv("DEMO_ACCESS_PASSWORD", password)
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            health = client.get("/healthz")
            as_alice = client.get("/", headers=_basic_auth_headers("alice", password))
            as_bob = client.get("/", headers=_basic_auth_headers("bob", password))
            empty_user = client.get("/", headers=_basic_auth_headers("", password))
            wrong_password = client.get(
                "/", headers=_basic_auth_headers("alice", "wrong-password")
            )

    assert health.status_code == 200
    assert health.json()["demo_auth_enabled"] is True
    assert password not in health.text
    assert as_alice.status_code == 200
    assert as_bob.status_code == 200
    assert empty_user.status_code == 401
    assert wrong_password.status_code == 401


def test_demo_auth_redacts_password_and_username_from_error_responses(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    password = "echoed-secret-pw-5521"
    username = "echoed-user-5521"
    with _StubUpstream(
        status=500,
        body={
            "error": "upstream_failure",
            "message": f"echo {password} {FAKE_API_KEY} {username}",
        },
    ) as stub:
        clean_bff_env.setenv("RUNTIME_INVOCATIONS_URL", stub.url)
        clean_bff_env.setenv("RUNTIME_API_KEY", FAKE_API_KEY)
        clean_bff_env.setenv("DEMO_ACCESS_PASSWORD", password)
        clean_bff_env.setenv("DEMO_ACCESS_USERNAME", username)
        with run_bff() as base:
            with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
                response = client.post(
                    "/api/chat",
                    json={"query": "ping", "mode": "live"},
                    headers=_basic_auth_headers(username, password),
                )

    assert response.status_code == 502
    assert response.json()["error"] == "upstream_http_error"
    assert password not in response.text
    assert username not in response.text
    assert FAKE_API_KEY not in response.text
    assert "***" in response.json()["message"]
    assert server._redact_text(f"pw={password} user={username}", password, username) == (
        "pw=*** user=***"
    )


def test_frontend_js_copy_text_falls_back_to_exec_command_and_cleans_up() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not available for JS unit checks")

    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>\s*([\s\S]*?)\s*</script>", html)
    assert match is not None, "inline <script> block missing from index.html"
    script_src = match.group(1)

    harness = r"""
const vm = require('vm');
const fs = require('fs');
const scriptSrc = fs.readFileSync(0, 'utf8');

function makeDocument(execResult) {
  const state = {
    appended: [],
    removed: [],
    execCalls: 0,
    lastCommand: null,
    lastTextarea: null,
    snapshots: [],
  };
  const body = {
    children: [],
    appendChild(el) {
      el.parentNode = body;
      body.children.push(el);
      state.appended.push(el);
    },
    removeChild(el) {
      const idx = body.children.indexOf(el);
      if (idx >= 0) body.children.splice(idx, 1);
      el.parentNode = null;
      state.removed.push(el);
    },
  };
  const document = {
    readyState: 'loading',
    addEventListener() {},
    body,
    createElement(tag) {
      if (tag !== 'textarea') throw new Error('unexpected element: ' + tag);
      return {
        tagName: 'TEXTAREA',
        value: '',
        attributes: {},
        style: {},
        parentNode: null,
        selected: false,
        setAttribute(name, value) {
          this.attributes[name] = String(value);
        },
        select() {
          this.selected = true;
          state.snapshots.push({
            attached: body.children.indexOf(this) >= 0,
            value: this.value,
            readonly: Object.prototype.hasOwnProperty.call(this.attributes, 'readonly'),
            position: this.style.position,
            opacity: this.style.opacity,
          });
        },
        focus() {},
        remove() {
          if (this.parentNode) this.parentNode.removeChild(this);
        },
      };
    },
    execCommand(command) {
      state.execCalls += 1;
      state.lastCommand = command;
      state.lastTextarea = body.children[body.children.length - 1] || null;
      state.bodyChildrenAtCopy = body.children.length;
      return execResult;
    },
  };
  return { document, state };
}

function makeWindow(secure) {
  return { isSecureContext: secure };
}

function makeSandbox(document, options) {
  const opts = options || {};
  const sandbox = {
    window: opts.window || makeWindow(false),
    document,
    console,
    setTimeout,
    clearTimeout,
  };
  if (opts.navigator !== undefined) sandbox.navigator = opts.navigator;
  return sandbox;
}

(async function main() {
  const out = {};

  // Case A: public HTTP IP (insecure context) with clipboard API present.
  {
    const { document, state } = makeDocument(true);
    const clipboardCalls = [];
    const sandbox = makeSandbox(document, {
      navigator: {
        clipboard: {
          writeText: async function (text) {
            clipboardCalls.push(text);
          },
        },
      },
    });
    vm.runInNewContext(scriptSrc, sandbox);
    const ui = sandbox.window.__AGENTARTS_UI__;
    if (!ui || typeof ui.copyTextToClipboard !== 'function') {
      throw new Error('copyTextToClipboard is not exposed');
    }
    const result = await ui.copyTextToClipboard('trace-http-ip');
    out.insecureWithClipboard = {
      result,
      clipboardCalls: clipboardCalls.length,
      execCalls: state.execCalls,
      lastCommand: state.lastCommand,
      snapshots: state.snapshots,
      removed: state.removed.length,
      remaining: document.body.children.length,
    };
  }

  // Case B: insecure context without navigator.clipboard at all.
  {
    const { document, state } = makeDocument(true);
    const sandbox = makeSandbox(document, { navigator: {} });
    vm.runInNewContext(scriptSrc, sandbox);
    const ui = sandbox.window.__AGENTARTS_UI__;
    const result = await ui.copyTextToClipboard('trace-no-clipboard');
    out.noClipboard = {
      result,
      execCalls: state.execCalls,
      removed: state.removed.length,
      remaining: document.body.children.length,
    };
  }

  // Case C: secure context with clipboard API uses writeText and no fallback.
  {
    const { document, state } = makeDocument(true);
    const clipboardCalls = [];
    const sandbox = makeSandbox(document, {
      window: makeWindow(true),
      navigator: {
        clipboard: {
          writeText: async function (text) {
            clipboardCalls.push(text);
          },
        },
      },
    });
    vm.runInNewContext(scriptSrc, sandbox);
    const ui = sandbox.window.__AGENTARTS_UI__;
    const result = await ui.copyTextToClipboard('trace-secure');
    out.secure = { result, clipboardCalls, execCalls: state.execCalls };
  }

  // Case D: execCommand false returns false, still cleans up the textarea.
  {
    const { document, state } = makeDocument(false);
    const sandbox = makeSandbox(document, { navigator: {} });
    vm.runInNewContext(scriptSrc, sandbox);
    const ui = sandbox.window.__AGENTARTS_UI__;
    const result = await ui.copyTextToClipboard('trace-fail');
    out.fail = {
      result,
      execCalls: state.execCalls,
      removed: state.removed.length,
      remaining: document.body.children.length,
    };
  }

  process.stdout.write(JSON.stringify(out));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    proc = subprocess.run(
        [node, "-e", harness],
        input=script_src,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"node harness failed: {proc.stderr}"
    out = json.loads(proc.stdout)

    insecure = out["insecureWithClipboard"]
    assert insecure["result"] is True
    assert insecure["clipboardCalls"] == 0
    assert insecure["execCalls"] == 1
    assert insecure["lastCommand"] == "copy"
    assert insecure["removed"] == 1
    assert insecure["remaining"] == 0
    assert insecure["snapshots"] == [
        {
            "attached": True,
            "value": "trace-http-ip",
            "readonly": True,
            "position": "fixed",
            "opacity": "0",
        }
    ]

    no_clipboard = out["noClipboard"]
    assert no_clipboard == {
        "result": True,
        "execCalls": 1,
        "removed": 1,
        "remaining": 0,
    }

    assert out["secure"] == {
        "result": True,
        "clipboardCalls": ["trace-secure"],
        "execCalls": 0,
    }
    assert out["fail"] == {
        "result": False,
        "execCalls": 1,
        "removed": 1,
        "remaining": 0,
    }


def test_deploy_ecs_files_are_lf_no_bom_with_required_directives() -> None:
    deploy_dir = FRONTEND_DIR / "deploy_ecs"
    targets = ("install_on_ecs.sh", "deploy_to_ecs.ps1", "README.md")
    for name in targets:
        path = deploy_dir / name
        assert path.is_file(), f"missing deploy file: {path}"
        data = path.read_bytes()
        assert not data.startswith(b"\xef\xbb\xbf"), f"{name} must not start with BOM"
        assert b"\r" not in data, f"{name} must use pure LF line endings"
        data.decode("utf-8")

    install_text = (deploy_dir / "install_on_ecs.sh").read_text(encoding="utf-8")
    for marker in (
        ">= (3, 10)",
        "/opt/agentarts-frontend",
        "/etc/agentarts-frontend.env",
        "chmod 600",
        "EnvironmentFile=/etc/agentarts-frontend.env",
        "ExecStart=/usr/bin/python3 -u /opt/agentarts-frontend/server.py",
        "Restart=always",
        "RestartSec=2",
        "MemoryMax=256M",
        "StandardOutput=journal",
        "systemctl daemon-reload",
        "systemctl enable --now",
        "systemctl restart",
        "curl -fsS",
        "/healthz",
    ):
        assert marker in install_text, f"install_on_ecs.sh missing: {marker}"

    deploy_text = (deploy_dir / "deploy_to_ecs.ps1").read_text(encoding="utf-8")
    for marker in (
        "[string]$HostIp",
        "[string]$User = \"root\"",
        "[string]$KeyPath",
        "[int]$Port = 80",
        "[string]$DemoPassword",
        "[string]$DemoUsername = \"demo\"",
        "[string]$EnvFile",
        "RUNTIME_INVOCATIONS_URL",
        "RUNTIME_API_KEY",
        "DEMO_ACCESS_PASSWORD",
        "DEMO_ACCESS_USERNAME",
        "UPSTREAM_TIMEOUT_SECONDS=120",
        "base64 -d > /etc/agentarts-frontend.env",
        "chmod 600",
        "install_on_ecs.sh",
        "demo_auth_enabled",
        "runtime_api_key_configured",
        "401",
        "200",
    ):
        assert marker in deploy_text, f"deploy_to_ecs.ps1 missing: {marker}"

    for line in deploy_text.splitlines():
        if "Write-Host" in line or "Write-Output" in line:
            for secret_var in (
                "$RuntimeApiKey",
                "$DemoPassword",
                "$EnvContent",
                "$EnvBase64",
                "$authToken",
            ):
                assert secret_var not in line, f"secret variable printed: {line}"

    bash = _find_usable_bash()
    if bash is not None:
        proc = subprocess.run(
            [bash, "-n", str(deploy_dir / "install_on_ecs.sh")],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


def test_build_fg_zip_excludes_deploy_ecs_and_contains_only_three_files(
    tmp_path: Path,
) -> None:
    output = tmp_path / "agentarts-rag-frontend-poc.zip"
    result = build_fg_zip.build_zip(output_path=output, source_dir=FRONTEND_DIR)
    assert result["files"] == ["bootstrap", "server.py", "index.html"]
    assert (FRONTEND_DIR / "deploy_ecs" / "install_on_ecs.sh").is_file()
    with zipfile.ZipFile(output, "r") as zf:
        names = zf.namelist()
        assert names == ["bootstrap", "server.py", "index.html"]
        assert not any("deploy_ecs" in name for name in names)
        for name in names:
            data = zf.read(name)
            assert not data.startswith(b"\xef\xbb\xbf")
            assert b"\r" not in data
    verify = build_fg_zip.verify_zip(output)
    assert verify["names"] == ["bootstrap", "server.py", "index.html"]


def test_frontend_js_explainable_evidence_cards_rendering_and_interactivity() -> None:
    """Track B: explainable evidence cards, highlights, section cleanup, tiers, drawers."""
    out = _run_node_harness(
        r"""
(async function () {
  const page = bootPage();
  const ui = page.ui;
  const state = ui.state;
  await sleep(0);

  const longText =
    'Self-Attention relates different positions of a single sequence in order to compute ' +
    'a representation of the sequence, reducing path length for long-range dependencies ' +
    'from O(n) in RNNs to O(1) operations. It also enables full parallelization across ' +
    'tokens and captures multi-head subspace interactions with ' +
    '<script>alert("Attention")</script>.';
  const shortSnippet =
    'Self-Attention relates different positions of a single sequence in order to compute ' +
    'a representation of the sequence, reducing path length for long-range dependencies…';

  const richResp = {
    ok: true,
    answer: 'Self-Attention cuts path length to O(1) [Attention, p.4] and works with KB [RAG, KB].',
    evidence_status: 'sufficient',
    evidence_reason: 'Matched 3 passages with top relevance 95.7% directly answering the query.',
    actor_id: 'researcher_alex',
    session_id: state.sessionsByActor.researcher_alex.sessionId,
    trace_id: 'eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee',
    memory_hits: 0,
    mode: 'live',
    citations: [
      {
        chunk_id: 'transformer_2017_kb_01',
        doc_id: 'transformer_2017',
        paper_short: 'Attention',
        page: 4,
        section: '4 Why Self-Attention',
        citation: '[Attention, p.4]',
        score: 0.95703125,
        text: longText,
        snippet: shortSnippet,
        char_count: longText.length,
        document_name: '1706.03762_attention_is_all_you_need.pdf',
        title: 'Attention Is All You Need',
        arxiv_id: '1706.03762',
        rank: 1,
        source_type: 'agentarts_kb',
        has_explicit_page: true
      },
      {
        chunk_id: 'rag_kb_noisy_02',
        doc_id: 'rag_2020',
        paper_short: 'RAG',
        page: 1,
        section: '<E(1)',
        citation: '[RAG, KB]',
        score: 0.72,
        text: 'RAG combines parametric memory with a dense vector index for fresh facts.',
        snippet: 'RAG combines parametric memory with a dense vector index for fresh facts.',
        char_count: 73,
        document_name: '2005.11401_rag.pdf',
        title: 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks',
        arxiv_id: 'javascript:alert(1)',
        rank: 2,
        source_type: 'local_hybrid',
        has_explicit_page: false
      },
      {
        chunk_id: 'lora_legacy_03',
        doc_id: 'lora_2021',
        paper_short: 'LoRA',
        page: 22,
        section: '',
        citation: '[LoRA, p.22]',
        score: 0.31
      }
    ]
  };

  const query = 'How does Self-Attention solve long-range dependencies vs RNNs <img src=x> ?';
  const start = ui.appendTurnStartInStore(state, 'researcher_alex', query, 'live');
  const resolved = ui.resolveTurnSuccessInStore(
    state, 'researcher_alex', start.loadingId, start.turn.seq, richResp
  );
  const msgId = resolved.assistantMsg.id;

  // Render in EN (collapsed by default)
  ui.setLanguage('en');
  ui.setInspectorTab('ev');
  const enCollapsedHtml = page.els['inspector-body'].innerHTML;

  // Expand card #0 and open technical metadata on card #0
  const alexSession = ui.getOrCreateSession(state, 'researcher_alex');
  ui.setCitationExpanded(alexSession, msgId, 0, true);
  ui.setCitationTechOpen(alexSession, msgId, 0, true);
  ui.renderInspector();
  const enExpandedHtml = page.els['inspector-body'].innerHTML;

  // Collapse card #0 again and switch to ZH
  ui.setCitationExpanded(alexSession, msgId, 0, false);
  ui.setCitationTechOpen(alexSession, msgId, 0, false);
  ui.setLanguage('zh');
  const zhHtml = page.els['inspector-body'].innerHTML;

  // Legacy data with no new fields and no evidence_reason degrades cleanly
  const legacyResp = {
    ok: true,
    answer: 'Legacy answer [Attention, p.2]',
    evidence_status: 'sufficient',
    actor_id: 'researcher_alex',
    session_id: alexSession.sessionId,
    trace_id: 'legacytrace000000000000000000000',
    memory_hits: 0,
    mode: 'live',
    citations: [{
      chunk_id: 'legacy_chunk_99',
      doc_id: 'transformer_2017',
      paper_short: 'Attention',
      page: 2,
      citation: '[Attention, p.2]',
      score: 0.85
    }]
  };
  const s2 = ui.appendTurnStartInStore(state, 'researcher_alex', 'Legacy query', 'live');
  ui.resolveTurnSuccessInStore(state, 'researcher_alex', s2.loadingId, s2.turn.seq, legacyResp);
  ui.setLanguage('en');
  ui.renderInspector();
  const legacyEnHtml = page.els['inspector-body'].innerHTML;

  // Direct helper checks
  const cleanedDirty = ui.cleanSectionTitle('<E(1)');
  const cleanedFormula = ui.cleanSectionTitle('<= 0.5');
  const cleanedValid = ui.cleanSectionTitle('4 Why Self-Attention');
  const tierHigh = ui.formatScoreMeta(0.95703125);
  const tierMed = ui.formatScoreMeta(0.72);
  const tierLow = ui.formatScoreMeta(0.31);
  const xssHighlight = ui.highlightQueryTerms(
    'Self-Attention <script>alert("Attention")</script>',
    'Self-Attention <script>'
  );

  process.stdout.write(JSON.stringify({
    enCollapsedHtml: enCollapsedHtml,
    enExpandedHtml: enExpandedHtml,
    zhHtml: zhHtml,
    legacyEnHtml: legacyEnHtml,
    cleanedDirty: cleanedDirty,
    cleanedFormula: cleanedFormula,
    cleanedValid: cleanedValid,
    tierHigh: tierHigh,
    tierMed: tierMed,
    tierLow: tierLow,
    xssHighlight: xssHighlight,
    safeArxivValid: ui.isSafeArxivId('1706.03762'),
    safeArxivInvalid: ui.isSafeArxivId('javascript:alert(1)'),
    turnsCount: alexSession.turns.length
  }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )

    en_col = out["enCollapsedHtml"]
    en_exp = out["enExpandedHtml"]
    zh_html = out["zhHtml"]
    legacy_html = out["legacyEnHtml"]

    # Top evidence gate banner
    assert 'data-evidence-gate="true"' in en_col
    assert "🛡️ Evidence Gate: " in en_col
    assert "Matched 3 passages with top relevance 95.7%" in en_col
    assert "🛡️ 证据门控判定：" in zh_html

    # Zero CJK in EN rendered inspector
    assert not CJK_RE.search(en_col)
    assert not CJK_RE.search(en_exp)
    assert not CJK_RE.search(legacy_html)

    # Tiers & percentages (no raw 8-digit float in main header!)
    assert out["tierHigh"]["tier"] == "high"
    assert out["tierHigh"]["pctText"] == "95.7%"
    assert out["tierMed"]["tier"] == "med"
    assert out["tierMed"]["pctText"] == "72.0%"
    assert out["tierLow"]["tier"] == "low"
    assert out["tierLow"]["pctText"] == "31.0%"
    assert "High 95.7%" in en_col
    assert "Medium 72.0%" in en_col
    assert "Low 31.0%" in en_col
    assert "高相关 95.7%" in zh_html
    assert "中相关 72.0%" in zh_html
    assert "低相关 31.0%" in zh_html

    # Dirty section cleanup: <E(1) stripped -> Body excerpt / 正文片段
    assert out["cleanedDirty"] == ""
    assert out["cleanedFormula"] == ""
    assert out["cleanedValid"] == "4 Why Self-Attention"
    assert "&lt;E(1)" not in en_col
    assert "§ 4 Why Self-Attention" in en_col
    assert "§ Body excerpt" in en_col
    assert "§ 正文片段" in zh_html

    # Explicit page vs Cloud KB
    assert ">p. 4<" in en_col
    assert ">Cloud KB<" in en_col
    assert ">云端知识库<" in zh_html
    assert "1706.03762_attention_is_all_you_need.pdf" in en_col

    # Core 3-line snippet shown by default; full text & metadata collapsed in <details>; XSS safe!
    assert "Full excerpt (" in en_col
    first_card = en_col.split('<div class="ev-card ')[1]
    before_details, _, inside_details = first_card.partition("<details ")
    assert "enables full parallelization" not in before_details
    assert "enables full parallelization" in inside_details
    assert "enables full parallelization" in en_exp
    assert "<script" not in en_exp.lower()
    assert "&lt;script&gt;" in en_exp
    assert '<mark class="ev-hl">' in en_col
    assert "<script" not in out["xssHighlight"].lower()
    assert "&lt;" in out["xssHighlight"] and "&gt;" in out["xssHighlight"]

    # arXiv external link (valid kept, javascript: rejected)
    assert out["safeArxivValid"] is True
    assert out["safeArxivInvalid"] is False
    assert 'href="https://arxiv.org/abs/1706.03762"' in en_col
    assert 'target="_blank" rel="noopener noreferrer"' in en_col
    assert "javascript:alert" not in en_col

    # Collapsible Technical Metadata: closed by default, chunk_id NOT in main card body!
    assert "transformer_2017_kb_01" not in before_details
    assert "transformer_2017" not in before_details
    assert "0.95703125" not in before_details
    assert 'data-ev-details="true" data-ev-tech="true" data-index="0">' in first_card
    assert "transformer_2017_kb_01" in inside_details
    assert "0.95703125" in inside_details
    assert "agentarts_kb" in inside_details
    assert 'data-ev-details="true" data-ev-tech="true" data-index="0" open>' in en_exp

    # Legacy citation graceful degradation (no evidence_reason, no text -> gentle hint)
    assert 'data-evidence-gate="true"' not in legacy_html
    assert "No passage excerpt attached" in legacy_html
    assert "Attention Is All You Need" in legacy_html
    legacy_before_details = legacy_html.partition("<details ")[0]
    assert "legacy_chunk_99" not in legacy_before_details
    assert out["turnsCount"] == 2


def test_frontend_js_latex_math_rendering_and_xss_safety() -> None:
    """Track B: inline/block LaTeX math formatting, currency guard, and XSS safety."""
    out = _run_node_harness(
        r"""
(async function () {
  const page = bootPage();
  const ui = page.ui;
  await sleep(0);

  const answerText = [
    'RNN hidden state \\(h_t\\) depends on \\(h_{t-1}\\), ' +
      'giving \\(O(n)\\) sequential steps [Attention, p.2].',
    'Restricted self-attention is \\(O(n/r)\\) and scales by \\(\\sqrt{d_k}\\) ' +
      'with \\(W^{Q}\\), \\(d^2\\), and \\(10^{-4}\\).',
    'Delta rule: \\(\\Delta W = B A\\), \\(\\alpha \\times \\beta \\le \\infty\\), ' +
      '\\(\\text{Attention}(Q,K,V)\\).',
    'Block formula:',
    '\\[ \\frac{Q K^T}{\\sqrt{d_k}} \\]',
    'Paired dollars: $h_t$ and $O(n)$ render, while prices like ' +
      '$50 or $50 to $100 or $50-$100 stay plain.',
    'Code span stays literal: `\\(h_t\\)` and `$O(n)$`.',
    'XSS guard: \\(<script>alert(1)</script>\\) and \\(a_{<img src=x onerror=alert(1)>}\\).'
  ].join('\n');

  const html = ui.formatAnswer(answerText, 99, '[Attention, p.2]');
  const directInline = ui.renderMathInline('Path \\(O(n)\\) costs $50.');
  const directExpr = ui.formatLatexMath('\\frac{a}{b} \\cdot \\sqrt{d_k}');

  process.stdout.write(JSON.stringify({
    html: html,
    directInline: directInline,
    directExpr: directExpr
  }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )

    html = out["html"]
    # Core inline LaTeX formulas rendered cleanly
    assert '<span class="math-inline"><i>h</i><sub>t</sub></span>' in html
    assert '<span class="math-inline"><i>h</i><sub>t-1</sub></span>' in html
    assert '<span class="math-inline">O(n)</span>' in html
    assert '<span class="math-inline">O(n/r)</span>' in html
    assert '<span class="math-inline">√(<i>d</i><sub>k</sub>)</span>' in html
    assert '<span class="math-inline"><i>W</i><sup>Q</sup></span>' in html
    assert '<span class="math-inline"><i>d</i><sup>2</sup></span>' in html
    assert '<span class="math-inline">10<sup>-4</sup></span>' in html
    assert "Δ W = B A" in html
    assert "α × β ≤ ∞" in html
    assert "Attention(Q,K,V)" in html

    # Block formula rendered cleanly
    expected_block = (
        '<div class="math-block">(Q <i>K</i><sup>T</sup>)/(√(<i>d</i><sub>k</sub>))</div>'
    )
    assert expected_block in html

    # Code span stays literal (only inside <code>), no stray \( \) outside <code>
    html_without_code = re.sub(r"<code>.*?</code>", "", html)
    assert r"\(" not in html_without_code
    assert r"\)" not in html_without_code
    assert r"\[" not in html_without_code
    assert r"\]" not in html_without_code
    assert r"<code>\(h_t\)</code>" in html
    assert "<code>$O(n)$</code>" in html

    # Citation button preserved
    assert 'class="cite-btn active" data-msg-id="99" data-citation="[Attention, p.2]"' in html

    # Currency prices untouched (never wrapped in math-inline)
    assert "prices like $50 or $50 to $100 or $50-$100 stay plain." in html
    assert out["directInline"] == 'Path <span class="math-inline">O(n)</span> costs $50.'
    assert out["directExpr"] == "(a)/(b) · √(<i>d</i><sub>k</sub>)"

    # XSS safety: zero raw <script> or <img>
    assert "<script" not in html.lower()
    assert "<img" not in html.lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html


def test_mock_mode_enriched_citations_evidence_reason_and_bilingual_zero_cjk(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    """Track B: offline 5-act mock exposes enriched citation fields + localized evidence_reason."""
    required_citation_fields = {
        "text",
        "snippet",
        "char_count",
        "document_name",
        "title",
        "arxiv_id",
        "rank",
        "source_type",
        "has_explicit_page",
    }
    en_responses: list[dict[str, Any]] = []
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            for idx, (act_id, actor_id, session_id, query_zh, _hits, status) in enumerate(
                FIVE_ACTS
            ):
                resp_zh = client.post(
                    "/api/chat",
                    json={
                        "query": query_zh,
                        "actor_id": actor_id,
                        "session_id": session_id,
                        "mode": "mock",
                        "lang": "zh",
                    },
                )
                assert resp_zh.status_code == 200, resp_zh.text
                zh_data = resp_zh.json()
                assert zh_data["act"] == act_id
                assert zh_data["evidence_status"] == status
                assert isinstance(zh_data.get("evidence_reason"), str)
                assert zh_data["evidence_reason"].strip()

                resp_en = client.post(
                    "/api/chat",
                    json={
                        "query": EN_ACT_QUERIES[idx],
                        "actor_id": actor_id,
                        "session_id": f"{session_id}_en",
                        "mode": "mock",
                        "lang": "en",
                    },
                )
                assert resp_en.status_code == 200, resp_en.text
                en_data = resp_en.json()
                assert en_data["act"] == act_id
                assert en_data["evidence_status"] == status
                assert isinstance(en_data.get("evidence_reason"), str)
                assert en_data["evidence_reason"].strip()
                assert not CJK_RE.search(en_data["evidence_reason"])
                en_responses.append(en_data)

                for c_idx, c in enumerate(en_data["citations"], start=1):
                    assert required_citation_fields.issubset(c.keys()), c
                    assert c["rank"] == c_idx
                    assert c["char_count"] == len(c["text"])
                    assert len(c["snippet"]) <= len(c["text"])
                    assert c["document_name"].endswith(".pdf")
                    assert c["has_explicit_page"] is True
                    assert re.match(r"^\d{4}\.\d{4,5}$", c["arxiv_id"])

    # Live passthrough maps evidence_reason cleanly and stays backward compatible
    mapped_with_reason = server.map_runtime_response(
        {
            "answer": "ok",
            "citations": [],
            "evidence_status": "sufficient",
            "evidence_reason": "Top-2 passages score 0.94",
        },
        requested_session_id="s1",
        requested_actor_id="a1",
        latency_ms=10.0,
    )
    assert mapped_with_reason["evidence_reason"] == "Top-2 passages score 0.94"
    mapped_legacy = server.map_runtime_response(
        {"answer": "ok", "citations": [], "evidence_status": "sufficient"},
        requested_session_id="s1",
        requested_actor_id="a1",
        latency_ms=10.0,
    )
    assert mapped_legacy["evidence_reason"] == ""

    # Verify I18N parity and zero CJK across all 5 EN mock acts in Node harness
    compact_acts = [
        {
            "actor_id": r["actor_id"],
            "evidence_status": r["evidence_status"],
            "evidence_reason": r["evidence_reason"],
            "act_title": r.get("act_title", ""),
            "citations": r["citations"][:2],
        }
        for r in en_responses
    ]
    encoded = base64.b64encode(
        json.dumps(compact_acts, ensure_ascii=False).encode("utf-8")
    ).decode("ascii")
    out = _run_node_harness(
        "const acts = JSON.parse(Buffer.from('"
        + encoded
        + "', 'base64').toString('utf8'));\n"
        + r"""
(async function () {
  const page = bootPage();
  const ui = page.ui;
  const state = ui.state;
  await sleep(0);
  ui.setLanguage('en');

  const enKeys = Object.keys(ui.I18N.en).sort();
  const zhKeys = Object.keys(ui.I18N.zh).sort();
  const enCjkKeys = enKeys.filter(function (k) {
    return /[\u4e00-\u9fff]/.test(String(ui.I18N.en[k]));
  });

  const renderedEvs = acts.map(function (r) {
    const start = ui.appendTurnStartInStore(state, r.actor_id, 'Attention RAG LoRA ReAct', 'mock');
    ui.resolveTurnSuccessInStore(state, r.actor_id, start.loadingId, start.turn.seq, r);
    ui.selectActor(r.actor_id);
    ui.setInspectorTab('ev');
    return page.els['inspector-body'].innerHTML;
  });

  process.stdout.write(JSON.stringify({
    dictParity: enKeys.join('|') === zhKeys.join('|'),
    enCjkKeys: enCjkKeys,
    renderedEvs: renderedEvs
  }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )
    assert out["dictParity"] is True
    assert out["enCjkKeys"] == []
    for idx, ev_html in enumerate(out["renderedEvs"]):
        assert not CJK_RE.search(ev_html), f"act{idx + 1} EN citations leaked CJK"
        assert 'data-evidence-gate="true"' in ev_html
        assert "arXiv Paper ↗" in ev_html
        assert "Full excerpt" in ev_html


def test_frontend_js_cite_click_auto_expands_and_smooth_scrolls() -> None:
    """Track B: clicking an inline citation badge auto-expands that card & smooth-scrolls."""
    out = _run_node_harness(
        r"""
(async function () {
  const scrollCalls = [];
  const citeBtn = makeNode('button', {
    'data-msg-id': '2',
    'data-citation': '[RAG, p.10]'
  });
  const highlightCard = makeNode('div', { class: 'ev-card highlight' });
  highlightCard.scrollIntoView = function (opts) {
    scrollCalls.push(opts || null);
  };

  const page = bootPage();
  const ui = page.ui;
  const state = ui.state;
  await sleep(0);

  // Hook document.querySelector so scrollActiveEvidence() finds highlightCard
  page.sandbox.document.querySelector = function (sel) {
    if (sel === '.ev-card.highlight') return highlightCard;
    return null;
  };

  const fullText =
    'RAG models combine pre-trained parametric memory with non-parametric memory ' +
    'represented by a dense vector index of external documents. Because the index ' +
    'can be swapped independently, enterprise facts can be hot-updated without ' +
    'retraining the model and answers remain grounded with explicit provenance.';
  const snippet =
    'RAG models combine pre-trained parametric memory with non-parametric memory ' +
    'represented by a dense vector index of external documents…';

  const start = ui.appendTurnStartInStore(
    state, 'researcher_alex', 'Compare Attention and RAG', 'mock'
  );
  const resolved = ui.resolveTurnSuccessInStore(
    state, 'researcher_alex', start.loadingId, start.turn.seq, {
    ok: true,
    answer: 'Attention [Attention, p.2] and RAG [RAG, p.10].',
    evidence_status: 'sufficient',
    actor_id: 'researcher_alex',
    session_id: state.sessionsByActor.researcher_alex.sessionId,
    trace_id: 'cccccccccccccccccccccccccccccccc',
    memory_hits: 0,
    mode: 'mock',
    citations: [
      {
        chunk_id: 'att_1', doc_id: 'attention_2017', paper_short: 'Attention',
        page: 2, section: '3 Model Architecture', citation: '[Attention, p.2]',
        score: 0.93, text: 'Self-attention passage.', snippet: 'Self-attention passage.'
      },
      {
        chunk_id: 'rag_2', doc_id: 'rag_2020', paper_short: 'RAG',
        page: 10, section: '2 Methods', citation: '[RAG, p.10]',
        score: 0.91, text: fullText, snippet: snippet, char_count: fullText.length
      }
    ]
  });

  const msgId = resolved.assistantMsg.id;
  citeBtn.setAttribute('data-msg-id', String(msgId));
  ui.setLanguage('en');
  ui.setInspectorTab('trace');

  // Hook messages.querySelectorAll('.cite-btn') once right before renderMessages()
  const messagesEl = page.els['messages'];
  messagesEl.querySelectorAll = function (sel) {
    if (sel === '.cite-btn') return [citeBtn];
    return [];
  };
  ui.renderMessages();

  const alexSession = ui.getOrCreateSession(state, 'researcher_alex');
  const expandedBefore = ui.isCitationExpanded(alexSession, msgId, 1);

  citeBtn.dispatch('click', { stopPropagation: function () {} });

  const expandedAfter = ui.isCitationExpanded(alexSession, msgId, 1);
  const inspectorHtml = page.els['inspector-body'].innerHTML;

  process.stdout.write(JSON.stringify({
    expandedBefore: expandedBefore,
    expandedAfter: expandedAfter,
    activeCitationIndex: alexSession.activeCitationIndex,
    inspectorTab: state.inspectorTab,
    scrollCalls: scrollCalls,
    inspectorHtml: inspectorHtml
  }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )

    assert out["expandedBefore"] is False
    assert out["expandedAfter"] is True
    assert out["activeCitationIndex"] == 1
    assert out["inspectorTab"] == "ev"
    assert out["scrollCalls"] == [{"behavior": "smooth", "block": "nearest"}]
    assert "explicit provenance" in out["inspectorHtml"]
    assert 'data-ev-details="true" data-ev-tech="true" data-index="1" open>' in out["inspectorHtml"]


def test_frontend_js_unique_rank_citation_parsing_and_1to1_matching() -> None:
    """Track B v0.1.6: #N unique citation markers parse and match 1-to-1 without collision."""
    out = _run_node_harness(
        r"""
(async function () {
  const page = bootPage();
  const ui = page.ui;
  await sleep(0);

  const citations = [
    { chunk_id: 'rag_1', doc_id: 'rag_2020', paper_short: 'RAG',
      citation: '[RAG, KB #1]', rank: 1, score: 0.94 },
    { chunk_id: 'lora_2', doc_id: 'lora_2021', paper_short: 'LoRA',
      page: 4, citation: '[LoRA, KB #2]', rank: 2, score: 0.91 },
    { chunk_id: 'lora_3', doc_id: 'lora_2021', paper_short: 'LoRA',
      citation: '[LoRA, KB #3]', rank: 3, score: 0.88 },
    { chunk_id: 'lora_4', doc_id: 'lora_2021', paper_short: 'LoRA',
      citation: '[LoRA, KB #4]', rank: 4, score: 0.82 }
  ];

  // Also test array-index rank fallback when items have no explicit `rank` field
  const noExplicitRank = [
    { doc_id: 'rag_2020', paper_short: 'RAG', citation: '[RAG, KB #1]' },
    { doc_id: 'lora_2021', paper_short: 'LoRA', citation: '[LoRA, KB #2]' },
    { doc_id: 'lora_2021', paper_short: 'LoRA', citation: '[LoRA, KB #3]' },
    { doc_id: 'lora_2021', paper_short: 'LoRA', citation: '[LoRA, KB #4]' }
  ];

  const parsed = {
    kbSpace: ui.parseCitationMarker('[LoRA, KB #3]'),
    kbCompact: ui.parseCitationMarker('[LoRA, KB#3]'),
    pageSpace: ui.parseCitationMarker('[LoRA, p. 4 #2]'),
    pageCompact: ui.parseCitationMarker('[LoRA, p.4 #2]'),
    rankOnly: ui.parseCitationMarker('[LoRA, #4]'),
    legacyKb: ui.parseCitationMarker('[LoRA, KB]'),
    legacyPage: ui.parseCitationMarker('[LoRA, p. 4]')
  };

  const matches = {
    kb3: ui.findMatchingCitationIndex(citations, '[LoRA, KB #3]'),
    kb3Compact: ui.findMatchingCitationIndex(citations, '[LoRA, KB#3]'),
    kb4: ui.findMatchingCitationIndex(citations, '[LoRA, KB #4]'),
    page4Rank2: ui.findMatchingCitationIndex(citations, '[LoRA, p. 4 #2]'),
    rankOnly4: ui.findMatchingCitationIndex(citations, '[LoRA, #4]'),
    fallbackIdx3: ui.findMatchingCitationIndex(noExplicitRank, '[LoRA, KB #3]'),
    fallbackIdx4: ui.findMatchingCitationIndex(noExplicitRank, '[LoRA, KB #4]'),
    legacyKb: ui.findMatchingCitationIndex(citations, '[LoRA, KB]'),
    legacyPage: ui.findMatchingCitationIndex(citations, '[LoRA, p. 4]')
  };

  const md = [
    'Point A [LoRA, KB #3], compact [LoRA, KB#3], paged [LoRA, p. 4 #2],',
    'short [LoRA, #4], and legacy [RAG, KB] / [LoRA, p. 4].'
  ].join(' ');
  const html = ui.formatAnswer(md, 15, '[LoRA, KB #3]', null, {
    citations: citations,
    activeIndex: 2
  });

  process.stdout.write(JSON.stringify({ parsed: parsed, matches: matches, html: html }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )

    parsed = out["parsed"]
    assert parsed["kbSpace"]["rank"] == 3 and parsed["kbSpace"]["isKb"] is True
    assert parsed["kbCompact"]["rank"] == 3 and parsed["kbCompact"]["isKb"] is True
    assert parsed["pageSpace"]["rank"] == 2 and parsed["pageSpace"]["page"] == 4
    assert parsed["pageCompact"]["rank"] == 2 and parsed["pageCompact"]["page"] == 4
    assert parsed["rankOnly"]["rank"] == 4
    assert parsed["legacyKb"]["rank"] is None and parsed["legacyKb"]["isKb"] is True
    assert parsed["legacyPage"]["rank"] is None and parsed["legacyPage"]["page"] == 4

    matches = out["matches"]
    assert matches["kb3"] == 2
    assert matches["kb3Compact"] == 2
    assert matches["kb4"] == 3
    assert matches["page4Rank2"] == 1
    assert matches["rankOnly4"] == 3
    assert matches["fallbackIdx3"] == 2
    assert matches["fallbackIdx4"] == 3
    assert matches["legacyKb"] == 1
    assert matches["legacyPage"] == 1

    html = out["html"]
    assert 'data-citation="[LoRA, KB #3]" data-citation-rank="3"' in html
    assert 'data-citation="[LoRA, p.4 #2]" data-citation-rank="2"' in html
    assert 'data-citation="[LoRA, #4]" data-citation-rank="4"' in html
    assert 'data-citation="[RAG, KB]"' in html
    assert 'data-citation="[LoRA, p.4]"' in html


def test_frontend_js_reverse_highlight_isolation_and_answer_scroll_pulse() -> None:
    """Track B v0.1.6: selecting card #3 highlights ONLY #3 in answer and smooth-scrolls."""
    out = _run_node_harness(
        r"""
(async function () {
  const page = bootPage();
  const ui = page.ui;
  const state = ui.state;
  await sleep(0);

  const citations = [
    { chunk_id: 'rag_1', doc_id: 'rag_2020', paper_short: 'RAG',
      citation: '[RAG, KB #1]', rank: 1, score: 0.93,
      used_in_answer: true, mention_count: 1, text: 'RAG passage 1.' },
    { chunk_id: 'lora_2', doc_id: 'lora_2021', paper_short: 'LoRA',
      citation: '[LoRA, KB #2]', rank: 2, score: 0.90,
      used_in_answer: true, mention_count: 1, text: 'LoRA passage 2.' },
    { chunk_id: 'lora_3', doc_id: 'lora_2021', paper_short: 'LoRA',
      citation: '[LoRA, KB #3]', rank: 3, score: 0.87,
      used_in_answer: true, mention_count: 2, text: 'LoRA passage 3.' },
    { chunk_id: 'lora_4', doc_id: 'lora_2021', paper_short: 'LoRA',
      citation: '[LoRA, KB #4]', rank: 4, score: 0.72,
      used_in_answer: false, mention_count: 0, text: 'LoRA candidate 4.' }
  ];

  const start = ui.appendTurnStartInStore(state, 'researcher_alex', 'Compare LoRA chunks', 'live');
  const resolved = ui.resolveTurnSuccessInStore(
    state, 'researcher_alex', start.loadingId, start.turn.seq, {
      ok: true,
      answer: 'RAG [RAG, KB #1], first LoRA [LoRA, KB #2], ' +
        'and key LoRA [LoRA, KB #3] again [LoRA, KB #3].',
      evidence_status: 'sufficient',
      actor_id: 'researcher_alex',
      session_id: state.sessionsByActor.researcher_alex.sessionId,
      trace_id: 'dddddddddddddddddddddddddddddddd',
      memory_hits: 0,
      mode: 'live',
      citations: citations
    }
  );
  const msgId = resolved.assistantMsg.id;
  const alexSession = ui.getOrCreateSession(state, 'researcher_alex');

  // Select card #3 (index 2)
  alexSession.activeCitationIndex = 2;
  alexSession.activeCitation = '[LoRA, KB #3]';
  ui.setLanguage('en');
  ui.renderMessages({ preserveScroll: true });
  const msgsWith3Selected = page.els['messages'].innerHTML;

  // Test reverse scroll + pulse animation when clicking right card #3
  const scrollCalls = [];
  const activeBadge = makeNode('button', {
    'data-msg-id': String(msgId),
    'data-citation': '[LoRA, KB #3]'
  });
  activeBadge.scrollIntoView = function (opts) { scrollCalls.push(opts || null); };
  page.els['messages'].querySelector = function (sel) {
    if (sel.indexOf('.cite-btn.active') !== -1) return activeBadge;
    return null;
  };
  const scrolled = ui.scrollActiveAnswerCitation(msgId, 'researcher_alex');
  const hasPulse = activeBadge.classList.contains('cite-pulse');

  // Switch selection to card #2 (index 1) -> ONLY #2 active, #3 inactive
  alexSession.activeCitationIndex = 1;
  alexSession.activeCitation = '[LoRA, KB #2]';
  ui.renderMessages({ preserveScroll: true });
  const msgsWith2Selected = page.els['messages'].innerHTML;

  process.stdout.write(JSON.stringify({
    msgsWith3Selected: msgsWith3Selected,
    msgsWith2Selected: msgsWith2Selected,
    scrolledFound: scrolled === activeBadge,
    scrollCalls: scrollCalls,
    hasPulse: hasPulse
  }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )

    html3 = out["msgsWith3Selected"]
    assert 'class="cite-btn active" data-msg-id="' in html3
    assert 'data-citation="[LoRA, KB #3]"' in html3
    # Card #3 active -> #3 buttons active, #2 and #1 buttons NOT active!
    assert (
        re.search(
            r'class="cite-btn active"[^>]*data-citation="\[LoRA, KB #3\]"', html3
        )
        is not None
    )
    assert (
        re.search(
            r'class="cite-btn active"[^>]*data-citation="\[LoRA, KB #2\]"', html3
        )
        is None
    )
    assert (
        re.search(
            r'class="cite-btn active"[^>]*data-citation="\[RAG, KB #1\]"', html3
        )
        is None
    )

    html2 = out["msgsWith2Selected"]
    assert (
        re.search(
            r'class="cite-btn active"[^>]*data-citation="\[LoRA, KB #2\]"', html2
        )
        is not None
    )
    assert (
        re.search(
            r'class="cite-btn active"[^>]*data-citation="\[LoRA, KB #3\]"', html2
        )
        is None
    )

    assert out["scrolledFound"] is True
    assert out["scrollCalls"] == [{"behavior": "smooth", "block": "center"}]
    assert out["hasPulse"] is True


def test_frontend_js_usage_status_badges_dual_counts_and_legacy_compat() -> None:
    """Track B v0.1.6: cited/candidate badges, dual summary counts, EN zero-CJK, legacy compat."""
    out = _run_node_harness(
        r"""
(async function () {
  const page = bootPage();
  const ui = page.ui;
  const state = ui.state;
  await sleep(0);

  const v16Resp = {
    ok: true,
    answer: 'RAG [RAG, p.10 #1] and [RAG, p.10 #1]; LoRA [LoRA, KB #2].',
    evidence_status: 'sufficient',
    evidence_reason: '3 of 4 retrieved passages were cited in the final answer.',
    actor_id: 'researcher_alex',
    session_id: state.sessionsByActor.researcher_alex.sessionId,
    trace_id: 'abababababababababababababababab',
    memory_hits: 0,
    mode: 'live',
    citations: [
      { chunk_id: 'c1', doc_id: 'rag_2020', paper_short: 'RAG', page: 10,
        citation: '[RAG, p.10 #1]', rank: 1, score: 0.94, has_explicit_page: true,
        used_in_answer: true, mention_count: 2, text: 'RAG dense vector index.' },
      { chunk_id: 'c2', doc_id: 'lora_2021', paper_short: 'LoRA',
        citation: '[LoRA, KB #2]', rank: 2, score: 0.89, has_explicit_page: false,
        used_in_answer: true, mention_count: 1, text: 'LoRA low-rank matrices.' },
      { chunk_id: 'c3', doc_id: 'lora_2021', paper_short: 'LoRA',
        citation: '[LoRA, KB #3]', rank: 3, score: 0.83,
        used_in_answer: true, mention_count: 1, text: 'LoRA zero inference latency.' },
      { chunk_id: 'c4', doc_id: 'lora_2021', paper_short: 'LoRA',
        citation: '[LoRA, KB #4]', rank: 4, score: 0.65,
        used_in_answer: false, mention_count: 0, text: 'Additional LoRA ablation details.' }
    ]
  };

  const s1 = ui.appendTurnStartInStore(state, 'researcher_alex', 'Compare RAG and LoRA', 'live');
  ui.resolveTurnSuccessInStore(state, 'researcher_alex', s1.loadingId, s1.turn.seq, v16Resp);
  ui.setLanguage('en');
  ui.setInspectorTab('ev');
  const enV16Html = page.els['inspector-body'].innerHTML;

  ui.setLanguage('zh');
  const zhV16Html = page.els['inspector-body'].innerHTML;

  // Legacy response: no #N, no used_in_answer -> no usage badges, legacy count text
  const legacyResp = {
    ok: true,
    answer: 'Legacy [RAG, p.10] and [LoRA, KB].',
    evidence_status: 'sufficient',
    actor_id: 'researcher_alex',
    session_id: state.sessionsByActor.researcher_alex.sessionId,
    trace_id: 'cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd',
    memory_hits: 0,
    mode: 'live',
    citations: [
      { chunk_id: 'l1', doc_id: 'rag_2020', paper_short: 'RAG', page: 10,
        citation: '[RAG, p.10]', score: 0.91, text: 'Legacy RAG.' },
      { chunk_id: 'l2', doc_id: 'lora_2021', paper_short: 'LoRA',
        citation: '[LoRA, KB]', score: 0.85, text: 'Legacy LoRA.' }
    ]
  };
  const s2 = ui.appendTurnStartInStore(state, 'researcher_alex', 'Legacy query', 'live');
  ui.resolveTurnSuccessInStore(state, 'researcher_alex', s2.loadingId, s2.turn.seq, legacyResp);
  ui.setLanguage('en');
  ui.renderInspector();
  const enLegacyHtml = page.els['inspector-body'].innerHTML;

  const enKeys = Object.keys(ui.I18N.en).sort();
  const zhKeys = Object.keys(ui.I18N.zh).sort();
  const enCjkKeys = enKeys.filter(function (k) {
    return /[\u4e00-\u9fff]/.test(String(ui.I18N.en[k]));
  });

  process.stdout.write(JSON.stringify({
    enV16Html: enV16Html,
    zhV16Html: zhV16Html,
    enLegacyHtml: enLegacyHtml,
    dictParity: enKeys.join('|') === zhKeys.join('|'),
    enCjkKeys: enCjkKeys
  }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )

    assert out["dictParity"] is True
    assert out["enCjkKeys"] == []

    en_v16 = out["enV16Html"]
    zh_v16 = out["zhV16Html"]
    en_legacy = out["enLegacyHtml"]

    assert not CJK_RE.search(en_v16)
    assert not CJK_RE.search(en_legacy)

    # Dual counts in top summary
    assert "4 retrieved · 3 cited" in en_v16
    assert "检索 4 条 · 引用 3 条" in zh_v16

    # Usage status badges: multi-mention, single-mention, and candidate-only
    assert "✓ Cited ×2" in en_v16
    assert "✓ Cited in answer" in en_v16
    assert "Retrieved candidate (not cited)" in en_v16
    assert "ev-card-candidate" in en_v16
    assert 'data-ev-usage="cited"' in en_v16
    assert 'data-ev-usage="candidate"' in en_v16

    assert "✓ 已引用 ×2" in zh_v16
    assert "✓ 已在回答中引用" in zh_v16
    assert "检索候选（未直接引用）" in zh_v16

    # Cloud KB still detected when citation is [LoRA, KB #3] without has_explicit_page
    assert ">Cloud KB<" in en_v16

    # Legacy compatibility: no usage badges, fallback to "2 citations"
    assert "2 citations" in en_legacy
    assert "retrieved ·" not in en_legacy
    assert "ev-usage-badge" not in en_legacy
    assert "ev-card-candidate" not in en_legacy


def test_mock_mode_unique_numbered_citations_and_usage_metadata(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    """Track B v0.1.6: offline 5-act mock carries #N unique citations + used_in_answer metadata."""
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            for idx, (act_id, actor_id, session_id, query_zh, _hits, _status) in enumerate(
                FIVE_ACTS
            ):
                for lang, query in (("zh", query_zh), ("en", EN_ACT_QUERIES[idx])):
                    resp = client.post(
                        "/api/chat",
                        json={
                            "query": query,
                            "actor_id": actor_id,
                            "session_id": f"{session_id}_{lang}",
                            "mode": "mock",
                            "lang": lang,
                        },
                    )
                    assert resp.status_code == 200, resp.text
                    data = resp.json()
                    assert data["act"] == act_id
                    cites = data["citations"]
                    assert len(cites) >= 1
                    for c in cites:
                        assert c["citation"].endswith(f"#{c['rank']}]"), c
                        assert isinstance(c["used_in_answer"], bool)
                        assert isinstance(c["mention_count"], int) and c["mention_count"] >= 0
                    if act_id == "act2":
                        assert len(cites) == 4
                        assert cites[0]["used_in_answer"] is True
                        assert cites[0]["mention_count"] == 2
                        assert cites[3]["used_in_answer"] is False
                        assert cites[3]["mention_count"] == 0
                    elif act_id == "act4":
                        assert cites[0]["used_in_answer"] is False
                        assert cites[0]["mention_count"] == 0


def test_frontend_js_kb_console_link_and_unnormalized_raw_score_rendering() -> None:
    """Track B: KB console link (EN/ZH empty+populated) & raw score > 1.0 never capped at 100%."""
    out = _run_node_harness(
        r"""
(async function () {
  const page = bootPage();
  const ui = page.ui;
  const state = ui.state;
  await sleep(0);

  const kbUrlEn = ui.getKnowledgeBaseConsoleUrl('en');
  const kbUrlZh = ui.getKnowledgeBaseConsoleUrl('zh');
  const kbUrlConst = ui.KNOWLEDGE_BASE_CONSOLE_URL;

  // 1. Empty Citations tab (before any turn) in EN and ZH
  ui.setLanguage('en');
  ui.setInspectorTab('ev');
  const emptyEnHtml = page.els['inspector-body'].innerHTML;

  ui.setLanguage('zh');
  const emptyZhHtml = page.els['inspector-body'].innerHTML;

  // 2. Populated Citations tab with raw coarse score > 1.0 (114.66601) + normalized score (0.85)
  const resp = {
    ok: true,
    answer: 'Degraded coarse retrieval candidate [LoRA, KB #1] and normal [RAG, p.10 #2].',
    evidence_status: 'sufficient',
    evidence_reason: 'Reranker fallback returned raw coarse score on candidate #1.',
    actor_id: 'researcher_alex',
    session_id: state.sessionsByActor.researcher_alex.sessionId,
    trace_id: 'efefefefefefefefefefefefefefefef',
    memory_hits: 0,
    mode: 'live',
    citations: [
      {
        chunk_id: 'lora_raw_01',
        doc_id: 'lora_2021',
        paper_short: 'LoRA',
        citation: '[LoRA, KB #1]',
        rank: 1,
        score: 114.66601,
        has_explicit_page: false,
        used_in_answer: true,
        mention_count: 1,
        text: 'LoRA coarse retrieval passage.'
      },
      {
        chunk_id: 'rag_norm_02',
        doc_id: 'rag_2020',
        paper_short: 'RAG',
        page: 10,
        citation: '[RAG, p.10 #2]',
        rank: 2,
        score: 0.85,
        has_explicit_page: true,
        used_in_answer: true,
        mention_count: 1,
        text: 'RAG normalized passage.'
      }
    ]
  };
  const s = ui.appendTurnStartInStore(state, 'researcher_alex', 'Compare LoRA and RAG', 'live');
  ui.resolveTurnSuccessInStore(state, 'researcher_alex', s.loadingId, s.turn.seq, resp);

  ui.setLanguage('en');
  ui.setInspectorTab('ev');
  const populatedEnHtml = page.els['inspector-body'].innerHTML;
  const rawMetaEn = ui.formatScoreMeta(114.66601);

  ui.setLanguage('zh');
  const populatedZhHtml = page.els['inspector-body'].innerHTML;
  const rawMetaZh = ui.formatScoreMeta(114.66601);

  const enKeys = Object.keys(ui.I18N.en).sort();
  const zhKeys = Object.keys(ui.I18N.zh).sort();
  const enCjkKeys = enKeys.filter(function (k) {
    return /[\u4e00-\u9fff]/.test(String(ui.I18N.en[k]));
  });

  process.stdout.write(JSON.stringify({
    kbUrlEn: kbUrlEn,
    kbUrlZh: kbUrlZh,
    kbUrlConst: kbUrlConst,
    emptyEnHtml: emptyEnHtml,
    emptyZhHtml: emptyZhHtml,
    populatedEnHtml: populatedEnHtml,
    populatedZhHtml: populatedZhHtml,
    rawMetaEn: rawMetaEn,
    rawMetaZh: rawMetaZh,
    dictParity: enKeys.join('|') === zhKeys.join('|'),
    enCjkKeys: enCjkKeys
  }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )

    expected_en_url = (
        "https://console.huaweicloud.com/agentarts/"
        "?region=cn-southwest-2&locale=en-us#/home/knowledge-center/knowledge-base"
    )
    expected_zh_url = (
        "https://console.huaweicloud.com/agentarts/"
        "?region=cn-southwest-2&locale=zh-cn#/home/knowledge-center/knowledge-base"
    )
    assert out["kbUrlEn"] == expected_en_url
    assert out["kbUrlConst"] == expected_en_url
    assert out["kbUrlZh"] == expected_zh_url
    assert out["dictParity"] is True
    assert out["enCjkKeys"] == []

    # Empty & populated states both render #btn-kb-console single-line strip with synced locale
    for html in (out["emptyEnHtml"], out["populatedEnHtml"]):
        assert not CJK_RE.search(html)
        assert 'id="btn-kb-console"' in html
        assert f'href="{expected_en_url}"' in html
        assert 'target="_blank" rel="noopener noreferrer"' in html
        assert "Huawei Cloud KB · ai-papers-kb" in html
        assert ">Console ↗</a>" in html
        assert "Hosting &amp; Runtime → Knowledge Base (ai-papers-kb)" in html

    for html in (out["emptyZhHtml"], out["populatedZhHtml"]):
        assert 'id="btn-kb-console"' in html
        assert f'href="{expected_zh_url}"' in html
        assert "华为云知识库 · ai-papers-kb" in html
        assert ">控制台 ↗</a>" in html
        assert "AgentArts 控制台 → 托管与运行 → 知识库 (ai-papers-kb)" in html

    # Raw coarse score > 1.0 (114.66601) renders Raw 114.7 / 粗排 114.7 and NEVER 100.0%
    assert out["rawMetaEn"]["tier"] == "raw"
    assert out["rawMetaEn"]["label"] == "Raw 114.7"
    assert out["rawMetaZh"]["tier"] == "raw"
    assert out["rawMetaZh"]["label"] == "粗排 114.7"
    assert "100.0%" not in out["populatedEnHtml"]
    assert "100.0%" not in out["populatedZhHtml"]
    assert 'data-ev-tier="raw"' in out["populatedEnHtml"]
    assert "Raw 114.7" in out["populatedEnHtml"]
    assert "High 85.0%" in out["populatedEnHtml"]
    assert "粗排 114.7" in out["populatedZhHtml"]
    assert "高相关 85.0%" in out["populatedZhHtml"]
    assert "114.66601" in out["populatedEnHtml"]


def test_frontend_html_has_sidebar_memory_console_link_and_flex_guard() -> None:
    """Static HTML/CSS check for #link-sidebar-memory-console and non-wrapping header row."""
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="link-sidebar-memory-console"' in html
    assert (
        'href="https://console.huaweicloud.com/agentarts/'
        '?region=cn-southwest-2&amp;locale=en-us#/home/memory/list"' in html
    )
    assert 'target="_blank" rel="noopener noreferrer"' in html
    assert 'title="Open Huawei Cloud AgentArts Memory Console (rag-demo)"' in html
    assert ">Console ↗</a>" in html
    assert ".section-label-row" in html
    assert "justify-content: space-between;" in html
    assert ".sidebar-console-link" in html
    assert "flex-shrink: 0;" in html
    assert ".memory-console-card" in html
    assert ".mem-console-inline-link" in html
    assert "#/home/memory/detail?id=" in html
    assert "&tab=search" in html
    assert "memory_space_id" in html
    assert not re.search(r"#/home/memory/detail\?id=[0-9a-f-]{8,}", html, re.IGNORECASE)


def test_frontend_js_memory_console_entries_bilingual_and_isolation() -> None:
    """Scheme A: Memory console URL helper, Memory & Trace card, sidebar & banner links."""
    out = _run_node_harness(
        r"""
(async function () {
  const page = bootPage();
  const ui = page.ui;
  const state = ui.state;
  await sleep(0);

  const memUrlEn = ui.getMemoryConsoleUrl('en');
  const memUrlZh = ui.getMemoryConsoleUrl('zh');
  const memUrlConst = ui.MEMORY_CONSOLE_URL;

  // 1. Empty Memory & Trace tab (before any turn) + sidebar link in EN and ZH
  ui.setLanguage('en');
  ui.setInspectorTab('trace');
  const emptyTraceEnHtml = page.els['inspector-body'].innerHTML;
  const sidebarLinkEl = page.els['link-sidebar-memory-console'];
  const sidebarEn = {
    href: sidebarLinkEl.getAttribute('href'),
    text: sidebarLinkEl.textContent,
    title: sidebarLinkEl.getAttribute('title')
  };

  ui.setLanguage('zh');
  const emptyTraceZhHtml = page.els['inspector-body'].innerHTML;
  const sidebarZh = {
    href: sidebarLinkEl.getAttribute('href'),
    text: sidebarLinkEl.textContent,
    title: sidebarLinkEl.getAttribute('title')
  };

  // 2. Populated Memory & Trace tab + purple Alex memory banner + isolated Sam banner
  const alexResp = {
    ok: true,
    answer: 'One-line conclusion: RAG adds fresh facts [RAG, p.10 #1].',
    evidence_status: 'sufficient',
    actor_id: 'researcher_alex',
    session_id: state.sessionsByActor.researcher_alex.sessionId,
    trace_id: '1234567890abcdef1234567890abcdef',
    memory_hits: 3,
    mode: 'live',
    retriever_backend: 'agentarts_kb',
    rerank_mode: 'agentarts_builtin',
    upstream_latency_ms: 820,
    node_timings: { recall_memory: 110, retrieve: 240, generate: 470 },
    citations: [
      {
        chunk_id: 'rag_p10',
        doc_id: 'rag_2020',
        paper_short: 'RAG',
        page: 10,
        citation: '[RAG, p.10 #1]',
        rank: 1,
        score: 0.92,
        has_explicit_page: true,
        used_in_answer: true,
        mention_count: 1,
        text: 'RAG non-parametric memory.'
      }
    ]
  };
  const samResp = {
    ok: true,
    answer: 'Standard neutral comparison [RAG, p.10 #1].',
    evidence_status: 'sufficient',
    actor_id: 'researcher_sam_clean',
    session_id: state.sessionsByActor.researcher_sam_clean.sessionId,
    trace_id: 'fedcba0987654321fedcba0987654321',
    memory_hits: 0,
    mode: 'live',
    citations: alexResp.citations
  };

  const sAlex = ui.appendTurnStartInStore(state, 'researcher_alex', 'Compare RAG and LoRA', 'live');
  ui.resolveTurnSuccessInStore(state, 'researcher_alex', sAlex.loadingId, sAlex.turn.seq, alexResp);
  const sSam = ui.appendTurnStartInStore(
    state, 'researcher_sam_clean', 'Compare RAG and LoRA', 'live'
  );
  ui.resolveTurnSuccessInStore(
    state, 'researcher_sam_clean', sSam.loadingId, sSam.turn.seq, samResp
  );

  // Single-chat view (Alex) + Memory & Trace tab in EN and ZH
  ui.selectActor('researcher_alex');
  ui.setViewMode('single');
  ui.setLanguage('en');
  ui.setInspectorTab('trace');
  const populatedTraceEnHtml = page.els['inspector-body'].innerHTML;
  const singleMsgsEnHtml = page.els['messages'].innerHTML;

  ui.setLanguage('zh');
  const populatedTraceZhHtml = page.els['inspector-body'].innerHTML;
  const singleMsgsZhHtml = page.els['messages'].innerHTML;

  // Compare view in EN and ZH
  ui.setViewMode('compare');
  ui.setLanguage('en');
  const compareMsgsEnHtml = page.els['messages'].innerHTML;
  ui.setLanguage('zh');
  const compareMsgsZhHtml = page.els['messages'].innerHTML;

  // Verify Sam's isolated banner does NOT render the purple memory banner inline link
  ui.setLanguage('en');
  const samBannerEn = ui.renderMemoryStatusBannerHtml(samResp, 'researcher_sam_clean');
  const alexEmptyBannerEn = ui.renderMemoryStatusBannerHtml(
    Object.assign({}, alexResp, { memory_hits: 0 }),
    'researcher_alex'
  );

  // Verify clicking a banner link in single view calls stopPropagation & preserves activeMsgId
  ui.setViewMode('single');
  const sAlex2 = ui.appendTurnStartInStore(state, 'researcher_alex', 'Second Alex turn', 'live');
  ui.resolveTurnSuccessInStore(
    state, 'researcher_alex', sAlex2.loadingId, sAlex2.turn.seq, alexResp
  );
  const activeBeforeClick = state.sessionsByActor.researcher_alex.activeMsgId;
  let linkStopped = false;
  const bannerLinkNode = makeNode('a', { 'data-memory-console-link': 'banner' });
  const olderCardNode = makeNode('div', { 'data-msg-id': String(sAlex.turn.assistantMsgId) });
  const origQsa = page.els['messages'].querySelectorAll;
  page.els['messages'].querySelectorAll = function (sel) {
    if (sel === '[data-memory-console-link="banner"]') return [bannerLinkNode];
    if (sel === '.msg-assistant[data-msg-id]') return [olderCardNode];
    return [];
  };
  ui.renderMessages();
  bannerLinkNode.dispatch('click', {
    stopPropagation: function () { linkStopped = true; }
  });
  olderCardNode.dispatch('click', {
    target: { closest: function (s) { return s.indexOf('a') !== -1 ? bannerLinkNode : null; } }
  });
  const activeAfterClick = state.sessionsByActor.researcher_alex.activeMsgId;
  page.els['messages'].querySelectorAll = origQsa;

  const enKeys = Object.keys(ui.I18N.en).sort();
  const zhKeys = Object.keys(ui.I18N.zh).sort();
  const enCjkKeys = enKeys.filter(function (k) {
    return /[\u4e00-\u9fff]/.test(String(ui.I18N.en[k]));
  });

  process.stdout.write(JSON.stringify({
    memUrlEn: memUrlEn,
    memUrlZh: memUrlZh,
    memUrlConst: memUrlConst,
    emptyTraceEnHtml: emptyTraceEnHtml,
    emptyTraceZhHtml: emptyTraceZhHtml,
    populatedTraceEnHtml: populatedTraceEnHtml,
    populatedTraceZhHtml: populatedTraceZhHtml,
    sidebarEn: sidebarEn,
    sidebarZh: sidebarZh,
    singleMsgsEnHtml: singleMsgsEnHtml,
    singleMsgsZhHtml: singleMsgsZhHtml,
    compareMsgsEnHtml: compareMsgsEnHtml,
    compareMsgsZhHtml: compareMsgsZhHtml,
    samBannerEn: samBannerEn,
    alexEmptyBannerEn: alexEmptyBannerEn,
    linkStopped: linkStopped,
    activeBeforeClick: activeBeforeClick,
    activeAfterClick: activeAfterClick,
    dictParity: enKeys.join('|') === zhKeys.join('|'),
    enCjkKeys: enCjkKeys
  }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )

    expected_en_url = (
        "https://console.huaweicloud.com/agentarts/"
        "?region=cn-southwest-2&locale=en-us#/home/memory/list"
    )
    expected_zh_url = (
        "https://console.huaweicloud.com/agentarts/"
        "?region=cn-southwest-2&locale=zh-cn#/home/memory/list"
    )

    assert out["memUrlEn"] == expected_en_url
    assert out["memUrlConst"] == expected_en_url
    assert out["memUrlZh"] == expected_zh_url
    assert out["dictParity"] is True
    assert out["enCjkKeys"] == []

    # 1. Memory & Trace top single-line strip: rendered in BOTH empty and populated states
    for html in (out["emptyTraceEnHtml"], out["populatedTraceEnHtml"]):
        assert not CJK_RE.search(html)
        assert 'id="btn-memory-console"' in html
        assert f'href="{expected_en_url}"' in html
        assert 'target="_blank" rel="noopener noreferrer"' in html
        assert "Huawei Cloud Memory · rag-demo" in html
        assert ">Console ↗</a>" in html
        assert "AgentArts Console → Hosting &amp; Runtime → Memory (rag-demo)" in html

    assert out["emptyTraceEnHtml"].index('id="btn-memory-console"') < out[
        "emptyTraceEnHtml"
    ].index('id="langgraph-flowchart-card"')
    assert out["populatedTraceEnHtml"].index('id="btn-memory-console"') < out[
        "populatedTraceEnHtml"
    ].index('class="trace-box"')

    for html in (out["emptyTraceZhHtml"], out["populatedTraceZhHtml"]):
        assert 'id="btn-memory-console"' in html
        assert f'href="{expected_zh_url}"' in html
        assert 'target="_blank" rel="noopener noreferrer"' in html
        assert "华为云记忆库 · rag-demo" in html
        assert ">控制台 ↗</a>" in html
        assert "AgentArts 控制台 → 托管与运行 → 记忆库 (rag-demo)" in html

    # 2a. Left sidebar #link-sidebar-memory-console synced across EN/ZH with 0 CJK in EN
    assert out["sidebarEn"]["href"] == expected_en_url
    assert out["sidebarEn"]["text"] == "Console ↗"
    assert out["sidebarEn"]["title"] == "Open Huawei Cloud AgentArts Memory Console (rag-demo)"
    assert not CJK_RE.search(out["sidebarEn"]["text"] + out["sidebarEn"]["title"])

    assert out["sidebarZh"]["href"] == expected_zh_url
    assert out["sidebarZh"]["text"] == "记忆库 ↗"
    assert out["sidebarZh"]["title"] == "打开华为云 AgentArts 记忆库控制台 (rag-demo)"

    # 2b. Purple memory banner inline link in both single and compare views
    for html in (out["singleMsgsEnHtml"], out["compareMsgsEnHtml"]):
        assert not CJK_RE.search(html)
        assert 'class="mem-console-inline-link"' in html
        assert 'data-memory-console-link="banner"' in html
        assert f'href="{expected_en_url}"' in html
        assert 'target="_blank" rel="noopener noreferrer"' in html
        assert "View in Console ↗" in html

    for html in (out["singleMsgsZhHtml"], out["compareMsgsZhHtml"]):
        assert 'class="mem-console-inline-link"' in html
        assert 'data-memory-console-link="banner"' in html
        assert f'href="{expected_zh_url}"' in html
        assert 'target="_blank" rel="noopener noreferrer"' in html
        assert "查看云端记忆 ↗" in html

    # Isolation: Sam's isolated banner and Alex's empty banner do not get the applied banner link
    assert 'data-memory-console-link="banner"' not in out["samBannerEn"]
    assert 'data-memory-console-link="banner"' not in out["alexEmptyBannerEn"]
    assert not CJK_RE.search(out["samBannerEn"])
    assert not CJK_RE.search(out["alexEmptyBannerEn"])

    # Event safety: clicking banner link stops propagation and does not change active turn
    assert out["linkStopped"] is True
    assert out["activeAfterClick"] == out["activeBeforeClick"]


def test_healthz_reports_memory_space_id_and_region_from_env(
    clean_bff_env: pytest.MonkeyPatch,
) -> None:
    """`/healthz` exposes optional memory_space_id & agentarts_region without hardcoding."""
    fake_space_id = "11111111-2222-3333-4444-555555555555"
    with run_bff() as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            unconfigured = client.get("/healthz").json()
            assert unconfigured["memory_space_id"] == ""
            assert unconfigured["agentarts_region"] == "cn-southwest-2"

            clean_bff_env.setenv("AGENTARTS_MEMORY_SPACE_ID", f"  {fake_space_id}  ")
            clean_bff_env.setenv("AGENTARTS_MEMORY_REGION", "cn-north-4")
            with_mem_region = client.get("/healthz").json()
            assert with_mem_region["memory_space_id"] == fake_space_id
            assert with_mem_region["agentarts_region"] == "cn-north-4"

            clean_bff_env.setenv("AGENTARTS_REGION", "ap-southeast-3")
            with_explicit_region = client.get("/healthz").json()
            assert with_explicit_region["memory_space_id"] == fake_space_id
            assert with_explicit_region["agentarts_region"] == "ap-southeast-3"

    server_src = (FRONTEND_DIR / "server.py").read_text(encoding="utf-8")
    assert not re.search(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        server_src,
        re.IGNORECASE,
    )


def test_frontend_js_memory_console_deep_link_from_healthz_and_fallback() -> None:
    """Memory console links deep-link to detail?id=...&tab=search when /healthz provides space ID,
    sync dynamically on EN/ZH toggle, and fall back to #/home/memory/list when unset or invalid."""
    fake_space_id = "11111111-2222-3333-4444-555555555555"
    out = _run_node_harness(
        rf"""
(async function () {{
  const fakeSpaceId = '{fake_space_id}';
  const page = bootPage({{
    health: {{
      resolved_mode: 'live',
      runtime_url: {{
        configured: true, scheme: 'https', host: 'example.com', path: '/invocations'
      }},
      runtime_api_key_configured: true,
      memory_space_id: fakeSpaceId,
      agentarts_region: 'cn-southwest-2'
    }}
  }});
  const ui = page.ui;
  const state = ui.state;
  await sleep(0);

  // Immediately after loadHealth() resolves (before any manual language switch),
  // sidebar link is already upgraded from list to detail+tab=search.
  const sidebarAfterBootHref = page.els['link-sidebar-memory-console'].getAttribute('href');

  const alexResp = {{
    ok: true,
    answer: 'One-line conclusion: RAG adds fresh facts [RAG, p.10 #1].',
    evidence_status: 'sufficient',
    actor_id: 'researcher_alex',
    session_id: state.sessionsByActor.researcher_alex.sessionId,
    trace_id: '1234567890abcdef1234567890abcdef',
    memory_hits: 3,
    mode: 'live',
    citations: [
      {{
        chunk_id: 'rag_p10',
        doc_id: 'rag_2020',
        paper_short: 'RAG',
        page: 10,
        citation: '[RAG, p.10 #1]',
        rank: 1,
        score: 0.92,
        has_explicit_page: true,
        used_in_answer: true,
        mention_count: 1,
        text: 'RAG non-parametric memory.'
      }}
    ]
  }};
  const sAlex = ui.appendTurnStartInStore(state, 'researcher_alex', 'Compare RAG and LoRA', 'live');
  ui.resolveTurnSuccessInStore(state, 'researcher_alex', sAlex.loadingId, sAlex.turn.seq, alexResp);

  ui.selectActor('researcher_alex');
  ui.setViewMode('single');
  ui.setLanguage('en');
  ui.setInspectorTab('trace');
  const enTraceHtml = page.els['inspector-body'].innerHTML;
  const enSingleMsgsHtml = page.els['messages'].innerHTML;
  const enSidebarHref = page.els['link-sidebar-memory-console'].getAttribute('href');

  ui.setLanguage('zh');
  const zhTraceHtml = page.els['inspector-body'].innerHTML;
  const zhSingleMsgsHtml = page.els['messages'].innerHTML;
  const zhSidebarHref = page.els['link-sidebar-memory-console'].getAttribute('href');

  ui.setViewMode('compare');
  const zhCompareMsgsHtml = page.els['messages'].innerHTML;
  ui.setLanguage('en');
  const enCompareMsgsHtml = page.els['messages'].innerHTML;

  // Custom region support
  const customRegionEn = ui.getMemoryConsoleUrl('en', {{ region: 'cn-north-4' }});
  const customRegionZh = ui.getMemoryConsoleUrl('zh', {{ region: 'cn-north-4' }});

  // Fallback when /healthz has empty or unsafe memory_space_id
  const emptyPage = bootPage({{
    health: {{ memory_space_id: '', agentarts_region: 'cn-southwest-2' }}
  }});
  await sleep(0);
  const emptyFallbackEn = emptyPage.ui.getMemoryConsoleUrl('en');
  const emptyFallbackZh = emptyPage.ui.getMemoryConsoleUrl('zh');
  const emptySidebarHref = emptyPage.els['link-sidebar-memory-console'].getAttribute('href');

  const unsafePage = bootPage({{
    health: {{ memory_space_id: 'bad/id?x="1"', agentarts_region: 'bad/region' }}
  }});
  await sleep(0);
  const unsafeFallbackEn = unsafePage.ui.getMemoryConsoleUrl('en');

  process.stdout.write(JSON.stringify({{
    sidebarAfterBootHref: sidebarAfterBootHref,
    enSidebarHref: enSidebarHref,
    zhSidebarHref: zhSidebarHref,
    enTraceHtml: enTraceHtml,
    zhTraceHtml: zhTraceHtml,
    enSingleMsgsHtml: enSingleMsgsHtml,
    zhSingleMsgsHtml: zhSingleMsgsHtml,
    enCompareMsgsHtml: enCompareMsgsHtml,
    zhCompareMsgsHtml: zhCompareMsgsHtml,
    customRegionEn: customRegionEn,
    customRegionZh: customRegionZh,
    emptyFallbackEn: emptyFallbackEn,
    emptyFallbackZh: emptyFallbackZh,
    emptySidebarHref: emptySidebarHref,
    unsafeFallbackEn: unsafeFallbackEn
  }}));
}})().catch(function (err) {{
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
}});
"""
    )

    expected_detail_en = (
        "https://console.huaweicloud.com/agentarts/"
        f"?region=cn-southwest-2&locale=en-us#/home/memory/detail?id={fake_space_id}&tab=search"
    )
    expected_detail_zh = (
        "https://console.huaweicloud.com/agentarts/"
        f"?region=cn-southwest-2&locale=zh-cn#/home/memory/detail?id={fake_space_id}&tab=search"
    )
    expected_list_en = (
        "https://console.huaweicloud.com/agentarts/"
        "?region=cn-southwest-2&locale=en-us#/home/memory/list"
    )
    expected_list_zh = (
        "https://console.huaweicloud.com/agentarts/"
        "?region=cn-southwest-2&locale=zh-cn#/home/memory/list"
    )

    assert out["sidebarAfterBootHref"] == expected_detail_en
    assert out["enSidebarHref"] == expected_detail_en
    assert out["zhSidebarHref"] == expected_detail_zh

    assert f'id="btn-memory-console" class="memory-console-btn" href="{expected_detail_en}"' in (
        out["enTraceHtml"]
    )
    assert f'id="btn-memory-console" class="memory-console-btn" href="{expected_detail_zh}"' in (
        out["zhTraceHtml"]
    )

    for html in (out["enSingleMsgsHtml"], out["enCompareMsgsHtml"]):
        assert f'href="{expected_detail_en}"' in html
        assert "#/home/memory/list" not in html

    for html in (out["zhSingleMsgsHtml"], out["zhCompareMsgsHtml"]):
        assert f'href="{expected_detail_zh}"' in html
        assert "#/home/memory/list" not in html

    assert out["customRegionEn"] == (
        "https://console.huaweicloud.com/agentarts/"
        f"?region=cn-north-4&locale=en-us#/home/memory/detail?id={fake_space_id}&tab=search"
    )
    assert out["customRegionZh"] == (
        "https://console.huaweicloud.com/agentarts/"
        f"?region=cn-north-4&locale=zh-cn#/home/memory/detail?id={fake_space_id}&tab=search"
    )

    assert out["emptyFallbackEn"] == expected_list_en
    assert out["emptyFallbackZh"] == expected_list_zh
    assert out["emptySidebarHref"] == expected_list_en
    assert out["unsafeFallbackEn"] == expected_list_en


def test_index_html_scheme_a_inspector_controls_responsive_and_zero_hardcoded_space_id() -> None:
    """Scheme A static contract: default collapsed drawer, resizer, wide/close, segmented pills."""
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    for marker in (
        'id="btn-inspector-toggle"',
        'aria-controls="inspector"',
        'aria-expanded="false"',
        'id="inspector-toggle-label"',
        'id="inspector-toggle-badge"',
        '<aside class="inspector" id="inspector" hidden>',
        'id="inspector-resizer"',
        'role="separator"',
        'aria-orientation="vertical"',
        'id="btn-inspector-wide"',
        'id="btn-inspector-close"',
        'id="inspector-backdrop"',
        ".inspector-resizer",
        "cursor: col-resize;",
        ".ev-quote-clamp",
        "-webkit-line-clamp: 3;",
        ".trace-kpi-grid",
        ".trace-footer-bar",
        ".console-strip",
        "@media (max-width: 960px)",
        "INSPECTOR_WIDTH_STORAGE_KEY",
    ):
        assert marker in html, f"missing Scheme A marker in index.html: {marker}"

    # Zero hardcoded private UUID space IDs in index.html or server.py
    uuid_re = re.compile(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        re.IGNORECASE,
    )
    assert not uuid_re.search(html)
    assert not uuid_re.search((FRONTEND_DIR / "server.py").read_text(encoding="utf-8"))


def test_frontend_js_scheme_a_inspector_collapse_resize_auto_expand_and_progressive_cards() -> None:
    """Scheme A interactive contract: collapse default, toggle badge, resize/wide persist,
    auto-expand on answer/cite/memory-banner/trace, inline LaTeX in excerpts, KPI & empty guide."""
    out = _run_node_harness(
        r"""
(async function () {
  const tracker = makeChatRequestTracker();
  const page = bootPage({
    fetch: tracker.fetch,
    storage: {}
  });
  const ui = page.ui;
  const state = ui.state;
  await sleep(0);

  // 1. Default collapsed on initial load; toggle shows Inspector · 0.83
  const initialSnap = {
    open: state.inspectorOpen,
    panelHidden: page.els['inspector'].hidden,
    ariaExpanded: page.els['btn-inspector-toggle'].getAttribute('aria-expanded'),
    toggleLabelEn: page.els['inspector-toggle-label'].textContent,
    toggleBadgeInit: page.els['inspector-toggle-badge'].textContent,
    widthInit: state.inspectorWidth
  };

  // Switch to ZH and check toggle label + restrained empty guide (zero dev jargon)
  ui.setLanguage('zh');
  const zhToggleLabel = page.els['inspector-toggle-label'].textContent;
  const zhEmptyEv = page.els['inspector-body'].innerHTML;
  ui.setInspectorTab('trace');
  const zhEmptyTrace = page.els['inspector-body'].innerHTML;

  ui.setLanguage('en');
  ui.setInspectorTab('ev');
  const enEmptyEv = page.els['inspector-body'].innerHTML;
  ui.setInspectorTab('trace');
  const enEmptyTrace = page.els['inspector-body'].innerHTML;
  ui.setInspectorTab('ev');

  // 2. Manual toggle open / wide / restore / close + persistence to localStorage
  page.els['btn-inspector-toggle'].dispatch('click', {});
  const afterToggleOpen = {
    open: state.inspectorOpen,
    panelHidden: page.els['inspector'].hidden,
    ariaExpanded: page.els['btn-inspector-toggle'].getAttribute('aria-expanded')
  };

  page.els['btn-inspector-wide'].dispatch('click', {});
  const afterWide = {
    width: state.inspectorWidth,
    stored: page.storageMap[ui.INSPECTOR_WIDTH_STORAGE_KEY],
    ariaPressed: page.els['btn-inspector-wide'].getAttribute('aria-pressed'),
    titleEn: page.els['btn-inspector-wide'].getAttribute('title')
  };

  page.els['btn-inspector-wide'].dispatch('click', {});
  const afterRestore = {
    width: state.inspectorWidth,
    stored: page.storageMap[ui.INSPECTOR_WIDTH_STORAGE_KEY],
    ariaPressed: page.els['btn-inspector-wide'].getAttribute('aria-pressed')
  };

  // Drag-like clamp bounds (min 360, max 640)
  const clampedLow = ui.applyInspectorWidth(200);
  const clampedHigh = ui.applyInspectorWidth(999);
  const customWidth = ui.applyInspectorWidth(488);
  const storedCustom = page.storageMap[ui.INSPECTOR_WIDTH_STORAGE_KEY];

  // Close via #btn-inspector-close
  page.els['btn-inspector-close'].dispatch('click', {});
  const afterClose = {
    open: state.inspectorOpen,
    panelHidden: page.els['inspector'].hidden,
    ariaExpanded: page.els['btn-inspector-toggle'].getAttribute('aria-expanded')
  };

  // 3. Reload restores persisted inspectorWidth from localStorage (still collapsed initially)
  const reloaded = bootPage({
    storage: { [ui.INSPECTOR_WIDTH_STORAGE_KEY]: '512' }
  });
  await sleep(0);
  const reloadedSnap = {
    open: reloaded.ui.state.inspectorOpen,
    width: reloaded.ui.state.inspectorWidth
  };

  // 4. Send a query while collapsed -> auto-expands inspector & badge updates to citation count
  ui.setRuntimeMode('mock');
  const sendPromise = ui.sendQuery('How does Self-Attention compute O(1) paths?');
  await sleep(0);
  tracker.resolveNext({
    ok: true,
    answer: 'Self-Attention scales by \\(\\sqrt{d_k}\\) [Attention, p.4 #1].',
    evidence_status: 'sufficient',
    evidence_reason: 'Top passage explains O(1) path length and scaling.',
    actor_id: 'researcher_alex',
    session_id: state.sessionsByActor.researcher_alex.sessionId,
    trace_id: 'aaaa1111bbbb2222cccc3333dddd4444',
    memory_hits: 3,
    upstream_latency_ms: 640,
    mode: 'mock',
    node_timings: {
      recall_memory: 30, retrieve: 140, rerank: 80,
      grade_evidence: 40, generate_with_citations: 310, save_memory: 40
    },
    citations: [
      {
        chunk_id: 'att_math_01',
        doc_id: 'transformer_2017',
        paper_short: 'Attention',
        page: 4,
        section: '3.2.1 Scaled Dot-Product Attention',
        citation: '[Attention, p.4 #1]',
        rank: 1,
        score: 0.95,
        used_in_answer: true,
        mention_count: 1,
        has_explicit_page: true,
        text: 'Self-Attention computes weights with \\(\\sqrt{d_k}\\) and \\(h_t\\) ' +
          'while cutting path length to $O(1)$ <script>alert(1)</script>.',
        snippet: 'Self-Attention computes weights with \\(\\sqrt{d_k}\\) and \\(h_t\\)…'
      }
    ]
  });
  await sendPromise;

  const afterAnswer = {
    open: state.inspectorOpen,
    badge: page.els['inspector-toggle-badge'].textContent,
    evHtml: page.els['inspector-body'].innerHTML
  };

  // 5. Collapse inspector, then click citation badge -> auto-expands to ev tab + pulse
  ui.setInspectorOpen(false);
  const pulseCard = makeNode('div', { class: 'ev-card highlight' });
  const scrollCalls = [];
  pulseCard.scrollIntoView = function (o) { scrollCalls.push(o); };
  page.sandbox.document.querySelector = function (sel) {
    if (sel === '.ev-card.highlight') return pulseCard;
    return null;
  };
  const activeMsg = ui.getOrCreateSession(state, 'researcher_alex').messages.filter(function (m) {
    return m.role === 'assistant';
  })[0];
  const citeNode = makeNode('button', {
    'data-msg-id': String(activeMsg.id),
    'data-citation': '[Attention, p.4 #1]'
  });
  const bannerNode = makeNode('div', { class: 'memory-status-banner memory-applied' });
  const traceBtnNode = makeNode('button', {
    'data-open-trace': 'true', 'data-msg-id': String(activeMsg.id)
  });
  const origQsa = page.els['messages'].querySelectorAll;
  page.els['messages'].querySelectorAll = function (sel) {
    if (sel === '.cite-btn') return [citeNode];
    if (sel === '.memory-status-banner') return [bannerNode];
    if (sel === '[data-open-trace="true"]') return [traceBtnNode];
    return [];
  };
  ui.renderMessages({ preserveScroll: true });

  citeNode.dispatch('click', { stopPropagation: function () {} });
  const afterCiteClick = {
    open: state.inspectorOpen,
    tab: state.inspectorTab,
    pulsed: pulseCard.classList.contains('ev-pulse'),
    scrolled: scrollCalls.length
  };

  // 6. Collapse inspector, then click purple memory banner (non-link area) -> opens trace tab
  ui.setInspectorOpen(false);
  bannerNode.dispatch('click', {
    stopPropagation: function () {},
    target: { closest: function () { return null; } }
  });
  const afterBannerClick = {
    open: state.inspectorOpen,
    tab: state.inspectorTab,
    traceHtml: page.els['inspector-body'].innerHTML
  };

  // 7. Collapse inspector, then click Trace trigger button -> opens trace tab
  ui.setInspectorOpen(false);
  traceBtnNode.dispatch('click', { stopPropagation: function () {} });
  const afterTraceBtnClick = {
    open: state.inspectorOpen,
    tab: state.inspectorTab
  };

  page.els['messages'].querySelectorAll = origQsa;

  // 8. Eval tab structure: Hero + Rerank A/B promoted + collapsible Radar & Coverage
  ui.setInspectorTab('eval');
  const evalHtml = page.els['inspector-body'].innerHTML;

  // I18N parity & zero CJK in EN
  const enKeys = Object.keys(ui.I18N.en).sort();
  const zhKeys = Object.keys(ui.I18N.zh).sort();
  const enCjkKeys = enKeys.filter(function (k) {
    return /[\u4e00-\u9fff]/.test(String(ui.I18N.en[k]));
  });

  process.stdout.write(JSON.stringify({
    initialSnap,
    zhToggleLabel,
    zhEmptyEv,
    zhEmptyTrace,
    enEmptyEv,
    enEmptyTrace,
    afterToggleOpen,
    afterWide,
    afterRestore,
    clampedLow,
    clampedHigh,
    customWidth,
    storedCustom,
    afterClose,
    reloadedSnap,
    afterAnswer,
    afterCiteClick,
    afterBannerClick,
    afterTraceBtnClick,
    evalHtml,
    dictParity: enKeys.join('|') === zhKeys.join('|'),
    enCjkKeys
  }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )

    assert out["dictParity"] is True
    assert out["enCjkKeys"] == []

    # 1. Default collapsed on initial entry
    assert out["initialSnap"] == {
        "open": False,
        "panelHidden": True,
        "ariaExpanded": "false",
        "toggleLabelEn": "Inspector",
        "toggleBadgeInit": "0.83",
        "widthInit": 400,
    }
    assert out["zhToggleLabel"] == "检查器"

    # Restrained empty state: 3-row guide, zero dev jargon (memory_hits / trace_id / Waterfall)
    for empty_html in (out["enEmptyEv"], out["enEmptyTrace"]):
        assert not CJK_RE.search(empty_html)
        for jargon in ("memory_hits", "trace_id", "Waterfall"):
            assert jargon not in empty_html
    for empty_zh in (out["zhEmptyEv"], out["zhEmptyTrace"]):
        for jargon in ("memory_hits", "trace_id", "Waterfall"):
            assert jargon not in empty_zh
    assert 'data-inspector-empty-guide="true"' in out["enEmptyEv"]
    assert "Paper Citation Evidence" in out["enEmptyEv"]
    assert "Cross-Session Memory &amp; Execution Trace" in out["enEmptyEv"]
    assert "Offline Evaluation Overview" in out["enEmptyEv"]
    assert "论文引用证据" in out["zhEmptyEv"]
    assert "跨会话记忆与调用链" in out["zhEmptyEv"]
    assert "离线评估概览" in out["zhEmptyEv"]

    # 2. Toggle open / wide / restore / clamp / persist / close
    assert out["afterToggleOpen"] == {"open": True, "panelHidden": False, "ariaExpanded": "true"}
    assert out["afterWide"] == {
        "width": 560,
        "stored": "560",
        "ariaPressed": "true",
        "titleEn": "Restore width (400px)",
    }
    assert out["afterRestore"] == {"width": 400, "stored": "400", "ariaPressed": "false"}
    assert out["clampedLow"] == 360
    assert out["clampedHigh"] == 640
    assert out["customWidth"] == 488
    assert out["storedCustom"] == "488"
    assert out["afterClose"] == {"open": False, "panelHidden": True, "ariaExpanded": "false"}
    assert out["reloadedSnap"] == {"open": False, "width": 512}

    # 3. Auto-expand on answer + inline LaTeX & highlight in citation excerpt + XSS safety
    assert out["afterAnswer"]["open"] is True
    assert out["afterAnswer"]["badge"] == "1"
    ev_html = out["afterAnswer"]["evHtml"]
    assert not CJK_RE.search(ev_html)
    assert '<span class="math-inline">√(<i>d</i><sub>k</sub>)</span>' in ev_html
    assert '<span class="math-inline"><i>h</i><sub>t</sub></span>' in ev_html
    assert '<mark class="ev-hl">Self-Attention</mark>' in ev_html
    assert "<script" not in ev_html.lower()
    assert "&lt;script&gt;" in ev_html
    assert "ev-quote-clamp" in ev_html

    # 4. Auto-expand on citation click, memory banner click, and trace trigger click
    assert out["afterCiteClick"] == {"open": True, "tab": "ev", "pulsed": True, "scrolled": 1}
    assert out["afterBannerClick"]["open"] is True
    assert out["afterBannerClick"]["tab"] == "trace"
    assert out["afterTraceBtnClick"] == {"open": True, "tab": "trace"}

    # 5. Tab 2 KPI 3-card row + Flowchart + Waterfall + bottom single-line Trace footer
    trace_html = out["afterBannerClick"]["traceHtml"]
    assert not CJK_RE.search(trace_html)
    assert 'data-trace-kpi="true"' in trace_html
    assert 'data-trace-footer="true"' in trace_html
    assert 'data-trace-meta="true"' in trace_html
    assert trace_html.index('data-trace-kpi="true"') < trace_html.index(
        'id="langgraph-flowchart-card"'
    )
    assert trace_html.index('id="langgraph-flowchart-card"') < trace_html.index(
        'data-trace-footer="true"'
    )

    # 6. Tab 3 Eval: Hero + Radar directly visible (<section>), followed by Rerank A/B & Coverage
    eval_html = out["evalHtml"]
    assert '<section class="eval-card eval-radar-card" data-eval-card="radar">' in eval_html
    assert '<details class="eval-card eval-radar-card' not in eval_html
    assert 'data-eval-radar="true"' in eval_html.split("<details ")[0]
    assert eval_html.index('data-eval-card="hero"') < eval_html.index('data-eval-card="radar"')
    assert eval_html.index('data-eval-card="radar"') < eval_html.index('data-eval-card="rerank-ab"')
    assert '<details class="eval-card eval-coverage-card eval-details-card"' in eval_html


def test_compare_flat_composer_css_contract_and_js_state_linkage() -> None:
    """Compare View + both sidebars closed enables 3-row edge-aligned flat composer on >=1100px;
    reverts cleanly on Single Chat View, sidebar open, or inspector open."""
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    for marker in (
        'id="app-shell"',
        'id="composer-wrap"',
        "@media (min-width: 1100px)",
        ".app-shell.compare-flat-composer #composer-wrap.composer-wrap",
        ".app-shell.compare-flat-composer .composer-speaker-row",
        "display: contents;",
        ".app-shell.compare-flat-composer #composer-speaker-pill",
        ".app-shell.compare-flat-composer #quick-prompts",
        ".app-shell.compare-flat-composer #composer-box",
        ".app-shell.compare-flat-composer #demo-settings",
        ".app-shell.compare-flat-composer #composer-session-tag",
        "width: min(330px, calc(100vw - 32px));",
        "syncComposerLayoutMode",
    ):
        assert marker in html, f"missing compare-flat-composer marker: {marker}"

    out = _run_node_harness(
        r"""
(async function () {
  const page = bootPage();
  const ui = page.ui;
  await sleep(0);

  // In node harness makeNode initializes hidden = false, so set initial DOM state like HTML
  page.els['sidebar'].hidden = true;
  ui.syncComposerLayoutMode();

  function snap() {
    const shell = page.els['app-shell'];
    const wrap = page.els['composer-wrap'];
    return {
      viewMode: ui.state.viewMode,
      sidebarHidden: Boolean(page.els['sidebar'].hidden),
      inspectorOpen: Boolean(ui.state.inspectorOpen),
      shellHasClass: shell.classList.contains('compare-flat-composer'),
      shellLayout: shell.getAttribute('data-composer-layout'),
      shellView: shell.getAttribute('data-view-mode'),
      wrapHasClass: wrap.classList.contains('composer-flat'),
      wrapLayout: wrap.getAttribute('data-composer-layout')
    };
  }

  const singleBothClosed = snap();

  // Switch to Compare View with both sidebars closed -> flat mode ON
  ui.setViewMode('compare');
  const compareBothClosed = snap();

  // Open right inspector -> flat mode OFF immediately
  ui.setInspectorOpen(true);
  const compareInspectorOpen = snap();

  // Close right inspector -> flat mode ON again
  ui.setInspectorOpen(false);
  const compareInspectorClosedAgain = snap();

  // Open left sidebar via toggle click -> flat mode OFF immediately
  page.els['sidebar-toggle'].dispatch('click', {});
  const compareSidebarOpen = snap();

  // Close left sidebar via toggle click -> flat mode ON again
  page.els['sidebar-toggle'].dispatch('click', {});
  const compareSidebarClosedAgain = snap();

  // Switch back to Single Chat View -> flat mode OFF
  ui.setViewMode('single');
  const backToSingle = snap();

  process.stdout.write(JSON.stringify({
    singleBothClosed,
    compareBothClosed,
    compareInspectorOpen,
    compareInspectorClosedAgain,
    compareSidebarOpen,
    compareSidebarClosedAgain,
    backToSingle
  }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )

    assert out["singleBothClosed"]["shellHasClass"] is False
    assert out["singleBothClosed"]["shellLayout"] == "standard"
    assert out["singleBothClosed"]["wrapHasClass"] is False

    assert out["compareBothClosed"] == {
        "viewMode": "compare",
        "sidebarHidden": True,
        "inspectorOpen": False,
        "shellHasClass": True,
        "shellLayout": "compare-flat",
        "shellView": "compare",
        "wrapHasClass": True,
        "wrapLayout": "compare-flat",
    }
    assert out["compareInspectorOpen"]["shellHasClass"] is False
    assert out["compareInspectorOpen"]["shellLayout"] == "standard"
    assert out["compareInspectorClosedAgain"]["shellHasClass"] is True

    assert out["compareSidebarOpen"]["sidebarHidden"] is False
    assert out["compareSidebarOpen"]["shellHasClass"] is False
    assert out["compareSidebarOpen"]["wrapLayout"] == "standard"
    assert out["compareSidebarClosedAgain"]["sidebarHidden"] is True
    assert out["compareSidebarClosedAgain"]["shellHasClass"] is True

    assert out["backToSingle"]["viewMode"] == "single"
    assert out["backToSingle"]["shellHasClass"] is False
    assert out["backToSingle"]["shellLayout"] == "standard"


def test_sidebar_resizer_contract_persistence_keyboard_and_anti_crush_clamp() -> None:
    """Left sidebar drag handle (#sidebar-resizer): 220-420px clamp, localStorage persistence,
    double-click/keyboard reset, bilingual aria/title, and mutual anti-crush with right panel."""
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    for marker in (
        "--sidebar-width: 260px;",
        'id="sidebar-resizer"',
        'class="sidebar-resizer"',
        ".sidebar-resizer",
        "SIDEBAR_WIDTH_STORAGE_KEY",
        "applySidebarWidth",
        "resetSidebarWidth",
        "getSidebarMaxWidth",
        "initSidebarResizer",
        ".app-shell:has(.sidebar[hidden]):has(.inspector[hidden]) .composer-wrap",
    ):
        assert marker in html, f"missing sidebar resizer marker: {marker}"

    out = _run_node_harness(
        r"""
(async function () {
  const page = bootPage({ storage: {} });
  const ui = page.ui;
  await sleep(0);

  const initSnap = {
    width: ui.state.sidebarWidth,
    min: ui.SIDEBAR_MIN_WIDTH,
    max: ui.SIDEBAR_MAX_WIDTH,
    def: ui.SIDEBAR_DEFAULT_WIDTH,
    ariaLabelEn: page.els['sidebar-resizer'].getAttribute('aria-label'),
    titleEn: page.els['sidebar-resizer'].getAttribute('title'),
    ariaValNow: page.els['sidebar-resizer'].getAttribute('aria-valuenow')
  };

  // Bilingual switch updates aria-label & title
  ui.setLanguage('zh');
  const zhResizer = {
    ariaLabelZh: page.els['sidebar-resizer'].getAttribute('aria-label'),
    titleZh: page.els['sidebar-resizer'].getAttribute('title')
  };
  ui.setLanguage('en');

  // Clamp bounds & persistence
  const clampedLow = ui.applySidebarWidth(120);
  const clampedHigh = ui.applySidebarWidth(680);
  const setCustom = ui.applySidebarWidth(348);
  const storedCustom = page.storageMap[ui.SIDEBAR_WIDTH_STORAGE_KEY];

  // Keyboard ArrowRight (+24), ArrowLeft (-24), Enter (reset to 260)
  page.els['sidebar-resizer'].dispatch('keydown', {
    key: 'ArrowRight', preventDefault: function () {}
  });
  const afterArrowRight = ui.state.sidebarWidth;
  page.els['sidebar-resizer'].dispatch('keydown', {
    key: 'ArrowLeft', preventDefault: function () {}
  });
  const afterArrowLeft = ui.state.sidebarWidth;
  page.els['sidebar-resizer'].dispatch('dblclick', { preventDefault: function () {} });
  const afterDblClick = {
    width: ui.state.sidebarWidth,
    stored: page.storageMap[ui.SIDEBAR_WIDTH_STORAGE_KEY]
  };

  // Mutual anti-crush clamp at 1280px with right inspector widened to 560px
  page.sandbox.window.innerWidth = 1280;
  page.els['sidebar'].hidden = false;
  ui.setInspectorOpen(true);
  ui.applyInspectorWidth(560, { persist: false });
  // Available for sidebar = 1280 - 560 - 420 = 300px
  const maxSidebarAt1280Wide = ui.getSidebarMaxWidth();
  const clampedBothOpen = ui.applySidebarWidth(420, { persist: false });

  // Reload restores stored width (360) from localStorage
  const reloaded = bootPage({
    storage: { [ui.SIDEBAR_WIDTH_STORAGE_KEY]: '360' }
  });
  await sleep(0);
  const reloadedWidth = reloaded.ui.state.sidebarWidth;

  const enKeys = Object.keys(ui.I18N.en).sort();
  const zhKeys = Object.keys(ui.I18N.zh).sort();
  const enCjkKeys = enKeys.filter(function (k) {
    return /[\u4e00-\u9fff]/.test(String(ui.I18N.en[k]));
  });

  process.stdout.write(JSON.stringify({
    initSnap,
    zhResizer,
    clampedLow,
    clampedHigh,
    setCustom,
    storedCustom,
    afterArrowRight,
    afterArrowLeft,
    afterDblClick,
    maxSidebarAt1280Wide,
    clampedBothOpen,
    reloadedWidth,
    dictParity: enKeys.join('|') === zhKeys.join('|'),
    enCjkKeys
  }));
})().catch(function (err) {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""
    )

    assert out["dictParity"] is True
    assert out["enCjkKeys"] == []
    assert out["initSnap"] == {
        "width": 260,
        "min": 220,
        "max": 420,
        "def": 260,
        "ariaLabelEn": "Resize sidebar (double-click to reset)",
        "titleEn": "Drag to resize sidebar (double-click to reset)",
        "ariaValNow": "260",
    }
    assert "拖拽调整左侧栏宽度" in out["zhResizer"]["ariaLabelZh"]
    assert "拖拽调整左侧栏宽度" in out["zhResizer"]["titleZh"]
    assert out["clampedLow"] == 220
    assert out["clampedHigh"] == 420
    assert out["setCustom"] == 348
    assert out["storedCustom"] == "348"
    assert out["afterArrowRight"] == 372
    assert out["afterArrowLeft"] == 348
    assert out["afterDblClick"] == {"width": 260, "stored": "260"}
    assert out["maxSidebarAt1280Wide"] == 300
    assert out["clampedBothOpen"] == 300
    assert out["reloadedWidth"] == 360







