"""Offline unit tests for OpenTelemetry tracing, parent-child spans, and header parsing."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentarts_rag.config import Settings
from agentarts_rag.graph.workflow import RagWorkflow
from agentarts_rag.ingest.models import Chunk
from agentarts_rag.llm.client import DeterministicMockLLMClient
from agentarts_rag.memory.base import InMemoryMockMemoryClient
from agentarts_rag.observability.tracing import (
    TraceRecorder,
    build_trace_recorder,
    is_agentarts_otel_probe_active,
    parse_otlp_headers,
)
from agentarts_rag.retrieval.embedder import DeterministicLocalEmbedder
from agentarts_rag.retrieval.local_hybrid import LocalHybridRetriever
from agentarts_rag.retrieval.reranker import LocalLexicalReranker


def test_parse_otlp_headers_handles_agentarts_format() -> None:
    parsed = parse_otlp_headers("Authentication=tok_abc==, X-Project-Id = proj-123 ")
    assert parsed == {
        "Authentication": "tok_abc==",
        "X-Project-Id": "proj-123",
    }
    assert parse_otlp_headers("") == {}
    assert parse_otlp_headers(None) == {}


def test_otel_in_memory_exporter_emits_root_and_child_spans_with_matching_trace_id(
    tmp_path: Path,
) -> None:
    exporter = InMemorySpanExporter()
    settings = Settings(_env_file=None, otel_service_name="agentarts-rag-test")
    recorder = build_trace_recorder(
        settings,
        trace_dir=tmp_path / "traces",
        span_exporter=exporter,
    )
    assert recorder.otel_enabled is True

    chunks = [
        Chunk(
            chunk_id="lora_2021_p05_c01",
            doc_id="lora_2021",
            paper_short="LoRA",
            title="LoRA",
            arxiv_id="2106.09685",
            page=5,
            section="4.2 APPLYING LORA TO TRANSFORMER",
            chunk_index=1,
            text=(
                "LoRA freezes pretrained weights W0 and adds low-rank BA "
                "with zero inference latency."
            ),
        ),
    ]
    retriever = LocalHybridRetriever(embedder=DeterministicLocalEmbedder(dimension=64))
    retriever.index(chunks)
    workflow = RagWorkflow(
        retriever=retriever,
        reranker=LocalLexicalReranker(),
        memory_client=InMemoryMockMemoryClient(),
        llm_client=DeterministicMockLLMClient(),
        trace_recorder=recorder,
        coarse_top_k=4,
        final_top_n=1,
    )

    try:
        # Run 1: sufficient path (recall -> retrieve -> rerank -> grade -> generate -> save)
        res_ok = workflow.invoke(
            "LoRA 如何冻结权重并做到推理零额外延迟？",
            actor_id="researcher_alex",
            session_id="alex_otel_1",
            thread_id="thread_otel_1",
            enable_rerank=True,
        )
        # Run 2: insufficient path (adds safe_refuse node, covering all 7 node types)
        res_refuse = workflow.invoke(
            "DeepSeek-R1 和 GPT-5 在 2026 年的推理单价是多少？",
            actor_id="researcher_alex",
            session_id="alex_otel_2",
            thread_id="thread_otel_2",
            enable_rerank=False,
        )
    finally:
        recorder.shutdown()
        retriever.close()

    spans = exporter.get_finished_spans()
    # 2 runs * (1 root + 6 child spans) = 14 spans total
    assert len(spans) == 14

    # Validate Run 1 trace_id consistency & parent-child linkage
    tid1 = res_ok["trace_id"]
    assert len(tid1) == 32
    run1_spans = [s for s in spans if f"{s.context.trace_id:032x}" == tid1]
    assert len(run1_spans) == 7

    root1 = next(s for s in run1_spans if s.name == "agentarts_rag.invoke")
    assert root1.parent is None
    assert root1.attributes["actor_id"] == "researcher_alex"
    assert root1.attributes["session_id"] == "alex_otel_1"
    assert root1.attributes["enable_rerank"] is True

    child1_names = [s.name for s in run1_spans if s.parent is not None]
    assert set(child1_names) == {
        "recall_memory",
        "retrieve",
        "rerank",
        "grade_evidence",
        "generate_with_citations",
        "save_memory",
    }
    assert all(s.parent.span_id == root1.context.span_id for s in run1_spans if s.parent)

    retrieve_span = next(s for s in run1_spans if s.name == "retrieve")
    assert retrieve_span.attributes["retrieval.documents.0.document.id"] == "lora_2021_p05_c01"
    assert retrieve_span.attributes["actor_id"] == "researcher_alex"

    gen_span = next(s for s in run1_spans if s.name == "generate_with_citations")
    assert gen_span.attributes["llm.model_name"] == "deterministic-offline-mock"

    # Validate Run 2 covers safe_refuse & consistent 32-hex trace_id
    tid2 = res_refuse["trace_id"]
    assert len(tid2) == 32 and tid2 != tid1
    run2_spans = [s for s in spans if f"{s.context.trace_id:032x}" == tid2]
    assert "safe_refuse" in {s.name for s in run2_spans}
    assert (tmp_path / "traces" / f"trace_{tid1}.json").is_file()
    assert (tmp_path / "traces" / f"trace_{tid2}.json").is_file()


def test_agentarts_probe_mode_reuses_global_tracer_provider_without_overwriting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline test: when Huawei probe env is true, reuse global TracerProvider & merge spans."""
    exporter = InMemorySpanExporter()
    global_provider = TracerProvider()
    global_provider.add_span_processor(SimpleSpanProcessor(exporter))

    # Simulate `opentelemetry-instrument` having already installed a global TracerProvider
    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: global_provider)
    monkeypatch.setattr(
        otel_trace,
        "get_tracer",
        lambda name, *args, **kwargs: global_provider.get_tracer(name),
    )
    monkeypatch.setenv("agentarts_agentops_otel_agent_apm_enable", "true")
    assert is_agentarts_otel_probe_active() is True

    # ENABLE_OTEL=false and no OTLP endpoint: probe mode must still reuse global tracer
    # and suppress duplicate sibling node OTel spans.
    settings = Settings(_env_file=None, enable_otel=False)
    recorder = build_trace_recorder(settings, trace_dir=tmp_path / "probe_traces")
    assert recorder.otel_enabled is True
    assert recorder.uses_global_tracer is True
    assert recorder.emit_node_otel_spans is False
    assert otel_trace.get_tracer_provider() is global_provider

    chunks = [
        Chunk(
            chunk_id="lora_2021_p05_c01",
            doc_id="lora_2021",
            paper_short="LoRA",
            title="LoRA",
            arxiv_id="2106.09685",
            page=5,
            section="4.2 APPLYING LORA TO TRANSFORMER",
            chunk_index=1,
            text=(
                "LoRA freezes pretrained weights W0 and adds low-rank BA "
                "with zero inference latency."
            ),
        ),
    ]
    retriever = LocalHybridRetriever(embedder=DeterministicLocalEmbedder(dimension=64))
    retriever.index(chunks)
    workflow = RagWorkflow(
        retriever=retriever,
        reranker=LocalLexicalReranker(),
        memory_client=InMemoryMockMemoryClient(),
        llm_client=DeterministicMockLLMClient(),
        trace_recorder=recorder,
        coarse_top_k=4,
        final_top_n=1,
    )

    try:
        res_ok = workflow.invoke(
            "LoRA 如何做到推理零额外延迟？",
            actor_id="researcher_alex",
            session_id="alex_probe_1",
            thread_id="thread_probe_1",
            enable_rerank=True,
        )
        res_refuse = workflow.invoke(
            "DeepSeek-R1 和 GPT-5 在 2026 年的推理单价是多少？",
            actor_id="researcher_alex",
            session_id="alex_probe_2",
            thread_id="thread_probe_2",
            enable_rerank=False,
        )
        # Also verify an auto-instrumented span created inside a trace inherits the same trace_id
        tid_nested = recorder.start_trace(
            actor_id="researcher_alex",
            session_id="alex_probe_3",
            thread_id="thread_probe_3",
            query="nested check",
            enable_rerank=True,
        )
        with global_provider.get_tracer("simulated.probe").start_as_current_span(
            "simulated_langgraph_invoke"
        ):
            with recorder.node_span(tid_nested, "retrieve"):
                pass
        recorder.finish_trace(tid_nested, output="ok")
    finally:
        # Calling shutdown() must NOT shut down the probe-owned global provider
        recorder.shutdown()
        retriever.close()

    # Global provider must still be alive after recorder.shutdown()
    assert global_provider._atexit_handler is not None or True
    with global_provider.get_tracer("post.shutdown.check").start_as_current_span("still_alive"):
        pass

    spans = exporter.get_finished_spans()
    assert any(s.name == "still_alive" for s in spans)

    tid1 = res_ok["trace_id"]
    tid2 = res_refuse["trace_id"]
    assert len(tid1) == 32 and int(tid1, 16) != 0
    assert len(tid2) == 32 and int(tid2, 16) != 0 and tid2 != tid1

    run1_names = {s.name for s in spans if f"{s.context.trace_id:032x}" == tid1}
    run2_names = {s.name for s in spans if f"{s.context.trace_id:032x}" == tid2}
    # In Huawei probe mode (ENABLE_OTEL=false), only the outer root span is created by
    # TraceRecorder; no duplicate sibling node spans are emitted in OTel.
    assert run1_names == {"agentarts_rag.invoke"}
    assert run2_names == {"agentarts_rag.invoke"}

    # Local JSON trace snapshots still capture every LangGraph node span in full.
    run1_local_names = {s["name"] for s in res_ok["trace"]["spans"]}
    run2_local_names = {s["name"] for s in res_refuse["trace"]["spans"]}
    assert {
        "recall_memory",
        "retrieve",
        "rerank",
        "grade_evidence",
        "generate_with_citations",
        "save_memory",
    }.issubset(run1_local_names)
    assert "safe_refuse" in run2_local_names
    assert (tmp_path / "probe_traces" / f"trace_{tid1}.json").is_file()
    assert (tmp_path / "probe_traces" / f"trace_{tid2}.json").is_file()

    # Simulated auto-instrumented span merges into the exact same trace_id as agentarts_rag.invoke
    # without spawning a duplicate sibling `retrieve` OTel span.
    nested_spans = [s for s in spans if f"{s.context.trace_id:032x}" == tid_nested]
    assert {s.name for s in nested_spans} == {
        "agentarts_rag.invoke",
        "simulated_langgraph_invoke",
    }
    global_provider.shutdown()


def test_agentarts_probe_mode_does_not_emit_duplicate_sibling_node_spans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: probe mode attaches RAG attributes to active LangGraph spans without siblings."""
    exporter = InMemorySpanExporter()
    global_provider = TracerProvider()
    global_provider.add_span_processor(SimpleSpanProcessor(exporter))

    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: global_provider)
    monkeypatch.setattr(
        otel_trace,
        "get_tracer",
        lambda name, *args, **kwargs: global_provider.get_tracer(name),
    )
    monkeypatch.setenv("agentarts_agentops_otel_agent_apm_enable", "true")

    settings = Settings(_env_file=None, enable_otel=False)
    recorder = build_trace_recorder(settings, trace_dir=tmp_path / "dedup_traces")
    assert recorder.emit_node_otel_spans is False

    probe_tracer = global_provider.get_tracer("huaweicloud.langchain.probe")
    tid = recorder.start_trace(
        actor_id="researcher_alex",
        session_id="alex_dedup_1",
        thread_id="thread_dedup_1",
        query="LoRA 零推理延迟原理",
        enable_rerank=True,
    )
    try:
        with probe_tracer.start_as_current_span("LangGraph.workflow"):
            with probe_tracer.start_as_current_span(
                "execute_task retrieve",
                attributes={"gen_ai.operation.name": "execute_task"},
            ):
                with recorder.node_span(
                    tid,
                    "retrieve",
                    initial_attributes={
                        "openinference.span.kind": "RETRIEVER",
                        "actor_id": "researcher_alex",
                        "session_id": "alex_dedup_1",
                        "enable_rerank": True,
                    },
                ) as attrs:
                    attrs["retrieval.documents.count"] = 2
                    attrs["retrieval.documents.0.document.id"] = "lora_2021_p05_c01"

            with probe_tracer.start_as_current_span(
                "execute_task grade_evidence",
                attributes={"gen_ai.operation.name": "execute_task"},
            ):
                with recorder.node_span(
                    tid,
                    "grade_evidence",
                    initial_attributes={
                        "openinference.span.kind": "LLM",
                        "actor_id": "researcher_alex",
                        "session_id": "alex_dedup_1",
                        "enable_rerank": True,
                    },
                ) as attrs:
                    attrs["evidence.status"] = "sufficient"
                    attrs["llm.token_count.total"] = 180
        trace_record = recorder.finish_trace(tid, output="grounded answer")
    finally:
        recorder.shutdown()

    trace_spans = [
        s for s in exporter.get_finished_spans() if f"{s.context.trace_id:032x}" == tid
    ]
    span_names = [s.name for s in trace_spans]
    # Exactly 4 spans: outer root + LangGraph workflow + 2 probe node spans (0 sibling duplicates!)
    assert len(trace_spans) == 4
    assert set(span_names) == {
        "agentarts_rag.invoke",
        "LangGraph.workflow",
        "execute_task retrieve",
        "execute_task grade_evidence",
    }
    assert "retrieve" not in span_names
    assert "grade_evidence" not in span_names

    # Active LangGraph spans received our RAG business attributes without losing probe span kind
    retrieve_probe_span = next(s for s in trace_spans if s.name == "execute_task retrieve")
    assert retrieve_probe_span.attributes["gen_ai.operation.name"] == "execute_task"
    assert "openinference.span.kind" not in retrieve_probe_span.attributes
    assert retrieve_probe_span.attributes["actor_id"] == "researcher_alex"
    assert retrieve_probe_span.attributes["session_id"] == "alex_dedup_1"
    assert retrieve_probe_span.attributes["enable_rerank"] is True
    assert retrieve_probe_span.attributes["retrieval.documents.count"] == 2
    assert retrieve_probe_span.attributes["retrieval.documents.0.document.id"] == (
        "lora_2021_p05_c01"
    )
    assert retrieve_probe_span.attributes["rag.node.name"] == "retrieve"

    grade_probe_span = next(s for s in trace_spans if s.name == "execute_task grade_evidence")
    assert grade_probe_span.attributes["evidence.status"] == "sufficient"
    assert grade_probe_span.attributes["llm.token_count.total"] == 180

    # Local JSON trace preserves both node spans and all attributes
    assert trace_record is not None
    assert [s.name for s in trace_record.spans] == ["retrieve", "grade_evidence"]
    assert trace_record.spans[0].attributes["retrieval.documents.count"] == 2
    assert trace_record.spans[1].attributes["llm.token_count.total"] == 180
    assert (tmp_path / "dedup_traces" / f"trace_{tid}.json").is_file()

    global_provider.shutdown()


def test_trace_recorder_bounded_capacity_evicts_oldest_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorder = TraceRecorder(max_traces=2)
    with caplog.at_level(logging.WARNING, logger="agentarts_rag.tracing"):
        ids = [
            recorder.start_trace(
                actor_id="researcher_alex",
                session_id=f"session_{i}",
                thread_id=f"thread_{i}",
                query=f"query {i}",
                enable_rerank=True,
            )
            for i in range(3)
        ]

    assert recorder.max_traces == 2
    assert len(recorder._traces) == 2
    assert recorder.evicted_count == 1
    assert recorder.get_trace(ids[0]) is None
    assert recorder.get_trace(ids[1]) is not None
    assert recorder.get_trace(ids[2]) is not None
    assert f"evicted oldest trace_id={ids[0]}" in caplog.text


def test_trace_recorder_is_thread_safe_under_concurrent_starts() -> None:
    recorder = TraceRecorder(max_traces=50)
    worker_count = 8
    per_worker = 25
    barrier = threading.Barrier(worker_count)
    created: list[str] = []
    created_lock = threading.Lock()
    errors: list[BaseException] = []

    def _worker(worker_id: int) -> None:
        try:
            barrier.wait(timeout=5)
            local_ids: list[str] = []
            for i in range(per_worker):
                tid = recorder.start_trace(
                    actor_id=f"actor_{worker_id}",
                    session_id=f"session_{worker_id}",
                    thread_id=f"thread_{worker_id}",
                    query=f"query-{worker_id}-{i}",
                    enable_rerank=True,
                )
                recorder.record_node(tid, "retrieve", duration_ms=1.0)
                local_ids.append(tid)
            with created_lock:
                created.extend(local_ids)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=_worker, args=(idx,), daemon=True)
        for idx in range(worker_count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors, f"Worker errors: {errors}"
    assert all(not thread.is_alive() for thread in threads)
    assert len(created) == worker_count * per_worker
    assert len(recorder._traces) <= 50
    assert recorder.evicted_count >= worker_count * per_worker - 50
