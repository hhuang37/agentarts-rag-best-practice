"""Five-act end-to-end interactive story demonstration (offline zero-cost or live cloud)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from agentarts_rag.config import Settings, get_settings
from agentarts_rag.eval.metrics import check_alex_preference_format, check_refusal
from agentarts_rag.graph.workflow import RagWorkflow
from agentarts_rag.llm.client import (
    BaseLLMClient,
    DeterministicMockLLMClient,
    OpenAICompatibleLLMClient,
)
from agentarts_rag.memory.base import ALEX_PREFERENCE_STATEMENT
from agentarts_rag.memory.factory import build_memory_client
from agentarts_rag.observability.tracing import (
    build_trace_recorder,
    is_agentarts_otel_probe_active,
)
from agentarts_rag.retrieval.factory import build_reranker, build_retriever
from agentarts_rag.retrieval.local_hybrid import LocalHybridRetriever


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 5-act AgentArts RAG storyline demo (Alex, Sam, Refusal, Trace)."
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Execution mode: `offline` (zero cloud cost, default) or `live` (MiniMax/OpenAI LLM).",
    )
    parser.add_argument(
        "--embedder",
        choices=("offline", "local_bge", "openai_api"),
        default=None,
        help="Override embedding backend (`offline`, `local_bge`, or `openai_api`).",
    )
    parser.add_argument(
        "--reranker",
        choices=("local_bge", "local_lexical", "api", "agentarts_builtin", "off"),
        default=None,
        help="Override reranker (`local_bge`, `local_lexical`, `api`, `agentarts_builtin`, `off`).",
    )
    parser.add_argument(
        "--memory",
        choices=("mock", "agentarts"),
        default=None,
        help="Override memory backend (`mock` or `agentarts`).",
    )
    parser.add_argument(
        "--enable-otel",
        action="store_true",
        default=False,
        help="Force-enable OpenTelemetry OTLP span export in live mode.",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=Path("evals/runs/demo_traces"),
        help="Directory to write JSON trace snapshots.",
    )
    return parser.parse_args(argv)


def _build_llm(cfg: Settings, *, offline: bool) -> BaseLLMClient:
    if offline:
        return DeterministicMockLLMClient()
    api_key = (
        cfg.effective_llm_api_key.get_secret_value()
        if cfg.effective_llm_api_key is not None
        else ""
    )
    return OpenAICompatibleLLMClient(
        base_url=cfg.effective_llm_base_url,
        api_key=api_key,
        model=cfg.effective_llm_model,
    )


def _resolve_rerank_mode(settings: Settings, *, offline: bool, reranker_arg: str | None) -> str:
    if reranker_arg is not None:
        return reranker_arg
    if offline:
        return "local_lexical"
    if settings.rerank_mode in {"local_bge", "api", "agentarts_builtin", "off"}:
        return settings.rerank_mode
    return "local_bge"


def run_five_act_demo(
    *,
    settings: Settings,
    mode: str = "offline",
    embedder_backend: str | None = None,
    reranker_mode: str | None = None,
    memory_backend: str | None = None,
    enable_otel: bool = False,
    trace_dir: Path = Path("evals/runs/demo_traces"),
) -> list[dict[str, Any]]:
    """Execute the 5-act storyline and return structured act outputs."""
    offline = mode == "offline"
    effective_rerank = _resolve_rerank_mode(
        settings,
        offline=offline,
        reranker_arg=reranker_mode,
    )
    retriever = build_retriever(
        settings,
        offline=offline,
        embedder_backend=embedder_backend,
    )
    reranker = build_reranker(
        settings,
        offline=offline,
        rerank_mode=effective_rerank,
    )
    llm_client = _build_llm(settings, offline=offline)
    memory_client = build_memory_client(
        settings,
        mode=mode,
        memory_backend=memory_backend,
    )
    if offline:
        use_otel: bool | None = False
    elif is_agentarts_otel_probe_active():
        # Reuse global TracerProvider initialized by `opentelemetry-instrument`
        use_otel = None
    else:
        use_otel = (
            (enable_otel or settings.enable_otel)
            and bool(settings.otel_exporter_otlp_endpoint.strip())
        )
    trace_recorder = build_trace_recorder(
        settings,
        trace_dir=trace_dir,
        enable_otel=use_otel,
    )

    workflow = RagWorkflow(
        retriever=retriever,
        reranker=reranker,
        memory_client=memory_client,
        llm_client=llm_client,
        trace_recorder=trace_recorder,
        coarse_top_k=settings.coarse_top_k,
        final_top_n=settings.final_top_n,
        enable_query_rewrite=settings.enable_query_rewrite,
    )

    acts: list[dict[str, Any]] = []
    try:
        # Act 1: Alex Session A — set preference + warm-up Transformer question
        act1_query = (
            f"{ALEX_PREFERENCE_STATEMENT}\n"
            "先热身一个问题：Transformer 自注意力机制相比 RNN "
            "在训练效率和长距离依赖上有哪些核心优势？"
        )
        res1 = workflow.invoke(
            act1_query,
            actor_id="researcher_alex",
            session_id="alex_session_a",
            thread_id="thread_alex_a",
            enable_rerank=True,
        )
        acts.append({"act": "Act 1 - Alex Session A (Preference + Warm-up)", "result": res1})

        # Act 2: Alex brand-new Session B — cross-document comparison (RAG vs LoRA)
        act2_query = (
            "企业想让大模型掌握自己的私有知识，从论文角度看 RAG 和 LoRA "
            "分别解决什么问题？落地时各有什么优缺点？"
        )
        res2 = workflow.invoke(
            act2_query,
            actor_id="researcher_alex",
            session_id="alex_session_b",
            thread_id="thread_alex_b",
            enable_rerank=True,
        )
        acts.append(
            {
                "act": "Act 2 - Alex Session B (Cross-Session Memory + Cross-Doc)",
                "result": res2,
            }
        )

        # Act 3: Sam brand-new session — strict user isolation control
        res3 = workflow.invoke(
            act2_query,
            actor_id="researcher_sam",
            session_id="sam_session_1",
            thread_id="thread_sam_1",
            enable_rerank=True,
            skip_save_memory=True,
        )
        acts.append({"act": "Act 3 - Sam Control (Cross-User Memory Isolation)", "result": res3})

        # Act 4: Out-of-corpus commercial pricing query -> safe_refuse
        act4_query = (
            "按这 4 篇论文的实验数据，DeepSeek-R1 和 GPT-5 在 2026 年的"
            "推理单价与企业微调报价分别是多少？"
        )
        res4 = workflow.invoke(
            act4_query,
            actor_id="researcher_alex",
            session_id="alex_session_b",
            thread_id="thread_alex_b",
            enable_rerank=True,
        )
        acts.append({"act": "Act 4 - Evidence Gate & Safe Refusal", "result": res4})
    finally:
        trace_recorder.shutdown()
        if isinstance(retriever, LocalHybridRetriever):
            retriever.close()

    return acts


def main(argv: list[str] | None = None, *, settings: Settings | None = None) -> int:
    args = parse_args(argv)
    cfg = settings or get_settings()

    if args.mode == "live":
        missing = cfg.missing_llm_chat_vars()
        if missing:
            print(
                "[ERROR] Missing required Chat LLM variables for --mode live: "
                f"{', '.join(missing)}",
                file=sys.stderr,
            )
            return 1

    acts = run_five_act_demo(
        settings=cfg,
        mode=args.mode,
        embedder_backend=args.embedder,
        reranker_mode=args.reranker,
        memory_backend=args.memory,
        enable_otel=args.enable_otel,
        trace_dir=args.trace_dir,
    )

    print(f"\n================ AgentArts RAG 5-Act Demo ({args.mode}) ================\n")
    for entry in acts:
        res = entry["result"]
        print(f"--- {entry['act']} ---")
        print(
            f"actor_id={res['actor_id']} | session_id={res['session_id']} | "
            f"recalled_memories={len(res['recalled_memories'])} | "
            f"evidence={res['evidence_status']} | trace_id={res['trace_id']}"
        )
        print(f"Selected Top-4: {res['selected_chunk_ids']}")
        print("Answer:")
        print(res["answer"])
        print()

    # Act 5: End-to-End Observability Trace Summary
    print("--- Act 5 - End-to-End Observability & Local Span Timeline ---")
    for entry in acts:
        res = entry["result"]
        trace = res["trace"]
        span_summary = " -> ".join(
            f"{span['name']}({span['duration_ms']:.2f}ms)" for span in trace["spans"]
        )
        print(
            f"  [{entry['act'][:5]}] trace_id={res['trace_id']} | "
            f"total={trace['total_duration_ms']:.2f}ms"
        )
        print(f"          spans: {span_summary}")
        print(
            f"          rerank: Top-4 coarse={res['coarse_chunk_ids'][:4]} "
            f"=> selected={res['selected_chunk_ids']}"
        )

    # Sanity assertions summary for demo viewers
    act2_res = acts[1]["result"]
    act3_res = acts[2]["result"]
    act4_res = acts[3]["result"]
    alex_ok = (
        len(act2_res["recalled_memories"]) > 0
        and check_alex_preference_format(act2_res["answer"])
    )
    alex_pref_markers = ("一句话结论", "不超过3条要点", "≤3", "回答偏好")
    sam_leaked_pref = any(
        any(marker in str(mem.get("content", "")) for marker in alex_pref_markers)
        for mem in act3_res["recalled_memories"]
    )
    sam_ok = (
        not sam_leaked_pref
        and not check_alex_preference_format(act3_res["answer"])
    )
    refusal_ok = check_refusal(act4_res["evidence_status"], act4_res["answer"])
    print("\nVerification Checks:")
    print(f"  - Alex cross-session preference recalled & formatted: {alex_ok}")
    print(
        f"  - Sam memory isolated (0 Alex prefs leaked, non-Alex style): {sam_ok}"
    )
    print(f"  - Out-of-corpus query safely refused: {refusal_ok}")
    print(f"  - Trace JSON snapshots saved to: {args.trace_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
