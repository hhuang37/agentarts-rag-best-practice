"""Run the 12-question single-variable Rerank A/B evaluation (off vs on) and export artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from agentarts_rag.config import Settings, get_settings
from agentarts_rag.eval.exporter import (
    export_eval_run,
    format_contexts_for_eval,
    load_golden_dataset,
    make_run_directory,
)
from agentarts_rag.eval.metrics import (
    check_alex_preference_format,
    check_citation_format,
    check_refusal,
    compute_hit_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
)
from agentarts_rag.graph.workflow import RagWorkflow
from agentarts_rag.llm.client import (
    BaseLLMClient,
    DeterministicMockLLMClient,
    OpenAICompatibleLLMClient,
)
from agentarts_rag.memory.base import InMemoryMockMemoryClient, seed_alex_preferences
from agentarts_rag.memory.factory import build_memory_client
from agentarts_rag.observability.tracing import (
    build_trace_recorder,
    is_agentarts_otel_probe_active,
)
from agentarts_rag.retrieval.factory import build_reranker, build_retriever
from agentarts_rag.retrieval.local_hybrid import LocalHybridRetriever


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run 12-question single-variable rerank A/B evaluation "
            "and export AgentArts dataset."
        )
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
        help=(
            "Override embedding backend "
            "(defaults to `offline` in offline mode, else EMBEDDING_BACKEND)."
        ),
    )
    parser.add_argument(
        "--reranker",
        choices=("local_bge", "local_lexical", "api", "off"),
        default=None,
        help=(
            "Override reranker for the `rerank_on` arm "
            "(defaults to `local_lexical` offline, else RERANK_MODE/local_bge)."
        ),
    )
    parser.add_argument(
        "--memory",
        choices=("mock", "agentarts"),
        default=None,
        help="Override memory backend (defaults to `mock` in offline mode, else MEMORY_BACKEND).",
    )
    parser.add_argument(
        "--enable-otel",
        action="store_true",
        default=False,
        help="Force-enable OpenTelemetry OTLP export (in live mode when OTLP endpoint is set).",
    )
    parser.add_argument(
        "--golden-path",
        type=Path,
        default=None,
        help="Path to golden_12.jsonl (defaults to settings.golden_eval_path).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Explicit output directory (defaults to evals/runs/<timestamp>/).",
    )
    parser.add_argument("--top-k", type=int, default=12, help="Coarse retrieval Top-K.")
    parser.add_argument("--top-n", type=int, default=4, help="Final selected Top-N.")
    return parser.parse_args(argv)


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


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
    if settings.rerank_mode in {"local_bge", "api"}:
        return settings.rerank_mode
    return "local_bge"


def run_ab_evaluation(
    *,
    settings: Settings,
    mode: str = "offline",
    embedder_backend: str | None = None,
    reranker_mode: str | None = None,
    memory_backend: str | None = None,
    enable_otel: bool = False,
    golden_path: Path | None = None,
    output_dir: Path | None = None,
    coarse_top_k: int = 12,
    final_top_n: int = 4,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Execute fixed-candidate single-variable A/B evaluation (`rerank_off` vs `rerank_on`)."""
    offline = mode == "offline"
    dataset_path = golden_path or settings.golden_eval_path
    questions = load_golden_dataset(dataset_path)

    effective_rerank_mode = _resolve_rerank_mode(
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
        rerank_mode=effective_rerank_mode,
    )
    llm_client = _build_llm(settings, offline=offline)
    memory_client = build_memory_client(
        settings,
        mode=mode,
        memory_backend=memory_backend,
    )
    if isinstance(memory_client, InMemoryMockMemoryClient):
        seed_alex_preferences(
            memory_client,
            actor_id="researcher_alex",
            session_id="eval_seed_alex",
        )

    run_dir = output_dir or make_run_directory(Path("evals/runs"))
    if offline:
        use_otel: bool | None = False
    elif is_agentarts_otel_probe_active():
        use_otel = None
    else:
        use_otel = (
            (enable_otel or settings.enable_otel)
            and bool(settings.otel_exporter_otlp_endpoint.strip())
        )
    trace_recorder = build_trace_recorder(
        settings,
        trace_dir=run_dir / "traces",
        enable_otel=use_otel,
    )

    workflow = RagWorkflow(
        retriever=retriever,
        reranker=reranker,
        memory_client=memory_client,
        llm_client=llm_client,
        trace_recorder=trace_recorder,
        coarse_top_k=coarse_top_k,
        final_top_n=final_top_n,
        enable_query_rewrite=settings.enable_query_rewrite,
    )

    details: list[dict[str, Any]] = []
    dataset_rows: list[dict[str, Any]] = []
    per_variant: dict[str, list[dict[str, Any]]] = {"rerank_off": [], "rerank_on": []}

    try:
        for item in questions:
            qid = item["id"]
            query = item["query"]
            actor_id = item["actor_id"]
            expected_ids: list[str] = list(item.get("expected_chunk_ids", []))
            expected_refusal = bool(item.get("expected_refusal", False))
            reference_output = str(
                item.get("reference_output") or item.get("expected_criteria", "")
            )

            # Fix the exact same coarse Top-K candidates for both A/B arms
            fixed_coarse = retriever.retrieve(query, top_k=coarse_top_k)

            for variant, enable_rerank in (("rerank_off", False), ("rerank_on", True)):
                result = workflow.invoke(
                    query,
                    actor_id=actor_id,
                    session_id=f"eval_{variant}_{qid}",
                    thread_id=f"thread_{variant}_{qid}",
                    enable_rerank=enable_rerank,
                    precomputed_coarse_candidates=fixed_coarse,
                    skip_save_memory=True,
                )

                selected_ids: list[str] = result["selected_chunk_ids"]
                coarse_ids: list[str] = result["coarse_chunk_ids"]
                evidence_status = str(result["evidence_status"])
                answer = str(result["answer"])
                recalled_memories = result["recalled_memories"]

                if not expected_refusal:
                    hit_at_n = compute_hit_at_k(selected_ids, expected_ids, final_top_n)
                    prec_at_n = compute_precision_at_k(selected_ids, expected_ids, final_top_n)
                    rec_at_n = compute_recall_at_k(selected_ids, expected_ids, final_top_n)
                    citation_ok = check_citation_format(answer)
                    refusal_ok = None
                else:
                    hit_at_n = None
                    prec_at_n = None
                    rec_at_n = None
                    citation_ok = None
                    refusal_ok = check_refusal(evidence_status, answer)

                alex_pref_ok = check_alex_preference_format(answer) if qid == "Q08" else None
                sam_isolated_ok = (
                    (len(recalled_memories) == 0 and not check_alex_preference_format(answer))
                    if qid == "Q09"
                    else None
                )

                detail_row = {
                    "id": qid,
                    "variant": variant,
                    "category": item["category"],
                    "actor_id": actor_id,
                    "expected_refusal": expected_refusal,
                    "expected_chunk_ids": expected_ids,
                    "coarse_chunk_ids": coarse_ids,
                    "selected_chunk_ids": selected_ids,
                    "evidence_status": evidence_status,
                    "hit_at_k": hit_at_n,
                    "precision_at_k": prec_at_n,
                    "recall_at_k": rec_at_n,
                    "citation_ok": citation_ok,
                    "refusal_ok": refusal_ok,
                    "recalled_memory_count": len(recalled_memories),
                    "alex_pref_ok": alex_pref_ok,
                    "sam_isolated_ok": sam_isolated_ok,
                    "trace_id": result["trace_id"],
                    "node_timings": result["node_timings"],
                }
                details.append(detail_row)
                per_variant[variant].append(detail_row)

                dataset_rows.append(
                    {
                        "id": qid,
                        "variant": variant,
                        "category": item["category"],
                        "actor_id": actor_id,
                        "input": query,
                        "context": format_contexts_for_eval(result["selected_contexts"]),
                        "reference_output": reference_output,
                        "actual_output": answer,
                        "retrieved_chunk_ids": selected_ids,
                        "expected_chunk_ids": expected_ids,
                        "evidence_status": evidence_status,
                        "trace_id": result["trace_id"],
                    }
                )
    finally:
        trace_recorder.shutdown()
        if isinstance(retriever, LocalHybridRetriever):
            retriever.close()

    def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        answerable = [r for r in rows if not r["expected_refusal"]]
        refusals = [r for r in rows if r["expected_refusal"]]
        q08 = next((r for r in rows if r["id"] == "Q08"), None)
        q09 = next((r for r in rows if r["id"] == "Q09"), None)

        return {
            "question_count": len(rows),
            "answerable_count": len(answerable),
            "refusal_count": len(refusals),
            f"hit_at_{final_top_n}": _mean([float(r["hit_at_k"]) for r in answerable]),
            f"precision_at_{final_top_n}": _mean([float(r["precision_at_k"]) for r in answerable]),
            f"recall_at_{final_top_n}": _mean([float(r["recall_at_k"]) for r in answerable]),
            "citation_format_rate": _mean(
                [1.0 if r["citation_ok"] else 0.0 for r in answerable]
            ),
            "refusal_accuracy": _mean(
                [1.0 if r["refusal_ok"] else 0.0 for r in refusals]
            ),
            "alex_memory_recalled": bool(q08 and q08["recalled_memory_count"] > 0),
            "alex_preference_format_ok": bool(q08 and q08["alex_pref_ok"]),
            "sam_memory_empty": bool(q09 and q09["recalled_memory_count"] == 0),
            "sam_isolation_ok": bool(q09 and q09["sam_isolated_ok"]),
        }

    off_agg = _aggregate(per_variant["rerank_off"])
    on_agg = _aggregate(per_variant["rerank_on"])
    summary = {
        "mode": mode,
        "retriever_backend": settings.retriever_backend,
        "embedder_class": type(retriever.embedder).__name__
        if isinstance(retriever, LocalHybridRetriever)
        else "remote",
        "reranker_class": type(reranker).__name__,
        "memory_class": type(memory_client).__name__,
        "otel_enabled": trace_recorder.otel_enabled,
        "coarse_top_k": coarse_top_k,
        "final_top_n": final_top_n,
        "variants": {
            "rerank_off": off_agg,
            "rerank_on": on_agg,
        },
        "delta_on_minus_off": {
            f"hit_at_{final_top_n}": round(
                on_agg[f"hit_at_{final_top_n}"] - off_agg[f"hit_at_{final_top_n}"], 4
            ),
            f"precision_at_{final_top_n}": round(
                on_agg[f"precision_at_{final_top_n}"] - off_agg[f"precision_at_{final_top_n}"], 4
            ),
            f"recall_at_{final_top_n}": round(
                on_agg[f"recall_at_{final_top_n}"] - off_agg[f"recall_at_{final_top_n}"], 4
            ),
        },
    }

    paths = export_eval_run(
        run_dir,
        summary=summary,
        details=details,
        dataset_rows=dataset_rows,
    )
    return summary, paths


def _print_report(summary: dict[str, Any], paths: dict[str, Path]) -> None:
    top_n = summary["final_top_n"]
    off = summary["variants"]["rerank_off"]
    on = summary["variants"]["rerank_on"]
    delta = summary["delta_on_minus_off"]

    print(f"\n=== 12-Question Single-Variable Rerank A/B Evaluation ({summary['mode']}) ===")
    print(
        f"Retriever: {summary['retriever_backend']} ({summary['embedder_class']}) | "
        f"Reranker: {summary['reranker_class']} | "
        f"Memory: {summary['memory_class']} | "
        f"OTel: {summary['otel_enabled']} | "
        f"Top-{summary['coarse_top_k']} -> Top-{top_n}\n"
    )
    print(f"{'Metric':<28} | {'Rerank OFF':>12} | {'Rerank ON':>12} | {'Delta':>10}")
    print("-" * 72)
    print(
        f"{f'Hit@{top_n} (Q01-Q09)':<28} | {off[f'hit_at_{top_n}']:>12.4f} | "
        f"{on[f'hit_at_{top_n}']:>12.4f} | {delta[f'hit_at_{top_n}']:>+10.4f}"
    )
    print(
        f"{f'Precision@{top_n} (Q01-Q09)':<28} | {off[f'precision_at_{top_n}']:>12.4f} | "
        f"{on[f'precision_at_{top_n}']:>12.4f} | {delta[f'precision_at_{top_n}']:>+10.4f}"
    )
    print(
        f"{f'Recall@{top_n} (Q01-Q09)':<28} | {off[f'recall_at_{top_n}']:>12.4f} | "
        f"{on[f'recall_at_{top_n}']:>12.4f} | {delta[f'recall_at_{top_n}']:>+10.4f}"
    )
    print(
        f"{'Citation Format Rate':<28} | {off['citation_format_rate']:>12.4f} | "
        f"{on['citation_format_rate']:>12.4f} | {'-':>10}"
    )
    print(
        f"{'Refusal Accuracy (Q10-Q12)':<28} | {off['refusal_accuracy']:>12.4f} | "
        f"{on['refusal_accuracy']:>12.4f} | {'-':>10}"
    )
    print(
        f"{'Alex Preference OK (Q08)':<28} | {str(off['alex_preference_format_ok']):>12} | "
        f"{str(on['alex_preference_format_ok']):>12} | {'-':>10}"
    )
    print(
        f"{'Sam Isolation OK (Q09)':<28} | {str(off['sam_isolation_ok']):>12} | "
        f"{str(on['sam_isolation_ok']):>12} | {'-':>10}"
    )
    print("\nExported artifacts:")
    for label, path in paths.items():
        print(f"  - {label}: {path}")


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

    summary, paths = run_ab_evaluation(
        settings=cfg,
        mode=args.mode,
        embedder_backend=args.embedder,
        reranker_mode=args.reranker,
        memory_backend=args.memory,
        enable_otel=args.enable_otel,
        golden_path=args.golden_path,
        output_dir=args.output_dir,
        coarse_top_k=args.top_k,
        final_top_n=args.top_n,
    )
    _print_report(summary, paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
