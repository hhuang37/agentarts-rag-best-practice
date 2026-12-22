[English](README.md) · [简体中文](README.zh-CN.md)

<p align="center">
  <img src="https://raw.githubusercontent.com/hhuang37/agentarts-rag-best-practice/main/assets/readme/hero.svg?v=10d7f28" width="100%" alt="AgentArts RAG — a reproducible 7-node LangGraph RAG pipeline with 1-to-1 citation, evidence gating, memory isolation, and a one-line local/cloud switch">
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C">
  <img alt="Huawei Cloud AgentArts" src="https://img.shields.io/badge/Cloud-Huawei%20Cloud%20AgentArts-C8102E">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-0F4C81">
</p>

**AgentArts RAG** is a reproducible reference implementation of a production-shaped RAG system, built on four classic AI papers (*Attention Is All You Need* 2017, *RAG* 2020, *LoRA* 2021, *ReAct* 2022) and orchestrated by an explicit **LangGraph 7-node state graph**. Every answer carries numbered citations back to the exact paper slice, an online evidence gate refuses questions the corpus cannot answer, long-term memory is isolated per user, and the whole retrieval stack switches between a **zero-cost local backend** and **Huawei Cloud AgentArts** with one line in `.env`.

## Demo video (7 min 26 s)

A Chinese-language walkthrough of the project: the four-paper corpus, the 7-node LangGraph state graph, 1-to-1 citation tracing, the online evidence gate, per-user memory isolation, and the one-line local ↔ cloud switch. Click the poster to play it inline on the project's GitHub Pages demo page.

<p align="center">
  <a href="https://hhuang37.github.io/agentarts-rag-best-practice/demo.html">
    <img src="./assets/demo/demo-poster.png" width="100%" alt="Demo video poster — the AgentArts RAG demo UI with the Alex / Sam memory-isolation comparison; click to play the 7-minute walkthrough inline">
  </a>
</p>

<p align="center">
  <a href="https://hhuang37.github.io/agentarts-rag-best-practice/demo.html">▶ Watch the explainer demo (7 min 26 s, plays inline)</a>
</p>

## Real proof

This repo ships the project's **final default demo UI** (`frontend_poc/` — a pure-stdlib BFF plus one static page, no Node, no build step): a collapsible, resizable left sidebar, a center chat area, and a toggleable right **Inspector** drawer with **Citations** and **Memory & Trace** tabs (plus an evaluation overview). The top bar carries only the title, sidebar toggle, language switch and Inspector button; model / reasoning-effort selection and connection details live in the collapsed **Demo Settings** at the lower left of the composer. Both screenshots below were captured from the final UI on local port **8001** in offline demo mode, with zero cloud cost and deterministic responses.

**1-to-1 citation tracing.** Blue `[Paper, p.X]` badges in the answer map to evidence cards in the right panel — click one and the matching slice highlights, with page, section, and relevance score. Cross-session memory (3 recalled preferences) shapes the answer format:

<p align="center">
  <img src="./assets/readme/demo-citations.png" width="100%" alt="Final 8001 demo UI, Act 2 cross-paper comparison: the answer cites [RAG, p.10] and [LoRA, p.1], and the open right-side Inspector shows the highlighted evidence card with page and section">
</p>

**Strict multi-user memory isolation.** Alex and Sam ask the *same* question in a paired side-by-side view. Alex gets 3 recalled preferences from AgentArts Memory; Sam, the 0-memory control, gets a neutral answer that never inherits Alex's format:

<p align="center">
  <img src="./assets/readme/demo-memory-isolation.png" width="100%" alt="Final 8001 demo UI: Alex vs Sam side-by-side compare on the same question, Alex shows memory_hits 3 with preference injection and Sam memory_hits 0 with strict isolation; the right Inspector is on the Memory & Trace tab">
</p>

## Architecture

<p align="center">
  <img src="./assets/readme/architecture.svg" width="100%" alt="Architecture: final default demo UI (collapsible sidebar, center chat area, right-side Inspector) with a zero-dependency BFF, an AgentArts Runtime running the LangGraph 7-node state graph, and pluggable backends for retrieval, memory, LLM, observability and evaluation">
</p>

The corpus is the four papers below, chunked into 188 deterministic slices (`data/processed/chunks.jsonl`) with stable `chunk_id` and page numbers, so offline evaluation is exactly reproducible:

| Paper | arXiv | Slices | Role in the demo |
| --- | --- | ---: | --- |
| Attention Is All You Need (2017) | [1706.03762](https://arxiv.org/abs/1706.03762) | 27 | Transformer foundations; single-doc warm-up |
| RAG (2020) | [2005.11401](https://arxiv.org/abs/2005.11401) | 42 | External, updatable, attributable knowledge |
| LoRA (2021) | [2106.09685](https://arxiv.org/abs/2106.09685) | 51 | Low-cost customization — the classic "RAG vs fine-tuning" contrast |
| ReAct (2022) | [2210.03629](https://arxiv.org/abs/2210.03629) | 68 | Reasoning + acting, bridging to agentic RAG |

## Quick start (zero cloud cost)

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

**1. Install dependencies**

```bash
uv sync
```

**2. Run the five-act offline demo**

```bash
uv run python scripts/run_demo.py --mode offline
```

This plays the scripted story end-to-end: cross-session memory recall, cross-paper RAG vs LoRA comparison, Sam's isolation control, an out-of-corpus question that trips the evidence gate, and a trace ID for every turn — all offline, no keys, no network.

**3. Open the final default demo UI (port 8001)**

```bash
PORT=8001 uv run python frontend_poc/server.py
```

Then open <http://127.0.0.1:8001>. This is the project's final default demo layout and the local main preview port; leave the mode on **Offline Demo** (under **Demo Settings**, lower left of the composer) to explore the five acts with zero cloud cost, or wire a real backend later. Port **8000** remains the old-version backup and the FunctionGraph-compatible default: `server.py` still defaults to 8000, and the ECS / FunctionGraph scripts are unchanged. On Windows PowerShell, set the port first with `$env:PORT=8001`.

**Switch to Huawei Cloud AgentArts (optional).** Copy `.env.example` to `.env`, fill in your credentials, and flip one line — the LangGraph code does not change:

```env
RETRIEVER_BACKEND=agentarts_kb   # was: local
```

## Core capabilities

- **One-line local ↔ cloud switch.** The same `BaseRetriever` interface fronts two backends: a local hybrid stack (Qdrant Local + BM25 + RRF fusion + cross-lingual BGE ONNX embedding and reranking, zero cloud cost) and the AgentArts knowledge-base workflow with built-in rerank. `RETRIEVER_BACKEND=local | agentarts_kb` decides.
- **1-to-1 citation tracing and evidence gating.** Each answer cites `[Paper, p.X]` / `[Paper, KB #N]` badges mapped to retrieved slices; a `used_in_answer` flag marks exactly which evidence shaped the response. The `grade_evidence` node is an online LLM judge: when evidence is insufficient, the graph routes to `safe_refuse` instead of hallucinating — on the 12-question benchmark, all 3 out-of-corpus questions were refused.
- **Cross-session memory with per-user isolation.** AgentArts Memory recalls preferences by stable `actor_id` across sessions; the paired Alex/Sam control shows 3 recalled preferences for Alex and a clean 0-memory answer for Sam on the identical question.
- **End-to-end observability and a 5-dimension evaluation loop.** The Huawei Cloud AgentArts OTel probe merges auto-instrumentation with all 7 LangGraph node spans under one `trace_id`; the offline evaluation exports real contexts and trace IDs, scoring 5 dimensions (composite 0.83 on the 12-question set). A single-variable rerank A/B on the same set measured Precision@4 0.50 → 0.61 and Recall@4 0.59 → 0.73 with Hit@4 at 100%.
- **Lightweight hosting.** The Runtime ships as a ~105 MB `linux/arm64` image (no local ONNX weights inside), and the frontend deploys to Huawei Cloud ECS as three static files via the bundled script.

## Documentation

- [System architecture](docs/architecture.md) — full design of the graph, retrievers, and backends
- [Project overview](docs/project-overview.md) — story, phases, and evaluation plan
- [Runtime deployment](docs/runtime-deployment.md) — building and hosting the ARM64 image on AgentArts Runtime
- [grade_evidence design](docs/grade-evidence-design.md) — why the gate is an LLM judge, not a score threshold
- [Memory pitfalls & v0.1.7 bugfix postmortem](docs/bugfix-memory-pitfalls.md) — four production pitfalls in long-term memory strategy config, refusal pollution, cross-lingual recall, and bilingual telemetry
- [Frontend & BFF](frontend_poc/README.md) — the final default demo UI, its API contract, and FunctionGraph packaging
- [ECS deployment](frontend_poc/deploy_ecs/README.md) — one-script hosting of the demo UI

## License

Released under the [MIT License](LICENSE).
