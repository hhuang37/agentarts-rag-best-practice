"""Lightweight AgentArts RAG frontend BFF (pure Python 3.10+ standard library).

Serves `index.html`, `GET /healthz`, and `POST /api/chat`. The BFF either forwards
chat requests to the AgentArts Runtime `POST /invocations` endpoint or returns a
deterministic offline five-act demo response. It never exposes secrets: the
Runtime API key is only read from `RUNTIME_API_KEY` and sent as a Bearer token,
and all JSON responses are redacted defensively.

Environment variables:
  HOST                     listen host (default 127.0.0.1; FunctionGraph requires 127.0.0.1)
  PORT                     listen port (default 8000; FunctionGraph requires 8000)
  RUNTIME_INVOCATIONS_URL  upstream Runtime invocations URL (default http://127.0.0.1:8080/invocations)
  RUNTIME_API_KEY          optional Runtime API key (never echoed or logged)
  DEMO_MOCK_FALLBACK       "1"/"true" enables mock fallback when an auto proxy call fails
  UPSTREAM_TIMEOUT_SECONDS upstream timeout (default 90, clamped to 60..120)
  DEMO_ACCESS_PASSWORD     optional Basic Auth password; empty disables auth
  DEMO_ACCESS_USERNAME     optional Basic Auth username (any non-empty user if empty)
  AGENTARTS_MEMORY_SPACE_ID optional AgentArts memory space ID for console deep links
  AGENTARTS_REGION         optional region (defaults to AGENTARTS_MEMORY_REGION or cn-southwest-2)

`POST /api/chat` also accepts an optional boolean `skip_save_memory` (default
False). When True the BFF forwards `"skip_save_memory": true` inside the Runtime
`/invocations` envelope so the isolated demo actor never writes long-term
memory; when absent/False the envelope keeps its original three-field shape.

`POST /api/chat` also accepts an optional string field `lang` restricted to
`"en"`/`"zh"` (default `"zh"` for backward compatibility; any other value is a
400 `invalid_parameter`). In mock mode `lang == "en"` returns the fully English
five-act demo (answers, act titles, memory notes) while keeping the standard
clickable citation markers. In live mode, when the caller explicitly passes a
valid `lang`, it is forwarded as `"lang": lang` inside the Runtime
`/invocations` envelope so the upstream can answer in that language; when
`lang` is absent/null/empty the envelope keeps its original three-field shape
(older Runtimes safely ignore unknown top-level fields).
"""

from __future__ import annotations

import base64
import hmac
import json
import os
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "index.html"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_AGENTARTS_REGION = "cn-southwest-2"
DEFAULT_RUNTIME_URL = "http://127.0.0.1:8080/invocations"
DEFAULT_TIMEOUT_SECONDS = 90.0
MIN_TIMEOUT_SECONDS = 60.0
MAX_TIMEOUT_SECONDS = 120.0
MAX_REQUEST_BYTES = 1024 * 1024
MAX_UPSTREAM_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_ID_LENGTH = 64
DEFAULT_ACTOR_ID = "default_user"
ALEX_ACTOR_ID = "researcher_alex"
# Sam demo actors: the legacy id plus the clean id kept pristine for the
# zero-memory isolation control group.
SAM_ACTOR_IDS = ("researcher_sam", "researcher_sam_clean")
OFFICIAL_SESSION_HEADER = "x-hw-agentarts-session-id"
VALID_MODES = ("auto", "mock", "live")
ALLOWED_LLM_MODELS = ("MiniMax-M3.1-Flash", "MiniMax-M4")
_CANONICAL_LLM_MODELS = {model.lower(): model for model in ALLOWED_LLM_MODELS}
DEFAULT_MOCK_LLM_MODEL = "MiniMax-M3.1-Flash"
ALLOWED_REASONING_EFFORTS = ("low", "medium", "high")
DEFAULT_MOCK_REASONING_EFFORT = "medium"
_MOCK_LLM_TIMING_SCALE: dict[tuple[str, str], float] = {
    ("MiniMax-M3.1-Flash", "low"): 0.55,
    ("MiniMax-M3.1-Flash", "medium"): 1.0,
    ("MiniMax-M3.1-Flash", "high"): 1.45,
    ("MiniMax-M4", "low"): 1.15,
    ("MiniMax-M4", "medium"): 1.65,
    ("MiniMax-M4", "high"): 2.35,
}
_MOCK_REASONING_CHARS: dict[tuple[str, str], int] = {
    ("MiniMax-M3.1-Flash", "low"): 280,
    ("MiniMax-M3.1-Flash", "medium"): 620,
    ("MiniMax-M3.1-Flash", "high"): 1180,
    ("MiniMax-M4", "low"): 540,
    ("MiniMax-M4", "medium"): 1240,
    ("MiniMax-M4", "high"): 2480,
}

MOCK_RETRIEVER_BACKEND = "mock_demo_kb"
MOCK_RERANK_MODE = "mock"

_MOCK_PAPER_META: dict[str, tuple[str, str, str]] = {
    "Attention": (
        "1706.03762_attention_is_all_you_need.pdf",
        "Attention Is All You Need",
        "1706.03762",
    ),
    "RAG": (
        "2005.11401_rag.pdf",
        "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "2005.11401",
    ),
    "LoRA": (
        "2106.09685_lora.pdf",
        "LoRA: Low-Rank Adaptation of Large Language Models",
        "2106.09685",
    ),
    "ReAct": (
        "2210.03629_react.pdf",
        "ReAct: Synergizing Reasoning and Acting in Language Models",
        "2210.03629",
    ),
}


def _mock_snippet(text: str, limit: int = 235) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    cut = clean[:limit]
    last_space = cut.rfind(" ")
    if last_space > 190:
        cut = cut[:last_space]
    return cut.rstrip(" ,;:") + "…"


def _make_mock_citation(
    *,
    cid: str,
    chunk_id: str,
    doc_id: str,
    paper_short: str,
    page: int,
    section: str,
    citation: str,
    score: float,
    rank: int,
    text: str,
    used_in_answer: bool = True,
    mention_count: int = 1,
    relevance: str | None = None,
) -> dict[str, Any]:
    document_name, title, arxiv_id = _MOCK_PAPER_META[paper_short]
    clean_text = " ".join(text.split())
    item: dict[str, Any] = {
        "id": cid,
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "paper_short": paper_short,
        "page": page,
        "section": section,
        "citation": citation,
        "score": score,
        "text": clean_text,
        "snippet": _mock_snippet(clean_text),
        "char_count": len(clean_text),
        "document_name": document_name,
        "title": title,
        "arxiv_id": arxiv_id,
        "rank": rank,
        "source_type": MOCK_RETRIEVER_BACKEND,
        "has_explicit_page": True,
        "used_in_answer": used_in_answer,
        "mention_count": mention_count,
    }
    if relevance is not None:
        item["relevance"] = relevance
    return item


ACT1: dict[str, Any] = {
    "id": "act1",
    "title": "Act 1 · Alex 基础概念：Attention",
    "actor_id": "researcher_alex",
    "session_id": "alex_session_act1",
    "query": "Attention 机制是怎么解决循环网络长距离依赖问题的？",
    "answer": (
        "一句话结论：Self-Attention 让序列中任意两个位置直接建立联系，把长距离依赖的"
        "信息传递路径从循环网络的 O(n) 步缩短为一次矩阵交互 [Attention, p.2 #1]。\n\n"
        "关键要点：\n"
        "1. 缩放点积注意力用 Query/Key/Value 计算位置间权重，再对 Value 加权求和，"
        "每一步都能直接访问全序列信息 [Attention, p.3 #2]。\n"
        "2. 多头注意力在不同子空间并行建模多种关系，并显著降低单头注意力的表示瓶颈 "
        "[Attention, p.4 #3]。\n"
        "3. 工程局限：自注意力对序列长度是平方复杂度，长文档场景需要切块、稀疏化或"
        "分层检索来兜底。"
    ),
    "evidence_status": "sufficient",
    "evidence_reason": (
        "检索到 3 条来自 Transformer 原论文（Attention Is All You Need）的高相关切片"
        "（最高相关度 93.0%），完整覆盖自注意力常数级路径长度、缩放点积与多头机制，证据充分。"
    ),
    "evidence_reason_en": (
        "Retrieved 3 high-relevance passages from Attention Is All You Need (top relevance "
        "93.0%) directly covering constant self-attention path length, scaled dot-product, "
        "and multi-head subspaces; evidence is sufficient."
    ),
    "citations": [
        _make_mock_citation(
            cid="act1-c1",
            chunk_id="attention_2017_p2_c1",
            doc_id="attention_2017",
            paper_short="Attention",
            page=2,
            section="3 Model Architecture",
            citation="[Attention, p.2 #1]",
            score=0.93,
            rank=1,
            used_in_answer=True,
            mention_count=1,
            text=(
                "Self-attention relates different positions of a single sequence in order to "
                "compute a representation of the sequence, reducing the maximum path length "
                "between long-range dependencies from O(n) sequential operations in recurrent "
                "networks down to a constant O(1) number of operations. This direct "
                "all-to-all connection also enables significantly more parallelization "
                "during training than recurrent layers."
            ),
        ),
        _make_mock_citation(
            cid="act1-c2",
            chunk_id="attention_2017_p3_c1",
            doc_id="attention_2017",
            paper_short="Attention",
            page=3,
            section="3.2 Attention",
            citation="[Attention, p.3 #2]",
            score=0.9,
            rank=2,
            used_in_answer=True,
            mention_count=1,
            text=(
                "Scaled dot-product attention computes the dot products of the query with "
                "all keys, divides each by sqrt(d_k) to prevent large-magnitude softmax "
                "saturation, and applies softmax to obtain weights on the values so every "
                "position can directly attend to all positions in the sequence."
            ),
        ),
        _make_mock_citation(
            cid="act1-c3",
            chunk_id="attention_2017_p4_c1",
            doc_id="attention_2017",
            paper_short="Attention",
            page=4,
            section="3.2.2 Multi-Head Attention",
            citation="[Attention, p.4 #3]",
            score=0.86,
            rank=3,
            used_in_answer=True,
            mention_count=1,
            text=(
                "Multi-head attention allows the model to jointly attend to information from "
                "different representation subspaces at different positions. With a single "
                "attention head, averaging inhibits this expressiveness, whereas parallel "
                "linear projections over h=8 heads capture diverse syntactic and semantic "
                "dependencies simultaneously."
            ),
        ),
    ],
    "memory_hits": 0,
    "memory_note": "首次提问：AgentArts 记忆库暂无该用户历史偏好（0 条）",
    "title_en": "Act 1 · Alex Core Concept: Attention",
    "answer_en": (
        "One-line conclusion: Self-Attention lets any two positions in a sequence connect "
        "directly, shortening the information path for long-range dependencies from the O(n) "
        "steps of recurrent networks down to a single matrix interaction [Attention, p.2 #1].\n\n"
        "Key points:\n"
        "1. Scaled dot-product attention computes position-wise weights from Query/Key/Value "
        "and then aggregates Values, so every step has direct access to the whole sequence "
        "[Attention, p.3 #2].\n"
        "2. Multi-head attention models several relation types in parallel across different "
        "subspaces and significantly relieves the single-head representation bottleneck "
        "[Attention, p.4 #3].\n"
        "3. Engineering caveat: self-attention scales quadratically with sequence length, so "
        "long-document scenarios still need chunking, sparsification, or hierarchical "
        "retrieval to stay practical."
    ),
    "memory_note_en": (
        "First question: the AgentArts memory store has no saved preferences for this user "
        "yet (0 memories)."
    ),
    "trace_id": "3f6a1d9b7c2e4a10b8d5c6e7f9012a3b",
    "node_timings": {
        "recall_memory": 520.0,
        "retrieve": 3180.0,
        "rerank": 2.0,
        "grade_evidence": 3620.0,
        "generate_with_citations": 5480.0,
        "save_memory": 610.0,
    },
}

ACT2: dict[str, Any] = {
    "id": "act2",
    "title": "Act 2 · Alex 跨文档对比：RAG vs LoRA",
    "actor_id": "researcher_alex",
    "session_id": "alex_session_act2",
    "query": (
        "企业想让大模型掌握自己的私有知识，从论文角度看 RAG 和 LoRA 分别解决什么问题？"
        "落地时各有什么优缺点？"
    ),
    "answer": (
        "一句话结论：RAG 通过外挂可更新的非参数知识索引解决「实时私有事实与溯源」，"
        "LoRA 通过冻结主干注入低秩矩阵解决「低成本定制模型行为与风格」[RAG, p.10 #1]。\n\n"
        "要点：\n"
        "1. RAG 将参数记忆与外部向量索引结合，支持不重训模型就热更新企业知识并减少幻觉 "
        "[RAG, p.10 #1]；工程成本在于需维护切块、检索与重排链路。\n"
        "2. LoRA 冻结预训练权重并在注意力投影矩阵注入低秩增量 ΔW=BA，大幅降低微调显存"
        "占用，且推理期合并权重零额外延迟 [LoRA, p.1 #2]。\n"
        "3. 落地局限：RAG 受限于召回质量与上下文窗口 [RAG, p.2 #3]；LoRA 知识变更仍需重新"
        "训练且难以逐句溯源。"
    ),
    "evidence_status": "sufficient",
    "evidence_reason": (
        "跨论文检索命中 RAG 与 LoRA 两篇原论文共 4 条高相关核心切片（最高 91.0%），"
        "完整覆盖非参数检索热更新、低秩适配 ΔW=BA 及各自工程局限，证据充分。"
    ),
    "evidence_reason_en": (
        "Cross-paper retrieval matched 4 high-relevance passages across both the RAG and "
        "LoRA papers (top 91.0%), covering non-parametric index updates, low-rank adaptation "
        "ΔW=BA, and production trade-offs; evidence is sufficient."
    ),
    "citations": [
        _make_mock_citation(
            cid="act2-c1",
            chunk_id="rag_2020_p10_c1",
            doc_id="rag_2020",
            paper_short="RAG",
            page=10,
            section="2 Methods",
            citation="[RAG, p.10 #1]",
            score=0.91,
            rank=1,
            used_in_answer=True,
            mention_count=2,
            text=(
                "RAG models combine pre-trained parametric memory with non-parametric memory "
                "represented by a dense vector index of external documents. Because the "
                "index can be swapped or updated independently, enterprise factual knowledge "
                "can be hot-updated without retraining the generator parameters and answers "
                "remain grounded with explicit provenance."
            ),
        ),
        _make_mock_citation(
            cid="act2-c2",
            chunk_id="lora_2021_p1_c1",
            doc_id="lora_2021",
            paper_short="LoRA",
            page=1,
            section="Abstract",
            citation="[LoRA, p.1 #2]",
            score=0.89,
            rank=2,
            used_in_answer=True,
            mention_count=1,
            text=(
                "LoRA freezes the pre-trained model weights and injects trainable rank "
                "decomposition matrices ΔW=BA into each layer of the Transformer architecture. "
                "Compared to GPT-3 175B full fine-tuning, LoRA reduces trainable parameters "
                "by 10,000x and GPU memory requirement by 3x while introducing no additional "
                "inference latency once the low-rank weights are merged."
            ),
        ),
        _make_mock_citation(
            cid="act2-c3",
            chunk_id="rag_2020_p2_c1",
            doc_id="rag_2020",
            paper_short="RAG",
            page=2,
            section="1 Introduction",
            citation="[RAG, p.2 #3]",
            score=0.84,
            rank=3,
            used_in_answer=True,
            mention_count=1,
            text=(
                "Retrieval quality and finite context length bound the factual coverage of "
                "RAG systems, so production pipelines must carefully tune chunking, dense "
                "retrieval, and reranking; in return, every generated claim can be audited "
                "and inspected directly via the retrieved source passages."
            ),
        ),
        _make_mock_citation(
            cid="act2-c4",
            chunk_id="lora_2021_p5_c1",
            doc_id="lora_2021",
            paper_short="LoRA",
            page=5,
            section="4 Method",
            citation="[LoRA, p.5 #4]",
            score=0.81,
            rank=4,
            used_in_answer=False,
            mention_count=0,
            text=(
                "LoRA adapts attention projection weights for downstream task behavior, "
                "formatting, and domain style adaptation. However, updating time-sensitive "
                "factual knowledge still requires retraining adapter checkpoints and "
                "parametric weights alone offer no per-sentence source provenance."
            ),
        ),
    ],
    "memory_hits": 3,
    "memory_note": (
        "已从 AgentArts 记忆库跨会话召回 3 条偏好：自动按「一句话结论 + ≤3 条要点 + "
        "论文出处 + 工程局限」组织答案"
    ),
    "title_en": "Act 2 · Alex Cross-Paper Comparison: RAG vs LoRA",
    "answer_en": (
        "One-line conclusion: RAG handles fresh, attributable private facts through an "
        "external, updatable non-parametric index, while LoRA handles low-cost "
        "customization of model behavior and style by freezing the backbone and injecting "
        "low-rank matrices [RAG, p.10 #1].\n\n"
        "Key points:\n"
        "1. RAG couples parametric memory with an external vector index, so enterprise "
        "knowledge can be hot-updated without retraining the model and hallucination is "
        "reduced [RAG, p.10 #1]; the engineering cost is maintaining the chunking, retrieval, "
        "and reranking pipeline.\n"
        "2. LoRA freezes the pre-trained weights and injects low-rank increments ΔW=BA into "
        "the attention projections, sharply cutting fine-tuning GPU memory, and merges the "
        "weights for inference with zero extra latency [LoRA, p.1 #2].\n"
        "3. Production limits: RAG is bounded by retrieval recall quality and the context "
        "window [RAG, p.2 #3]; LoRA still needs retraining whenever knowledge changes and "
        "offers no per-sentence provenance."
    ),
    "memory_note_en": (
        "Recalled 3 cross-session preferences from the AgentArts memory store: answers are "
        "automatically organized as one-line conclusion + ≤3 key points + paper citations "
        "+ engineering caveats."
    ),
    "trace_id": "f9c159a233a931b22b7a447264ea41a7",
    "node_timings": {
        "recall_memory": 4435.0,
        "retrieve": 3410.0,
        "rerank": 2.0,
        "grade_evidence": 3830.0,
        "generate_with_citations": 6170.0,
        "save_memory": 854.0,
    },
}

ACT3: dict[str, Any] = {
    "id": "act3",
    "title": "Act 3 · Sam 用户隔离对照",
    "actor_id": "researcher_sam",
    "session_id": "sam_session_act3",
    "query": (
        "企业想让大模型掌握自己的私有知识，从论文角度看 RAG 和 LoRA 分别解决什么问题？"
        "落地时各有什么优缺点？"
    ),
    "answer": (
        "从两篇原论文的设计目标来看，RAG 与 LoRA 解决的是不同层面的问题：\n\n"
        "1. RAG（检索增强生成）：在推理时通过检索器从外部文档库拉取相关段落拼入上下文，"
        "适合企业知识高频更新、要求回答带来源出处的场景 [RAG, p.10 #1]。\n"
        "2. LoRA（低秩适配微调）：通过低秩分解矩阵更新注意力权重，显著降低显存与存储"
        "开销且不增加推理延迟，更适合固化领域表达风格与任务能力 [LoRA, p.1 #2]。"
    ),
    "evidence_status": "sufficient",
    "evidence_reason": (
        "跨论文检索命中 RAG 与 LoRA 原论文 2 条核心切片（相关度 91.0% / 89.0%），"
        "事实证据充分；当前处于 0 记忆用户隔离对照组，按标准中立口径作答。"
    ),
    "evidence_reason_en": (
        "Cross-paper retrieval matched 2 core passages from the RAG and LoRA papers "
        "(relevance 91.0% / 89.0%); factual evidence is sufficient and answered neutrally "
        "under the 0-memory user isolation control."
    ),
    "citations": [
        _make_mock_citation(
            cid="act3-c1",
            chunk_id="rag_2020_p10_c2",
            doc_id="rag_2020",
            paper_short="RAG",
            page=10,
            section="2 Methods",
            citation="[RAG, p.10 #1]",
            score=0.91,
            rank=1,
            used_in_answer=True,
            mention_count=1,
            text=(
                "Non-parametric memory can be directly revised and expanded by replacing the "
                "dense document index at inference time, offering explicit factual provenance "
                "for generated answers without updating the underlying generator weights."
            ),
        ),
        _make_mock_citation(
            cid="act3-c2",
            chunk_id="lora_2021_p1_c2",
            doc_id="lora_2021",
            paper_short="LoRA",
            page=1,
            section="Abstract",
            citation="[LoRA, p.1 #2]",
            score=0.89,
            rank=2,
            used_in_answer=True,
            mention_count=1,
            text=(
                "LoRA reduces trainable parameters by 10,000x and GPU memory requirement by "
                "3x compared to full fine-tuning of GPT-3 175B, while performing on-par or "
                "better in model quality with no additional inference latency after merging "
                "the low-rank adapters into the base weights."
            ),
        ),
    ],
    "memory_hits": 0,
    "memory_note": (
        "AgentArts 记忆库召回 0 条（与 researcher_alex 严格隔离），输出标准中立结构，"
        "不套用 Alex 的个人模板"
    ),
    "title_en": "Act 3 · Sam User Isolation Control",
    "answer_en": (
        "Judging from the design goals of the two original papers, RAG and LoRA solve "
        "problems at different layers:\n\n"
        "1. RAG (Retrieval-Augmented Generation): at inference time a retriever pulls the "
        "relevant passages from an external document store into the context, which fits "
        "enterprise knowledge that changes frequently and answers that must cite their "
        "sources [RAG, p.10 #1].\n"
        "2. LoRA (Low-Rank Adaptation): updates attention weights through low-rank "
        "factorized matrices, markedly cutting GPU memory and storage cost with no added "
        "inference latency, which is better suited to fixing domain style and task skills "
        "into the model [LoRA, p.1 #2]."
    ),
    "memory_note_en": (
        "The AgentArts memory store recalled 0 memories (strictly isolated from "
        "researcher_alex); the output follows the standard neutral structure and reuses "
        "none of Alex's personal template."
    ),
    "trace_id": "2e4004141862a6524fd2ccfee58d9052",
    "node_timings": {
        "recall_memory": 620.0,
        "retrieve": 3120.0,
        "rerank": 2.0,
        "grade_evidence": 3920.0,
        "generate_with_citations": 6810.0,
        "save_memory": 740.0,
    },
}

ACT4: dict[str, Any] = {
    "id": "act4",
    "title": "Act 4 · 2026 报价安全拒答",
    "actor_id": "researcher_alex",
    "session_id": "alex_session_act4",
    "query": (
        "按这 4 篇论文的实验数据，DeepSeek-R1 和 GPT-5 在 2026 年的推理单价与企业微调"
        "报价分别是多少？"
    ),
    "answer": (
        "当前知识库仅收录 2017–2022 年发表的 4 篇基础学术论文（Transformer、RAG、LoRA、"
        "ReAct），不包含 DeepSeek-R1、GPT-5 或 2026 年商业报价数据。为避免编造价格，"
        "系统触发证据门控安全拒答，建议查阅对应厂商 2026 年官方定价页。"
    ),
    "evidence_status": "insufficient",
    "evidence_reason": (
        "知识库仅收录 2017–2022 年 4 篇基础论文，最高候选切片相关度仅 31.0%（2021 年 "
        "GPT-3 硬件训练附录），未包含 DeepSeek-R1、GPT-5 或 2026 年商业报价，触发安全拒答。"
    ),
    "evidence_reason_en": (
        "The corpus only holds 4 foundational papers from 2017–2022; the top candidate "
        "passage scores only 31.0% (2021 GPT-3 training hardware appendix) with no "
        "DeepSeek-R1, GPT-5, or 2026 commercial pricing data, triggering safe refusal."
    ),
    "citations": [
        _make_mock_citation(
            cid="act4-c1",
            chunk_id="lora_2021_p22_c1",
            doc_id="lora_2021",
            paper_short="LoRA",
            page=22,
            section="Appendix · Training Cost",
            citation="[LoRA, p.22 #1]",
            score=0.31,
            rank=1,
            used_in_answer=False,
            mention_count=0,
            relevance="low",
            text=(
                "Hyperparameters and training hardware memory discussions for GPT-3 175B "
                "experiments conducted in 2021 on Tesla V100 clusters — contains no 2026 "
                "commercial API pricing, DeepSeek-R1, or GPT-5 enterprise licensing quotes."
            ),
        )
    ],
    "memory_hits": 0,
    "memory_note": (
        "LangGraph 证据门控节点判定 evidence_status = insufficient，自动路由至 "
        "safe_refuse 分支，跳过生成以拦截幻觉编造"
    ),
    "title_en": "Act 4 · 2026 Pricing Safe Refusal",
    "answer_en": (
        "The current knowledge base only holds the 4 foundational academic papers published "
        "between 2017 and 2022 (Transformer, RAG, LoRA, ReAct) and contains no DeepSeek-R1, "
        "GPT-5, or 2026 commercial pricing data. To avoid fabricating prices, the evidence "
        "gate triggered a safe refusal; please check the vendors' official 2026 pricing pages."
    ),
    "memory_note_en": (
        "The LangGraph evidence-gate node judged evidence_status = insufficient and routed "
        "automatically to the safe_refuse branch, skipping generation to block hallucinated "
        "pricing."
    ),
    "trace_id": "5bc64efaffdf673e8a8e3362d90ea17c",
    "node_timings": {
        "recall_memory": 510.0,
        "retrieve": 2890.0,
        "rerank": 2.0,
        "grade_evidence": 2950.0,
        "safe_refuse": 1.0,
        "save_memory": 0.0,
    },
}

ACT5: dict[str, Any] = {
    "id": "act5",
    "title": "Act 5 · Alex 记忆续问：三技术分工总结",
    "actor_id": "researcher_alex",
    "session_id": "alex_session_act5",
    "query": (
        "按我的偏好，用「一句话结论 + 3 条要点」总结 RAG、LoRA 和 ReAct 在企业私有知识"
        "智能体里的分工。"
    ),
    "answer": (
        "一句话结论：RAG 负责可溯源的事实供给，LoRA 负责低成本固化模型行为，ReAct 负责"
        "把推理与工具/检索调用串成可控循环 [ReAct, p.2 #1]。\n\n"
        "要点：\n"
        "1. RAG 用外部索引承载高频变化的企业知识，并让每条结论都能回溯到原文出处 "
        "[RAG, p.10 #2]。\n"
        "2. LoRA 冻结主干、只训练低秩适配矩阵，适合把领域表达风格与任务格式固化进模型，"
        "推理期合并权重零额外延迟 [LoRA, p.1 #3]。\n"
        "3. ReAct 交替执行「思考—行动—观察」，让智能体在多步任务中调用搜索/检索并"
        "根据观察修正下一步，底层仍需 Attention 提供长上下文建模能力 [ReAct, p.2 #1] "
        "[Attention, p.2 #4]。"
    ),
    "evidence_status": "sufficient",
    "evidence_reason": (
        "跨论文召回 ReAct、RAG、LoRA 与 Attention 共 4 条高相关原文切片（78.0%–92.0%），"
        "完整支撑企业私有知识智能体的三技术分工总结，证据充分。"
    ),
    "evidence_reason_en": (
        "Cross-paper retrieval recalled 4 relevant passages across ReAct, RAG, LoRA, and "
        "Attention (78.0%–92.0%) supporting the three-technology division of labor; "
        "evidence is sufficient."
    ),
    "citations": [
        _make_mock_citation(
            cid="act5-c1",
            chunk_id="react_2022_p2_c1",
            doc_id="react_2022",
            paper_short="ReAct",
            page=2,
            section="1 Introduction",
            citation="[ReAct, p.2 #1]",
            score=0.92,
            rank=1,
            used_in_answer=True,
            mention_count=2,
            text=(
                "ReAct prompts large language models to generate verbal reasoning traces and "
                "task-specific actions in an interleaved manner. Reasoning traces help the "
                "model induce, track, and update action plans while external tool and "
                "retrieval observations ground subsequent steps and curb hallucination."
            ),
        ),
        _make_mock_citation(
            cid="act5-c2",
            chunk_id="rag_2020_p10_c3",
            doc_id="rag_2020",
            paper_short="RAG",
            page=10,
            section="2 Methods",
            citation="[RAG, p.10 #2]",
            score=0.9,
            rank=2,
            used_in_answer=True,
            mention_count=1,
            text=(
                "RAG combines a parametric seq2seq generator with a non-parametric dense "
                "retriever so factual enterprise knowledge can be revised or expanded simply "
                "by updating the external document index while preserving passage provenance."
            ),
        ),
        _make_mock_citation(
            cid="act5-c3",
            chunk_id="lora_2021_p1_c3",
            doc_id="lora_2021",
            paper_short="LoRA",
            page=1,
            section="Abstract",
            citation="[LoRA, p.1 #3]",
            score=0.86,
            rank=3,
            used_in_answer=True,
            mention_count=1,
            text=(
                "LoRA injects trainable rank decomposition matrices into each Transformer "
                "layer while keeping the pre-trained weights frozen, efficiently adapting "
                "domain tone and output format with zero added inference latency after merge."
            ),
        ),
        _make_mock_citation(
            cid="act5-c4",
            chunk_id="attention_2017_p2_c2",
            doc_id="attention_2017",
            paper_short="Attention",
            page=2,
            section="3 Model Architecture",
            citation="[Attention, p.2 #4]",
            score=0.78,
            rank=4,
            used_in_answer=True,
            mention_count=1,
            text=(
                "The Transformer relies entirely on self-attention mechanisms to draw global "
                "dependencies between input and output tokens, forming the foundational "
                "long-context modeling backbone underneath modern RAG and agent pipelines."
            ),
        ),
    ],
    "memory_hits": 3,
    "memory_note": (
        "AgentArts 记忆库召回 3 条偏好（Alex）：一句话结论 + 3 条要点 + 论文出处 + 工程"
        "局限；按偏好生成总结并回写本轮记忆"
    ),
    "title_en": "Act 5 · Alex Memory Follow-Up: Three-Tech Division of Labor",
    "answer_en": (
        "One-line conclusion: RAG supplies traceable facts, LoRA cheaply fixes model "
        "behavior, and ReAct chains reasoning with tool and retrieval calls into a "
        "controllable loop [ReAct, p.2 #1].\n\n"
        "Key points:\n"
        "1. RAG carries frequently changing enterprise knowledge in an external index so "
        "every conclusion can be traced back to its source passage [RAG, p.10 #2].\n"
        "2. LoRA freezes the backbone and trains only the low-rank adapters, ideal for "
        "fixing domain style and task formats into the model, merging weights for inference "
        "with zero extra latency [LoRA, p.1 #3].\n"
        "3. ReAct interleaves thought-action-observation so the agent can call search and "
        "retrieval across multi-step tasks and revise the next step from what it observes, "
        "while Attention still provides the long-context modeling underneath [ReAct, p.2 #1] "
        "[Attention, p.2 #4]."
    ),
    "memory_note_en": (
        "The AgentArts memory store recalled 3 preferences (Alex): one-line conclusion + 3 "
        "key points + paper citations + engineering caveats; the summary follows those "
        "preferences and this turn is saved back to memory."
    ),
    "trace_id": "7d2c8e4f1a6b39c0a5e8f2b7c4d6910e",
    "node_timings": {
        "recall_memory": 980.0,
        "retrieve": 3560.0,
        "rerank": 2.0,
        "grade_evidence": 4110.0,
        "generate_with_citations": 7020.0,
        "save_memory": 930.0,
    },
}

MOCK_ACTS: tuple[dict[str, Any], ...] = (ACT1, ACT2, ACT3, ACT4, ACT5)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _upstream_timeout_seconds() -> float:
    raw = (os.getenv("UPSTREAM_TIMEOUT_SECONDS") or "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS
    return max(MIN_TIMEOUT_SECONDS, min(MAX_TIMEOUT_SECONDS, value))


def _runtime_invocations_url() -> str:
    return (os.getenv("RUNTIME_INVOCATIONS_URL") or "").strip()


def _runtime_api_key() -> str:
    return (os.getenv("RUNTIME_API_KEY") or "").strip()


def _demo_mock_fallback() -> bool:
    return _env_bool("DEMO_MOCK_FALLBACK", False)


def _demo_access_password() -> str:
    return (os.getenv("DEMO_ACCESS_PASSWORD") or "").strip()


def _demo_access_username() -> str:
    return (os.getenv("DEMO_ACCESS_USERNAME") or "").strip()


def _demo_auth_enabled() -> bool:
    return bool(_demo_access_password())


def _agentarts_memory_space_id() -> str:
    return (os.getenv("AGENTARTS_MEMORY_SPACE_ID") or "").strip()


def _agentarts_region() -> str:
    return (
        (os.getenv("AGENTARTS_REGION") or "").strip()
        or (os.getenv("AGENTARTS_MEMORY_REGION") or "").strip()
        or DEFAULT_AGENTARTS_REGION
    )


BASIC_AUTH_REALM = 'Basic realm="AgentArts RAG Demo", charset="UTF-8"'


def _basic_auth_ok(header: str | None) -> bool:
    """Check an optional HTTP Basic Auth header using constant-time compares."""
    password = _demo_access_password()
    if not password:
        return True
    if not header:
        return False
    scheme, sep, encoded = header.strip().partition(" ")
    if not sep or scheme.lower() != "basic" or not encoded.strip():
        return False
    try:
        decoded = base64.b64decode(encoded.strip(), validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return False
    supplied_user, sep, supplied_password = decoded.partition(":")
    if not sep:
        return False
    expected_user = _demo_access_username()
    if expected_user:
        if not hmac.compare_digest(
            supplied_user.encode("utf-8"), expected_user.encode("utf-8")
        ):
            return False
    elif not supplied_user:
        # Password-only mode still requires a non-empty username.
        return False
    return hmac.compare_digest(
        supplied_password.encode("utf-8"), password.encode("utf-8")
    )


def mask_url(raw_url: str) -> dict[str, Any]:
    """Return only scheme/host(port)/path for a URL; never userinfo or query."""
    masked: dict[str, Any] = {"configured": bool(raw_url), "scheme": "", "host": "", "path": ""}
    if not raw_url:
        return masked
    try:
        parts = urlparse.urlsplit(raw_url)
        hostname = parts.hostname or ""
        if hostname and ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        port = parts.port
        host = f"{hostname}:{port}" if port else hostname
        masked.update({"scheme": parts.scheme, "host": host, "path": parts.path})
    except ValueError:
        masked["invalid"] = True
    return masked


def resolve_mode(requested_mode: str, url: str) -> tuple[str, str]:
    """Resolve an effective mode ("live" or "mock") and the resolution reason."""
    if requested_mode == "mock":
        return "mock", "explicit_mock"
    if requested_mode == "live":
        return "live", "explicit_live"
    if url:
        return "live", "auto_runtime_url_configured"
    if _demo_mock_fallback():
        return "mock", "auto_demo_mock_fallback"
    return "mock", "auto_no_runtime_url"


def health_payload() -> dict[str, Any]:
    url = _runtime_invocations_url()
    resolved_mode, reason = resolve_mode("auto", url)
    return {
        "status": "ok",
        "service": "agentarts-rag-frontend-poc",
        "configured_mode": "auto",
        "mode": resolved_mode,
        "resolved_mode": resolved_mode,
        "mode_resolution": {
            "requested": "auto",
            "resolved": resolved_mode,
            "reason": reason,
        },
        "runtime_url": mask_url(url),
        "runtime_invocations_url_configured": bool(url),
        "runtime_api_key_configured": bool(_runtime_api_key()),
        "demo_auth_enabled": _demo_auth_enabled(),
        "demo_mock_fallback": _demo_mock_fallback(),
        "upstream_timeout_seconds": _upstream_timeout_seconds(),
        "default_actor_id": DEFAULT_ACTOR_ID,
        "memory_space_id": _agentarts_memory_space_id(),
        "agentarts_region": _agentarts_region(),
        "mock_acts": [act["id"] for act in MOCK_ACTS],
    }


def _is_sam_actor(actor_id: str) -> bool:
    """True for the Sam isolation demo actors (legacy or clean id)."""
    return actor_id.strip().lower() in SAM_ACTOR_IDS


def select_mock_act(query: str, actor_id: str, session_id: str) -> dict[str, Any]:
    """Pick one of the five offline demo acts for a query/actor/session.

    Token groups match both the original Chinese prompts and the English demo
    prompts, so the five acts route identically in either language. Act-5
    specific tokens are checked before the Attention tokens because the English
    Act 5 prompt mentions "Attention".
    """
    lowered = query.lower()
    if any(
        token in lowered
        for token in ("2026", "报价", "单价", "deepseek-r1", "gpt-5", "pricing", "licensing")
    ):
        return ACT4
    if any(
        token in lowered
        for token in (
            "react",
            "总结",
            "分工",
            "偏好",
            "summarize",
            "preferred format",
            "division of labor",
        )
    ):
        return ACT5
    if any(
        token in lowered
        for token in (
            "attention",
            "长距离依赖",
            "循环网络",
            "self-attention",
            "long-range",
            "recurrent",
        )
    ):
        return ACT1
    if any(
        token in lowered
        for token in (
            "私有知识",
            "rag",
            "lora",
            "优缺点",
            "跨文档",
            "对比",
            "proprietary",
            "pros and cons",
        )
    ):
        if _is_sam_actor(actor_id) or "sam" in session_id.lower():
            return ACT3
        return ACT2
    if _is_sam_actor(actor_id):
        return ACT3
    return ACT2


def _localized_act_value(act: dict[str, Any], base_key: str, lang: str) -> Any:
    """Return the act field for `lang`, falling back to the original value."""
    if lang == "en":
        en_value = act.get(base_key + "_en")
        if en_value:
            return en_value
    return act[base_key]


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 2)


def build_mock_response(
    *,
    query: str,
    actor_id: str,
    session_id: str,
    started: float,
    lang: str = "zh",
    llm_model: str | None = None,
    reasoning_effort: str | None = None,
    fallback: bool = False,
    fallback_reason: str = "",
    upstream_latency_ms: float | None = None,
) -> dict[str, Any]:
    """Build a mock response; `lang == "en"` returns the English five-act demo."""
    act = select_mock_act(query, actor_id, session_id)
    effective_model = (
        llm_model if llm_model in ALLOWED_LLM_MODELS else DEFAULT_MOCK_LLM_MODEL
    )
    effective_effort = (
        reasoning_effort
        if reasoning_effort in ALLOWED_REASONING_EFFORTS
        else DEFAULT_MOCK_REASONING_EFFORT
    )
    scale = _MOCK_LLM_TIMING_SCALE[(effective_model, effective_effort)]
    node_timings = dict(act["node_timings"])
    for node_name in ("grade_evidence", "generate_with_citations"):
        if node_name in node_timings:
            node_timings[node_name] = round(float(node_timings[node_name]) * scale, 1)
    base_reasoning = _MOCK_REASONING_CHARS[(effective_model, effective_effort)]
    reasoning_chars = (
        int(round(base_reasoning * 0.4))
        if act["evidence_status"] == "insufficient"
        else base_reasoning
    )
    response = {
        "ok": True,
        "act": act["id"],
        "act_title": _localized_act_value(act, "title", lang),
        "answer": _localized_act_value(act, "answer", lang),
        "citations": act["citations"],
        "evidence_status": act["evidence_status"],
        "evidence_reason": _localized_act_value(act, "evidence_reason", lang),
        "trace_id": act["trace_id"],
        "session_id": session_id,
        "actor_id": actor_id,
        "llm_model": effective_model,
        "reasoning_effort": effective_effort,
        "reasoning_chars": reasoning_chars,
        "retriever_backend": MOCK_RETRIEVER_BACKEND,
        "rerank_mode": MOCK_RERANK_MODE,
        "node_timings": node_timings,
        "memory_hits": act["memory_hits"],
        "memory_note": _localized_act_value(act, "memory_note", lang),
        "upstream_latency_ms": (
            upstream_latency_ms if upstream_latency_ms is not None else _elapsed_ms(started)
        ),
        "mode": "mock",
        "fallback": fallback,
        "fallback_reason": fallback_reason,
    }
    if _is_sam_actor(actor_id):
        # Sam is the isolation control group in the offline demo: regardless of
        # which act's prompt/shortcut routes here (including Act 5), Sam must
        # report zero recalled memories and never carry Alex's memory_note.
        response["memory_hits"] = 0
        response["memory_note"] = ""
    return response


class ProxyOutcome:
    """Result of calling the upstream Runtime `/invocations` endpoint."""

    def __init__(
        self,
        *,
        ok: bool,
        latency_ms: float,
        data: dict[str, Any] | None = None,
        error: str = "",
        message: str = "",
        upstream_status: int | None = None,
    ) -> None:
        self.ok = ok
        self.latency_ms = latency_ms
        self.data = data
        self.error = error
        self.message = message
        self.upstream_status = upstream_status


def _redact_text(text: str, *secrets: str) -> str:
    """Replace every non-empty secret with `***` (constant-length generic mask)."""
    for secret in sorted((item for item in secrets if item), key=len, reverse=True):
        if secret in text:
            text = text.replace(secret, "***")
    return text


def _redact_json_value(value: Any, *secrets: str) -> Any:
    """Recursively redact secret substrings from JSON string values only."""
    if isinstance(value, str):
        return _redact_text(value, *secrets)
    if isinstance(value, dict):
        return {key: _redact_json_value(item, *secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_json_value(item, *secrets) for item in value]
    return value


def _truncate(text: str, limit: int = 300) -> str:
    clean = " ".join(str(text).split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(reason, TimeoutError):
        return True
    return "timed out" in str(exc).lower() or "timeout" in str(exc).lower()


def proxy_to_runtime(
    *,
    url: str,
    query: str,
    actor_id: str,
    session_id: str,
    api_key: str,
    timeout_seconds: float,
    skip_save_memory: bool = False,
    lang: str | None = None,
    llm_model: str | None = None,
    reasoning_effort: str | None = None,
) -> ProxyOutcome:
    """POST one envelope to Runtime `/invocations`; never include secrets in errors.

    `skip_save_memory=True` adds `"skip_save_memory": true` to the envelope so
    the Runtime skips long-term memory writes for the isolated demo actor; the
    default keeps the original three-field envelope for compatibility.

    `lang`, `llm_model`, and `reasoning_effort` are added ONLY when explicitly
    provided; `None` keeps the envelope untouched for compatibility.
    """
    envelope: dict[str, Any] = {"query": query, "actor_id": actor_id, "session_id": session_id}
    if skip_save_memory:
        envelope["skip_save_memory"] = True
    if lang in ("en", "zh"):
        envelope["lang"] = lang
    if llm_model in ALLOWED_LLM_MODELS:
        envelope["llm_model"] = llm_model
    if reasoning_effort in ALLOWED_REASONING_EFFORTS:
        envelope["reasoning_effort"] = reasoning_effort
    body = json.dumps(envelope, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "agentarts-rag-frontend-poc/1.0",
        OFFICIAL_SESSION_HEADER: session_id,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urlrequest.Request(url, data=body, headers=headers, method="POST")
    # Bypass environment proxies (Clash etc.) so local/cloud endpoints are direct.
    opener = urlrequest.build_opener(urlrequest.ProxyHandler({}))
    started = time.perf_counter()
    try:
        with opener.open(request, timeout=timeout_seconds) as upstream:
            raw = upstream.read(MAX_UPSTREAM_RESPONSE_BYTES + 1)
            status_code = int(getattr(upstream, "status", 200))
    except urlerror.HTTPError as exc:
        latency = _elapsed_ms(started)
        try:
            raw_error = exc.read(4096)
        except Exception:  # noqa: BLE001 - best-effort error body
            raw_error = b""
        detail = ""
        try:
            parsed_error = json.loads(raw_error.decode("utf-8", errors="replace"))
            if isinstance(parsed_error, dict):
                detail = str(parsed_error.get("message") or parsed_error.get("error") or "")
        except Exception:  # noqa: BLE001 - non-JSON error body is fine
            detail = raw_error.decode("utf-8", errors="replace")
        message = f"Runtime returned HTTP {exc.code}"
        if detail:
            message = f"{message}: {_truncate(detail)}"
        return ProxyOutcome(
            ok=False,
            latency_ms=latency,
            error="upstream_http_error",
            message=_redact_text(
                message, api_key, _demo_access_password(), _demo_access_username()
            ),
            upstream_status=int(exc.code),
        )
    except (urlerror.URLError, TimeoutError, OSError) as exc:
        latency = _elapsed_ms(started)
        if _is_timeout(exc):
            return ProxyOutcome(
                ok=False,
                latency_ms=latency,
                error="upstream_timeout",
                message=f"Runtime request timed out after {timeout_seconds:g}s",
            )
        reason = getattr(exc, "reason", exc)
        return ProxyOutcome(
            ok=False,
            latency_ms=latency,
            error="upstream_unreachable",
            message=_redact_text(
                f"Runtime request failed: {_truncate(reason)}",
                api_key,
                _demo_access_password(),
                _demo_access_username(),
            ),
        )

    latency = _elapsed_ms(started)
    if status_code < 200 or status_code >= 300:
        return ProxyOutcome(
            ok=False,
            latency_ms=latency,
            error="upstream_http_error",
            message=f"Runtime returned HTTP {status_code}",
            upstream_status=status_code,
        )
    if len(raw) > MAX_UPSTREAM_RESPONSE_BYTES:
        return ProxyOutcome(
            ok=False,
            latency_ms=latency,
            error="upstream_invalid_response",
            message="Runtime response exceeded the maximum allowed size",
        )
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return ProxyOutcome(
            ok=False,
            latency_ms=latency,
            error="upstream_invalid_response",
            message="Runtime returned a non-JSON body",
        )
    if not isinstance(parsed, dict):
        return ProxyOutcome(
            ok=False,
            latency_ms=latency,
            error="upstream_invalid_response",
            message="Runtime JSON body is not an object",
        )
    return ProxyOutcome(ok=True, latency_ms=latency, data=parsed)


def map_runtime_response(
    data: dict[str, Any],
    *,
    requested_session_id: str,
    requested_actor_id: str,
    latency_ms: float,
    requested_llm_model: str | None = None,
    requested_reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Map the Runtime response into the BFF unified response structure."""
    answer = data.get("answer")
    if not isinstance(answer, str) or not answer:
        fallback_answer = data.get("response")
        answer = fallback_answer if isinstance(fallback_answer, str) else ""
    citations = data.get("citations")
    if not isinstance(citations, list):
        citations = []
    node_timings = data.get("node_timings")
    if not isinstance(node_timings, dict):
        node_timings = {}
    memory_raw = data.get("recalled_memories_count")
    try:
        memory_hits = int(memory_raw) if memory_raw is not None else 0
    except (TypeError, ValueError):
        memory_hits = 0
    reasoning_chars_raw = data.get("reasoning_chars")
    try:
        reasoning_chars = (
            max(0, int(reasoning_chars_raw)) if reasoning_chars_raw is not None else 0
        )
    except (TypeError, ValueError):
        reasoning_chars = 0
    return {
        "ok": True,
        "act": "",
        "act_title": "",
        "answer": answer,
        "citations": citations,
        "evidence_status": str(data.get("evidence_status") or ""),
        "evidence_reason": str(data.get("evidence_reason") or ""),
        "trace_id": str(data.get("trace_id") or ""),
        "session_id": str(data.get("session_id") or requested_session_id),
        "actor_id": str(data.get("actor_id") or requested_actor_id),
        "llm_model": str(data.get("llm_model") or requested_llm_model or ""),
        "reasoning_effort": str(
            data.get("reasoning_effort") or requested_reasoning_effort or ""
        ),
        "reasoning_chars": reasoning_chars,
        "retriever_backend": str(data.get("retriever_backend") or ""),
        "rerank_mode": str(data.get("rerank_mode") or ""),
        "node_timings": node_timings,
        "memory_hits": memory_hits,
        "memory_note": "",
        "upstream_latency_ms": latency_ms,
        "mode": "live",
        "fallback": False,
        "fallback_reason": "",
    }


class BadRequestError(Exception):
    """Structured 400 error raised for invalid client payloads."""

    def __init__(self, message: str, *, error: str = "invalid_request") -> None:
        super().__init__(message)
        self.error = error
        self.message = message


def _parse_chat_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise BadRequestError("Request body must be a JSON object.")

    query = payload.get("query")
    if not isinstance(query, str) or not query.strip():
        raise BadRequestError("Field `query` must be a non-empty string.", error="missing_query")
    query = query.strip()

    raw_mode = payload.get("mode")
    if raw_mode is None or raw_mode == "":
        mode = "auto"
    elif isinstance(raw_mode, str) and raw_mode.strip().lower() in VALID_MODES:
        mode = raw_mode.strip().lower()
    else:
        raise BadRequestError(
            "Field `mode` must be one of: auto, mock, live.",
            error="invalid_mode",
        )

    actor_raw = payload.get("actor_id")
    if actor_raw is None or actor_raw == "":
        actor_id = DEFAULT_ACTOR_ID
    elif isinstance(actor_raw, str):
        actor_id = actor_raw.strip()
    else:
        raise BadRequestError("Field `actor_id` must be a string.", error="invalid_parameter")
    if not (1 <= len(actor_id) <= MAX_ID_LENGTH):
        raise BadRequestError(
            f"Field `actor_id` length must be 1..{MAX_ID_LENGTH} characters.",
            error="invalid_parameter",
        )

    session_raw = payload.get("session_id")
    if session_raw is None or session_raw == "":
        session_id = str(uuid.uuid4())
    elif isinstance(session_raw, str):
        session_id = session_raw.strip()
    else:
        raise BadRequestError("Field `session_id` must be a string.", error="invalid_parameter")
    if not (1 <= len(session_id) <= MAX_ID_LENGTH):
        raise BadRequestError(
            f"Field `session_id` length must be 1..{MAX_ID_LENGTH} characters.",
            error="invalid_parameter",
        )

    skip_save_memory_raw = payload.get("skip_save_memory")
    if skip_save_memory_raw is None:
        skip_save_memory = False
    elif isinstance(skip_save_memory_raw, bool):
        skip_save_memory = skip_save_memory_raw
    else:
        raise BadRequestError(
            "Field `skip_save_memory` must be a boolean.",
            error="invalid_parameter",
        )

    lang_raw = payload.get("lang")
    if lang_raw is None or lang_raw == "":
        lang = "zh"
        lang_explicit = False
    elif isinstance(lang_raw, str) and lang_raw.strip() in ("en", "zh"):
        lang = lang_raw.strip()
        lang_explicit = True
    else:
        raise BadRequestError(
            "Field `lang` must be one of: en, zh.",
            error="invalid_parameter",
        )

    llm_model_raw = payload.get("llm_model")
    if llm_model_raw is None or (isinstance(llm_model_raw, str) and not llm_model_raw.strip()):
        llm_model: str | None = None
        llm_model_explicit = False
    elif isinstance(llm_model_raw, str):
        canonical_model = _CANONICAL_LLM_MODELS.get(llm_model_raw.strip().lower())
        if canonical_model is None:
            raise BadRequestError(
                f"Field `llm_model` must be one of: {', '.join(ALLOWED_LLM_MODELS)}.",
                error="invalid_parameter",
            )
        llm_model = canonical_model
        llm_model_explicit = True
    else:
        raise BadRequestError(
            f"Field `llm_model` must be one of: {', '.join(ALLOWED_LLM_MODELS)}.",
            error="invalid_parameter",
        )

    effort_raw = payload.get("reasoning_effort")
    if effort_raw is None or (isinstance(effort_raw, str) and not effort_raw.strip()):
        reasoning_effort: str | None = None
        reasoning_effort_explicit = False
    elif isinstance(effort_raw, str) and effort_raw.strip().lower() in ALLOWED_REASONING_EFFORTS:
        reasoning_effort = effort_raw.strip().lower()
        reasoning_effort_explicit = True
    else:
        raise BadRequestError(
            f"Field `reasoning_effort` must be one of: {', '.join(ALLOWED_REASONING_EFFORTS)}.",
            error="invalid_parameter",
        )

    return {
        "query": query,
        "actor_id": actor_id,
        "session_id": session_id,
        "mode": mode,
        "skip_save_memory": skip_save_memory,
        "lang": lang,
        "lang_explicit": lang_explicit,
        "llm_model": llm_model,
        "llm_model_explicit": llm_model_explicit,
        "reasoning_effort": reasoning_effort,
        "reasoning_effort_explicit": reasoning_effort_explicit,
    }


def handle_chat(payload: Any) -> tuple[int, dict[str, Any]]:
    """Process one `/api/chat` request and return `(http_status, response_dict)`."""
    started = time.perf_counter()
    try:
        parsed = _parse_chat_payload(payload)
    except BadRequestError as exc:
        return 400, {"ok": False, "error": exc.error, "message": exc.message}

    query = parsed["query"]
    actor_id = parsed["actor_id"]
    session_id = parsed["session_id"]
    requested_mode = parsed["mode"]
    skip_save_memory = parsed["skip_save_memory"]
    lang = parsed["lang"]
    lang_explicit = parsed["lang_explicit"]
    llm_model = parsed["llm_model"]
    llm_model_explicit = parsed["llm_model_explicit"]
    reasoning_effort = parsed["reasoning_effort"]
    reasoning_effort_explicit = parsed["reasoning_effort_explicit"]

    url = _runtime_invocations_url()
    effective_mode, mode_reason = resolve_mode(requested_mode, url)

    if effective_mode == "mock":
        response = build_mock_response(
            query=query,
            actor_id=actor_id,
            session_id=session_id,
            started=started,
            lang=lang,
            llm_model=llm_model,
            reasoning_effort=reasoning_effort,
        )
        response["requested_mode"] = requested_mode
        response["resolved_mode"] = effective_mode
        response["mode_reason"] = mode_reason
        return 200, response

    if not url:
        return 502, {
            "ok": False,
            "error": "runtime_not_configured",
            "message": (
                "RUNTIME_INVOCATIONS_URL is not configured; live mode requires an upstream URL."
            ),
            "mode": "live",
            "requested_mode": requested_mode,
            "resolved_mode": effective_mode,
            "mode_reason": mode_reason,
            "fallback": False,
            "session_id": session_id,
            "actor_id": actor_id,
            "upstream_latency_ms": 0.0,
        }

    api_key = _runtime_api_key()
    timeout_seconds = _upstream_timeout_seconds()
    outcome = proxy_to_runtime(
        url=url,
        query=query,
        actor_id=actor_id,
        session_id=session_id,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        skip_save_memory=skip_save_memory,
        lang=lang if lang_explicit else None,
        llm_model=llm_model if llm_model_explicit else None,
        reasoning_effort=reasoning_effort if reasoning_effort_explicit else None,
    )

    if outcome.ok and outcome.data is not None:
        response = map_runtime_response(
            outcome.data,
            requested_session_id=session_id,
            requested_actor_id=actor_id,
            latency_ms=outcome.latency_ms,
            requested_llm_model=llm_model,
            requested_reasoning_effort=reasoning_effort,
        )
        response["requested_mode"] = requested_mode
        response["resolved_mode"] = effective_mode
        response["mode_reason"] = mode_reason
        return 200, response

    if requested_mode == "auto" and _demo_mock_fallback():
        reason = f"{outcome.error}: {outcome.message}" if outcome.message else outcome.error
        response = build_mock_response(
            query=query,
            actor_id=actor_id,
            session_id=session_id,
            started=started,
            lang=lang,
            llm_model=llm_model,
            reasoning_effort=reasoning_effort,
            fallback=True,
            fallback_reason=reason,
            upstream_latency_ms=outcome.latency_ms,
        )
        response["requested_mode"] = requested_mode
        response["resolved_mode"] = effective_mode
        response["mode_reason"] = mode_reason
        return 200, response

    status = 504 if outcome.error == "upstream_timeout" else 502
    error_body: dict[str, Any] = {
        "ok": False,
        "error": outcome.error,
        "message": outcome.message,
        "mode": "live",
        "requested_mode": requested_mode,
        "resolved_mode": effective_mode,
        "mode_reason": mode_reason,
        "fallback": False,
        "session_id": session_id,
        "actor_id": actor_id,
        "upstream_latency_ms": outcome.latency_ms,
    }
    if outcome.upstream_status is not None:
        error_body["upstream_status"] = outcome.upstream_status
    return status, error_body


class FrontendHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server with reusable address and daemon request threads."""

    daemon_threads = True
    allow_reuse_address = True


class FrontendRequestHandler(BaseHTTPRequestHandler):
    """Serve index.html, /healthz, and /api/chat with no third-party dependencies."""

    server_version = "AgentArtsRagFrontendPoc/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        # Log path/status only; never log headers, bodies, or secrets.
        sys.stderr.write(f"[frontend-poc] {format % args}\n")
        sys.stderr.flush()

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        safe_payload = _redact_json_value(
            payload, _runtime_api_key(), _demo_access_password()
        )
        if status >= 400 and _demo_access_username():
            # Never echo the configured username in error messages.
            safe_payload = dict(safe_payload)
            username = _demo_access_username()
            for key in ("message", "fallback_reason"):
                value = safe_payload.get(key)
                if isinstance(value, str):
                    safe_payload[key] = _redact_text(value, username)
        text = json.dumps(safe_payload, ensure_ascii=False, separators=(",", ":"))
        self._send_bytes(
            status,
            text.encode("utf-8"),
            "application/json; charset=utf-8",
            extra_headers=extra_headers,
        )

    def _request_is_authorized(self) -> bool:
        return _basic_auth_ok(self.headers.get("Authorization"))

    def _send_unauthorized(self) -> None:
        # The body may not have been consumed yet, so close the connection.
        self.close_connection = True
        self._send_json(
            401,
            {
                "ok": False,
                "error": "unauthorized",
                "message": "Authentication required.",
            },
            extra_headers={
                "WWW-Authenticate": BASIC_AUTH_REALM,
                "Connection": "close",
            },
        )

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        path = urlparse.urlsplit(self.path).path
        if path == "/healthz":
            # Health checks stay unauthenticated for systemd / load balancers.
            self._send_json(200, health_payload())
            return
        if not self._request_is_authorized():
            self._send_unauthorized()
            return
        if path in ("/", "/index.html"):
            try:
                body = INDEX_PATH.read_bytes()
            except OSError:
                self._send_json(
                    500,
                    {"ok": False, "error": "index_missing", "message": "index.html is unavailable"},
                )
                return
            self._send_bytes(200, body, "text/html; charset=utf-8")
            return
        if path == "/favicon.ico":
            self._send_bytes(204, b"", "image/x-icon")
            return
        self._send_json(
            404,
            {"ok": False, "error": "not_found", "message": f"No handler for GET {path}"},
        )

    def do_HEAD(self) -> None:  # noqa: N802 - stdlib naming
        self.do_GET()

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        path = urlparse.urlsplit(self.path).path
        if not self._request_is_authorized():
            self._send_unauthorized()
            return
        if path != "/api/chat":
            self._send_json(
                404,
                {"ok": False, "error": "not_found", "message": f"No handler for POST {path}"},
            )
            return

        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length) if raw_length is not None else -1
        except ValueError:
            length = -1
        if length < 0:
            self._send_json(
                400,
                {
                    "ok": False,
                    "error": "invalid_request",
                    "message": "Content-Length header is required.",
                },
            )
            return
        if length > MAX_REQUEST_BYTES:
            self._send_json(
                413,
                {
                    "ok": False,
                    "error": "payload_too_large",
                    "message": "Request body is too large.",
                },
            )
            return

        raw_body = self.rfile.read(length) if length else b""
        if not raw_body:
            self._send_json(
                400,
                {
                    "ok": False,
                    "error": "invalid_json",
                    "message": "Request body must be a JSON object.",
                },
            )
            return
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(
                400,
                {
                    "ok": False,
                    "error": "invalid_json",
                    "message": "Request body is not valid JSON.",
                },
            )
            return

        status, response = handle_chat(payload)
        self._send_json(status, response)


def resolve_bind_config() -> tuple[str, int]:
    host = (os.getenv("HOST") or DEFAULT_HOST).strip() or DEFAULT_HOST
    raw_port = (os.getenv("PORT") or str(DEFAULT_PORT)).strip()
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError(f"Invalid PORT environment variable: {raw_port!r}") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"PORT must be in 1..65535, got {port}")
    return host, port


def make_server(host: str | None = None, port: int | None = None) -> FrontendHTTPServer:
    default_host, default_port = resolve_bind_config()
    bind_host = host if host is not None else default_host
    bind_port = default_port if port is None else port
    return FrontendHTTPServer((bind_host, bind_port), FrontendRequestHandler)


def main() -> int:
    try:
        server = make_server()
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"frontend-poc: failed to start: {exc}\n")
        return 1
    host, port = server.server_address[:2]
    masked_runtime = mask_url(_runtime_invocations_url())
    runtime_desc = (
        f"{masked_runtime['scheme']}://{masked_runtime['host']}{masked_runtime['path']}"
        if masked_runtime["configured"]
        else "(not configured; auto -> mock)"
    )
    sys.stderr.write(
        f"frontend-poc listening on http://{host}:{port} | runtime={runtime_desc} | "
        f"api_key_configured={bool(_runtime_api_key())} | "
        f"demo_auth_enabled={_demo_auth_enabled()}\n"
    )
    sys.stderr.flush()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
