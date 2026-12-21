"""Offline unit tests for `AgentArtsKBRetriever`, SSE parsing, and `parse_agentarts_segments`."""

from __future__ import annotations

import json

import httpx
import pytest

from agentarts_rag.eval.metrics import check_citation_format
from agentarts_rag.retrieval.agentarts_kb import (
    AgentArtsKBRetriever,
    _clean_subtitle,
    normalize_session_id,
    parse_agentarts_segments,
    parse_agentarts_sse,
    sanitize_section_title,
)
from agentarts_rag.retrieval.base import BaseRetriever


def _build_sanitized_sse_response() -> str:
    """Sanitized real Huawei Cloud AgentArts Workflow SSE response fixture."""
    output_list = [
        {
            "document_name": "lora_2021.pdf",
            "subtitle": "lora_2021\n8 CONCLUSION AND FUTURE WORK(1)",
            "content": (
                "LoRA merges low-rank matrices BA into W0 so deployed inference incurs "
                "zero additional latency compared to full fine-tuning."
            ),
            "score": 0.9125,
            "knowledge_base_id": "kb-redacted-001",
            "file_id": "file-redacted-lora",
            "knowledge_base_type": "internal",
        },
        {
            "document_name": "rag_2020.pdf",
            "subtitle": "rag_2020\n3 Experiments 3.2 Abstractive Question Answering",
            "content": (
                "RAG combines parametric seq2seq memory with a non-parametric dense index "
                "that can be hot-swapped without retraining."
            ),
            "score": 0.845,
            "knowledge_base_id": "kb-redacted-001",
            "file_id": "file-redacted-rag",
            "knowledge_base_type": "internal",
        },
        {
            "document_name": "transformer_2017.pdf",
            "subtitle": "transformer_2017\n3.2 Attention",
            "content": (
                "Self-attention connects all positions with O(1) path length and enables "
                "substantially more parallelization than recurrent networks."
            ),
            "score": 0.78,
            "knowledge_base_id": "kb-redacted-001",
            "file_id": "file-redacted-transformer",
            "knowledge_base_type": "internal",
        },
        {
            "document_name": "react_2022.pdf",
            "subtitle": "react_2022\n2 ReAct: Synergizing Reasoning + Acting",
            "content": (
                "ReAct interleaves reasoning traces and tool actions to ground answers in "
                "external observations and reduce hallucination."
            ),
            "score": 0.72,
            "knowledge_base_id": "kb-redacted-001",
            "file_id": "file-redacted-react",
            "knowledge_base_type": "internal",
        },
    ]
    events = [
        {
            "event": "workflow_started",
            "data": {"start_time": 1797597903194},
            "createdTime": 1797597903194,
        },
        {
            "event": "message",
            "data": {
                "text": repr(output_list),
                "reasoning_content": "",
                "index": 0,
                "node_id": "node_end",
                "node_type": "End",
                "node_name": "结束",
                "workflow_id": "wf-redacted",
                "workflow_name": "ai-papers-retriever",
            },
            "createdTime": 1797597904000,
        },
        {
            "event": "workflow_finished",
            "data": {
                "status": {"code": 1, "desc": "succeeded"},
                "outputs": {
                    "responseContent": repr(output_list),
                    "user_fields": {"output_list": output_list},
                },
                "metadata": {"enable_history": True},
                "start_time": 1797597903194,
                "end_time": 1797597905000,
                "execution_id": "exec-redacted",
            },
            "createdTime": 1797597905000,
        },
        {"event": "end", "createdTime": 1797597905026},
    ]
    return "\n\n".join(f"data: {json.dumps(ev, ensure_ascii=False)}" for ev in events) + "\n"


def test_agentarts_kb_live_sse_contract_and_flat_payload() -> None:
    captured: dict[str, object] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            text=_build_sanitized_sse_response(),
        )

    endpoint = "https://agentarts.cn-southwest-2.huaweicloud.com/runtimes/kb_wf/invocations"
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        retriever = AgentArtsKBRetriever(
            endpoint=endpoint,
            api_key="kb-secret-token",
            invoke_mode="published",
            input_key="query",
            http_client=client,
        )
        assert isinstance(retriever, BaseRetriever)

        results = retriever.retrieve(
            "RAG 和 LoRA 的区别",
            top_k=5,
            session_id="alex session/with spaces!@#",
            trace_id="trace-1234567890abcdef",
        )

    assert captured["method"] == "POST"
    assert captured["url"] == endpoint
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert headers["content-type"] == "application/json"
    assert headers["authorization"] == "Bearer kb-secret-token"
    assert headers["x-invoke-mode"] == "published"
    assert headers["x-request-id"] == "trace-1234567890abcdef"
    sid = headers["x-hw-agentarts-session-id"]
    assert 1 <= len(sid) <= 64
    assert all(ch.isalnum() or ch in "_-" for ch in sid)

    # Default payload_style="flat" matches console "查看API" cURL
    assert captured["body"] == {"query": "RAG 和 LoRA 的区别"}
    assert len(results) == 4

    # Verify all 4 paper filename -> canonical doc_id / paper_short / [paper_short, KB] mappings
    assert [(r.chunk.doc_id, r.chunk.paper_short) for r in results] == [
        ("lora_2021", "LoRA"),
        ("rag_2020", "RAG"),
        ("transformer_2017", "Attention Is All You Need"),
        ("react_2022", "ReAct"),
    ]
    assert results[0].chunk.chunk_id == "lora_2021_kb_01"
    assert results[0].chunk.section == "8 CONCLUSION AND FUTURE WORK"
    assert results[0].chunk.citation == "[LoRA, KB]"
    assert check_citation_format(f"结论如下 {results[0].chunk.citation}") is True
    assert results[0].metadata["knowledge_base_id"] == "kb-redacted-001"
    assert results[0].metadata["file_id"] == "file-redacted-lora"
    assert results[1].chunk.section == "3 Experiments 3.2 Abstractive Question Answering"
    assert results[1].chunk.citation == "[RAG, KB]"

    with pytest.raises(NotImplementedError):
        retriever.index([])


def test_agentarts_kb_inputs_payload_style_and_legacy_json_response() -> None:
    captured: dict[str, object] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "outputs": {
                    "knowledgeSegments": [
                        {
                            "chunk_id": "lora_2021_p02_c02",
                            "doc_id": "lora_2021",
                            "paper_short": "LoRA",
                            "page": 2,
                            "section": "1 INTRODUCTION",
                            "score": 0.94,
                            "content": "Merge BA into W0 for zero inference latency.",
                        },
                        {
                            "document_name": "rag_2020.pdf",
                            "page_number": 7,
                            "similarity": 0.87,
                            "text": "Index hot-swapping updates RAG knowledge at test time.",
                        },
                    ]
                }
            },
        )

    endpoint = "https://agentarts.cn-southwest-2.huaweicloud.com/runtimes/kb_wf/invocations"
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        retriever = AgentArtsKBRetriever(
            endpoint=endpoint,
            api_key="kb-secret-token",
            invoke_mode="debug",
            input_key="query",
            payload_style="inputs",
            http_client=client,
        )
        results = retriever.retrieve("LoRA vs RAG", top_k=5)

    assert captured["body"] == {"inputs": {"query": "LoRA vs RAG"}}
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "lora_2021_p02_c02"
    assert results[0].chunk.citation == "[LoRA, p.2]"
    assert results[1].chunk.doc_id == "rag_2020"
    assert results[1].chunk.paper_short == "RAG"
    assert results[1].chunk.page == 7
    assert results[1].chunk.citation == "[RAG, p.7]"


def test_parse_agentarts_segments_handles_python_literal_sse_and_json_envelopes() -> None:
    # 1. SSE message-only fallback with Python literal list in data.text
    py_list = [
        {
            "document_name": "lora_2021.pdf",
            "subtitle": "lora_2021\n4 METHOD",
            "content": "Low-rank adaptation freezes pretrained weights.",
            "score": 0.89,
        }
    ]
    sse_msg_only = (
        f'data: {json.dumps({"event": "message", "data": {"text": repr(py_list)}})}\n\n'
        'data: {"event": "end"}\n'
    )
    parsed_sse = parse_agentarts_sse(sse_msg_only)
    assert isinstance(parsed_sse, list)
    r_sse = parse_agentarts_segments(sse_msg_only)
    assert len(r_sse) == 1
    assert r_sse[0].chunk.doc_id == "lora_2021"
    assert r_sse[0].chunk.paper_short == "LoRA"
    assert r_sse[0].chunk.section == "4 METHOD"
    assert r_sse[0].chunk.citation == "[LoRA, KB]"

    # 2. workflow_finished responseContent (Python literal) without user_fields
    r_rc = parse_agentarts_segments({"outputs": {"responseContent": repr(py_list)}})
    assert len(r_rc) == 1
    assert r_rc[0].chunk.doc_id == "lora_2021"

    # 3. data.knowledgeSegments without page -> [AgentArts KB, KB]
    r1 = parse_agentarts_segments(
        {
            "data": {
                "knowledgeSegments": [
                    {"text": "Self-attention has O(1) path length.", "score": 0.91}
                ]
            }
        }
    )
    assert len(r1) == 1
    assert r1[0].chunk.doc_id == "agentarts_kb"
    assert r1[0].chunk.paper_short == "AgentArts KB"
    assert r1[0].chunk.citation == "[AgentArts KB, KB]"
    assert r1[0].score == 0.91

    # 4. Top-level knowledgeSegments with explicit page
    r2 = parse_agentarts_segments(
        {
            "knowledgeSegments": [
                {
                    "segment": "ReAct interleaves reasoning and acting.",
                    "source": "react_2022",
                    "page": 3,
                }
            ]
        }
    )
    assert len(r2) == 1
    assert r2[0].chunk.doc_id == "react_2022"
    assert r2[0].chunk.paper_short == "ReAct"
    assert r2[0].chunk.page == 3
    assert r2[0].chunk.citation == "[ReAct, p.3]"

    # 5. Stringified JSON inside outputs.knowledgeSegments
    stringified = json.dumps(
        [{"content": "Low-rank matrices BA", "title": "LoRA", "page": 4, "score": 0.88}]
    )
    r3 = parse_agentarts_segments({"outputs": {"knowledgeSegments": stringified}})
    assert len(r3) == 1
    assert r3[0].chunk.doc_id == "lora_2021"
    assert r3[0].chunk.page == 4
    assert r3[0].chunk.citation == "[LoRA, p.4]"


def test_normalize_session_id_enforces_length_and_charset() -> None:
    long_id = "a" * 100
    normalized = normalize_session_id(long_id)
    assert len(normalized) == 64

    auto_id = normalize_session_id(None)
    assert 1 <= len(auto_id) <= 64
    assert auto_id.startswith("sess_")


@pytest.mark.parametrize(
    "raw_section,expected",
    [
        ("<E(1)", ""),
        ("E(1)", ""),
        ("<EQ(1)", ""),
        ("<Attention>", ""),
        ("1.2.3", ""),
        ("--- +++ ===", ""),
        ("∑_{i=1}^n x_i", ""),
        ("Q*K^T / sqrt(d_k)", ""),
        ("a_1 + b_2", ""),
        ("", ""),
        ("   ", ""),
        ("4 Why Self-Attention(1)", "4 Why Self-Attention"),
        ("8 CONCLUSION AND FUTURE WORK(1)", "8 CONCLUSION AND FUTURE WORK"),
        ("2 Background", "2 Background"),
        ("3.2 Attention", "3.2 Attention"),
        ("2.1 QA", "2.1 QA"),
        ("Attention (2017)", "Attention (2017)"),
        ("第 3 章 实验与分析(2)", "第 3 章 实验与分析"),
    ],
)
def test_sanitize_section_title_filters_noise_and_keeps_clean_headings(
    raw_section: str,
    expected: str,
) -> None:
    assert sanitize_section_title(raw_section) == expected


def test_clean_subtitle_and_parse_segments_drop_dirty_sections_and_keep_metadata() -> None:
    assert (
        _clean_subtitle(
            "transformer_2017\n<E(1)",
            doc_id="transformer_2017",
            document_name="transformer_2017.pdf",
        )
        == ""
    )
    assert (
        _clean_subtitle(
            "transformer_2017\n4 Why Self-Attention(1)",
            doc_id="transformer_2017",
            document_name="transformer_2017.pdf",
        )
        == "4 Why Self-Attention"
    )

    segments = parse_agentarts_segments(
        {
            "outputs": {
                "user_fields": {
                    "output_list": [
                        {
                            "document_name": "transformer_2017.pdf",
                            "subtitle": "transformer_2017\n<E(1)",
                            "content": "Scaled dot-product attention divides by sqrt(d_k).",
                            "score": 0.91,
                        },
                        {
                            "file_name": "transformer_2017.pdf",
                            "subtitle": "transformer_2017\n4 Why Self-Attention(1)",
                            "content": "Self-attention has O(1) maximum path length.",
                            "score": 0.88,
                        },
                    ]
                }
            }
        }
    )
    assert len(segments) == 2
    assert segments[0].chunk.section == ""
    assert segments[0].metadata["document_name"] == "transformer_2017.pdf"
    assert segments[0].metadata["has_explicit_page"] is False
    assert segments[1].chunk.section == "4 Why Self-Attention"
    assert segments[1].metadata["document_name"] == "transformer_2017.pdf"
    assert segments[1].metadata["has_explicit_page"] is False
