"""Huawei Cloud AgentArts Knowledge Base Workflow API retriever adapter.

Empirically calibrated against a live published AgentArts task workflow (`ai-papers-retriever`):
  - POST https://{endpoint}/runtimes/{runtime_name}/invocations
  - Required Headers:
      * Content-Type: application/json
      * Authorization: Bearer {api_key}
      * x-hw-agentarts-session-id: <1..64 chars matching [A-Za-z0-9_-]>
  - Optional Headers:
      * X-Invoke-Mode: published | debug
      * X-Request-Id: <trace_id>
  - Request Body:
      * Default (`payload_style="flat"`, matches console "查看API" cURL):
          {<input_key>: <query>}
      * Optional (`payload_style="inputs"`, legacy doc `agentarts_06_0022.html`):
          {"inputs": {<input_key>: <query>}}
  - Response:
      * Live runtime returns `text/event-stream; charset=utf-8` (SSE) with:
          - `workflow_started`
          - `message` chunks (`data.text` streaming stringified `output_list`)
          - `workflow_finished` carrying structured JSON at
            `data.outputs.user_fields.output_list` and stringified `data.outputs.responseContent`
          - `end`
      * Also backward-compatible with plain JSON envelopes (`outputs.knowledgeSegments`,
        `outputs.output_list`, `data.knowledgeSegments`, top-level lists/dicts).
"""

from __future__ import annotations

import ast
import json
import re
import uuid
from collections.abc import Sequence
from typing import Any, Literal

import httpx

from agentarts_rag.ingest.models import CORE_PAPERS, Chunk, RetrievedChunk

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_INVALID_SESSION_CHAR_RE = re.compile(r"[^A-Za-z0-9_-]")
_TRAILING_SLICE_INDEX_RE = re.compile(r"\s*\(\d{1,3}\)\s*$")
_SECTION_WORD_RE = re.compile(r"[A-Za-z]{2,}|[\u4e00-\u9fff]{2,}")
_SECTION_SUBSTANTIVE_WORD_RE = re.compile(r"[A-Za-z]{3,}|[\u4e00-\u9fff]{2,}")
_SECTION_ILLEGAL_FRAGMENT_RE = re.compile(r"[<>\\{}$^=]")
_SECTION_MEANINGFUL_CHAR_RE = re.compile(r"[A-Za-z\u4e00-\u9fff]")
_SECTION_NON_SPACE_RE = re.compile(r"\S")
_SEGMENT_KEYS: tuple[str, ...] = (
    "output_list",
    "knowledgeSegments",
    "knowledge_segments",
    "segments",
    "documents",
    "chunks",
    "responseContent",
)


def normalize_session_id(session_id: str | None = None) -> str:
    """Validate or generate an AgentArts-compliant session ID (<=64 chars, `[A-Za-z0-9_-]`)."""
    if session_id:
        candidate = _INVALID_SESSION_CHAR_RE.sub("_", session_id.strip())[:64]
        if candidate and _SESSION_ID_RE.match(candidate):
            return candidate
    return f"sess_{uuid.uuid4().hex[:24]}"


def _parse_structured_string(raw: str) -> Any:
    """Parse a JSON string or Python literal string (e.g. AgentArts `responseContent`)."""
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    if stripped[0] in {"[", "{"}:
        try:
            return ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            pass
    return None


def parse_agentarts_sse(raw_text: str) -> Any:
    """Extract the best structured payload from an AgentArts `text/event-stream` response."""
    finished_payload: Any = None
    message_texts: list[str] = []

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        data_part = line[5:].strip()
        if not data_part or data_part == "[DONE]":
            continue
        try:
            event_obj = json.loads(data_part)
        except json.JSONDecodeError:
            continue
        if not isinstance(event_obj, dict):
            continue

        event_name = str(event_obj.get("event") or "").strip().lower()
        event_data = event_obj.get("data")
        if event_name == "workflow_finished" and isinstance(event_data, dict):
            outputs = event_data.get("outputs")
            if outputs is not None:
                finished_payload = {"outputs": outputs}
        elif event_name == "message" and isinstance(event_data, dict):
            text_piece = event_data.get("text")
            if isinstance(text_piece, str) and text_piece:
                message_texts.append(text_piece)

    if finished_payload is not None:
        return finished_payload

    combined_text = "".join(message_texts).strip()
    if combined_text:
        parsed = _parse_structured_string(combined_text)
        if parsed is not None:
            return parsed
        return [{"text": combined_text}]

    return []


def _infer_paper_metadata(raw: dict[str, Any]) -> tuple[str, str, str, str]:
    """Infer `(doc_id, paper_short, title, arxiv_id)` from segment metadata with clean fallbacks."""
    doc_id = str(raw.get("doc_id") or raw.get("document_id") or "").strip()
    raw_doc_name = str(
        raw.get("paper_short")
        or raw.get("document_name")
        or raw.get("file_name")
        or raw.get("source")
        or ""
    ).strip()
    paper_short = raw_doc_name
    title = str(raw.get("title") or "").strip()
    arxiv_id = str(raw.get("arxiv_id") or "").strip()
    subtitle = str(raw.get("subtitle") or "").strip()

    probe = f"{doc_id} {raw_doc_name} {title} {subtitle}".lower()
    for paper in CORE_PAPERS:
        if (
            paper.doc_id in probe
            or paper.filename.lower() in probe
            or paper.paper_short.lower() in probe
            or paper.arxiv_id in probe
        ):
            doc_id = paper.doc_id
            paper_short = paper.paper_short
            title = title or paper.title
            arxiv_id = arxiv_id or paper.arxiv_id
            break

    if not doc_id and raw_doc_name:
        stem = re.sub(r"\.pdf$", "", raw_doc_name, flags=re.IGNORECASE).strip()
        doc_id = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_").lower()

    doc_id = doc_id or "agentarts_kb"
    paper_short = paper_short or (doc_id if doc_id != "agentarts_kb" else "AgentArts KB")
    title = title or paper_short
    return doc_id, paper_short, title, arxiv_id


def sanitize_section_title(raw_section: Any) -> str:
    """Clean a chunk section heading and filter OCR/formula noise like `<E(1)` or `E(1)`."""
    text = re.sub(r"\s+", " ", str(raw_section or "")).strip()
    if not text:
        return ""

    # Strip trailing KB page-slice markers such as `(1)` or `(2)` while keeping 4-digit years.
    cleaned = _TRAILING_SLICE_INDEX_RE.sub("", text).strip()
    if not cleaned:
        return ""

    # Require at least one valid 2+ letter English word or 2+ consecutive Chinese characters.
    if not _SECTION_WORD_RE.search(cleaned):
        return ""

    # Drop angle-bracket / LaTeX / formula fragments lacking substantive heading prose.
    if _SECTION_ILLEGAL_FRAGMENT_RE.search(cleaned):
        if "<" in cleaned or ">" in cleaned:
            return ""
        if len(_SECTION_SUBSTANTIVE_WORD_RE.findall(cleaned)) < 2:
            return ""

    # Drop mostly-symbol or numeric noise fragments.
    meaningful_count = len(_SECTION_MEANINGFUL_CHAR_RE.findall(cleaned))
    if meaningful_count < 2:
        return ""
    non_space_count = len(_SECTION_NON_SPACE_RE.findall(cleaned))
    if non_space_count > 0 and (meaningful_count / non_space_count) < 0.35:
        return ""

    return cleaned


def _clean_subtitle(raw_subtitle: Any, *, doc_id: str, document_name: str) -> str:
    """Normalize AgentArts KB `subtitle` (e.g. `rag_2020\\n3 Experiments`) into a section label."""
    text = str(raw_subtitle or "").strip()
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    prefixes = {doc_id.lower()}
    if document_name:
        prefixes.add(document_name.lower())
        prefixes.add(re.sub(r"\.pdf$", "", document_name, flags=re.IGNORECASE).lower())
    if lines and lines[0].lower() in prefixes:
        lines = lines[1:]
    return sanitize_section_title(" ".join(lines).strip())


def _extract_segment_list(payload: Any) -> list[Any]:
    """Locate segment list across AgentArts SSE, `user_fields.output_list`, and JSON envelopes."""
    current = payload
    if isinstance(current, str):
        stripped = current.strip()
        if not stripped:
            return []
        if "data:" in stripped and ("\n" in stripped or stripped.startswith("data:")):
            current = parse_agentarts_sse(stripped)
        else:
            parsed = _parse_structured_string(stripped)
            if parsed is not None:
                current = parsed
            else:
                return [{"text": stripped}]

    if isinstance(current, list):
        return current

    if not isinstance(current, dict):
        return []

    # Priority: outputs.user_fields -> outputs -> data.outputs.user_fields -> data -> top-level
    containers: list[Any] = []
    outputs = current.get("outputs")
    if isinstance(outputs, dict) and isinstance(outputs.get("user_fields"), dict):
        containers.append(outputs["user_fields"])
    if outputs is not None:
        containers.append(outputs)

    data_node = current.get("data")
    if isinstance(data_node, dict):
        data_outputs = data_node.get("outputs")
        if isinstance(data_outputs, dict) and isinstance(data_outputs.get("user_fields"), dict):
            containers.append(data_outputs["user_fields"])
        if data_outputs is not None:
            containers.append(data_outputs)
        containers.append(data_node)

    if current.get("user_fields") is not None:
        containers.append(current["user_fields"])
    if current.get("result") is not None:
        containers.append(current["result"])
    containers.append(current)

    for container in containers:
        if isinstance(container, str):
            parsed_container = _parse_structured_string(container)
            if parsed_container is None:
                continue
            container = parsed_container
        if isinstance(container, list):
            return container
        if not isinstance(container, dict):
            continue
        for seg_key in _SEGMENT_KEYS:
            if seg_key not in container or container[seg_key] is None:
                continue
            raw_segments = container[seg_key]
            if isinstance(raw_segments, str):
                parsed = _parse_structured_string(raw_segments)
                if isinstance(parsed, list):
                    return parsed
                if isinstance(parsed, dict):
                    return [parsed]
                if raw_segments.strip():
                    return [{"text": raw_segments.strip()}]
                continue
            if isinstance(raw_segments, list):
                return raw_segments
            if isinstance(raw_segments, dict):
                return [raw_segments]

    return []


def parse_agentarts_segments(payload: Any) -> list[RetrievedChunk]:
    """Parse AgentArts workflow SSE / JSON response payload into canonical `RetrievedChunk`s."""
    raw_segments = _extract_segment_list(payload)
    results: list[RetrievedChunk] = []

    for idx, item in enumerate(raw_segments, start=1):
        if isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            raw_dict: dict[str, Any] = {"text": text}
        elif isinstance(item, dict):
            raw_dict = dict(item)
            nested_meta = raw_dict.get("metadata")
            if isinstance(nested_meta, dict):
                raw_dict = {**nested_meta, **raw_dict}
            text = str(
                raw_dict.get("content")
                or raw_dict.get("text")
                or raw_dict.get("segment")
                or raw_dict.get("chunk_text")
                or raw_dict.get("snippet")
                or ""
            ).strip()
            if not text:
                continue
        else:
            continue

        raw_score = (
            raw_dict.get("score")
            if raw_dict.get("score") is not None
            else raw_dict.get("similarity", raw_dict.get("relevance_score"))
        )
        try:
            score = float(raw_score) if raw_score is not None else round(1.0 / idx, 6)
        except (TypeError, ValueError):
            score = round(1.0 / idx, 6)

        doc_id, paper_short, title, arxiv_id = _infer_paper_metadata(raw_dict)
        document_name = str(
            raw_dict.get("document_name") or raw_dict.get("file_name") or ""
        ).strip()

        raw_page = raw_dict.get("page")
        if raw_page is None:
            raw_page = raw_dict.get("page_number")
        has_explicit_page = False
        page = 1
        if raw_page is not None and str(raw_page).strip() != "":
            try:
                parsed_page = int(raw_page)
                if parsed_page >= 1:
                    page = parsed_page
                    has_explicit_page = True
            except (TypeError, ValueError):
                pass

        raw_chunk_idx = raw_dict.get("chunk_index") or idx
        try:
            chunk_index = max(1, int(raw_chunk_idx))
        except (TypeError, ValueError):
            chunk_index = idx

        explicit_chunk_id = str(
            raw_dict.get("chunk_id")
            or raw_dict.get("segment_id")
            or raw_dict.get("id")
            or ""
        ).strip()
        if explicit_chunk_id:
            chunk_id = explicit_chunk_id
        elif has_explicit_page:
            chunk_id = f"{doc_id}_p{page:02d}_c{chunk_index:02d}"
        else:
            chunk_id = f"{doc_id}_kb_{idx:02d}"

        raw_section = str(raw_dict.get("section") or raw_dict.get("heading") or "").strip()
        section = sanitize_section_title(raw_section)
        if not section and raw_dict.get("subtitle"):
            section = _clean_subtitle(
                raw_dict.get("subtitle"),
                doc_id=doc_id,
                document_name=document_name,
            )

        citation_label = None if has_explicit_page else f"[{paper_short}, KB]"

        chunk = Chunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            paper_short=paper_short,
            title=title,
            arxiv_id=arxiv_id,
            page=page,
            section=section,
            chunk_index=chunk_index,
            text=text,
            bbox=raw_dict.get("bbox") if isinstance(raw_dict.get("bbox"), list) else None,
            source_type=str(raw_dict.get("source_type") or "agentarts_kb"),
            citation_label=citation_label,
        )

        meta: dict[str, Any] = {
            "backend": "agentarts_kb",
            "raw_keys": sorted(raw_dict.keys()),
            "has_explicit_page": has_explicit_page,
        }
        if document_name:
            meta["document_name"] = document_name
        for passthrough_key in (
            "document_name",
            "subtitle",
            "knowledge_base_id",
            "file_id",
            "knowledge_base_type",
        ):
            if raw_dict.get(passthrough_key) is not None:
                meta[passthrough_key] = raw_dict[passthrough_key]

        results.append(
            RetrievedChunk(
                chunk=chunk,
                score=score,
                rank=idx,
                retriever_name="agentarts_kb",
                metadata=meta,
            )
        )

    return results


class AgentArtsKBRetriever:
    """Retriever backed by a published Huawei Cloud AgentArts Knowledge Base workflow API."""

    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        invoke_mode: str = "published",
        input_key: str = "query",
        payload_style: Literal["flat", "inputs"] = "flat",
        default_session_id: str | None = None,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not endpoint.strip():
            raise ValueError("AGENTARTS_KB_ENDPOINT must be configured for AgentArtsKBRetriever")
        if not api_key.strip():
            raise ValueError("AGENTARTS_KB_API_KEY must be configured for AgentArtsKBRetriever")
        self.endpoint = endpoint.strip()
        self._api_key = api_key.strip()
        self.invoke_mode = invoke_mode.strip() or "published"
        self.input_key = input_key.strip() or "query"
        self.payload_style: Literal["flat", "inputs"] = (
            "inputs" if str(payload_style).strip().lower() == "inputs" else "flat"
        )
        self.default_session_id = normalize_session_id(default_session_id)
        self.timeout = timeout
        self._http_client = http_client

    def index(self, chunks: Sequence[Chunk]) -> None:
        """AgentArts KB indexing is managed via the AgentArts console upload workflow."""
        _ = chunks
        raise NotImplementedError(
            "AgentArtsKBRetriever queries a managed AgentArts Knowledge Base workflow API; "
            "upload documents in the Huawei Cloud AgentArts console instead of calling index()."
        )

    def _build_request_body(self, query: str) -> dict[str, Any]:
        if self.payload_style == "inputs":
            return {"inputs": {self.input_key: query}}
        return {self.input_key: query}

    def retrieve(
        self,
        query: str,
        top_k: int = 12,
        filters: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
        trace_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Invoke the published AgentArts KB workflow API and map segments to `RetrievedChunk`."""
        if top_k <= 0:
            return []

        effective_session = normalize_session_id(
            session_id
            or (str(filters["session_id"]) if filters and "session_id" in filters else None)
            or self.default_session_id
        )
        effective_trace = trace_id or (
            str(filters["trace_id"]) if filters and "trace_id" in filters else None
        )

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "x-hw-agentarts-session-id": effective_session,
        }
        if self.invoke_mode:
            headers["X-Invoke-Mode"] = self.invoke_mode
        if effective_trace:
            headers["X-Request-Id"] = effective_trace

        body = self._build_request_body(query)

        if self._http_client is not None:
            response = self._http_client.post(self.endpoint, headers=headers, json=body)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(self.endpoint, headers=headers, json=body)

        response.raise_for_status()

        content_type = str(response.headers.get("content-type") or "").lower()
        if "text/event-stream" in content_type:
            segments = parse_agentarts_segments(response.text)
        else:
            try:
                segments = parse_agentarts_segments(response.json())
            except ValueError:
                segments = parse_agentarts_segments(response.text)

        # Optional client-side metadata filtering (e.g. doc_id / paper_short)
        if filters:
            filtered: list[RetrievedChunk] = []
            for item in segments:
                keep = True
                for key, expected in filters.items():
                    if key in {"session_id", "trace_id"}:
                        continue
                    if getattr(item.chunk, key, None) != expected:
                        keep = False
                        break
                if keep:
                    filtered.append(item)
            segments = filtered

        return [
            item.model_copy(update={"rank": idx})
            for idx, item in enumerate(segments[:top_k], start=1)
        ]
