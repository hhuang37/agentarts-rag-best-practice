# `grade_evidence` 证据门控模块技术参考文档

本文档记录 `agentarts-rag-best-practice` 仓库中 `grade_evidence`（在线 LLM-as-a-Judge）节点的完整实现，覆盖架构定位、数据流、状态字段、System Prompt 双向边界校准、JSON 解析与兜底规则、条件路由、离线演示实现以及客户技术答疑速查。所有代码片段与行号均与当前仓库源码一致。

---

## 1. 核心定位

### 1.1 在线证据门控 vs. 离线评测 LLM Judge

`grade_evidence` 是 LangGraph 主链路中的**在线实时门控节点**（对应 Corrective RAG 中的证据充分性判定），在生成回答之前拦截缺乏依据的提问，直接路由到 `safe_refuse` 安全拒答节点。它与离线评测阶段（例如将 `eval/exporter.py` 导出的 CSV/JSONL 导入 AgentArts 离线评估或使用外部裁判模型打分）的 LLM Judge 承担完全不同的职责：

| 维度 | 在线证据门控（`grade_evidence`） | 离线评测 LLM Judge（如 AgentArts 离线评估 / Ragas） |
| --- | --- | --- |
| 执行时机 | 每次用户请求实时串行执行，位于 `rerank` 之后、`generate_with_citations` 之前 | 批量回归评测时异步执行，在回答生成之后 |
| 输入内容 | 仅看 `query` 与 Top-N 检索重排切片（默认 `final_top_n=4`），此时尚未生成回答 | 看 `input`、`context`、`actual_output` 及可选 `reference_output` |
| 输出目标 | 二元路由决策（`sufficient` / `insufficient`）+ 面向用户的简短 `reason` | 多维质量分（如 Faithfulness、Relevance、Correctness）与聚合报表 |
| 失败影响 | 直接影响线上体验：误拒（False Negative）会拦截正常问题；漏拒（False Positive）会导致幻觉进入生成阶段 | 仅影响离线指标统计，不阻塞线上请求 |
| 延迟与确定性要求 | 极低温（`temperature=0.01`）、精简 JSON 输出、必须具备解析失败兜底 | 可容忍更高延迟与更长评语 |

### 1.2 为什么不用检索/重排分数硬卡阈值

源码中 `grade_evidence` 节点与两个 LLM 客户端**均未设置任何检索分数或重排分数阈值**，原因有三点：

1. **多后端分数不可比**：本项目支持 `local_hybrid`（Qdrant + BM25 + RRF 融合分）、`local_bge`（`bge-reranker-v2-m3-int8` logit/sigmoid 分数）、`api` 重排分数以及 `agentarts_kb` 云端知识库工作流分数。不同检索与重排后端的分数量纲和分布区间差异大，单一硬阈值无法跨模式复用。
2. **语义相关不等于事实可答**：对于“2026 年商业模型推理单价”“微软 GraphRAG 的 HotpotQA F1”或“AgentArts 记忆库并发 QPS/SLA”等库外问题，向量与关键词检索依然会返回高相似度的 `RAG` 或 `LoRA` 切片（因为共享“推理”“RAG”“记忆”等词）。仅靠分数无法区分“主题接近”与“证据确实包含所问事实”。
3. **跨论文对比需要结构化覆盖校验**：例如“对比 RAG 和 LoRA 分别解决什么问题”这类查询，即使 Top-4 全部高分命中其中一篇论文、另一篇命中 0 条，平均分依然很高。在线 LLM 门控可以直接逐篇核对是否满足覆盖要求，避免带偏或编造缺失论文的内容。

---

## 2. 端到端数据流与状态字段

### 2.1 图拓扑与执行路径

```mermaid
flowchart LR
    R["rerank (Top-N 切片)"] --> G["grade_evidence (证据门控)"]
    G --> D{"_route_after_grading"}
    D -->|"evidence_status == 'sufficient'"| GEN["generate_with_citations"]
    D -->|"其他（含 'insufficient'）"| REF["safe_refuse (安全拒答)"]
    GEN --> MEM["save_memory"]
    REF --> MEM
```

节点执行顺序由 `src/agentarts_rag/graph/workflow.py` 中的 `RagWorkflow._compile_graph()` 显式装配：

1. `rerank` 输出 Top-N 候选切片（默认 `final_top_n=4`），序列化写入 `state["selected_contexts"]`。
2. `grade_evidence` 反序列化 `selected_contexts`，根据 `state["query"]` 与 `state["response_lang"]` 解析语言，按需透传 `model_name` 与 `reasoning_effort`，调用 `llm_client.grade_evidence(...)` 得到 `EvidenceGrade`。
3. `_route_after_grading` 检查 `state.get("evidence_status") == "sufficient"`：成立则进入 `generate_with_citations`，否则进入 `safe_refuse`（将 `evidence_reason` 拼入拒答话术，并将 `citations` 置空）。
4. 两条分支最终汇合至 `save_memory` 后结束。

### 2.2 `EvidenceGrade` 输出契约

定义于 `src/agentarts_rag/llm/client.py:347-356`：

| 字段 | 类型 | 默认值 / 约束 | 说明 |
| --- | --- | --- | --- |
| `status` | `Literal["sufficient", "insufficient"]` | 必填 | 门控判定结果，直接决定下游条件路由 |
| `reason` | `str` | 必填 | 判定理由；在 `insufficient` 路径中会被 `safe_refuse` 直接展示给用户 |
| `confidence` | `float` | `1.0`（范围 `0.0..1.0`） | 置信度；在线 JSON 解析成功时固定 `0.9`，空切片与解析异常兜底时为 `1.0`，离线 mock 按规则计算 |
| `model_name` | `str` | `""` | 实际执行的模型名称 |
| `reasoning_effort` | `str` | `""` | 实际透传的推理强度（`low` / `medium` / `high` 或空串） |
| `reasoning_chars` | `int` | `0`（`>= 0`） | 隐藏推理内容字符数（取自 `reasoning_content` 或 `<think>` 块，在线监控用） |
| `token_usage` | `dict[str, int]` | `{}` | 本次门控调用的 `prompt_tokens` / `completion_tokens` / `total_tokens` |

### 2.3 `RagAgentState` 写入字段与 OTel Span 属性

`grade_evidence` 节点（`src/agentarts_rag/graph/nodes.py:298-350`）完成调用后，向 LangGraph 状态与 OpenTelemetry Span 写入如下字段：

| 目标位置 | 字段 / 属性名 | 来源与说明 |
| --- | --- | --- |
| `RagAgentState` 返回值 | `evidence_status` | `grade.status`（`"sufficient"` 或 `"insufficient"`） |
| `RagAgentState` 返回值 | `evidence_reason` | `grade.reason` |
| `RagAgentState` 返回值 | `llm_model` | `grade.model_name` 或请求模型 / 客户端默认模型 |
| `RagAgentState` 返回值 | `reasoning_effort` | `grade.reasoning_effort` 或请求值 |
| `RagAgentState` 返回值 | `reasoning_chars` | `grade.reasoning_chars`（供后续 `generate_with_citations` 累加） |
| `RagAgentState` 返回值 | `node_timings["grade_evidence"]` | 节点耗时（毫秒，保留 3 位小数） |
| OTel Span (`grade_evidence`) | `openinference.span.kind` | 固定 `"LLM"` |
| OTel Span (`grade_evidence`) | `evidence.status` / `evidence.reason` / `evidence.confidence` / `evidence.context_count` | 判定状态、理由、置信度与输入切片数 |
| OTel Span (`grade_evidence`) | `llm.model_name` / `llm.reasoning_effort` / `llm.reasoning_chars` | 模型与推理观测属性 |
| OTel Span (`grade_evidence`) | `llm.token_count.prompt` / `.completion` / `.total` | 通过 `_apply_token_usage_attrs` 写入 |
| Trace 根级补充属性 | `evidence.status` | `RagWorkflow.invoke` 在 `finish_trace` 时一并上报（`workflow.py:161`） |

---

## 3. 完整代码索引表

| 模块职责 | 文件路径 | 函数 / 类 / 常量名 | 行号 |
| --- | --- | --- | --- |
| LangGraph 节点实现 | `src/agentarts_rag/graph/nodes.py` | `build_graph_nodes` -> `grade_evidence` | L298–L350 |
| 可选参数兼容探测 | `src/agentarts_rag/graph/nodes.py` | `_accepts_kwarg` | L25–L39 |
| 安全拒答下游节点 | `src/agentarts_rag/graph/nodes.py` | `build_graph_nodes` -> `safe_refuse` | L406–L452 |
| 图状态定义 | `src/agentarts_rag/graph/state.py` | `RagAgentState` | L8–L34 |
| 条件路由函数 | `src/agentarts_rag/graph/workflow.py` | `_route_after_grading` | L26–L31 |
| 状态图边装配 | `src/agentarts_rag/graph/workflow.py` | `RagWorkflow._compile_graph` | L61–L94（边绑定 L80–L89） |
| 结构化输出模型 | `src/agentarts_rag/llm/client.py` | `EvidenceGrade` | L347–L356 |
| LLM 协议接口 | `src/agentarts_rag/llm/client.py` | `BaseLLMClient.grade_evidence` | L375–L384 |
| 响应语言解析 | `src/agentarts_rag/llm/client.py` | `resolve_response_language` | L78–L90 |
| 推理标签与围栏正则 | `src/agentarts_rag/llm/client.py` | `_THINK_BLOCK_RE` / `_UNCLOSED_THINK_RE` / `_CODE_FENCE_RE` | L141–L144 |
| 推理内容剥离与计数 | `src/agentarts_rag/llm/client.py` | `strip_thinking_content` / `extract_reasoning_chars` / `extract_message_content` | L147–L154, L216–L237 |
| 保留 `reasoning_content` 适配器 | `src/agentarts_rag/llm/client.py` | `_ReasoningAwareChatOpenAI` | L240–L262 |
| 索引引用角标格式化 | `src/agentarts_rag/llm/client.py` | `format_indexed_citation` | L548–L552 |
| 在线证据上下文拼装 | `src/agentarts_rag/llm/client.py` | `OpenAICompatibleLLMClient._format_contexts` | L1257–L1267 |
| 在线 Chat 底层调用 | `src/agentarts_rag/llm/client.py` | `OpenAICompatibleLLMClient._invoke_chat` | L1181–L1255 |
| 在线 LLM 门控主实现 | `src/agentarts_rag/llm/client.py` | `OpenAICompatibleLLMClient.grade_evidence` | L1269–L1367 |
| 离线库外规则表 | `src/agentarts_rag/llm/client.py` | `_OUT_OF_CORPUS_PATTERNS` | L104–L120 |
| 离线确定性门控实现 | `src/agentarts_rag/llm/client.py` | `DeterministicMockLLMClient.grade_evidence` | L793–L907 |
| 离线分词与论文名探测 | `src/agentarts_rag/retrieval/tokenizer.py` | `tokenize` / `detect_mentioned_papers` | L156–L196 |
| 运行时在线/离线切换 | `src/agentarts_rag/runtime/server.py` | `_resolve_offline_mode` / `_build_runtime_llm` | L57–L91 |

---

## 4. 输入组装与 System Prompt 双向边界校准

### 4.1 节点入参与动态转发逻辑

`grade_evidence` 节点不会把原始检索分数或历史对话记忆传给门控模型，只传入当前 `query` 和 `selected_contexts`。另外，通过 `_accepts_kwarg` 做签名探测，保证自定义或旧版测试 double 不会因未声明新关键字参数而报错；仅当请求模型 `requested_model` 与客户端默认模型 `llm_client.model` 不同时才显式透传 `model_name`。

### 4.2 证据上下文组装（`_format_contexts`）

代码位置：`src/agentarts_rag/llm/client.py:1257-1267`

```python
    def _format_contexts(self, contexts: Sequence[RetrievedChunk]) -> str:
        blocks: list[str] = []
        for rank, item in enumerate(_dedupe_contexts(contexts), start=1):
            c = item.chunk
            section = sanitize_section_title(c.section)
            badge = format_indexed_citation(item, rank=rank)
            blocks.append(
                f"[Evidence {rank}] {badge} "
                f"(chunk_id={c.chunk_id}, section={section})\n{c.text}"
            )
        return "\n\n".join(blocks)
```

实现细节：
- 先调用 `_dedupe_contexts(contexts)` 按 `chunk_id` 去重，再按 `1..N` 顺次编号。
- `badge` 由 `format_indexed_citation` 生成：本地 PDF 切片为 `[paper_short, p. {page} #{rank}]`，无显式页码的云端 KB 切片为 `[paper_short, KB #{rank}]`。
- 传入的是完整 `c.text` 原文（不做 220–260 字 snippet 截断），也不附加检索/重排数值分数。

### 4.3 双向边界校准设计

在线门控最常见的工程问题有两种：一是“过度保守”导致把库内正常机理题误拒（例如论文摘录讲清了 LoRA 的低秩注入机制，但未穷举全部部署缺点）；二是“过度宽松”导致把库外价格、SLA 或漏检一篇论文的对比题放进生成阶段引发编造。

`OpenAICompatibleLLMClient.grade_evidence` 在 System Prompt 中用两条对称硬规则锁死边界：
- **正向必放规则（`sufficient`）**：只要摘录覆盖问题核心机制，且多论文对比题中**每一篇被点名的论文**都有至少 1 条实质命中，就**必须**判为 `sufficient`。明确禁止因为“未穷举所有缺点、工程细节或对比维度”而拒答；未展开的细节留给下游生成器如实说明。
- **负向封口规则（`insufficient`）**：严格限定仅允许在三类场景下拒答：
  1. `a)` 明确询问库外事实、外部论文/模型（如 DeepSeek、GPT-5、GraphRAG）、商业授权/报价/日期（如 2026 报价）、SLA/QPS/云服务配额，或摘录中完全缺失的具体指标数字；
  2. `b)` 多论文对比题中，被点名的某篇目标论文在检索片段里完全缺失（0 条命中）；
  3. `c)` 检索片段与问题主题完全无关。
- **调用参数与语言约束**：强制 `temperature=0.01` 提升判定稳定性，底层 `_invoke_chat` 自动携带 `extra_body={"reasoning_split": True}`；根据 `resolve_response_language(query, response_lang)` 动态追加语言要求，英文模式下要求 `reason` 为简洁专业英文且零中文字符，中文模式下要求简洁中文。

### 4.4 真实原代码：`OpenAICompatibleLLMClient.grade_evidence`（Prompt 构建与调用段）

代码位置：`src/agentarts_rag/llm/client.py:1269-1340`

```python
    def grade_evidence(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
        *,
        response_lang: str | None = None,
        model_name: str | None = None,
        reasoning_effort: str | None = None,
    ) -> EvidenceGrade:
        resolved_lang = resolve_response_language(query, response_lang)
        normalized_model = normalize_llm_model(model_name)
        effective_model = normalized_model or self.model
        effective_effort = normalize_reasoning_effort(reasoning_effort)
        if not contexts:
            return EvidenceGrade(
                status="insufficient",
                reason=(
                    "No retrieved contexts available."
                    if resolved_lang != "zh"
                    else "未检索到任何论文片段，无法提供有依据的回答。"
                ),
                confidence=1.0,
                model_name=effective_model,
                reasoning_effort=effective_effort or "",
                reasoning_chars=0,
            )

        language_instruction = (
            '\nLanguage requirement: Write the `reason` field value in concise, '
            "professional English with zero Chinese characters."
            if resolved_lang == "en"
            else '\n语言要求：请用简洁中文填写 `reason` 字段的值。'
        )
        system_prompt = (
            "You are a calibrated RAG evidence gatekeeper for a 4-paper corpus "
            "(Attention Is All You Need, RAG, LoRA, ReAct).\n"
            "Decision rules (apply strictly):\n"
            "1. `sufficient` (REQUIRED whenever applicable): the retrieved excerpts "
            "cover the core mechanism(s) the query asks about; for a multi-paper "
            "comparison, every paper explicitly named in the query has at least one "
            "substantive excerpt hit. If this holds, you MUST return `sufficient` — "
            "even when the excerpts do not exhaustively list every implementation "
            "drawback, engineering detail, or comparison dimension. Partial coverage "
            "of those details is NOT a reason to return `insufficient`; the answer "
            "generator will truthfully note what the excerpts do not cover.\n"
            "2. `insufficient` (ONLY for these three cases):\n"
            "   a) the query explicitly asks for out-of-corpus facts, external "
            "papers/models (e.g. DeepSeek, GPT-5, GraphRAG), commercial licensing/"
            "pricing/dates (e.g. 2026 pricing), SLA/QPS/cloud-service quotas, or "
            "specific metric numbers completely absent from the excerpts;\n"
            "   b) in a multi-paper comparison, a target paper named in the query is "
            "completely missing from the retrieved excerpts (0 snippets);\n"
            "   c) the retrieved snippets are completely unrelated to the query topic.\n"
            "Never reject an on-topic conceptual mechanism question merely because "
            "some sub-details (e.g. drawbacks) are not fully enumerated. Do not "
            "invent any other rejection criteria.\n"
            'Respond ONLY with valid JSON: '
            '{"status": "sufficient"|"insufficient", "reason": "..."}'
            f"{language_instruction}"
        )
        user_prompt = (
            f"User Query:\n{query}\n\n"
            f"Retrieved Evidence:\n{self._format_contexts(contexts)}"
        )
        raw, usage, reasoning_chars = self._invoke_chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.01,
            model_name=normalized_model,
            reasoning_effort=effective_effort,
        )
```

---

## 5. 结构化 JSON 解析与双层安全兜底

为了兼容不同 OpenAI-compatible 推理模型（部分端点不支持 `response_format: json_schema` 或会在正文内嵌 `<think>` 与 Markdown 代码围栏），`OpenAICompatibleLLMClient.grade_evidence` 未依赖厂商专属的 `with_structured_output`，而是采用**前置快路径 + 文本净化 + JSON 严格解析 + 异常启发式兜底**的多层防线：

1. **零调用快路径（空切片短路）**：当 `not contexts` 时直接返回 `EvidenceGrade(status="insufficient", confidence=1.0, reasoning_chars=0)`，跳过 LLM 请求，节省延迟与 Token。
2. **剥离推理内容（`<think>` 与 `reasoning_content`）**：`_invoke_chat` 在返回正文前调用 `extract_message_content` -> `strip_thinking_content`，移除完整 `<think>...</think>` 以及未闭合的 `<think>...` 截断尾部；若模型通过 OpenAI 兼容扩展字段返回 `reasoning_content` / `reasoning_details`，`_ReasoningAwareChatOpenAI` 会将其保留在 `additional_kwargs` 并由 `extract_reasoning_chars` 统计字符数，同时不会污染 JSON 正文。
3. **去除代码围栏**：使用 `_CODE_FENCE_RE`（```` ^```(?:json)?\s*|\s*```$ ````）剥离模型包裹的 ```` ```json ... ``` ````。
4. **正则提取与严格校验（第一层解析）**：使用 `re.search(r"\{.*\}", cleaned, re.DOTALL)` 提取最外层 JSON 对象并 `json.loads`。对 `status` 字段执行**严格小写等值校验**（仅当 `parsed.get("status") == "sufficient"` 时才判充分，其余任意值或大小写偏差一律归为 `"insufficient"`），默认偏向安全拒答（Fail-Safe）。解析成功时 `confidence` 固定为 `0.9`。
5. **子串启发式兜底（第二层兜底）**：若 JSON 语法损坏导致 `json.loads` 或任意解析步骤抛异常，进入 `except Exception` 分支。仅当 `raw_lower` 中包含 `"sufficient"` 且**不包含** `"insufficient"` 时才判 `"sufficient"`，否则一律判 `"insufficient"`；`reason` 回退为 `cleaned or "Unable to parse grader JSON"`，`confidence` 使用 Pydantic 默认值 `1.0`。需要注意，上游网络或 API 异常本身不在该 `try` 块内捕获，会向上传播。

### 5.1 真实原代码：推理内容剥离工具

代码位置：`src/agentarts_rag/llm/client.py:141-154, 231-237`

```python
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_INNER_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def strip_thinking_content(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks emitted by reasoning models."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned.lower():
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()
```

```python
def extract_message_content(message: Any) -> str:
    """Extract clean assistant content from a LangChain AIMessage or OpenAI chat message.

    Safely ignores separate `reasoning_content` fields (both top-level attributes and
    `additional_kwargs["reasoning_content"]`) and strips inline `<think>` tags.
    """
    return strip_thinking_content(_extract_raw_content_text(message))
```

### 5.2 真实原代码：JSON 解析与双层兜底段

代码位置：`src/agentarts_rag/llm/client.py:1341-1367`

```python
        cleaned = _CODE_FENCE_RE.sub("", raw).strip()
        try:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            parsed = json.loads(match.group(0) if match else cleaned)
            status = "sufficient" if parsed.get("status") == "sufficient" else "insufficient"
            reason = str(parsed.get("reason") or cleaned)
            return EvidenceGrade(
                status=status,
                reason=reason,
                confidence=0.9,
                model_name=effective_model,
                reasoning_effort=effective_effort or "",
                reasoning_chars=reasoning_chars,
                token_usage=usage,
            )
        except Exception:
            raw_lower = cleaned.lower()
            is_suff = "sufficient" in raw_lower and "insufficient" not in raw_lower
            status = "sufficient" if is_suff else "insufficient"
            return EvidenceGrade(
                status=status,
                reason=cleaned or "Unable to parse grader JSON",
                model_name=effective_model,
                reasoning_effort=effective_effort or "",
                reasoning_chars=reasoning_chars,
                token_usage=usage,
            )
```

---

## 6. 条件路由与离线演示模式实现

### 6.1 条件路由函数（`_route_after_grading`）

代码位置：`src/agentarts_rag/graph/workflow.py:26-31` 及边装配 `L80-L89`

```python
def _route_after_grading(
    state: RagAgentState,
) -> Literal["generate_with_citations", "safe_refuse"]:
    if state.get("evidence_status") == "sufficient":
        return "generate_with_citations"
    return "safe_refuse"
```

```python
        builder.add_edge("rerank", "grade_evidence")
        builder.add_conditional_edges(
            "grade_evidence",
            _route_after_grading,
            {
                "generate_with_citations": "generate_with_citations",
                "safe_refuse": "safe_refuse",
            },
        )
```

路由语义同样采用白名单放行：只有明确等于 `"sufficient"` 才进入引用生成，任何空值或异常值都会落入 `safe_refuse`。

### 6.2 离线演示模式（`DeterministicMockLLMClient.grade_evidence`）

当 `RAG_RUNTIME_OFFLINE=true`，或未配置在线 LLM 凭据且 `RAG_OFFLINE_MODE=true`（`server.py:_resolve_offline_mode`），或在单测中直接实例化未注入 `llm_client` 的 `RagWorkflow` 时，系统自动切换至 `DeterministicMockLLMClient`。

其门控按固定 5 步确定性规则执行，零外部 API 费用：
1. **库外实体正则拦截（`_OUT_OF_CORPUS_PATTERNS`）**：命中 2026 商业模型报价（DeepSeek-R1 / GPT-5）、微软 GraphRAG 或 AgentArts 并发 QPS/SLA 三类正则时，直接拒答（`confidence=0.98`）。
2. **空切片拦截**：`not contexts` 直接拒答（`confidence=1.0`）。
3. **双语词项重合度校验**：将 `query` 做双语概念扩展分词（`tokenize(query, expand_bilingual=True)`），与切片的 `paper_short + section + text`（不扩展）求交集；交集数小于 `self.min_token_overlap`（默认 `2`）时拒答（`confidence=0.85`）。
4. **点名论文存在性校验**：用 `detect_mentioned_papers(query)` 提取查询提到的 `doc_id`，若与检索片段的 `doc_id` 集合交集为空，则拒答（`confidence=0.9`）。注意与在线 LLM 的差异：离线 mock 仅检查“至少命中 1 篇点名论文”，而在线 Prompt 要求多论文对比题中“每篇被点名的论文均须命中”。
5. **放行并计算置信度**：通过上述 4 关后返回 `sufficient`，置信度按 `min(0.99, 0.65 + coverage_ratio * 0.35)` 计算，其中 `coverage_ratio = round(overlap / max(1, len(query_tokens)), 3)`。

代码位置：`src/agentarts_rag/llm/client.py:786-907`

```python
class DeterministicMockLLMClient:
    """Zero-cost deterministic offline LLM for grading, grounded answers, and memory tests."""

    def __init__(self, min_token_overlap: int = 2) -> None:
        self.min_token_overlap = min_token_overlap
        self.model = "deterministic-offline-mock"

    def grade_evidence(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
        *,
        response_lang: str | None = None,
        model_name: str | None = None,
        reasoning_effort: str | None = None,
    ) -> EvidenceGrade:
        lowered_query = query.lower()
        resolved_lang = resolve_response_language(query, response_lang)
        effective_model = normalize_llm_model(model_name) or self.model
        effective_effort = normalize_reasoning_effort(reasoning_effort) or ""
        reasoning_chars = _mock_reasoning_chars(
            effective_model,
            effective_effort,
            stage="grade",
        )

        # 1. Explicit out-of-corpus entity/topic check (guards against false positives)
        for pattern, zh_description, en_description in _OUT_OF_CORPUS_PATTERNS:
            if re.search(pattern, lowered_query, re.IGNORECASE):
                reason = (
                    f"问题涉及 4 篇论文未收录的外部信息（{zh_description}），"
                    "检索证据不足以支撑作答。"
                    if resolved_lang == "zh"
                    else (
                        "The question asks for out-of-corpus external information not covered "
                        f"by the 4 papers ({en_description}); the retrieved evidence is "
                        "insufficient to support an answer."
                    )
                )
                return EvidenceGrade(
                    status="insufficient",
                    reason=reason,
                    confidence=0.98,
                    model_name=effective_model,
                    reasoning_effort=effective_effort,
                    reasoning_chars=reasoning_chars,
                )

        if not contexts:
            return EvidenceGrade(
                status="insufficient",
                reason=(
                    "未检索到任何论文片段，无法提供有依据的回答。"
                    if resolved_lang == "zh"
                    else "No paper excerpts were retrieved; a grounded answer cannot be provided."
                ),
                confidence=1.0,
                model_name=effective_model,
                reasoning_effort=effective_effort,
                reasoning_chars=reasoning_chars,
            )

        # 2. Lexical grounding check between query concepts and selected contexts
        query_tokens = set(tokenize(query, expand_bilingual=True))
        context_tokens: set[str] = set()
        for item in contexts:
            context_tokens.update(
                tokenize(
                    f"{item.chunk.paper_short} {item.chunk.section} {item.chunk.text}",
                    expand_bilingual=False,
                )
            )
        overlap = len(query_tokens & context_tokens)
        if overlap < self.min_token_overlap:
            return EvidenceGrade(
                status="insufficient",
                reason=(
                    f"Top-{len(contexts)} 证据与问题的核心术语重合度过低"
                    f"（overlap={overlap}），无法严谨作答。"
                    if resolved_lang == "zh"
                    else (
                        f"Top-{len(contexts)} evidence has too little core-term overlap with "
                        f"the question (overlap={overlap}) to support a rigorous answer."
                    )
                ),
                confidence=0.85,
                model_name=effective_model,
                reasoning_effort=effective_effort,
                reasoning_chars=reasoning_chars,
            )

        # 3. For explicit cross-document queries, verify at least one mentioned paper is present
        mentioned = set(detect_mentioned_papers(query))
        present_papers = {item.chunk.doc_id for item in contexts}
        if mentioned and not (mentioned & present_papers):
            return EvidenceGrade(
                status="insufficient",
                reason=(
                    "检索片段未覆盖问题所指定的目标论文。"
                    if resolved_lang == "zh"
                    else "Retrieved excerpts do not cover the target paper named in the question."
                ),
                confidence=0.9,
                model_name=effective_model,
                reasoning_effort=effective_effort,
                reasoning_chars=reasoning_chars,
            )

        coverage_ratio = round(overlap / max(1, len(query_tokens)), 3)
        return EvidenceGrade(
            status="sufficient",
            reason=(
                f"Top-{len(contexts)} 论文片段覆盖问题核心概念"
                f"（overlap={overlap}, ratio={coverage_ratio}）。"
                if resolved_lang == "zh"
                else (
                    f"Top-{len(contexts)} paper excerpts cover the query's core concepts "
                    f"(overlap={overlap}, ratio={coverage_ratio})."
                )
            ),
            confidence=min(0.99, 0.65 + coverage_ratio * 0.35),
            model_name=effective_model,
            reasoning_effort=effective_effort,
            reasoning_chars=reasoning_chars,
        )
```

---

## 7. 客户汇报 / 技术答疑速查要点

### Q1：多加一次 `grade_evidence` LLM 调用，会不会明显拉高延迟和成本？怎么控制？
- 门控节点输入仅包含 Top-N 切片（默认 4 条），输出只需要 2 个极短 JSON 字段（`status` 和一句话 `reason`），Token 消耗远小于正文生成。
- 空切片时直接短路返回，不消耗任何 LLM 调用；调用时使用 `temperature=0.01`，且支持按请求传入轻量模型或较低 `reasoning_effort`（如 `low`）平衡成本与精度。
- 拦截下来的库外问题直接走零 LLM 调用的 `safe_refuse` 模板节点，反而省掉了长回答生成阶段的 Token 和耗时。

### Q2：如果门控模型输出格式跑偏、带 `<think>` 思考过程或者没按合法 JSON 返回，线上会崩溃吗？
- 不会。客户端先剥离 `<think>...</think>` 及未闭合标签，再去除 Markdown 代码围栏，再用正则提取 JSON 对象。
- 即使 JSON 彻底损坏，异常分支也会退化为子串安全检查（仅当出现 `sufficient` 且不含 `insufficient` 才放行），默认 Fail-Safe 走向 `safe_refuse`，不会把未校验的幻觉内容放进生成节点。

### Q3：为什么不直接在重排模型后面设一个 `score > 0.5` 的阈值，而是要用 LLM 做门控？
- 重排分数只衡量“文本相关性”，无法判断“证据是否包含用户要的具体事实”。例如问“2026 年模型报价”或“对比两篇论文但漏召回其中一篇”，重排分数可能依然偏高。
- 同时系统兼容本地 ONNX 重排、API 重排和 AgentArts 云端知识库内置重排，各后端分数量纲不统一。用在线 LLM 做语义与覆盖面门控，既解耦检索后端，又能把“主题沾边但缺乏实据”的边界问题拦下来。

### Q4：门控太严会不会把正常问题也误杀？Prompt 是怎么防误拒的？
- System Prompt 做了双向边界校准：不仅列明了仅允许拒答的 3 种封闭情形（库外事实/缺失指标、对比题缺失目标论文、完全无关），还明确规定“只要核心机制与被点名论文已命中，就必须判 `sufficient`”。
- 对于摘录未穷举的次要缺点或工程细节，门控放行，由下游 `generate_with_citations` 如实注明“当前论文摘录未直接展开该细节”，避免出现“能答八成却整题拒答”的僵硬体验。
