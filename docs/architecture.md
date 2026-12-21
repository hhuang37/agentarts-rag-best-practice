# AgentArts RAG 最佳实践架构方案与五幕演示故事

本项目位于 `<repo-root>`，围绕 **4 篇国民级 AI 经典论文**（*Attention Is All You Need*、*RAG*、*LoRA*、*ReAct*），构建一套高可读、可复现、可对照评测的 **Python + LangGraph + MiniMax Token Plan + 本机开源 ONNX 检索重排 + 华为云 AgentArts** RAG 最佳实践参考工程。

---

## 1. 目标、技术栈与工程边界

- **主技术栈（Phase 2 已全部落地）**：
  - **应用编排**：Python 3.10+ · **LangGraph** 7 节点显式状态图（含 `MemorySaver` 检查点）。
  - **对话与证据门控 LLM**：厂商无关 OpenAI 兼容接口（优先 **MiniMax Token Plan** `https://api.minimaxi.com/v1`，已实测 `MiniMax-M2.7`，兼容 `MiniMax-M3.1-Flash` / `MiniMax-M4` 等推理模型，内置 `<think>...</think>` 与 `reasoning_content` 安全剥离，向后兼容旧 `MAAS_*` 环境变量）。
  - **零云端费用向量化与重排**：本机开源 ONNX（`fastembed`，Windows 无需 PyTorch / Docker）+ Qdrant Local + BM25 + RRF：
    - 默认跨语言 Embedding：`jinaai/jina-embeddings-v2-base-zh`（768 维，0.64 GB，原生中英混合语义与 8192 token 上下文，适配中文提问检索英文 500–700 token 论文切片）。
    - 默认跨语言 Rerank：`BAAI/bge-reranker-v2-m3-int8`（0.57 GB，BGE-M3 多语言 INT8 ONNX 重排模型）。
    - 可通过 `.env` 的 `LOCAL_BGE_EMBED_MODEL` / `LOCAL_BGE_RERANK_MODEL` / `HF_ENDPOINT` 自由切换与加速。
  - **云端企业能力（华为云 AgentArts）**：
    - **AgentArts Memory**（`AgentArtsMemoryClient` 严格对齐 `huaweicloud/agentarts-sdk-python` `45f100ca` 签名，支持 `seed_demo_memory.py` 预热与 `actor_id` 跨会话隔离）。
    - **AgentArts OTel 观测（官方华为云探针已真云实测打通）**：
      - 推荐安装华为云官方 AgentArts OTel 探针 `.whl`（`huaweicloud_opentelemetry_instrumentation_langchain-1.0.1-py3-none-any.whl`），在 `.env` 配置官方 6 个环境变量（`agentarts_agentops_otel_agent_apm_enable=true`、`agent_resource_id`、`agent_name`、`agentarts_agentops_apm_token`、`agentarts_agentops_apm_exporter_endpoint`、`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true`，并保持 `ENABLE_OTEL=false`），业务代码零手工 `import` 探针包。
      - 当 `agentarts_agentops_otel_agent_apm_enable=true` 时，`TraceRecorder` 自动复用 `opentelemetry-instrument` 已初始化的全局 `TracerProvider`（不新建/覆盖），通过标准 OTel Context / Baggage 传播将华为官方探针自动插桩与 7 个 LangGraph 业务节点 Span 合并在同一条云端 32 位 hex `trace_id` 调用链中；通过 `scripts/run_with_agentarts_otel.ps1` 启动（静默注入 `.env`、启用 `gzip` 压缩与 30s gRPC 超时并兼容 Windows 同步执行）。
      - 亦保留标准 OpenTelemetry SDK + OTLP HTTP Exporter 路径（未启用官方探针时可置 `ENABLE_OTEL=true` 单独使用）。
    - **AgentArts 离线评估导出**（输出带真实 Top-4 `context` 与 `trace_id` 的 `.jsonl` / `.csv` 评测集）。
    - **可选云上知识库工作流 API（已真云实测打通）**：通过 `.env` 切换 `RETRIEVER_BACKEND=agentarts_kb` + `RERANK_MODE=agentarts_builtin` 即可与本地索引零改动互换。

---

## 2. 首版 4 篇经典论文语料与切块契约

### 2.1 语料清单

| `doc_id` | `paper_short` | arXiv ID | 论文标题 | 核心角色 |
| --- | --- | --- | --- | --- |
| `transformer_2017` | `Attention Is All You Need` | `1706.03762` | Attention Is All You Need | 现代大模型架构底座（自注意力、多头注意力、并行训练） |
| `rag_2020` | `RAG` | `2005.11401` | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks | 外挂非参数知识库，支持知识动态更新、溯源与缓解幻觉 |
| `lora_2021` | `LoRA` | `2106.09685` | LoRA: Low-Rank Adaptation of Large Language Models | 冻结原权重低秩微调，省显存且推理零额外延迟 |
| `react_2022` | `ReAct` | `2210.03629` | ReAct: Synergizing Reasoning and Acting in Language Models | 推理与行动交替（Thought-Action-Observation），减少事实幻觉 |

### 2.2 切块契约（`Chunk` Schema）

188 条确定性切片持久化于 `data/processed/chunks.jsonl`，确保离线评测的 `chunk_id` 与页码绝对稳定可复现：

```json
{
  "chunk_id": "rag_2020_p02_c03",
  "doc_id": "rag_2020",
  "paper_short": "RAG",
  "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
  "arxiv_id": "2005.11401",
  "page": 2,
  "section": "2 Methods",
  "chunk_index": 3,
  "text": "...",
  "bbox": null,
  "source_type": "pdf_text"
}
```

### 2.3 双检索后端与多模式重排设计

```text
LangGraph [retrieve] 节点（业务代码零感知底层存储）
        │  统一调用 BaseRetriever.retrieve(query, top_k=12)
        ▼
  ┌─────┴───────────────────────────────────────────┐
  │ RETRIEVER_BACKEND=local                         │ RETRIEVER_BACKEND=agentarts_kb
  ▼                                                 ▼
LocalHybridRetriever                         AgentArtsKBRetriever
(Qdrant Local + BM25 + RRF，零 Docker)       (HTTP 调用华为云 AgentArts 知识库工作流 API)
  │  EMBEDDING_BACKEND:                             │  POST https://{endpoint}/runtimes/{runtime_name}/invocations
  │    - local_bge (默认 fastembed ONNX)             │  Authorization: Bearer <AGENTARTS_KB_API_KEY>
  │    - openai_api (OpenAI 兼容向量 API)            │  Body: {"query": "..."} (flat 默认，兼容 inputs 包装)
  │    - offline (纯 Python 哈希零下载)               │  解析 SSE workflow_finished -> outputs.user_fields.output_list
  └─────┬───────────────────────────────────────────┘
        ▼
LangGraph [rerank] 节点（RERANK_MODE=local_bge | api | agentarts_builtin | off）
```

### 2.4 AgentArts 云上知识库 + 薄壳任务型 Workflow 实操模式与实测契约

因官方高代码 SDK（`huaweicloud/agentarts-sdk-python`）暂未暴露独立的知识库检索客户端，生产落地采用**「平台知识库 + 薄壳任务型工作流 + Runtime API」**标准模式，已通过华为云 `cn-southwest-2` 真云实测验收：

1. **平台知识库创建（`ai-papers-kb`）与 OCR 增强取舍**：
   - 在 AgentArts 控制台新建知识库 `ai-papers-kb`，上传 4 篇经典论文 PDF（`transformer_2017.pdf`、`rag_2020.pdf`、`lora_2021.pdf`、`react_2022.pdf`）。
   - **是否开启 OCR 增强**：4 篇 arXiv 原生 PDF 属于可选中文本型文档，首版**无需开启 OCR 增强**即可完成高质量分段与检索，兼顾建库速度与成本；若业务文档包含扫描件、复杂双栏表格或图片公式，再按需在知识库解析配置中开启 OCR 文档增强。
2. **薄壳任务型 Workflow（`ai-papers-retriever`：开始 → 知识检索 → 结束）**：
   - 仅保留 3 个节点：`**开始**`（定义入参 `query`）→ `**知识检索**`（绑定 `ai-papers-kb` 并启用云端内置检索/重排）→ `**结束**`（输出 `output_list`）。
   - **「输入」vs「引用」绑定原理**：节点参数面板中，**「输入」**代表静态常量字符串（若误用「输入」，每次请求都会检索写死的字面量）；必须切为**「引用」**模式——将「知识检索」节点查询参数引用至 `开始.query`，并将「结束」节点的 `output_list` 输出变量引用至 `知识检索.output_list`，确保查询与召回片段动态流转。
   - **部署弹窗强制 MaaS API Key 说明**：将该薄壳工作流发布/部署为 API 时，**控制台部署弹窗会强制要求选择或填写一个 MaaS API Key（运行态模型鉴权配置）**，即便画布中没有 LLM 对话节点也需完成配置方可发布；发布后外部客户端调用接口时使用工作流生成的专属 `AGENTARTS_KB_API_KEY`（绝不写入代码库或文档）。
3. **真云实测校准后的请求/响应契约**：
   - **请求端点**：`POST https://{endpoint}/runtimes/{runtime_name}/invocations`
   - **请求头**：`Content-Type: application/json`、`Authorization: Bearer <AGENTARTS_KB_API_KEY>`、`x-hw-agentarts-session-id: <1..64 字符 [A-Za-z0-9_-]>`，可选 `X-Invoke-Mode: published|debug` 与 `X-Request-Id: <trace_id>`。
   - **请求体**：实测确认华为云控制台「查看API」生成的**顶层平铺格式 `{"query": "<用户问题>"}`**（默认 `AGENTARTS_KB_PAYLOAD_STYLE=flat`）直接生效；同时也支持 `AGENTARTS_KB_PAYLOAD_STYLE=inputs` 发送旧文档 `{"inputs": {"query": "..."}}` 格式。
   - **真实响应（SSE 流 `text/event-stream; charset=utf-8`）**：按 `workflow_started` → `message` → `workflow_finished` → `end` 依次返回；最终结构化数据位于 `workflow_finished` 事件的 `data.outputs.user_fields.output_list`（同时 `data.outputs.responseContent` 与 `message.data.text` 提供 Python 字面量列表字符串）：
     ```json
     {
       "event": "workflow_finished",
       "data": {
         "status": {"code": 1, "desc": "succeeded"},
         "outputs": {
           "user_fields": {
             "output_list": [
               {
                 "document_name": "lora_2021.pdf",
                 "subtitle": "lora_2021\n8 CONCLUSION AND FUTURE WORK(1)",
                 "content": "...",
                 "score": 0.9125,
                 "knowledge_base_id": "<kb_id>",
                 "file_id": "<file_id>",
                 "knowledge_base_type": "internal"
               }
             ]
           }
         }
       }
     }
     ```
   - **下游字段校准与优雅引用**：`AgentArtsKBRetriever` 兼容解析 SSE、JSON 与 Python 字面量字符串，将 `document_name` 自动映射为标准 `doc_id` 与 `paper_short`（`Attention Is All You Need` / `RAG` / `LoRA` / `ReAct`），清洗 `subtitle` 为 `section`；云端片段无页码时自动生成 `[论文简称, KB]` 引用标记（有页码时保持 `[论文简称, p.X]`），与 `grade_evidence`、`generate_with_citations` 及评测指标完全兼容。

---

## 3. LangGraph 显式状态图编排与 OTel Span 结构

```text
agentarts_rag.invoke (OTel Root Span, openinference.span.kind=CHAIN)
  ├── [recall_memory]            RETRIEVER  按 actor_id 跨会话召回偏好与语义记忆（session_id=None）
  ├── [retrieve]                 RETRIEVER  统一 BaseRetriever 返回 coarse_top_k=12，记录 retrieval.documents.{i}.*
  ├── [rerank]                   RERANKER   enable_rerank 开关控制精排/截断 Top-4，记录重排前后 chunk_id
  ├── [grade_evidence]           LLM        结构化门控（剥离 <think> 后解析 JSON），记录 llm.model_name & token_count
  │     ├── sufficient   ──► [generate_with_citations]  LLM        融合长期记忆偏好 + Top-4 证据生成 [paper_short, p.X]
  │     └── insufficient ──► [safe_refuse]              GUARDRAIL  明确说明 4 篇论文不含该依据，零编造
  └── [save_memory]              CHAIN      按 actor_id + session_id 写入本轮交互（AgentArts / Mock）
```

- **AgentArts Memory 契约（严格对齐 SDK `45f100ca`）**：
  - `MemoryClient(region_name=..., api_key=...)`
  - `TextMessage(role=..., content=..., actor_id=..., assistant_id=...)`（严禁传空字符串 `""`，空值统一规范化为 `None`）
  - `add_messages(space_id=..., session_id=..., messages=[...], is_force_extract=...)`
  - `search_memories(space_id=..., filters=MemorySearchFilter(..., session_id=None, top_k=...))`
  - `list_memories(space_id=..., limit=..., offset=0, filters=MemoryListFilter(..., session_id=None))`
- **AgentArts OTel 契约**：
  - **官方华为云 AgentArts OTel 探针模式（推荐）**：
    - 在 `.venv` 中安装 `huaweicloud_opentelemetry_instrumentation_langchain-1.0.1-py3-none-any.whl`（不额外安装上游 `opentelemetry-instrumentation-langchain`，不在业务代码手工 `import` 探针包）。
    - 通过 `.\scripts\run_with_agentarts_otel.ps1 scripts/run_demo.py --mode live --memory agentarts` 启动：脚本静默加载 `.env` 环境变量（不打印任何值）、自动设置 `OTEL_EXPORTER_OTLP_COMPRESSION=gzip` 与 `OTEL_EXPORTER_OTLP_TIMEOUT=30`，通过官方 OpenTelemetry `auto_instrumentation` `sitecustomize.py` 同步启动并初始化 `HuaweiLangChainDistro` / `HuaweiLangChainConfigurator`（上报 `service.name=AgentArts.<agent_resource_id>.default`）。
    - `TraceRecorder` 检测到 `agentarts_agentops_otel_agent_apm_enable=true` 时直接复用全局 `otel_trace.get_tracer("agentarts_rag")`，提取真实 32 位 hex `trace_id`，并与官方 LangGraph 自动插桩 Span 合并在同一调用链。
  - **通用 OTLP HTTP 模式（可选）**：
    - `parse_otlp_headers()` 支持逗号分隔的 `key=value`（如 `Authentication=<token>`）；未启用官方探针且 `ENABLE_OTEL=true` 时，自建 OTLP HTTP `TracerProvider` 上报。

---

## 4. 五幕演示故事梗概（`scripts/run_demo.py`）

1. **第 1 幕 · 立规矩与热身（Alex 会话 A）**：`actor_id="researcher_alex"` 声明偏好（一句话结论 + ≤3 条要点 + 论文简称与页码 + 工程成本与局限）并询问 Transformer 相比 RNN 的优势；系统带引用作答并写入记忆（真云演示前可用 `scripts/seed_demo_memory.py --live --force-extract --wait` 预热）。
2. **第 2 幕 · 新会话跨文档对比（Alex 会话 B）**：开启全新 `session_id` / `thread_id` 提问 RAG 与 LoRA 对比；`recall_memory` 跨会话召回 Alex 偏好，`retrieve` + `rerank` 选出两篇论文核心证据并自动按 Alex 偏好作答。
3. **第 3 幕 · 跨用户隔离对照（Sam 新会话）**：`actor_id="researcher_sam"` 问同一问题，召回记忆严格为空，输出标准段落回答、不串味。
4. **第 4 幕 · 证据门控与安全拒答**：追问 4 篇论文未收录的 2026 年商业模型报价，`grade_evidence` 判定 `insufficient`，走 `safe_refuse` 明确拒答、零编造。
5. **第 5 幕 · 端到端观测 Trace 链路**：按 `trace_id` 输出每一幕的 Span 耗时与重排前后顺序对比，保存本地 Trace JSON 并上报至 AgentArts OTel 观测台。

---

## 5. 分阶段里程碑

| 阶段 | 范围与核心交付 | 状态 |
| --- | --- | --- |
| **Phase 0** | 工程骨架、配置分层、PDF 解析与确定性切块（188 块）、连通自检、基础单测 | 已完成 |
| **Phase 1** | 双检索后端、三模式重排、内存隔离与 Trace 接缝、LangGraph 7 节点显式图、12 题精准标注与单变量 A/B 导出 | 已完成 |
| **Phase 2（当前）** | 泛化 LLM（MiniMax-M2.7 + `<think>` 剥离）、本机开源跨语言 ONNX（`fastembed`）、真实 AgentArts Memory（含 429 退避重试与偏好兜底召回）、**华为云官方 AgentArts OTel 探针（`huaweicloud_opentelemetry_instrumentation_langchain` 1.0.1 + 全局 `TracerProvider` 复用 + `run_with_agentarts_otel.ps1`）**、**AgentArts 云上知识库（`ai-papers-kb` + 薄壳 Workflow SSE/JSON 契约校准）**与「本地 ↔ 云上知识库」一键丝滑切换 | **四合一全链路（模型 + 云上知识库 + 云上记忆 + 云上观测）真云实测全部通过** |
| **Phase 3（可选）** | 插拔华为云 OCR 智能文档解析 + `bbox` 区域高亮与 Web 界面 | 可选扩展 |
