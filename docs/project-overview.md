# AgentArts RAG 最佳实践：故事选型、架构设计与四阶段实施总览

更新日期：2026-12-18 · 项目目录：`<repo-root>`

这份文档把前面定稿的**演示故事选型**、**系统架构与双后端切换设计**、**模型策略**、**首轮 12 题评测集**以及 **Phase 0–3 总体计划与当前进展**收拢到一处，方便在项目目录内直接查阅。

---

## 一、演示故事选型：AI 经典论文研究助手

### 1. 为什么定这套故事
- **沿用 AWS Lab 6 研究 RAG 骨架，升级为华为云 AgentArts 生产级闭环**：以 DeepLearning.AI + AWS 公开课（`https-deeplearning-ai/sc-landingai` Lab 6）的“论文研究 RAG 助手”为对标原型，把原课程中偏生僻的医学论文替换为团队与技术客户都耳熟能详的 **4 篇国民级 AI 经典论文**。
- **一口气补齐原 AWS 示例核查出的三处能力缺口**：
  1. **跨会话长期记忆真闭环**：原 AWS Notebook 按时间动态生成 `ACTOR_ID` 且未配 `retrieval_config`，跨会话长期记忆并未闭合；我们用 **AgentArts Memory** 稳定 `actor_id` + 跨会话策略检索 + 用户隔离对照。
  2. **可控编排与单变量重排 A/B**：原示例只有单工具黑盒检索；我们用 **LangGraph `StateGraph`** 显式拆解 7 个节点，支持固定粗召回候选、仅切重排开关做公平对照。
  3. **全链路观测与离线评估闭环**：原示例只有 Lambda 日志，无应用层 Trace 和评测；我们补齐 **AgentArts OpenTelemetry 观测（`trace_id`）** 与 **RAG Triad + 离线评估坏例回溯**。
- **OCR 保持可插拔后置**：首版用纯 Python PDF 解析保留论文简称、页码、章节与段落边界（预留 `DocumentParser` 接口与 `bbox` 字段），先把 RAG 下游核心链路跑透；二期按需插拔华为云 OCR 智能文档解析并输出 bbox 区域高亮图。

### 2. 起步 4 篇国民级 AI 经典论文（均已下载并切块验证）

| `doc_id` | 论文简称 | arXiv 链接 | 实际切块规模 | 在演示里的作用 |
| --- | --- | --- | --- | --- |
| `transformer_2017` | **Attention Is All You Need** | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | 15 页 / 27 块 | Transformer 架构底座，第 1 幕单文档热身题 |
| `rag_2020` | **RAG** | [arXiv:2005.11401](https://arxiv.org/abs/2005.11401) | 19 页 / 42 块 | 外挂知识库、可更新、可溯源、减幻觉 |
| `lora_2021` | **LoRA** | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | 26 页 / 51 块 | 低成本微调；与 RAG 组成企业最高频的**「外挂知识库 vs 微调」**跨文档对比 |
| `react_2022` | **ReAct** | [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) | 33 页 / 68 块 | 推理+调工具行动，自然衔接 Agentic RAG |
| **合计** | — | — | **93 页 / 188 块** | 落盘于 `data/processed/chunks.jsonl` |

### 3. 一镜到底的五幕演示故事线

主角为负责技术选型的架构师 **Alex**（`actor_id = researcher_alex`），对照用户为 **Sam**（`actor_id = researcher_sam`）：

1. **第 1 幕 · 立规矩与热身（AgentArts Memory 写入与沉淀）**
   - **会话 A**：Alex 交代个人偏好——「以后先给**一句话结论**，再用**最多 3 条要点**展开，每条标出**论文简称和页码**，重点说明**工程成本与局限性**」；随后热身问「Transformer 相比 RNN 的核心优势是什么？」→ 命中 *Attention Is All You Need*，沉淀到 AgentArts 记忆库。
2. **第 2 幕 · 新会话跨文档对比 + 用户隔离（跨会话记忆召回 + 混合检索与重排）**
   - **全新会话 B**（空白对话历史，不再重复格式要求）：Alex 直接问「企业想让大模型掌握私有知识，从论文看 **RAG 和 LoRA** 分别解决什么问题？落地各有什么优缺点？」→ 自动召回偏好，跨 *RAG* 与 *LoRA* 两篇论文检索重排，按三段式 + `[论文简称, p.X]` 出处作答。
   - **用户隔离对照**：换对照用户 **Sam** 问同一道题 → 照样给出有理有据的跨论文回答，但**不串入 Alex 的格式和偏好**。
3. **第 3 幕 · 守住知识边界（LangGraph 证据门控 + 安全拒答）**
   - 追问库外问题：「按这 4 篇论文的数据，DeepSeek-R1 和 GPT-5 在 2026 年的推理单价与企业微调报价是多少？」→ `grade_evidence` 判定库外证据不足，自动走 `safe_refuse` 分支，明确拒答、绝不编造数字。
4. **第 4 幕 · 看透黑盒（AgentArts 端到端观测）**
   - 打开 AgentArts 观测页，凭同一条 `trace_id` 展开 7 个 LangGraph 节点父子 Span，直接看到记忆召回、粗召回候选、重排前后变化、模型名称、各步耗时与 Token 消耗。
5. **第 5 幕 · 用数据证明变好（AgentArts 评测 + 重排 A/B + 坏例回溯）**
   - 对固定 **12 题评测集** 跑单变量 A/B（仅切重排开关），代码算 **Hit@4 / Precision@4 / Recall@4**，导出真实送入模型的 `context` 与 `trace_id` 到 AgentArts 离线评估跑幻觉、答案相关性、引用相关性、正确性与拒答检测，并从低分坏例沿 `trace_id` 跳回观测页验证重排提升。

---

## 二、总体架构与核心技术设计

### 1. LangGraph 7 节点显式状态图

```text
START
  │
  ▼
[recall_memory]           按 actor_id 跨会话召回 AgentArts 长期记忆（session_id=None）
  │
  ▼
[retrieve]                通过统一 BaseRetriever 接口粗召回 Top-12 候选片段
  │
  ▼
[rerank]                  按 RERANK_MODE（local_bge / api / agentarts_builtin / off）精排截断 Top-4
  │
  ▼
[grade_evidence]          结构化证据门控判定（sufficient / insufficient）
  ├── sufficient   ──► [generate_with_citations]  融合长期记忆偏好与 Top-4 证据生成带页码回答
  └── insufficient ──► [safe_refuse]              守住知识边界安全拒答，不编造库外信息
  │
  ▼
[save_memory]             按 actor_id + session_id 写入 AgentArts 记忆库
  │
  ▼
END                       全链路贯通 32 位 hex trace_id（本地 JSON Trace + OTel OTLP 上报）
```

### 2. 本地 ↔ 华为云 AgentArts 知识库：一键丝滑切换

为实现“先在本地零成本跑通，再无缝切上华为云 AgentArts 云上知识库”，检索层采用 **统一 `BaseRetriever` 抽象 + 双后端适配器 + `.env` 一行切换**：

```text
LangGraph [retrieve] 节点（业务代码零感知底层存储）
        │  统一调用 BaseRetriever.retrieve(query, top_k=12)
        ▼
  ┌─────┴──────────────────────────────────────────────┐
  │ RETRIEVER_BACKEND=local                            │ RETRIEVER_BACKEND=agentarts_kb
  ▼                                                    ▼
LocalHybridRetriever                            AgentArtsKBRetriever
(Qdrant Local 磁盘持久化 + BM25 + RRF，零 Docker)  (调用华为云 AgentArts 薄壳知识库工作流 API)
  │                                                    │  POST /runtimes/{runtime_name}/invocations
  │                                                    │  Authorization: Bearer <AGENTARTS_KB_API_KEY>
  │                                                    │  Body: {"query": "..."} (flat 默认 / inputs 可选)
  │                                                    │  SSE workflow_finished -> outputs.user_fields.output_list
  └─────┬──────────────────────────────────────────────┘
        ▼
统一返回 list[RetrievedChunk]，后续重排 / 门控 / 记忆 / OTel 观测 / 离线评估零改动
```

- **云上知识库落盘实操模式（已真云实测校准）**：
  - **知识库创建（`ai-papers-kb`）与 OCR 增强**：上传 4 篇 arXiv 原生 PDF（`transformer_2017.pdf`、`rag_2020.pdf`、`lora_2021.pdf`、`react_2022.pdf`）；纯文本型英文 PDF 首版可关闭 OCR 增强以降本提速，遇到扫描件或复杂图表 PDF 时再开启 OCR 增强。
  - **薄壳任务型 Workflow（`ai-papers-retriever`：开始 → 知识检索 → 结束）**：
    - 核查 `huaweicloud/agentarts-sdk-python` 当前无独立 KB 检索客户端，因此按官方 [使用 API 调用工作流](https://support.huaweicloud.com/bestpractice-agentarts/agentarts_06_0022.html) + [搭建知识问答助手工作流](https://support.huaweicloud.com/bestpractice-agentarts/agentarts_06_0009.html) 在云端搭 3 节点薄壳工作流（`开始` → `知识检索` → `结束`）。
    - **「输入」vs「引用」绑定原理**：节点参数选**「输入」**会传静态常量，必须切为**「引用」**——「知识检索」输入引用 `开始.query`，「结束」节点输出 `output_list` 引用 `知识检索.output_list`。
    - **部署弹窗强制 MaaS API Key 说明**：薄壳工作流虽无对话节点，控制台部署弹窗仍会强制要求配置 MaaS API Key（运行态依赖）；发布后客户端调用凭证为工作流专属 `AGENTARTS_KB_API_KEY`。
  - **实测校准后的请求/响应契约**：
    - **请求体**：实测确认控制台「查看API」生成的顶层平铺格式 `{"query": "..."}`（默认 `AGENTARTS_KB_PAYLOAD_STYLE=flat`）直接返回 200，亦兼容 `AGENTARTS_KB_PAYLOAD_STYLE=inputs` 的 `{"inputs": {"query": "..."}}`。
    - **响应结构**：真实返回 `Content-Type: text/event-stream; charset=utf-8`（SSE），在 `workflow_finished` 事件的 `data.outputs.user_fields.output_list` 输出结构化片段数组（字段：`document_name`、`subtitle`、`content`、`score`、`knowledge_base_id`、`file_id`、`knowledge_base_type`），并在 `data.outputs.responseContent` / `message.data.text` 输出 Python 字面量字符串。
    - **自动校准与一键切换**：`AgentArtsKBRetriever` 已同时兼容 SSE / JSON / Python 字面量，自动将 `document_name` 映射为 `doc_id` 与 `paper_short` 并生成 `[论文简称, KB]` 引用（有页码时为 `[论文简称, p.X]`）；实测仅修改环境变量 `RETRIEVER_BACKEND=local|agentarts_kb` 与 `RERANK_MODE=local_bge|agentarts_builtin` 即可零代码改动在本地索引与云上知识库间丝滑切换。

### 3. 模型供应策略（暂不用华为云 MaaS，零额外账单）

结合现有账号权益核查官方规则后的最优组合：

| 能力 | 选定方案 | 依据与优势 |
| --- | --- | --- |
| **Chat 对话 & 证据门控** | **MiniMax 国内站 Token Plan**（`https://api.minimaxi.com/v1`） | 原生 OpenAI 协议，国内直连稳定，无“仅限编程 IDE”条款限制（相比智谱 `/api/coding/paas/v4` Coding Plan 更适合跑自建 RAG 脚本）；客户端已内置 `<think>` / `reasoning_content` 剥离 |
| **本地 Embedding（中英跨语言）** | `fastembed` 本机免费 ONNX：**`jinaai/jina-embeddings-v2-base-zh`** | 768 维、0.64 GB、8192 tokens，原生支持中文提问检索英文论文，Windows 零 PyTorch、零云端向量费 |
| **本地 Rerank（中英跨语言）** | `fastembed` 本机免费 ONNX：**`BAAI/bge-reranker-v2-m3-int8`** | 0.57 GB，BGE-M3 多语言 INT8 ONNX，4 篇论文 12 条候选 CPU 亚秒级重排，零 API 费 |
| **记忆 / 观测 / 评估** | **华为云 AgentArts** | 聚焦 AgentArts 高代码官方文档与 SDK 完整开放的三大企业能力（Memory、OTel 观测、离线评估） |

---

## 三、首轮 12 题固定评测集（`evals/golden_12.jsonl`）

已基于 `data/processed/chunks.jsonl` 的 188 个真实切片逐题核对并填入 `expected_chunk_ids`：

| 类别 | 题号 | 考察重点 |
| --- | --- | --- |
| **单文档事实（3 题）** | `Q01`–`Q03` | *Attention Is All You Need* 自注意力优势；*LoRA* 低秩微调与零推理延迟；*ReAct* Thought-Action-Observation 缓解幻觉 |
| **跨文档对比（4 题）** | `Q04`–`Q07` | *RAG* vs *LoRA* 私有知识接入对比；*RAG* vs *ReAct* 获取外部知识差异；*LoRA* 注入 *Transformer* 注意力权重；*RAG* + *ReAct* 组合方式 |
| **跨会话记忆与隔离（2 题）** | `Q08`–`Q09` | Alex 新会话自动遵循“一句话结论 + ≤3 条要点 + 页码 + 成本局限”偏好；Sam 同问严格隔离不串味 |
| **库外安全拒答（3 题）** | `Q10`–`Q12` | 2026 年商用模型定价、未收录论文 GraphRAG 跑分、华为云内部 QPS/SLA，全部要求触发 `safe_refuse` |

---

## 四、总体四阶段计划与当前进展

| 阶段 | 核心目标 | 关键交付与验证结果 | 当前状态 |
| --- | --- | --- | --- |
| **Phase 0**<br>脚手架与数据就绪 | 清理旧遗留，搭干净工程骨架、抽象接口与 4 篇论文切块 | 完成 `pyproject.toml`、`.env.example`、`DocumentParser`、`BaseRetriever`、4 篇 PDF 自动下载与 `chunks.jsonl`（93 页 / 188 切片）、17/17 离线单测全绿 | **已完成并验收** |
| **Phase 1**<br>双检索后端 + LangGraph 图 + 12 题 A/B | 落地本地混合检索、AgentArts KB 适配器、7 节点图与 12 题 A/B 框架 | Qdrant Local + BM25 + RRF、`AgentArtsKBRetriever`、三模式重排、7 节点 `StateGraph` + `MemorySaver`、12 题精准标注；离线重排 A/B 实测：Precision@4 `0.5000 → 0.6111 (+0.1111)`、Recall@4 `0.5926 → 0.7315 (+0.1389)`、Hit@4 / 拒答 / 隔离 `100%`、31/31 单测全绿 | **已完成并验收** |
| **Phase 2 · 第①步**<br>模型与云端 SDK 代码改造 | 泛化 LLM 接 MiniMax、补本机免费跨语言 ONNX 模型、接入真实 AgentArts Memory & OTel | 新增 `LocalBGEEmbedder` / `LocalBGEReranker`、`AgentArtsMemoryClient`、`seed_demo_memory.py`、OTel OTLP 父子 Span 探针与 5 项连通自检；**45/45 单测全绿**、`ruff` 0 错误、全程零云费用 | **已完成并验收** |
| **Phase 2 · 第②步**<br>真云四合一全链路收口 | 完成 MiniMax-M2.7 + AgentArts 云上知识库 + AgentArts 记忆库 + 华为云官方 AgentArts OTel 探针四合一真云全链路实测与本地/云端切换验证 | 打通 AgentArts 薄壳工作流 API（`{"query": "..."}` + SSE `workflow_finished.data.outputs.user_fields.output_list` 实测校准）、安装华为云官方探针 `huaweicloud_opentelemetry_instrumentation_langchain 1.0.1`、完成 `TraceRecorder` 全局 `TracerProvider` 复用适配与 `scripts/run_with_agentarts_otel.ps1` 启动脚本；`check_connectivity.py --live` 5/5 全绿、四合一五幕真云演示（Alex 跨会话偏好、Sam 跨用户隔离、库外安全拒答、`[AgentArts-OTel]` 0 导出报错与真实 `trace_id` 上报）全部通过 | **已完成并验收** |
| **Phase 3**<br>可选二期增强 | 按需插拔华为云 OCR 智能文档解析 + bbox 区域高亮截图 + 轻量演示前端 | 不阻塞前序交付，待 Phase 2 全链路跑通后再按演示需要决定 | **待排期** |

---

## 五、下一步操作清单（Phase 2 真云联调）

在 `<repo-root>` 下执行（密钥只放本机 `.env`，绝不提交 Git）：

```powershell
# 1. 如需连华为云 AgentArts Memory，安装官方 SDK 可选扩展
uv sync --extra agentarts

# 2. 下载并安装华为云官方 AgentArts OTel 探针（不手工 import，不额外安装上游 opentelemetry-instrumentation-langchain）
curl.exe -LO https://obs-apm2-cn-southwest-2.obs.cn-southwest-2.myhuaweicloud.com/PYTHON/version.26.11.30/huaweicloud_opentelemetry_instrumentation_langchain-1.0.1-py3-none-any.whl
uv pip install --python .venv\Scripts\python.exe huaweicloud_opentelemetry_instrumentation_langchain-1.0.1-py3-none-any.whl --reinstall
Remove-Item huaweicloud_opentelemetry_instrumentation_langchain-1.0.1-py3-none-any.whl

# 3. 复制 .env.example 为 .env 并填入凭据（保持 ENABLE_OTEL=false 避免与官方探针冲突）：
#    - MiniMax Token Plan: LLM_BASE_URL=https://api.minimaxi.com/v1, LLM_API_KEY, LLM_MODEL=MiniMax-M2.7
#    - 本机跨语言 ONNX 镜像加速: HF_ENDPOINT=https://hf-mirror.com
#    - AgentArts Memory: MEMORY_BACKEND=agentarts, AGENTARTS_MEMORY_REGION, SPACE_ID, API_KEY
#    - AgentArts 官方 OTel 探针 6 项变量:
#      agentarts_agentops_otel_agent_apm_enable=true, agent_resource_id, agent_name,
#      agentarts_agentops_apm_token, agentarts_agentops_apm_exporter_endpoint,
#      OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true
#    - （可选切云上知识库）RETRIEVER_BACKEND=agentarts_kb, AGENTARTS_KB_ENDPOINT, AGENTARTS_KB_API_KEY, RERANK_MODE=agentarts_builtin

# 4. 检查配置与真云连通性（安装外部 .whl 后使用 uv run --no-sync 保留探针包）
uv run --no-sync python scripts/check_connectivity.py --dry-run --strict
uv run --no-sync python scripts/check_connectivity.py --live --strict

# 5. （本地检索模式）首次缓存本机跨语言 ONNX 权重并构建本地 Qdrant + BM25 索引
uv run --no-sync python scripts/build_index.py --embedder local_bge

# 6. 预热 Alex 会话 A 长期记忆并等待云端抽取完成
uv run --no-sync python scripts/seed_demo_memory.py --live --force-extract --wait

# 7. 通过官方探针启动脚本运行真云五幕四合一演示（同步上报真实 trace_id 至华为云 AgentArts 观测台）
.\scripts\run_with_agentarts_otel.ps1 scripts/run_demo.py --mode live --memory agentarts

# 8. 运行真云 12 题重排 A/B 评测并导出 AgentArts 离线评估数据集（同步上报 OTel Trace）
.\scripts\run_with_agentarts_otel.ps1 scripts/run_eval.py --mode live --embedder local_bge --reranker local_bge --memory agentarts
```
