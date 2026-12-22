[English](README.md) · [简体中文](README.zh-CN.md)

<p align="center">
  <img src="./assets/readme/hero-zh.svg" width="100%" alt="AgentArts RAG——基于 4 篇经典论文的可复现 LangGraph 7 节点 RAG 参考工程：1 对 1 引用溯源、证据门控防幻觉、跨会话记忆隔离、本地/云端一行切换">
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/%E7%BC%96%E6%8E%92-LangGraph-1C3C3C">
  <img alt="Huawei Cloud AgentArts" src="https://img.shields.io/badge/%E4%BA%91-Huawei%20Cloud%20AgentArts-C8102E">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-0F4C81">
</p>

**AgentArts RAG** 是一套可复现的生产级 RAG 参考工程：语料为 4 篇经典 AI 论文（*Attention Is All You Need* 2017、*RAG* 2020、*LoRA* 2021、*ReAct* 2022），由显式的 **LangGraph 7 节点状态图**编排。每个回答都带编号引用、可回溯到论文切片原文；在线证据门控会拒答语料回答不了的问题；长期记忆按用户严格隔离；整个检索栈只需 `.env` 一行，即可在**本地零成本后端**与**华为云 AgentArts**之间切换。

## 演示视频（7 分 26 秒）

一段项目讲解：4 篇论文语料、LangGraph 7 节点状态图、1 对 1 引用溯源、在线证据门控、按用户隔离的记忆，以及本地 ↔ 云端一行切换。点击封面在项目 GitHub Pages 演示页内直接播放，无需跳转。

<p align="center">
  <a href="https://hhuang37.github.io/agentarts-rag-best-practice/demo.html">
    <img src="./assets/demo/demo-poster.png" width="100%" alt="演示视频封面：AgentArts RAG 演示界面与 Alex / Sam 记忆隔离对比，点击原地播放 7 分钟讲解">
  </a>
</p>

<p align="center">
  <a href="https://hhuang37.github.io/agentarts-rag-best-practice/demo.html">▶ 观看讲解演示（7 分 26 秒，原地播放）</a>
</p>

## 实景展示

本仓库自带项目**最终默认演示前端**（`frontend_poc/`——纯标准库 BFF + 一个静态页面，无需 Node、无需构建）：左侧可收起、可拖宽的侧栏 + 中间对话区 + 右侧可开关的 Inspector 抽屉（「论文引用 / Citations」与「记忆 & Trace」页签，另有评估概览）。顶栏只保留标题、侧栏入口、语言切换与 Inspector 按钮；模型与推理强度、连接详情都收在输入框左下的「演示设置」里。以下两张截图均取自本地 8001 端口的最终版式、离线演示模式：零云费、响应完全确定。

**1 对 1 切片溯源。** 回答中的蓝色 `[论文, p.X]` 角标与右栏证据卡一一对应——点击角标即高亮对应切片，附页码、章节与相关度分数。跨会话记忆（召回 3 条偏好）自动约束回答格式：

<p align="center">
  <img src="./assets/readme/demo-citations.png" width="100%" alt="8001 最终版式：第 2 幕跨文档对比。回答引用 [RAG, p.10] 与 [LoRA, p.1]；右侧 Inspector 高亮显示对应证据卡及页码章节">
</p>

**多用户记忆严格隔离。** 并排对比视图中，Alex 与 Sam 提出*同一*问题：Alex 一侧命中 3 条 AgentArts 记忆偏好；作为 0 记忆对照组的 Sam 得到标准中性回答，绝不继承 Alex 的格式偏好：

<p align="center">
  <img src="./assets/readme/demo-memory-isolation.png" width="100%" alt="8001 最终版式：Alex 与 Sam 同题并排对比，Alex 命中 3 条记忆并注入偏好、Sam 命中 0 条严格隔离；右侧 Inspector 停在「记忆 & Trace」页签">
</p>

## 运行架构

<p align="center">
  <img src="./assets/readme/architecture-zh.svg" width="100%" alt="架构：最终默认演示前端（可收起侧栏、中间对话区、右侧 Inspector）与零依赖 BFF、AgentArts Runtime 运行 LangGraph 7 节点状态图、可插拔的检索/记忆/大模型/观测评估后端">
</p>

语料为下列 4 篇论文，切块为 188 条确定性切片（`data/processed/chunks.jsonl`），`chunk_id` 与页码稳定，离线评测结果可精确复现：

| 论文 | arXiv | 切块数 | 演示角色 |
| --- | --- | ---: | --- |
| Attention Is All You Need (2017) | [1706.03762](https://arxiv.org/abs/1706.03762) | 27 | Transformer 架构底座；单文档热身 |
| RAG (2020) | [2005.11401](https://arxiv.org/abs/2005.11401) | 42 | 外挂、可更新、可溯源的知识 |
| LoRA (2021) | [2106.09685](https://arxiv.org/abs/2106.09685) | 51 | 低成本定制——经典的「RAG vs 微调」对比 |
| ReAct (2022) | [2210.03629](https://arxiv.org/abs/2210.03629) | 68 | 推理 + 行动，衔接 Agentic RAG |

## 快速开始（零云费）

需要 Python 3.10+ 与 [uv](https://docs.astral.sh/uv/)。

**1. 安装依赖**

```bash
uv sync
```

**2. 跑通离线五幕演示**

```bash
uv run python scripts/run_demo.py --mode offline
```

脚本按剧本完整走一遍：跨会话记忆召回、RAG vs LoRA 跨论文对比、Sam 隔离对照、触发证据门控的库外提问、每一轮的 trace_id——全程离线，无需密钥、不发网络请求。

**3. 打开最终默认演示前端（8001 主预览）**

```bash
PORT=8001 uv run python frontend_poc/server.py
```

浏览器打开 <http://127.0.0.1:8001>。这是项目最终默认演示版式与本地主预览端口；把模式保持为 **Offline Demo**（在输入框左下的「演示设置」中）即可零云费探索五幕演示，接真实后端随时可做。端口 **8000** 保留为旧版备份与 FunctionGraph 兼容默认端口：`server.py` 默认仍为 8000，ECS / FunctionGraph 脚本不受影响。Windows PowerShell 中先用 `$env:PORT=8001` 设置端口。

**切换华为云 AgentArts（可选）。** 复制 `.env.example` 为 `.env` 填入凭据，改一行即可——LangGraph 业务代码零改动：

```env
RETRIEVER_BACKEND=agentarts_kb   # 原值: local
```

## 核心能力

- **本地 ↔ 云端一键切换。** 统一 `BaseRetriever` 接口对接两种后端：本地混合栈（Qdrant Local + BM25 + RRF 融合 + 跨语言 BGE ONNX 向量与重排，零云费），或 AgentArts 知识库工作流 + 内置重排。由 `RETRIEVER_BACKEND=local | agentarts_kb` 决定。
- **1 对 1 编号溯源与证据门控。** 回答中的 `[论文, p.X]` / `[论文, KB #N]` 角标映射到检索切片；`used_in_answer` 标记真正参与回答的证据。`grade_evidence` 节点是在线 LLM 裁判：证据不足时路由到 `safe_refuse` 安全拒答而非编造——12 题基准上 3 道库外题全部正确拒答。
- **跨会话记忆与按用户隔离。** AgentArts 记忆库按稳定 `actor_id` 跨会话召回偏好；Alex/Sam 同题配对对照显示 Alex 命中 3 条偏好、Sam 保持 0 记忆干净作答。
- **端到端观测与 5 维评估闭环。** 华为云 AgentArts OTel 探针将自动插桩与 7 个 LangGraph 节点 Span 合并在同一条 `trace_id`；离线评估导出真实 context 与 trace_id，按 5 个维度打分（12 题集综合分 0.83）。同集单变量重排 A/B 实测：Precision@4 0.50 → 0.61、Recall@4 0.59 → 0.73、Hit@4 100%。
- **轻量托管。** Runtime 打包为约 105 MB 的 `linux/arm64` 镜像（不含本地 ONNX 权重）；前端用附带脚本以 3 个静态文件一键部署到华为云 ECS。

## 文档

- [系统架构](docs/architecture.md)——状态图、检索器与后端的完整设计
- [项目总览](docs/project-overview.md)——故事选型、阶段与评测计划
- [Runtime 部署](docs/runtime-deployment.md)——构建 ARM64 镜像并托管到 AgentArts Runtime
- [grade_evidence 设计](docs/grade-evidence-design.md)——为什么门控用 LLM 裁判而不是分数阈值
- [长期记忆避坑实录（v0.1.7 Bugfix）](docs/bugfix-memory-pitfalls.md)——策略错配、安全拒答污染、跨语种偏好检索与双语埋点 4 个生产 Bug 单复盘
- [前端与 BFF](frontend_poc/README.md)——最终默认演示前端、API 契约与 FunctionGraph 打包
- [ECS 部署](frontend_poc/deploy_ecs/README.md)——演示 UI 的一键托管

## 许可证

以 [MIT License](LICENSE) 发布。
