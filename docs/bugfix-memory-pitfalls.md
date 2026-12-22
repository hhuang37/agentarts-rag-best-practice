# 长期记忆生产排障与避坑实录（`v0.1.7` Bugfix Report）

> **Production Postmortem & Memory Hardening Guide (v0.1.7)**
>
> *English Abstract:* This engineering postmortem documents four interrelated production bugs discovered while operating Huawei Cloud AgentArts Long-Term Memory with our 7-node LangGraph RAG pipeline: (1) a console strategy-type misconfiguration that silently created duplicate `summary` extractors while leaving `user_preference` empty, (2) long-term memory pollution caused by persisting `safe_refuse` turns, (3) cross-lingual recall degradation when querying `user_preference` with raw technical queries, and (4) bilingual preference-detection and OTel telemetry drift after switching stored preferences to English. Each entry provides production symptoms, exact console/code root causes, fixes shipped in `v0.1.7`, and a reproducible verification checklist.

> [!NOTE]
> 本文档面向开源读者与生产落地团队，所有云端示例均已脱敏（使用 `<your-space-id>`、`<your-org>` 等占位符），不含任何真实密钥、Token 或私有环境地址。

---

## 问题总览（Bug Summary）

| Bug 编号 | 严重度 | 类别 | 一句话摘要 | 修复版本 |
| --- | :---: | --- | --- | :---: |
| [BUG-001](#bug-001p1--控制台配置陷阱策略卡片默认选中导致-user_preference-长期为空与-summary-3-倍重复抽取) | **P1** | 控制台配置陷阱 | 创建记忆策略弹窗默认选中「总结」，误将偏好策略建成 `summary` 导致 `user_preference` 为空且 `summary` 3 倍重复抽取 | 控制台修正 + `v0.1.7` 观测兜底 |
| [BUG-002](#bug-002p1--记忆污染陷阱safe_refuse-安全拒答轮次写入长期记忆并反向污染正常问答) | **P1** | 记忆污染陷阱 | `safe_refuse` 直接汇入 `save_memory`，把拒答记录持续写入 `semantic`，在后续正常问答中挤进 Top-2 污染 Prompt | `v0.1.7` |
| [BUG-003](#bug-003p2--跨语种检索退化查-user_preference-直接传入技术问题原文导致漏召回) | **P2** | 跨语种检索退化 | `recall_memory` 用当前轮技术问题原文检索 `user_preference`，在「英文偏好 + 中文提问」下易跨语种漏召回 | `v0.1.7` |
| [BUG-004](#bug-004p2--双语偏好识别与观测埋点失准英文-user_preference-下埋点误报-false-与输出格式漂移) | **P2** | 双语识别与埋点失准 | 偏好识别仅匹配中文关键词，切换英文偏好后 `llm.used_memory_preference` 误报 `False`、中文缺显式语言约束、英文易多出额外子列表 | `v0.1.7` |

```mermaid
flowchart TD
    B1["BUG-001: 控制台误建 3x summary<br/>user_preference 长期为空"] -->|"被迫依赖 semantic 兜底"| B2["BUG-002: safe_refuse 写入记忆<br/>历史拒答挤进 semantic Top-2"]
    B1 -->|"重建正确英文 user_preference 后"| B3["BUG-003: 技术问题原文跨语种查偏好<br/>存在漏召回风险"]
    B3 -->|"成功召回英文 user_preference JSON 后"| B4["BUG-004: 仅识别中文关键词<br/>OTel 埋点误报 False & 双语格式漂移"]
```

---

## BUG-001（P1 · 控制台配置陷阱）：策略卡片默认选中导致 `user_preference` 长期为空与 `summary` 3 倍重复抽取

- **Bug 编号**：`BUG-001`
- **严重度**：**P1**（长期记忆核心分层失效 + 3 倍后台抽取开销）
- **定位位置**：华为云 AgentArts 控制台 → `托管与运行 → 记忆库 → <your-memory-space> → 长期记忆提取策略`

### 1. 线上现象

1. 通过 `list_memories(space_id="<your-space-id>", filters=MemoryListFilter(actor_id="researcher_alex"))` 巡检线上记忆库时，发现 `strategy_type="user_preference"` 始终为 **0 条**；
2. 用户偏好声明被错误抽取进 `semantic`（且内容不稳定），而同一轮对话在 `summary` 下重复出现 **3 份几乎相同的摘要记录**；
3. 应用侧不得不每次都触发 `semantic` 兜底查询，增加了额外的云端网络 RTT。

### 2. 根因分析与控制台定位

排查记忆库策略列表后发现，控制台「添加长期记忆提取策略」弹窗存在三个极易踩中的交互与机制细节：

1. **策略类型卡片默认停留在「总结（`summary`）」**：弹窗打开时默认高亮「总结」卡片。创建第 2、3 条策略时，若只改了策略名称（例如分别命名为 `记忆-用户偏好`、`记忆-语义记忆`）而未先点击切换类型卡片，平台会静默建出 3 条名称不同但底层类型全为 `summary` 的策略——于是每次抽取触发 3 倍 `summary`，而 `user_preference` 根本不存在。
2. **新增策略不会自动回溯历史会话**：删掉错误策略并新建真正的 `user_preference` 策略后，历史已经写入短期事件的旧会话**不会**自动补抽成长期记忆，必须通过新的消息写入（如 `seed_demo_memory.py --live --force-extract --wait`）重新触发抽取。
3. **隔离维度必须保持默认 `actor_id`，切勿改选 `session_id`**：用户偏好是典型的**跨会话长期记忆**（Session A 立规矩 → Session B/C/D 自动生效）。如果误把 `user_preference` 策略的隔离维度改成 `session_id`，偏好会被锁死在预热时的那一个会话 ID 内，新会话跨 session 检索必然返回空。

### 3. 影响面

- `user_preference` 策略层完全失效，偏好只能靠 `semantic` 碰运气兜底；
- 每轮对话触发 3 倍 `summary` 抽取，放大云端记忆库延迟与限流（HTTP 429）概率；
- 新建策略若不重新 seed 或配错隔离维度，线上演示会出现「明明配了策略却 0 召回」的假故障。

### 4. 修复方案

1. **控制台策略核查与重建**：
   - 删除误建的重复 `summary` 策略，确认记忆库最终只保留且类型严格对应：**`summary`（1 条）+ `semantic`（1 条）+ `user_preference`（1 条）**；
   - 核对策略的隔离维度保持默认 **`actor_id`**（切勿选 `session_id`）；
2. **重新预热偏好记忆**：
   - 使用 `v0.1.7` 默认英文预热脚本重新写入并强制抽取：
     ```bash
     uv run python scripts/seed_demo_memory.py \
       --actor-id researcher_alex \
       --session-id alex_pref_en_v1 \
       --lang en --live --force-extract --wait
     ```
3. **代码侧观测兜底（`src/agentarts_rag/graph/nodes.py:L129-L175`）**：
   - 在 `recall_memory` 的 OTel Span 新增 `memory.used_preference_fallback` 布尔属性：一旦控制台再次出现 `user_preference` 缺失导致回退 `semantic`，观测大盘可第一时间告警定位，而不是静默降级。

### 5. 回归验证结果

- 控制台与 `list_memories` 复查：`researcher_alex` 下 `strategy_type="user_preference"` 成功生成结构化偏好 JSON（1 条），无重复 `summary` 膨胀；
- 跨全新 `session_id` 调用时 `recall_memory` 直接命中 `user_preference`，`memory.used_preference_fallback == False`。

---

## BUG-002（P1 · 记忆污染陷阱）：`safe_refuse` 安全拒答轮次写入长期记忆并反向污染正常问答

- **Bug 编号**：`BUG-002`
- **严重度**：**P1**（长期记忆数据污染 + 反向毒化正常 RAG 生成质量）
- **定位位置**：`src/agentarts_rag/graph/workflow.py:L89-L90`、`src/agentarts_rag/graph/nodes.py:L476-L526`

### 1. 线上现象

连续跑过几轮第 4 幕库外题（如询问 2026 年商业模型推理单价、触发 `grade_evidence -> safe_refuse`）后，再向同一用户（`researcher_alex`）提出正常的库内论文技术问题，检查 `recall_memory` 召回结果时发现：**历史拒答话术（“4 篇论文未收录相关数据，无法作答……”）被作为 `semantic` 记忆排入了 Top-2**，直接拼进 `generate_with_citations` 的 LLM Prompt，干扰模型正常回答。

### 2. 根因分析与代码定位

在 LangGraph 状态图（`src/agentarts_rag/graph/workflow.py:L89-L90`）中，正常生成与安全拒答两条分支都会汇入 `save_memory`：

```python
builder.add_edge("generate_with_citations", "save_memory")
builder.add_edge("safe_refuse", "save_memory")
```

而在 `v0.1.6` 及之前，`save_memory` 节点仅判断了 `skip_save_memory` 标志和 `actor_id == "default"`，**没有检查 `state.get("evidence_status")`**。因此只要调用方未显式传 `skip_save_memory=True`（线上真实用户流量默认 `False`），每一次库外拒答都会把「库外问题 + 拒答模板」提交给 AgentArts Memory，被后台异步抽取为多条毫无信息量甚至带负面否定语气的 `semantic` 脏记忆，随时间不断累积。

### 3. 影响面

- 线上每触发一次安全拒答就会产生脏记忆，污染该用户的长期记忆空间；
- 脏记忆在后续正常技术问答中挤占 `semantic` Top-K 召回名额，甚至诱导生成模型错误模仿拒答口吻。

### 4. 修复方案

保留 `safe_refuse -> save_memory` 图拓扑（确保 OTel Trace 仍能清晰展示 `save_memory` 节点的跳过状态与原因），并在 `src/agentarts_rag/graph/nodes.py:L476-L526` 中对 `save_memory` 加固守卫逻辑：

```python
skip = bool(state.get("skip_save_memory", False))
evidence_insufficient = state.get("evidence_status") == "insufficient"
...
if skip:
    skip_reason = "skip_save_memory"
elif evidence_insufficient:
    skip_reason = "insufficient_evidence"
elif not actor_id or actor_id == "default":
    skip_reason = "default_actor"
else:
    skip_reason = ""
should_skip = bool(skip_reason)
```

当 `evidence_status == "insufficient"` 时：
- 即使 `skip_save_memory=False`，也强制跳过 `memory_client.add_messages(...)`；
- 记录 `logger.info` 审计日志，并在 OTel `save_memory` Span 写入 `memory.saved_count=0`、`memory.skipped=True`、`memory.skip_reason="insufficient_evidence"`。

### 5. 回归验证结果

- 单元测试 `tests/test_langgraph_workflow.py::test_safe_refuse_skips_save_memory_even_when_skip_flag_is_false` 断言在 `skip_save_memory=False` 条件下 `list_memories("researcher_alex") == []` 且 Span `memory.skip_reason == "insufficient_evidence"`，稳定通过；
- 云端清理历史拒答脏记录后，即使不传 `skip_save_memory=True` 执行库外拒答题，复查 `list_memories` 确认新增记忆条数为 **0**。

---

## BUG-003（P2 · 跨语种检索退化）：查 `user_preference` 直接传入技术问题原文导致漏召回

- **Bug 编号**：`BUG-003`
- **严重度**：**P2**（跨语种偏好漏召回 + 多余兜底延迟）
- **定位位置**：`src/agentarts_rag/graph/nodes.py:L27-L46, L123-L176`

### 1. 线上现象

在云端将 `user_preference` 规范化为英文结构化偏好后，如果用户用纯中文提问技术细节（例如「对比 RAG 和 LoRA 在企业私有知识场景的优缺点？」），用该技术问题原文直接检索 `user_preference` 存在语义跨度过大问题：问题说的是「RAG / LoRA / 企业私有知识」，而偏好记录说的是「one-line conclusion / at most 3 bullet points / citations / engineering costs」。当偏好条数增多或跨语种检索相似度偏低时，存在漏召回风险，并被迫退回 `semantic` 兜底。

### 2. 根因分析与代码定位

`v0.1.6` 中 `recall_memory` 对 `user_preference` 的查询直接透传了当前轮业务问题 `query`：

```python
# 修复前（v0.1.6）
pref_memories = memory_client.search_memories(
    actor_id=actor_id,
    query=query,  # 技术问题原文与回答格式偏好语义距离远
    session_id=None,
    strategy_type="user_preference",
    top_k=3,
)
```

而在 AgentArts Memory 的实际语义检索设计中，`semantic` 记忆适合用当前技术问题 `query` 检索相关主题事实，而 `user_preference` 记忆应当用**稳定的偏好意图查询词**定向命中格式/风格偏好。

### 3. 影响面

- 英文偏好 + 中文提问（或偏好条数增长后）场景下，`user_preference` 召回不稳定；
- 漏召回时额外触发一次云端 `semantic` 兜底请求，增加 P95 延迟。

### 4. 修复方案

在 `src/agentarts_rag/graph/nodes.py:L27-L46, L126-L157` 中：

1. 定义中英双语偏好意图查询常量 `_PREFERENCE_INTENT_QUERY`：
   ```python
   _PREFERENCE_INTENT_QUERY = (
       "user answer format preference output style one-line conclusion "
       "bullet points citations engineering cost limitations "
       "用户回答格式偏好 输出风格 一句话结论 要点 工程成本 局限"
   )
   ```
2. `recall_memory` 查询 `strategy_type="user_preference"` 时固定使用 `query=_PREFERENCE_INTENT_QUERY`（保持 `session_id=None` 跨会话检索）；
3. 仅当 `user_preference` 返回空列表时，才走 `strategy_type="semantic"` 兜底，并将兜底关键词 `_FALLBACK_PREFERENCE_KEYWORDS` 同步扩展至中英双语（大小写不敏感匹配）；
4. `semantic` 主题记忆检索继续使用当前轮 `query`，各司其职；在 OTel Span 上报 `memory.used_preference_fallback`。

### 5. 回归验证结果

- 单元测试 `tests/test_langgraph_workflow.py::test_recall_memory_uses_bilingual_intent_query_for_english_user_preference` 验证中文提问时精确发起 2 次检索（`user_preference` 双语意图直击 + `semantic` 原问题检索），**0 次兜底**（`memory.used_preference_fallback is False`）；
- 中英文双语实测均稳定命中云端英文 `user_preference`。

---

## BUG-004（P2 · 双语偏好识别与观测埋点失准）：英文 `user_preference` 下埋点误报 `False` 与输出格式漂移

- **Bug 编号**：`BUG-004`
- **严重度**：**P2**（可观测性失真 + 中英文回答格式一致性受损）
- **定位位置**：`src/agentarts_rag/llm/client.py:L115-L131, L744-L761, L1084-L1139, L1453-L1506`、`src/agentarts_rag/memory/base.py:L16-L37, L201-L206`、`scripts/seed_demo_memory.py`

### 1. 线上现象

切换到英文 JSON `user_preference` 后，排查发现四处联动问题：

1. **OTel 埋点误报**：虽然 LLM 实际收到了英文偏好记录，但 `generate_with_citations` Span 的 `llm.used_memory_preference` 属性上报为 `False`；
2. **离线 Mock 漏触发**：`DeterministicMockLLMClient` 同样未识别英文偏好，离线回归与在线行为不一致；
3. **中文回答缺显式跨语种约束**：中文回答收到英文 `user_preference` JSON 原文时，缺少「严格执行偏好结构，但必须纯中文输出」的显式指令，偶发中英夹杂或忽略部分格式要求；
4. **英文回答排版膨胀**：原 `_ALEX_ENGLISH_MEMORY_GUIDANCE` 与英文 System Prompt 带有 `(e.g. **Limitations:**)` 示例，容易诱发模型在写完 3 条主 bullet 后额外另起一整段 `Limitations:` 子列表，超出「最多 3 条要点」的紧凑约定。

### 2. 根因分析与代码定位

1. `src/agentarts_rag/llm/client.py` 原 `_ALEX_PREF_MARKERS` 只包含中文词条（`"一句话结论"`, `"不超过3条要点"`, `"≤3"`, `"工程成本"`, `"局限"`），因此 `_has_alex_preference()` 对英文偏好返回 `False`，连带导致 `used_memory_preference=False` 及 `_format_memories_for_english()` 跳过结构化注入。
2. 中文生成路径原代码直接把 `memories` 原始文本拼进 Prompt，未注入针对英文偏好的中文执行护栏。
3. `scripts/seed_demo_memory.py` 原先仅内置中文预热语料，不方便一键切换中/英文偏好预热。

### 3. 影响面

- APM / OTel 观测指标失真，无法准确统计偏好生效比例；
- 英文输出偶发多出冗余 `Limitations:` 段落，中文输出在英文偏好下可能出现语种混杂。

### 4. 修复方案

1. **双语偏好识别（`src/agentarts_rag/llm/client.py:L115-L131, L744-L761`）**：
   - 拆分为 `_ALEX_PREF_MARKERS_ZH` 与 `_ALEX_PREF_MARKERS_EN`（覆盖 `one-line conclusion`、`at most 3`、`3 concise bullet`、`bullet point`、`engineering cost`、`limitation` 等）；
   - `_has_alex_preference()` 同时识别中英文 `user_preference` 与 `semantic` 兜底记录，在线客户端与 `DeterministicMockLLMClient` 共享同一判定函数。
2. **收紧英文排版约束（`src/agentarts_rag/llm/client.py:L1084-L1092, L1453-L1460`）**：
   - 从 `_ALEX_ENGLISH_MEMORY_GUIDANCE` 和英文 System Prompt 规则 4 中移除容易诱发额外段落的 `**Limitations:**` 写法，明确要求将工程成本与局限直接融合在**总计最多 3 条 bullet** 之内（`do not append a separate Limitations section or extra sub-list`），同时避免重复拼接多份指导语（`emitted_alex_guidance` 去重）。
3. **加固中文跨语种输出护栏（`src/agentarts_rag/llm/client.py:L1094-L1139, L1500-L1504`）**：
   - 新增 `_ALEX_CHINESE_MEMORY_GUIDANCE` 与 `_format_memories_for_chinese()`；
   - 在中文 System Prompt 规则 4 明确要求：「即使偏好记录以英文存储，也必须严格遵循其输出格式与关注维度，但最终回答必须完全使用自然、专业的中文输出」。
4. **预热脚本双语支持（`src/agentarts_rag/memory/base.py`、`scripts/seed_demo_memory.py`）**：
   - 新增 `ALEX_PREFERENCE_STATEMENT_EN` 并扩展 `_PREFERENCE_CUES` 英文关键词；
   - `scripts/seed_demo_memory.py` 新增 `--lang en|zh` 参数（默认 `en`）。

### 5. 回归验证结果

- 单元测试 `tests/test_llm_client.py::test_english_user_preference_works_for_both_english_and_chinese_answers` 与 `tests/test_seed_demo_memory.py::test_seed_demo_memory_supports_lang_en_and_zh` 覆盖在线/离线、中/英文提问、`used_memory_preference is True`、无 `**Limitations:**` 诱导语、中文零英混约束与双语预热 CLI，全部通过。

---

## 可复现的验证清单（Verification Checklist）

### 1. AgentArts 控制台与记忆库策略核验

| 检查项 | 期望配置 / 参数 | 避坑提醒 |
| --- | --- | --- |
| 记忆库空间 | `space_id = <your-space-id>`（开启公网访问 + API Key 认证） | 切勿将真实 `space_id` 或 API Key 写入代码库 |
| 长期记忆提取策略数量与类型 | 精确 3 条：`summary` (1) + `semantic` (1) + `user_preference` (1) | 添加策略时**务必切换卡片类型**，不要停留在默认「总结」 |
| 隔离维度 | 保持默认 `actor_id`（自定义隔离维度留空） | **切勿选 `session_id`**，否则无法跨会话召回 |
| 历史会话回溯 | 修改/新增策略后重新运行 `seed_demo_memory.py --lang en --live --force-extract --wait` | 新增策略不会自动回溯旧会话 |
| 检索调用参数 | `search_memories(actor_id="researcher_alex", query=_PREFERENCE_INTENT_QUERY, session_id=None, strategy_type="user_preference", top_k=3)` | 跨会话召回必须传 `session_id=None` |

### 2. 中英双语与安全拒答实测对照矩阵

| 验证场景 | 请求身份 (`actor_id`) | 关键预期 | 观测 / 记忆核验 |
| --- | --- | --- | --- |
| **用例 A：英文提问 + 英文 `user_preference`** | `researcher_alex`（全新 `session_id`） | HTTP `200`，以 `**One-line conclusion:**` 开头，总计 `≤ 3` 条带 `[Paper, KB #N]` 引用的紧凑 bullet，工程成本与局限融合在 3 条内、无额外 `Limitations:` 子列表，零中文字符 | `memory.used_preference_fallback = False`；`llm.used_memory_preference = True` |
| **用例 B：中文提问 + 英文 `user_preference`** | `researcher_alex`（全新 `session_id`） | HTTP `200`，纯自然中文输出，以「一句话结论：」开头 + `≤ 3` 条带引用要点 + 点出工程成本与局限 | `memory.used_preference_fallback = False`；`llm.used_memory_preference = True` |
| **用例 C：安全拒答防污染（Act 4）** | `researcher_alex`（`skip_save_memory=False`） | HTTP `200`，`evidence_status = "insufficient"`，明确说明 4 篇论文不含外部商业报价/SLA | `save_memory` Span `memory.skipped = True`、`memory.skip_reason = "insufficient_evidence"`；调用 `list_memories` 复查确认 **0 新增拒答记录** |
| **用例 D：跨用户严格隔离（Act 3）** | `researcher_sam`（同题对照） | HTTP `200`，标准中性论述，**不继承** Alex 的「一句话结论 + ≤3 条要点」模板 | `recalled_memories_count = 0`；`llm.used_memory_preference = False` |

### 3. 本地一键回归命令

```bash
# 1. 代码静态检查
uv run ruff check src scripts tests

# 2. 聚焦本次 4 项修复的核心单测
uv run pytest tests/test_langgraph_workflow.py tests/test_llm_client.py tests/test_seed_demo_memory.py

# 3. 全仓回归测试
uv run pytest

# 4. 预热脚本 dry-run 核验（默认英文，支持 --lang zh）
uv run python scripts/seed_demo_memory.py --dry-run
uv run python scripts/seed_demo_memory.py --dry-run --lang zh
```

### 4. `v0.1.7` 变更文件映射

| 文件路径 | 关联 Bug | 核心改动 |
| --- | --- | --- |
| [src/agentarts_rag/graph/nodes.py](../src/agentarts_rag/graph/nodes.py) | `BUG-001` / `BUG-002` / `BUG-003` | 新增 `_PREFERENCE_INTENT_QUERY` 双语直击 `user_preference`、上报 `memory.used_preference_fallback`；`save_memory` 在 `evidence_status == "insufficient"` 时自动跳过写入并记录 `skip_reason="insufficient_evidence"` |
| [src/agentarts_rag/llm/client.py](../src/agentarts_rag/llm/client.py) | `BUG-004` | 扩展中英双语偏好关键词识别（修复 `llm.used_memory_preference` 埋点）、收紧英文模板避免额外 `Limitations:` 子列表、新增中文跨语种偏好执行护栏 |
| [src/agentarts_rag/memory/base.py](../src/agentarts_rag/memory/base.py) | `BUG-004` | 新增 `ALEX_PREFERENCE_STATEMENT_EN` 并扩展 `_PREFERENCE_CUES` 英文关键词 |
| [src/agentarts_rag/memory/__init__.py](../src/agentarts_rag/memory/__init__.py) | `BUG-004` | 导出 `ALEX_PREFERENCE_STATEMENT_EN` |
| [scripts/seed_demo_memory.py](../scripts/seed_demo_memory.py) | `BUG-001` / `BUG-004` | 支持 `--lang en|zh`（默认 `en`）与 `get_demo_messages()` 辅助函数 |
| [tests/test_langgraph_workflow.py](../tests/test_langgraph_workflow.py) | `BUG-002` / `BUG-003` | 新增安全拒答跳过记忆写入测试、双语偏好直击无兜底测试 |
| [tests/test_llm_client.py](../tests/test_llm_client.py) | `BUG-004` | 新增英文 `user_preference` 在中英文问答与在线/离线客户端的双语回归测试及紧凑排版断言 |
| [tests/test_seed_demo_memory.py](../tests/test_seed_demo_memory.py) | `BUG-004` | 新增 `--lang en|zh` 预热参数单测 |
| [docs/bugfix-memory-pitfalls.md](bugfix-memory-pitfalls.md) | 全部 | 本工程 Bug 单与生产避坑复盘文档 |
