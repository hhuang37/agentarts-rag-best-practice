# AgentArts RAG 最终默认演示前端 + 轻量 BFF（frontend_poc）

本目录是项目最终默认的客户演示前端：纯 Python 3.10+ 标准库 BFF（`server.py`）+ 一个静态页面（`index.html`），仍保持零第三方前端依赖、无需 Node 与构建步骤。最终版式为「左侧可收起/可拖宽侧栏 + 中间对话区 + 右侧可开关 Inspector 抽屉（论文引用 / 记忆 & Trace 双页签，另有评估概览）」；顶栏仅标题、侧栏入口、语言切换与 Inspector 按钮，输入框左下是默认收起的「演示设置」（模型/推理强度、运行模式与连接详情）。浏览器只与本服务的 `/healthz`、`/api/chat` 交互，不直连 AgentArts Runtime，也不在页面或代码中出现任何密钥。

## 1. 目录内容

| 文件 | 说明 |
| --- | --- |
| `server.py` | 轻量 BFF：`GET /`、`GET /healthz`、`POST /api/chat`；默认监听 `127.0.0.1:8000` |
| `index.html` | 最终默认版式：可收起/可拖宽左栏（资料空间、模式、身份、五幕）、中间对话区与可点击引用角标、可开关右侧 Inspector 抽屉（论文引用 / 记忆 & Trace 双页签 + 评估概览），输入框左下默认收起「演示设置」 |
| `bootstrap` | FunctionGraph HTTP 函数启动脚本（纯 LF、无 BOM）；探测 Python 路径后 `exec "$PYTHON_BIN" -u "$RUNTIME_CODE_ROOT/server.py"` |
| `build_fg_zip.py` | 生成 `dist/agentarts-rag-frontend-poc.zip`（仅打包 `bootstrap`、`server.py`、`index.html`）并自检 |
| `fg_probe.py` | 华为云 FunctionGraph / APIG 只读探查与 PoC 脚本（**绝不进入 zip**，运行时从 CSV 读取凭据，不内嵌密钥） |
| `dist/agentarts-rag-frontend-poc.zip` | 构建产物，供 FunctionGraph HTTP 函数上传 |
| `README.md` | 本文件 |

## 2. 本地启动

```bash
# 终端 1：启动 AgentArts Runtime（默认 127.0.0.1:8080，读取仓库 .env，勿打印其内容）
uv run --no-sync python app.py

# 终端 2：启动前端 BFF（本地主预览端口 8001）
PORT=8001 uv run --no-sync python frontend_poc/server.py
# Windows PowerShell: $env:PORT=8001; uv run --no-sync python frontend_poc/server.py
# 或：PORT=8001 python frontend_poc/server.py   （仅依赖标准库，任意 Python 3.10+ 均可）
```

浏览器打开 <http://127.0.0.1:8001>，这是项目最终默认演示版式的本地主预览端口。端口 **8000** 仅作为旧版备份与 FunctionGraph 兼容默认端口保留：`server.py` 默认端口仍是 8000（不改），ECS / FunctionGraph 部署脚本不受影响。

顶栏只显示标题、侧栏入口、语言切换与 Inspector 按钮；运行模式（实时后端 / 离线演示）、LLM 模型与推理强度在输入框左下的「演示设置」中切换，展开其中的「连接详情」可看到页面调用 `/healthz` 得到的后端模式、脱敏后的 Runtime 地址与 API Key 是否已配置。默认 `auto` 模式在配置了 `RUNTIME_INVOCATIONS_URL` 时走真实代理，否则走离线五幕演示。

### 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | BFF 监听地址；FunctionGraph HTTP 函数要求绑定 `127.0.0.1` |
| `PORT` | `8000` | BFF 监听端口（默认值不变）；本地主预览显式设为 `8001`，FunctionGraph HTTP 函数统一开放 `8000` |
| `RUNTIME_INVOCATIONS_URL` | `http://127.0.0.1:8080/invocations`（仅文档默认；未显式配置时视为未配置，`auto` 解析为 mock） | Runtime 推理入口 URL |
| `RUNTIME_API_KEY` | 空 | 可选；配置后 BFF 转发时附加 `Authorization: Bearer <RUNTIME_API_KEY>`。**只从环境变量读取，绝不回显、不写入日志或响应** |
| `DEMO_MOCK_FALLBACK` | 空（false） | `1`/`true` 开启：`auto` 模式代理失败时降级为离线演示并返回 `fallback=true` |
| `UPSTREAM_TIMEOUT_SECONDS` | `90` | 上游 Runtime 超时秒数，自动夹紧到 `60..120` |

### `mode` 解析规则（`POST /api/chat` 入参 `mode`）

| 请求 `mode` | 解析结果 |
| --- | --- |
| `mock` | 强制离线五幕演示响应（即使配置了 Runtime URL，也不访问上游） |
| `live` | 必须走代理；未配置 `RUNTIME_INVOCATIONS_URL` 返回 `502` 结构化错误 `runtime_not_configured`；上游错误原样以结构化错误返回，**不降级** |
| `auto`（默认） | 配置了 `RUNTIME_INVOCATIONS_URL` 时走代理；代理失败且 `DEMO_MOCK_FALLBACK=1` 时降级 mock（`fallback=true`、`fallback_reason` 说明原因）；未配置 URL 时直接 mock |

`GET /healthz` 返回的 `mode` / `resolved_mode` 是 `auto` 模式的实际解析结果（`live` 或 `mock`），`mode_resolution` 给出原因；`runtime_url` 只回显 `scheme`、`host`（含端口）与 `path`，**剔除 userinfo 与 query**；`runtime_api_key_configured` 只返回布尔值。

## 3. BFF 与 Runtime 契约

### 转发请求

- URL：`RUNTIME_INVOCATIONS_URL`（默认 `http://127.0.0.1:8080/invocations`）
- Header：
  - `Content-Type: application/json`
  - `x-hw-agentarts-session-id: <session_id>`（官方 session header，取请求体 `session_id`，缺省生成 UUID）
  - `Authorization: Bearer <RUNTIME_API_KEY>`（仅当环境变量已配置）
- Body（Runtime 顶层信封）：`{"query": <query>, "actor_id": <actor_id>, "session_id": <session_id>}`
- 上游超时默认 90 秒（60~120 可配）；直连上游，显式忽略系统 HTTP(S) 代理。
- 错误处理：非法 JSON → `400 invalid_json`；缺 query → `400 missing_query`；非法 mode → `400 invalid_mode`；`actor_id`/`session_id` 必须 1..64 字符；上游超时 → `504 upstream_timeout`；上游非 2xx → `502 upstream_http_error`（带 `upstream_status`）；不可达 → `502 upstream_unreachable`；响应非 JSON → `502 upstream_invalid_response`。所有响应在序列化时都会把当前 `RUNTIME_API_KEY` 值替换为 `***`，防止上游异常回显导致密钥泄露。

### 统一响应结构与 Runtime 字段映射

```json
{
  "ok": true,
  "answer": "...",
  "citations": [...],
  "evidence_status": "sufficient",
  "trace_id": "...",
  "session_id": "...",
  "actor_id": "...",
  "retriever_backend": "agentarts_kb",
  "rerank_mode": "agentarts_builtin",
  "node_timings": {"recall_memory": 0, "retrieve": 0, "rerank": 0, "grade_evidence": 0, "generate_with_citations": 0, "save_memory": 0},
  "memory_hits": 2,
  "upstream_latency_ms": 12345.6,
  "mode": "live",
  "fallback": false,
  "requested_mode": "auto",
  "resolved_mode": "live",
  "mode_reason": "auto_runtime_url_configured"
}
```

| BFF 字段 | 来源 |
| --- | --- |
| `answer` | Runtime `answer`（缺省回退 `response`） |
| `citations` / `evidence_status` / `trace_id` / `retriever_backend` / `rerank_mode` / `node_timings` | Runtime 同名字段，类型不符时兜底为空列表/空字符串/空对象 |
| `session_id` / `actor_id` | Runtime 回显值，缺省回退请求值（官方 header 优先于 payload，由 Runtime 决定最终值） |
| `memory_hits` | Runtime `recalled_memories_count` 映射为整数（缺省 0） |
| `upstream_latency_ms` | BFF 对上游 `POST /invocations` 的实测耗时（毫秒）；mock/fallback 时为实测 mock 处理耗时或失败的上游尝试耗时 |
| `mode` / `fallback` / `fallback_reason` | `live` 或 `mock`；是否由 `DEMO_MOCK_FALLBACK` 降级；降级原因 |
| `act` / `act_title` / `memory_note` | 仅离线 mock 五幕演示填充（live 为空字符串） |

> 离线 mock 的 `citations`、`node_timings`、`trace_id`、`memory_hits`、`memory_note` 是五幕演示数据（含 1 幕 `evidence_status=insufficient` 安全拒答与 Alex/Sam 记忆隔离对照）；`upstream_latency_ms` 仍为服务端实测毫秒。

## 4. 测试

```bash
uv run --no-sync pytest tests/test_frontend_poc.py -v
uv run --no-sync ruff check src scripts tests app.py frontend_poc
```

`tests/test_frontend_poc.py` 不访问外网/真实云：进程内拉起随机端口 BFF，使用本地 stub 上游验证转发 Header/信封/映射/密钥零泄露、五幕 mock、错误与降级、输入校验，以及 zip 打包与 bootstrap 冒烟。

## 5. 华为云 FunctionGraph HTTP 函数打包与部署

### 5.1 构建代码包

```bash
python frontend_poc/build_fg_zip.py
```

- 产物：`frontend_poc/dist/agentarts-rag-frontend-poc.zip`（约 20~25 KB）。
- 包内**恰为三个文件**（zip 根目录，无目录项）：
  - `bootstrap`：Unix 权限 `0o755`，纯 LF 无 BOM；
  - `server.py`：`0o644`，纯 LF 无 BOM；
  - `index.html`：`0o644`，纯 LF 无 BOM。
- 固定 `date_time`（`2024-01-01 00:00:00`）与 Unix 权限位，重复构建字节一致；构建后自检文件集合、权限位、纯 LF 无 BOM、体积上限，且断言不含 `.env`、CSV、`fg_probe.py` 等任何敏感/探查文件。

### 5.2 HTTP 函数规范要点（官方文档）

- FunctionGraph HTTP 函数不区分编程语言，**入口必须是代码包根目录的 `bootstrap` 文件**（名称不可更改），由它自行启动 Web 服务。
- 端口统一开放 **8000**，绑定地址必须为 **127.0.0.1**；HTTP/1.1；响应体不超过 6 MB。
- `bootstrap` 依次探测 `/opt/function/runtime/python3.*/rtsp/python/bin/python3`（适配 `python3.10` / `python3.12` 等）与 `PATH` 中的 `python3`，找到后执行 `exec "$PYTHON_BIN" -u "$RUNTIME_CODE_ROOT/server.py"`（`RUNTIME_CODE_ROOT` 缺省为脚本所在目录）；找不到时向 stderr 报错并以 `127` 退出。
- `server.py` 仅使用 Python 标准库，兼容 Python 3.10+；默认即监听 `127.0.0.1:8000`，无需额外配置。

### 5.3 创建与配置

1. 在 FunctionGraph 控制台（目标区域如 `cn-southwest-2`）创建「HTTP函数」，上传 `agentarts-rag-frontend-poc.zip`。
2. 配置：内存 `256 MB`、超时 `30 秒`（若真实代理 Runtime 建议 ≥90 秒，并在文档同步调整）；环境变量按需：
   - `DEMO_MOCK_FALLBACK=1`（离线演示/降级；不注入任何真实密钥即可完整演示五幕）；
   - 若要真实代理：在控制台密文配置 `RUNTIME_INVOCATIONS_URL` 与 `RUNTIME_API_KEY`（**严禁写入代码包、镜像或仓库**）。注意 HTTP 函数访问公网 Runtime 需开启「函数访问公网」；如 FunctionGraph 所在网络无法直连 Runtime 地址，可评估 VPC 内网或公网可达方案。
3. 触发方式：HTTP 函数仅支持 APIG / APIC 触发器；共享版 APIG 当前是否可用、是否必须购买 APIG 专享版实例，以及函数 URL 是否可用，均以本仓库探查脚本实测报告为准（见任务报告/`fg_probe.py`）。

### 5.4 cn-southwest-2 实测结论（2026-12-19）

- 可用运行时列表包含 `http` 与 `Python3.10` / `Python3.12`；已用 `fg_probe.py create` 创建 `poc-rag-frontend-test`（`runtime=http`、`handler=bootstrap`、256MB、30s、`user_data={"DEMO_MOCK_FALLBACK":"1"}`），bootstrap 在云端选中了 Python 3.10 路径并成功拉起 `server.py`。
- 使用官方 `InvokeFunction` 同步测试调用（`X-Cff-Request-Version: v1`，APIG 风格 HTTP 事件）模拟 `GET /` 与 `GET /healthz`，两次响应 `statusCode` 均为 `200`（响应体 Base64 编码，`/` 为新版演示 HTML，`/healthz` 为 mock 模式 JSON）。
- APIG 专享版实例数 `0`；共享版存量接口 `GET /v1.0/apigw/api-groups` 返回 `404 APIGW.0101`（官方文档：共享版已下线，仅存量用户可用）。函数 URL 接口在文档中存在且 `ShowFunctionUrl` 返回 200（空配置），但 `CreateFunctionUrl` 在本账号/区域返回 `500 FSS.0500`（`IAM` 与 `NONE` 两种鉴权均失败），因此**目前无法零成本暴露公网 URL，需购买 APIG 专享版实例（按版本 + 公网带宽计费）**。
- 函数 `poc-rag-frontend-test` 保留供查验（无固定月费，按调用计费且在免费额度内；LTS 日志默认 `enable_lts_log=true`）；可用 `python frontend_poc/fg_probe.py delete` 或在控制台随时删除。

## 6. 安全红线

- 仓库 `.env`、`各种API-KEY/credentials.csv`、API Key 等**绝不**写入前端代码、`frontend_poc/` 产物或 zip；`frontend_poc/fg_probe.py` 仅在运行时从本地 CSV 读取凭据，且不打包进 zip。
- BFF 的 `/healthz` 与错误响应不包含密钥、不包含带 userinfo/query 的原始 URL；`index.html` 不直连 Runtime。
- 不自动购买/创建任何按小时计费资源（APIG 专享版、ECS、ELB、NAT 等）；FunctionGraph 探查与 PoC 仅使用按调用计费、无固定月费的函数并遵守免费额度与零额外付费红线。
