# 华为云 AgentArts Runtime 托管部署指南（Stage A）

本文档说明如何将本项目的 LangGraph RAG 工作流封装为符合华为云 **AgentArts Runtime** 规范的轻量云原生 **ARM64** 容器镜像，并在华为云 AgentArts 控制台完成部署与验证。

---

## 1. 运行时架构与接口契约

运行时入口由 [app.py](../app.py) 与 [src/agentarts_rag/runtime/server.py](../src/agentarts_rag/runtime/server.py) 提供，基于官方 `agentarts-sdk==0.1.13` 的 `AgentArtsRuntimeApp`（Starlette + Uvicorn）构建，默认监听 `0.0.0.0:8080`（可通过 `PORT` 环境变量覆盖）。

- **健康探针 `GET /ping`**：由 `AgentArtsRuntimeApp` 原生响应，返回 HTTP `200` 与 `{"status": "Healthy", "time_of_last_update": <unix_ts>}`；`RagWorkflow` 采用线程安全懒加载单例，且每次推理通过 `asyncio.to_thread` 在工作线程中执行，确保冷启动或高耗时调用期间 `/ping` 永不阻塞。
- **推理入口 `POST /invocations`**：
  - **支持两种请求信封**：
    1. 顶层扁平信封：`{"query": "..."}`（字段也可用 `message`、`input`、`prompt`）；
    2. AgentArts 嵌套信封：`{"inputs": {"query": "..."}}`（`inputs` 内同样支持 `message`、`input`、`prompt` 别名）。
    - 问题文本解析按 `query` → `message` → `input` → `prompt` 顺序取首个非空字符串；**顶层字段优先于 `inputs.*` 嵌套字段**。缺失或为空时返回 HTTP `400` 与结构化错误 JSON；`inputs` 不是 JSON 对象时返回 `400`（`error: "invalid_parameter"`）。
  - **可选请求字段**：
    - `actor_id`：用户隔离标识，优先级为官方请求头 `X-HW-AgentGateway-User-Id` → 顶层 `payload.actor_id` → 嵌套 `inputs.actor_id` → 默认 `default_user`。
    - `session_id`：会话标识，优先级为官方请求头 `x-hw-agentarts-session-id`（`RequestContext.session_id`）→ 顶层 `payload.session_id` → 嵌套 `inputs.session_id` → 自动生成 UUID。
    - `actor_id` / `session_id` 长度必须在 `1..64` 字符内；超长时由 HTTP 层直接返回 `400`（`error: "invalid_parameter"`），不会穿透到 Memory SDK 变成 `500`。
    - `thread_id`：LangGraph `MemorySaver` 线程标识（顶层字段），默认 `thread_<session_id>`。
    - `enable_rerank`：可选布尔覆盖开关（未传时沿用环境配置 `ENABLE_RERANK`）。
    - `skip_save_memory`：是否跳过本轮记忆写入，默认 `false`。
  - **标准响应 JSON 字段**：
    - `answer` 与 `response`（等值文本，兼容评测集与多端客户端）
    - `evidence_status`（`sufficient` / `insufficient`）
    - `citations`（结构化引用列表）
    - `recalled_memories_count`（本轮召回长期记忆条数）
    - `trace_id`（32 位 hex OTel / 本地 Trace ID）
    - `actor_id`、`session_id`
    - `retriever_backend`、`rerank_mode`
    - `node_timings`（7 节点耗时字典，单位 ms）

---

## 2. 轻量云原生 ARM64 镜像设计

- **云端优先零本地重依赖**：[Dockerfile](../Dockerfile) 基于 `python:3.12-slim`，仅安装云端运行依赖（`agentarts-sdk[langgraph]`、`langchain-openai`、`openai`、`httpx`、`pydantic-settings`、`opentelemetry-*` 与可选华为云官方 OTel 探针 `.whl`），**不包含** `fastembed`、`onnxruntime`、`qdrant-client`、`rank-bm25`、`pymupdf` 及本地 BGE ONNX 模型权重，默认：
  - `RAG_OFFLINE_MODE=false`
  - `RETRIEVER_BACKEND=agentarts_kb`
  - `RERANK_MODE=agentarts_builtin`
  - `MEMORY_BACKEND=agentarts`
  - `PORT=8080`
- **严格构建上下文隔离**：[.dockerignore](../.dockerignore) 明确排除 `.env`、`.env.*`、`各种API-KEY/`、`*apiKey*.json`、`credentials.csv`、`*.pem`/`*.key` 等敏感文件（同时补充 `**/` 前缀规则，防止子目录同名文件误入构建上下文）、`.venv/`、`data/raw/`、`data/index/`、`evals/runs/`、`tests/`、`*.whl`、`.git/` 及 `__pycache__/` 等缓存目录；`Dockerfile` 仅白名单 `COPY` 运行时源码与入口脚本，杜绝本地密钥打入镜像。
- **OTel 探针自动切换入口**：[scripts/runtime_entrypoint.sh](../scripts/runtime_entrypoint.sh)（严格 LF 换行、无 BOM）在容器启动时检查 `agentarts_agentops_otel_agent_apm_enable`（自动转小写并清理前后空白/回车）：
  - 为 `true` 且已安装 `opentelemetry-instrument` 时，自动设置 `OTEL_EXPORTER_OTLP_COMPRESSION=gzip` 与 `OTEL_EXPORTER_OTLP_TIMEOUT=30` 并执行 `exec opentelemetry-instrument python app.py`；
  - 否则直接执行 `exec python app.py`。

---

## 3. 构建并推送非 OCI `linux/arm64` 镜像至华为云 SWR

华为云 AgentArts Runtime 要求 **`linux/arm64` 架构** 且使用 **Docker v2 非 OCI Manifest 格式**。

> **重要（Docker 29.x / Buildx v0.38.1）**：仅设置 `BUILDKIT_USE_OCI_MEDIA_TYPES=0` 再传裸 `--push` 已不足以保证输出经典 Docker v2 media type，Buildx 仍可能生成 OCI manifest/index 导致 SWR 基础版或 AgentArts 推送/部署失败。构建脚本和手工命令必须显式使用 `--output type=registry,oci-mediatypes=false`（同时保留 `--provenance=false --sbom=false`），并确保当前 buildx builder 使用 **`docker-container`** driver；legacy `docker` driver 无法保证非 OCI 导出，脚本在 `-Push` 时会直接报错并提示创建 `docker-container` builder。

### 3.1 登录华为云 SWR（严禁硬编码凭据）

在华为云 SWR 控制台获取临时登录指令，在本机终端执行：

```powershell
docker login -u <region>@<ak> -p <temporary_login_token> swr.<region>.myhuaweicloud.com
```

### 3.2 准备 `docker-container` buildx builder

推送前先确认 buildx builder 的 driver 为 `docker-container`（`docker` driver 为 legacy，脚本会直接报错拒绝推送）：

```powershell
docker buildx ls
docker buildx inspect --bootstrap

# 若当前没有 docker-container builder，创建并切换：
docker buildx create --name agentarts-nonoci --driver docker-container --use
# 或在构建脚本中显式指定：-Builder agentarts-nonoci
```

### 3.3 使用辅助脚本构建并推送

```powershell
# 1. 先执行 Dry-Run 检查构建参数（-Push 下会同时打印 driver 与 --output type=registry,oci-mediatypes=false）
.\scripts\build_runtime_image.ps1 `
    -Image swr.cn-southwest-2.myhuaweicloud.com/<your-org>/agentarts-rag-runtime:v0.1.0 `
    -Push -DryRun

# 2. 正式构建并推送 linux/arm64 非 OCI 镜像（要求当前/指定的 buildx builder 为 docker-container）
.\scripts\build_runtime_image.ps1 `
    -Image swr.cn-southwest-2.myhuaweicloud.com/<your-org>/agentarts-rag-runtime:v0.1.0 `
    -Builder agentarts-nonoci `
    -Push
```

> 若本机未开启 Docker Desktop 或未启用 ARM64 跨架构仿真（QEMU binfmt），可在华为云鲲鹏 ARM64 ECS 上拉取代码后执行同等非 OCI 构建命令（同样要求 `docker-container` builder）：
>
> ```bash
> # 如尚未创建 docker-container builder：
> docker buildx create --name agentarts-nonoci --driver docker-container --use
> docker buildx use agentarts-nonoci
>
> # 显式 --output type=registry,oci-mediatypes=false 才会强制经典 Docker v2 media type
> docker buildx build \
>   --platform linux/arm64 \
>   --provenance=false \
>   --sbom=false \
>   --output type=registry,oci-mediatypes=false \
>   -t swr.cn-southwest-2.myhuaweicloud.com/<your-org>/agentarts-rag-runtime:v0.1.0 \
>   .
> ```
>
> 注意：NFS/SWR 版本差异可能导致 `docker buildx build` 仍按 builder 能力处理输出；推送后务必按 3.4 节检查远端 manifest mediaType。

### 3.4 推送后检查 manifest mediaType（确认非 OCI）

```powershell
# 直接读取远端 manifest 的 mediaType，期望值为经典 Docker v2：
docker buildx imagetools inspect swr.cn-southwest-2.myhuaweicloud.com/<your-org>/agentarts-rag-runtime:v0.1.0 `
  --format '{{.Manifest.MediaType}}'
# 期望输出：application/vnd.docker.distribution.manifest.v2+json

# 或查看原始 JSON 中的 mediaType 字段（确认不是 OCI 类型）：
docker buildx imagetools inspect --raw swr.cn-southwest-2.myhuaweicloud.com/<your-org>/agentarts-rag-runtime:v0.1.0 `
  | Select-String -Pattern '"mediaType"' | Select-Object -First 3
```

若看到 `application/vnd.oci.image.manifest.v1+json` 或 `application/vnd.oci.image.index.v1+json`，说明推送的仍是 OCI manifest/index，请检查是否使用了 `docker-container` builder 与显式 `--output type=registry,oci-mediatypes=false`，不要继续部署。

---

## 4. AgentArts 控制台必填环境变量清单（零明文密钥）

在 AgentArts Runtime 创建/编辑页面的「环境变量」中配置以下条目（**所有密钥仅在控制台安全注入，严禁写入镜像或代码库**）：

| 分组 | 环境变量名 | 示例 / 建议值 | 必填说明 |
| --- | --- | --- | --- |
| 运行模式 | `RAG_OFFLINE_MODE` | `false` | 镜像默认已设为 `false` |
| 检索与重排 | `RETRIEVER_BACKEND` | `agentarts_kb` | 镜像默认，使用云上知识库工作流 |
| 检索与重排 | `RERANK_MODE` | `agentarts_builtin` | 镜像默认，复用云端内置重排 |
| 检索与重排 | `COARSE_TOP_K` | `12` | 可选，默认 `12` |
| 检索与重排 | `FINAL_TOP_N` | `4` | 可选，默认 `4` |
| Chat LLM | `LLM_BASE_URL` | `https://api.minimaxi.com/v1` | **必填**（OpenAI 兼容接口地址） |
| Chat LLM | `LLM_API_KEY` | `<your-llm-api-key>` | **必填**（在控制台密文填入） |
| Chat LLM | `LLM_MODEL` | `MiniMax-M2.7` | **必填** |
| 云上知识库 | `AGENTARTS_KB_ENDPOINT` | `https://<endpoint>/runtimes/<kb-runtime>/invocations` | **必填** |
| 云上知识库 | `AGENTARTS_KB_API_KEY` | `<your-kb-workflow-api-key>` | **必填**（在控制台密文填入） |
| 云上知识库 | `AGENTARTS_KB_INVOKE_MODE` | `published` | 建议 `published` |
| 云上知识库 | `AGENTARTS_KB_INPUT_KEY` | `query` | 默认 `query` |
| 云上知识库 | `AGENTARTS_KB_PAYLOAD_STYLE` | `flat` | 默认 `flat` |
| 长期记忆 | `MEMORY_BACKEND` | `agentarts` | 镜像默认 `agentarts`（无需记忆时可改 `mock`） |
| 长期记忆 | `AGENTARTS_MEMORY_REGION` | `cn-southwest-2` | 按记忆空间所在区域填写 |
| 长期记忆 | `AGENTARTS_MEMORY_SPACE_ID` | `<your-memory-space-id>` | `MEMORY_BACKEND=agentarts` 时**必填** |
| 长期记忆 | `AGENTARTS_MEMORY_API_KEY` | `<your-memory-api-key>` | `MEMORY_BACKEND=agentarts` 时**必填** |
| 长期记忆 | `AGENTARTS_MEMORY_ASSISTANT_ID` | `agentarts-rag-assistant` | 建议与预热脚本保持一致 |
| 官方 OTel 观测 | `ENABLE_OTEL` | `false` | 启用官方探针时保持 `false`，避免冲突 |
| 官方 OTel 观测 | `agentarts_agentops_otel_agent_apm_enable` | `true` | 为 `true` 时入口脚本自动启用 `opentelemetry-instrument` |
| 官方 OTel 观测 | `agent_resource_id` | `<your-agent-resource-id>` | 开启观测时填写（若控制台自动注入可不重复填） |
| 官方 OTel 观测 | `agent_name` | `agentarts-rag-best-practice` | 开启观测时填写 |
| 官方 OTel 观测 | `agentarts_agentops_apm_token` | `<your-agentarts-apm-token>` | 开启观测时填写（密文） |
| 官方 OTel 观测 | `agentarts_agentops_apm_exporter_endpoint` | `https://apm-access.cn-southwest-2.myhuaweicloud.com` | 按区域填写 APM 上报端点 |
| 官方 OTel 观测 | `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | `true` | 开启观测时建议 `true` |
| 端口 | `PORT` | `8080` | 镜像默认 `8080`，需与控制台端口配置一致 |

---

## 5. AgentArts 控制台 4 项必配项检查清单

在华为云 AgentArts 控制台创建/发布高代码 Runtime 时，**以下 4 项配置必须逐一核对确认**：

1. **前缀配置**：
   - 容器监听端口保持 `8080`，服务路径前缀按控制面标准配置对齐（确保网关将外部 `GET /ping` 与 `POST /invocations` 正确转发到容器根路径 `/ping` 与 `/invocations`；切勿配置错误路径重写导致控制面健康检查 404）。
2. **公网访问**：
   - 如需从本机调试脚本、评测客户端或外部演示页面直接访问托管后的 Runtime，必须在部署配置中开启 **公网访问**（并同步启用下方 API Key 认证以保证公网安全边界）。
3. **开启观测**：
   - 在控制台部署页面打开 **开启观测** 开关，使运行时接入 AgentArts APM / Trace 观测台；同时确认镜像内已安装华为云官方 OTel 探针且 `agentarts_agentops_otel_agent_apm_enable=true`、`ENABLE_OTEL=false`，即可在观测台看到自动插桩与 7 个 LangGraph 节点在同一条 `trace_id` 下聚合展示。
4. **API Key 认证**：
   - 开启 **API Key 认证** 并在发布后生成专属调用 API Key（严禁在公网访问开启时关闭鉴权）。外部调用端请求头需携带：
     - `Authorization: Bearer <your-runtime-api-key>`
     - `Content-Type: application/json`
     - `x-hw-agentarts-session-id: <1..64 字符会话 ID>`

---

## 6. 本机 HTTP 联调与冒烟测试

无需容器即可在本机直接验证 `app.py` 与本地 `.env` 的真云全链路：

```powershell
# 启动本机 HTTP Runtime（注意加 --no-sync 保留 .venv 中的华为云 OTel 探针）
uv run --no-sync python app.py
```

另开终端执行健康检查与两种请求信封的推理测试：

```powershell
# 1. 健康检查
Invoke-RestMethod -Method Get -Uri http://127.0.0.1:8080/ping

$headers = @{
    "Content-Type" = "application/json"
    "x-hw-agentarts-session-id" = "smoke_session_01"
}

# 2a. 顶层扁平信封：{"query": "..."}
$bodyFlat = @{
    query = "LoRA 如何在推理阶段实现零额外延迟？"
    actor_id = "smoke_tester"
    skip_save_memory = $true
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/invocations -Headers $headers -Body $bodyFlat

# 2b. AgentArts 嵌套信封：{"inputs": {"query": "..."}}
$bodyNested = @{
    inputs = @{
        query = "LoRA 如何在推理阶段实现零额外延迟？"
        actor_id = "smoke_tester"
        session_id = "nested_session_01"
    }
    skip_save_memory = $true
} | ConvertTo-Json -Depth 4

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/invocations -Headers $headers -Body $bodyNested
```

> 优先级提醒：`session_id` 官方请求头 `x-hw-agentarts-session-id` 优先于顶层 `session_id` 与 `inputs.session_id`；`actor_id` 官方请求头 `X-HW-AgentGateway-User-Id` 优先于顶层 `actor_id` 与 `inputs.actor_id`。
