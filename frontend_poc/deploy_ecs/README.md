# AgentArts RAG 前端演示 ECS 部署速查（0 费用准备）

本目录只用于把 `frontend_poc/` 以最小改动托管到华为云 ECS（推荐西南-贵阳一按需最小规格），给客户演示提供公网访问链接。脚本本身不创建云资源，云资源请在控制台手动按需开通，演示结束后按下方清单释放停费。

## 1. 控制台前置

1. 购买/启动一台最小规格按需 ECS（Ubuntu 22.04/24.04 或 Huawei Cloud EulerOS 2.0 均可），绑定弹性公网 IP（EIP）。
2. 在 ECS 所属安全组入方向放行 TCP `80`（演示期间可先对 `0.0.0.0/0` 开放，结束后收回）；SSH 默认使用 `22`。
3. 本地仓库根目录 `.env` 需已有 `RUNTIME_INVOCATIONS_URL` 与 `RUNTIME_API_KEY`（不要提交、不要外发）。

## 2. 一行部署（Windows PowerShell）

在仓库根目录执行（`-DemoPassword` 不传时会以安全方式交互输入，不会回显）：

```powershell
powershell -ExecutionPolicy Bypass -File .\frontend_poc\deploy_ecs\deploy_to_ecs.ps1 -HostIp <ECS公网IP> -User root -KeyPath <SSH私钥路径>
```

可选参数：`-Port 80`（应用端口，默认 80）、`-DemoUsername demo`（默认 `demo`）、`-EnvFile <本地.env路径>`（默认仓库根目录 `.env`）。

脚本会通过 `scp` 上传 `server.py`、`index.html`、`install_on_ecs.sh`，经 SSH stdin（远端命令行不出现密钥）写入 `/etc/agentarts-frontend.env` 并 `chmod 600`，再远程执行 `install_on_ecs.sh`，最后从本机验收公网四步：`/healthz` 200 且鉴权开启、无鉴权 `/` 401、无鉴权 `POST /api/chat` 401、Basic Auth `/` 200。脚本不会打印 API Key 或演示口令。

## 3. 服务与日志

```bash
# 实时查看日志（启动失败先看这里）
sudo journalctl -u agentarts-frontend -f

# 查看服务状态与最近 100 行
sudo systemctl status agentarts-frontend --no-pager
sudo journalctl -u agentarts-frontend -n 100 --no-pager

# 本机健康检查
curl -fsS http://127.0.0.1/healthz
```

关键文件：

- 应用目录：`/opt/agentarts-frontend/`（`server.py`、`index.html`）
- 环境变量：`/etc/agentarts-frontend.env`（权限 `600`，含上游 URL/API Key、演示口令、端口）
- systemd 单元：`/etc/systemd/system/agentarts-frontend.service`

## 4. 更换演示口令 / 用户名

编辑环境文件（不要把口令贴到聊天、工单或 Git）：

```bash
sudo nano /etc/agentarts-frontend.env
# 修改 DEMO_ACCESS_PASSWORD=... 或 DEMO_ACCESS_USERNAME=...
sudo systemctl restart agentarts-frontend
curl -fsS http://127.0.0.1/healthz
```

如需改端口，同时修改 `/etc/agentarts-frontend.env` 中的 `PORT` 并放行安全组对应端口。`/healthz` 保持免鉴权仅用于健康检查，不包含口令、用户名或密钥明文。

## 5. 演示结束后的释放停费清单

1. 控制台确认已停止并删除演示 ECS（按需实例停止后仍可能计费，建议直接删除）。
2. 解绑并**释放**弹性公网 IP：未绑定的 EIP 可能产生保留费用，必须点“释放”。
3. 删除演示专用安全组规则、云硬盘/快照等关联资源（如创建过）。
4. 打开“费用中心 → 账单明细/资源包”确认 ECS、EIP、云硬盘无在途计费。
5. 清理本地 `.env` 外的临时导出文件；演示口令无需保留可删除。
