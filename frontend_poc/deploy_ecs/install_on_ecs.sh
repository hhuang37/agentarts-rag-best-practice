#!/usr/bin/env bash
# Idempotent installer for the AgentArts RAG frontend PoC.
# Target hosts: Ubuntu 22.04/24.04 and Huawei Cloud EulerOS 2.0 (systemd).
# Run as root or with sudo: bash install_on_ecs.sh
# Expects server.py and index.html to sit next to this script.

set -euo pipefail

APP_DIR="/opt/agentarts-frontend"
ENV_FILE="/etc/agentarts-frontend.env"
SERVICE_NAME="agentarts-frontend"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$(id -u)" -eq 0 ]; then
  SUDO=""
else
  if ! command -v sudo >/dev/null 2>&1; then
    echo "ERROR: root privileges or sudo are required." >&2
    exit 1
  fi
  SUDO="sudo"
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 is required (Python 3.10+)." >&2
  exit 1
fi
if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "ERROR: Python 3.10 or newer is required; found $(python3 --version 2>&1)." >&2
  exit 1
fi
if [ ! -x /usr/bin/python3 ]; then
  echo "ERROR: /usr/bin/python3 not found; systemd unit expects it." >&2
  exit 1
fi

for required in server.py index.html; do
  if [ ! -f "${SCRIPT_DIR}/${required}" ]; then
    echo "ERROR: ${SCRIPT_DIR}/${required} not found next to install_on_ecs.sh." >&2
    exit 1
  fi
done

if ! command -v systemctl >/dev/null 2>&1; then
  echo "ERROR: systemctl not found; this installer targets systemd hosts." >&2
  exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "ERROR: curl is required for the local health check." >&2
  exit 1
fi

$SUDO install -d -m 0755 "$APP_DIR"
$SUDO install -m 0644 "${SCRIPT_DIR}/server.py" "${APP_DIR}/server.py"
$SUDO install -m 0644 "${SCRIPT_DIR}/index.html" "${APP_DIR}/index.html"

if [ ! -f "$ENV_FILE" ]; then
  printf 'HOST=0.0.0.0\nPORT=80\nUPSTREAM_TIMEOUT_SECONDS=120\n' | $SUDO tee "$ENV_FILE" >/dev/null
fi
$SUDO chmod 600 "$ENV_FILE"

$SUDO tee "$SERVICE_FILE" >/dev/null <<'UNIT'
[Unit]
Description=AgentArts RAG Frontend PoC
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
EnvironmentFile=/etc/agentarts-frontend.env
WorkingDirectory=/opt/agentarts-frontend
ExecStart=/usr/bin/python3 -u /opt/agentarts-frontend/server.py
Restart=always
RestartSec=2
MemoryMax=256M
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
UNIT

$SUDO systemctl daemon-reload
$SUDO systemctl enable --now "$SERVICE_NAME"
$SUDO systemctl restart "$SERVICE_NAME"

PORT_VALUE="$($SUDO grep -E '^PORT=' "$ENV_FILE" | tail -n 1 | cut -d= -f2- | tr -d '\r"' || true)"
PORT_VALUE="${PORT_VALUE:-80}"
HEALTH_URL="http://127.0.0.1:${PORT_VALUE}/healthz"

ready=0
for _ in $(seq 1 20); do
  if curl -fsS "$HEALTH_URL" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 0.5
done
if [ "$ready" -ne 1 ]; then
  echo "ERROR: health check failed at ${HEALTH_URL}." >&2
  echo "Inspect logs with: journalctl -u ${SERVICE_NAME} -n 100 --no-pager" >&2
  exit 1
fi

echo "AgentArts frontend installed and healthy at ${HEALTH_URL} (service=${SERVICE_NAME}, port=${PORT_VALUE})."
