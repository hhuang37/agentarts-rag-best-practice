"""Root entrypoint for Huawei Cloud AgentArts Runtime hosting (`GET /ping`, `POST /invocations`).

Run locally:
    uv run --no-sync python app.py

Run inside container (or via `scripts/runtime_entrypoint.sh`):
    python app.py
    opentelemetry-instrument python app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agentarts_rag.runtime.server import app, create_runtime_app, run_server  # noqa: E402

__all__ = ["app", "create_runtime_app", "run_server"]


if __name__ == "__main__":
    run_server(runtime_app=app)
