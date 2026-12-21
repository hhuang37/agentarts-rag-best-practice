"""Pre-seed Alex Session A preferences into Huawei Cloud AgentArts Memory.

Defaults to `--dry-run` (zero network requests, never prints secrets).
Pass `--live` to actually submit messages to AgentArts Memory, `--force-extract` to set
`is_force_extract=True`, and `--wait` to poll `list_memories` until extraction persists.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from typing import Any

from agentarts_rag.config import Settings, get_settings
from agentarts_rag.memory.agentarts_client import AgentArtsMemoryClient
from agentarts_rag.memory.base import ALEX_PREFERENCE_STATEMENT

DEFAULT_DEMO_MESSAGES: list[dict[str, str]] = [
    {
        "role": "user",
        "content": (
            f"{ALEX_PREFERENCE_STATEMENT}\n"
            "先热身一个问题：Transformer 自注意力机制相比 RNN "
            "在训练效率和长距离依赖上有哪些核心优势？"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "一句话结论：Transformer 完全舍弃循环结构，"
            "通过自注意力将序列并行化并把长距离依赖路径缩短至 O(1) "
            "[Attention Is All You Need, p.6]。\n"
            "- 要点 1（并行效率）：自注意力层仅需 O(1) 次顺序操作，"
            "相比 RNN 的 O(n) 显著提升 GPU 并行训练吞吐 "
            "[Attention Is All You Need, p.6]。\n"
            "- 要点 2（长距依赖）：任意两位置信号路径长度为 O(1)，便于捕获跨句依赖 "
            "[Attention Is All You Need, p.6]。\n"
            "- 要点 3（工程成本与局限）：序列长度 n 远大于维度 d 时自注意力 O(n^2·d) 显存开销上升，"
            "已记录您的输出偏好供后续跨会话复用 [Attention Is All You Need, p.6]。"
        ),
    },
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Pre-seed Alex's Session A preference & warm-up messages into AgentArts Memory "
            "(defaults to --dry-run, zero network calls)."
        )
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help=(
            "Preview seed payload and verify env readiness "
            "without making network calls (default)."
        ),
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Explicitly send seed messages to Huawei Cloud AgentArts Memory.",
    )
    parser.add_argument(
        "--actor-id",
        default="researcher_alex",
        help="Target actor_id (default: researcher_alex).",
    )
    parser.add_argument(
        "--session-id",
        default="alex_session_a",
        help="Target session_id for Session A seeding (default: alex_session_a).",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        default=False,
        help="Pass is_force_extract=True to trigger immediate cloud memory extraction.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        default=False,
        help="Poll list_memories after seeding until at least one extracted memory appears.",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=180.0,
        help="Maximum seconds to wait when --wait is enabled (default: 180).",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Polling interval in seconds when --wait is enabled (default: 5).",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    client: AgentArtsMemoryClient | None = None,
) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = settings or get_settings()

    missing = cfg.missing_agentarts_memory_vars()
    assistant_id = cfg.agentarts_memory_assistant_id.strip() or None

    if not args.live:
        print("=== AgentArts Demo Memory Seeder (dry-run) ===")
        print(f"Region          : {cfg.effective_memory_region}")
        print(f"Space ID        : {cfg.agentarts_memory_space_id or '<UNSET>'}")
        print(f"Assistant ID    : {assistant_id or '<NONE>'}")
        print(f"API Key Set     : {cfg.effective_memory_api_key is not None}")
        print(f"Actor ID        : {args.actor_id}")
        print(f"Session ID      : {args.session_id}")
        print(f"Force Extract   : {args.force_extract}")
        print(f"Wait for Persist: {args.wait}")
        print(f"Messages Count  : {len(DEFAULT_DEMO_MESSAGES)}")
        for idx, msg in enumerate(DEFAULT_DEMO_MESSAGES, start=1):
            preview = msg["content"].replace("\n", " ")[:90]
            print(f"  [{idx}] ({msg['role']}) {preview}...")
        if missing:
            print(f"[INFO] Missing env vars for --live: {', '.join(missing)}")
        else:
            print("[OK] All AgentArts Memory env vars are present. Re-run with --live to submit.")
        print("No network requests were made (--dry-run).")
        return 0

    if client is None and missing:
        print(
            f"[ERROR] Missing required AgentArts Memory env vars for --live: {', '.join(missing)}",
            file=sys.stderr,
        )
        return 1

    active_client: Any = client
    if active_client is None:
        api_key = (
            cfg.effective_memory_api_key.get_secret_value()
            if cfg.effective_memory_api_key is not None
            else ""
        )
        active_client = AgentArtsMemoryClient(
            space_id=cfg.agentarts_memory_space_id,
            region_name=cfg.effective_memory_region,
            api_key=api_key,
            assistant_id=assistant_id,
        )

    print("=== AgentArts Demo Memory Seeder (live) ===")
    print(
        f"Submitting {len(DEFAULT_DEMO_MESSAGES)} messages for actor_id={args.actor_id}, "
        f"session_id={args.session_id}, is_force_extract={args.force_extract} ..."
    )
    active_client.add_messages(
        actor_id=args.actor_id,
        session_id=args.session_id,
        messages=DEFAULT_DEMO_MESSAGES,
        is_force_extract=args.force_extract,
    )
    print("[OK] Messages submitted to AgentArts Memory.")

    if args.wait:
        deadline = time.monotonic() + max(1.0, args.wait_timeout)
        print(
            f"Polling list_memories for actor_id={args.actor_id} "
            f"(timeout={args.wait_timeout:.0f}s, interval={args.poll_interval:.1f}s)..."
        )
        while True:
            memories = active_client.list_memories(args.actor_id, limit=20, offset=0)
            if memories:
                print(f"[OK] Cloud extraction persisted {len(memories)} memory record(s):")
                for rec in memories:
                    print(f"  - [{rec.strategy_type}] {rec.content[:100]}")
                return 0
            if time.monotonic() >= deadline:
                print(
                    "[WARN] Timed out waiting for cloud memory extraction. "
                    "Check AgentArts console or retry later.",
                    file=sys.stderr,
                )
                return 1
            time.sleep(max(0.1, args.poll_interval))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
