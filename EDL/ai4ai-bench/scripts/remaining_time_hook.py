#!/usr/bin/env python3
"""Inject the live RSI node clock beside each Claude Code tool result."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any


def _duration(seconds: float) -> str:
    whole = max(0, math.ceil(seconds))
    minutes, seconds = divmod(whole, 60)
    return f"{minutes}m {seconds:02d}s"


def time_context(
    deadline: dict[str, Any],
    *,
    now: float | None = None,
) -> str:
    current = time.time() if now is None else now
    hard_deadline = float(
        deadline.get("hard_deadline_unix", deadline.get("deadline_unix", current))
    )
    hard_remaining = hard_deadline - current
    target = deadline.get("target_deadline_unix")
    if isinstance(target, (int, float)):
        target_remaining = float(target) - current
        if target_remaining > 0:
            target_text = (
                f"required completion target remaining {_duration(target_remaining)}"
            )
        else:
            target_text = (
                f"REQUIRED COMPLETION TARGET PASSED by {_duration(-target_remaining)}; "
                "finish the current bounded check and submit now"
            )
    else:
        target_text = "no separate target is declared for this repair continuation"

    if hard_remaining > 0:
        hard_text = f"emergency watchdog remaining {_duration(hard_remaining)}"
    else:
        hard_text = f"EMERGENCY WATCHDOG PASSED by {_duration(-hard_remaining)}"
    return (
        f"RSI NODE CLOCK: {target_text}; {hard_text}. The watchdog is recovery margin, "
        "not additional analysis time. Keep the candidate focused and submit by the target."
    )


def hook_payload(event: str, message: str) -> dict[str, Any]:
    return {
        "hookSpecificOutput": {
            "hookEventName": event,
            "additionalContext": message,
        }
    }


def main() -> int:
    try:
        incoming = json.load(sys.stdin)
        event = str(incoming.get("hook_event_name") or "PostToolUse")
        deadline_path = Path(
            os.environ.get("RSI_AGENT_DEADLINE_FILE", "/logs/deadline.json")
        )
        deadline = json.loads(deadline_path.read_text(encoding="utf-8"))
        payload = hook_payload(event, time_context(deadline))
    except Exception as error:  # A clock display failure must never fail the Agent's tool.
        event = "PostToolUse"
        payload = hook_payload(
            event,
            "RSI NODE CLOCK: live deadline unavailable "
            f"({type(error).__name__}); use the opening time card and submit conservatively.",
        )
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
