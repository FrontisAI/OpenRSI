from __future__ import annotations

import json
import uuid
from collections import defaultdict
from pathlib import Path

from nanorsi.storage import append_json, now


class Ledger:
    def __init__(self, root):
        self.path = Path(root) / "usage.jsonl"

    def begin(self, role, model, **metadata):
        call_id = uuid.uuid4().hex
        append_json(self.path, {"event": "request_started", "call_id": call_id, "role": role, "model": model, "at": now(), **metadata})
        return call_id

    def finish(self, call_id, role, model, *, usage=None, status="ok", thinking_chars=0, **metadata):
        usage = usage or {}
        # Output tokens normally INCLUDE reasoning. Never add a thinking estimate to output.
        append_json(self.path, {"event": "request_finished", "call_id": call_id, "role": role, "model": model, "at": now(), "status": status, "raw_usage": usage, "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"), "cache_read_input_tokens": usage.get("cache_read_input_tokens"), "cache_creation_input_tokens": usage.get("cache_creation_input_tokens"), "thinking_chars": thinking_chars, "thinking_tokens_estimate": round(thinking_chars / 4) if thinking_chars else None, "reported_cost": usage.get("cost", usage.get("total_cost")), **metadata})

    def summary(self, *, node_id=None):
        rows = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if node_id is not None:
            rows = [r for r in rows if r.get("node_id") == node_id]
        starts = {r["call_id"]: r for r in rows if r["event"] == "request_started"}
        finishes = {r["call_id"]: r for r in rows if r["event"] == "request_finished"}
        totals, roles = defaultdict(int), defaultdict(lambda: defaultdict(int))
        for call_id, row in finishes.items():
            role = row["role"]
            for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "thinking_chars", "thinking_tokens_estimate", "tool_calls"):
                if isinstance(row.get(key), (int, float)):
                    totals[key] += row[key]
                    roles[role][key] += row[key]
            roles[role]["finished_calls"] += 1
        known_costs = [r["reported_cost"] for r in finishes.values() if isinstance(r.get("reported_cost"), (int, float))]
        return dict(totals) | {"api_calls_started": len(starts), "api_calls_finished": len(finishes), "unfinished_calls": len(set(starts) - set(finishes)), "calls_missing_token_usage": sum(r.get("output_tokens") is None for r in finishes.values()), "reported_cost": sum(known_costs) if known_costs else None, "reported_cost_call_count": len(known_costs), "by_role": {k: dict(v) for k, v in roles.items()}, "note": "Provider input/cache fields are separate. Thinking estimate is descriptive, not additional billed output. Missing price/cost stays unknown."}
