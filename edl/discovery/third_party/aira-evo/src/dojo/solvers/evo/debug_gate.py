"""Deterministic, auditable gating for expensive Debug chains.

The gate decides whether another repair attempt is worth scheduling.  It does
not generate code and it is disabled by default so legacy solver configs keep
their original behaviour.
"""

from __future__ import annotations

from typing import Any

from dojo.solvers.evo.experience import extract_failure_evidence
from dojo.solvers.evo.search_brain_history import generation_operator


def _info(node: Any) -> dict[str, Any]:
    value = getattr(getattr(node, "metric", None), "info", {}) or {}
    return dict(value) if isinstance(value, dict) else {}


def failure_evidence(node: Any) -> dict[str, Any]:
    info = _info(node)
    raw = info.get("raw_run_log") or ""
    clear = info.get("clear_run_log") or info.get("feedback") or ""
    term_out = getattr(node, "term_out", None) or []
    if not clear:
        clear = "\n".join(map(str, term_out)) if isinstance(term_out, (list, tuple)) else str(term_out)
    status = str(info.get("status") or "")
    status_code = info.get("status_code")
    return extract_failure_evidence(status, status_code, str(raw), str(clear))


def failure_signature(node: Any) -> str:
    """Return the same terminal failure class used by memory and history."""
    return failure_evidence(node)["signature"] or "unknown"


def debug_depth(node: Any) -> int:
    """Count Debug ancestors on the primary repair lineage."""

    depth = 0
    current = node
    seen: set[str] = set()
    while current is not None:
        node_id = str(getattr(current, "id", "") or "")
        if node_id and node_id in seen:
            break
        if node_id:
            seen.add(node_id)
        # Only count the consecutive repair lineage.  An Improve/Crossover
        # child starts a fresh Debug budget even when its parent was repaired.
        if generation_operator(current) != "debug":
            break
        depth += 1
        parents = list(getattr(current, "parents", None) or [])
        current = parents[0] if parents else None
    return depth


def _failure_fingerprint(node: Any) -> str | None:
    return failure_evidence(node)["fingerprint"]


def debug_gate_decision(
    node: Any,
    *,
    cycle_time_seconds: float,
    remaining_time_seconds: float,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return an auditable allow/stop decision for the next Debug attempt."""

    policy = dict(config or {})
    mode = str(policy.get("mode", "enforce"))
    if mode not in {"shadow", "enforce"}:
        raise ValueError(f"Unsupported debug gate mode: {mode!r}")
    enabled = bool(policy.get("enabled", False))
    evidence = failure_evidence(node)
    signature = evidence["signature"] or "unknown"
    depth = debug_depth(node)
    is_resource_failure = evidence["is_resource_failure"]

    max_attempts = int(
        policy.get(
            "resource_max_attempts" if is_resource_failure else "max_attempts",
            1 if is_resource_failure else 3,
        )
    )
    max_attempts = max(0, max_attempts)
    ratio = float(policy.get("max_cycle_time_ratio", 0.2))
    max_cycle_time = min(
        float(policy.get("max_cycle_time_seconds", float("inf"))),
        max(0.0, float(remaining_time_seconds)) * max(0.0, ratio),
    )
    previous_nodes = getattr(node, "parents", None) or []
    previous_fingerprint = _failure_fingerprint(previous_nodes[0]) if previous_nodes else None
    same_as_parent = (
        bool(previous_nodes)
        and bool(getattr(previous_nodes[0], "is_buggy", False))
        and getattr(node, "code", None) is not None
        and getattr(previous_nodes[0], "code", None) == node.code
        and previous_fingerprint is not None
        and previous_fingerprint == evidence["fingerprint"]
    )

    if bool(policy.get("abort_on_same_signature", True)) and same_as_parent:
        action = "abandon"
        reason = f"same terminal failure repeated with unchanged code: {signature}"
    elif depth >= max_attempts:
        action = "abandon"
        reason = f"debug depth {depth} reached limit {max_attempts} for {signature}"
    elif cycle_time_seconds >= max_cycle_time:
        action = "abandon"
        reason = f"debug cycle budget exhausted ({cycle_time_seconds:.0f}s >= {max_cycle_time:.0f}s)"
    elif is_resource_failure:
        action = "resource_repair"
        reason = "allow one repair only when the prompt reduces compute explicitly"
    else:
        action = "debug_once"
        reason = f"allow bounded local repair for {signature}"

    # Shadow is observational: it must not narrow prompts, inject memory or
    # even request resource-specific behavior through the action field.
    actual_action = action if enabled and mode == "enforce" else "debug_once"
    return {
        "enabled": enabled,
        "mode": mode,
        "proposed_action": action,
        "action": actual_action,
        "actual_action": actual_action,
        "signature": signature,
        "fingerprint": evidence["fingerprint"],
        "is_resource_failure": is_resource_failure,
        "depth": depth,
        "max_attempts": max_attempts,
        "cycle_time_seconds": float(cycle_time_seconds),
        "remaining_time_seconds": float(remaining_time_seconds),
        "max_cycle_time_seconds": float(max_cycle_time),
        "reason": reason,
    }
