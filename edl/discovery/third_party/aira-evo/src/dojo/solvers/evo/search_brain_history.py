"""Derive Search Brain advice outcomes from evaluated journal lineage."""

from __future__ import annotations

import json
import math
import statistics
from typing import Any

from dojo.core.solvers.utils.journal import Node
from dojo.solvers.evo.experience import detect_error_signature


PLAN_SUMMARY_MAX_CHARS = 500
GATE_TEXT_MAX_CHARS = 300
COMPACT_FAILURE_LIMIT = 5
COMPACT_GATE_EVENT_LIMIT = 3
GENERATION_OPERATORS = {"draft", "debug", "improve", "crossover"}
GATE_HISTORY_FIELDS = {
    "event_id", "node_id", "root_node_id", "event", "type", "mode", "action",
    "proposed_action", "actual_action", "reason", "signature", "depth", "debug_depth",
    "cycle_time_seconds", "remaining_time_seconds", "max_cycle_time_seconds",
    "max_attempts", "terminal", "outcome", "recovered", "repair_attempts", "total_exec_time_seconds",
    "repair_attempts_started", "attempted_node_id", "cost_complete", "recorded_exec_time_seconds",
    "timestamp_utc",
}
SEARCH_BRAIN_HISTORY_NOTE = (
    "These records are the evaluated results of a previous Search Brain optimization_plan "
    "after Operation code generation, sandbox evaluation, and automatic debug. "
    "baseline_score is the pre-plan score, result_score is the final score, and positive "
    "score_delta always means better."
)


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _node_score(node: Node) -> float | None:
    return _finite_number(getattr(getattr(node, "metric", None), "value", None))


def _node_valid(node: Node) -> bool:
    return _node_score(node) is not None and not bool(getattr(node, "is_buggy", False))


def generation_operator(node: Any) -> str:
    """Ignore analysis, planning and memory operations appended after generation."""

    return next(
        (
            operator
            for operator in reversed(getattr(node, "operators_used", None) or [])
            if operator in GENERATION_OPERATORS
        ),
        "",
    )


def node_failure_signature(node: Node) -> str | None:
    if _node_valid(node):
        return None
    info = getattr(getattr(node, "metric", None), "info", {}) or {}
    if not isinstance(info, dict):
        info = {}
    raw = str(info.get("raw_run_log") or "")
    clear = str(info.get("clear_run_log") or info.get("feedback") or "")
    term_out = getattr(node, "term_out", None) or ""
    if isinstance(term_out, (list, tuple)):
        term_out = "\n".join(map(str, term_out))
    clear = "\n".join([clear, str(term_out)])
    signature = detect_error_signature(str(info.get("status") or ""), info.get("status_code"), raw, clear)
    # Buggy evaluation wins over a contradictory transport/success label.
    if signature is None and bool(getattr(node, "is_buggy", False)):
        signature = detect_error_signature("failed", info.get("status_code"), raw, clear)
    return signature


def _bounded_gate_event(event: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value[:GATE_TEXT_MAX_CHARS] if isinstance(value, str) else value
        for key, value in event.items()
        if key in GATE_HISTORY_FIELDS and isinstance(value, (str, int, float, bool, type(None)))
    }


def _model_visible_gate_event(event: Any) -> bool:
    # Shadow advice is audit-only: merely observing must not steer the next LLM.
    return isinstance(event, dict) and str(event.get("mode") or "").strip().lower() != "shadow"


def _model_gate_payload(event: dict[str, Any]) -> dict[str, Any]:
    # Audit sequence numbers can change when shadow observation is toggled.
    return {key: value for key, value in _bounded_gate_event(event).items() if key != "event_id"}


def _node_gate_event(event: dict[str, Any], node_id: str) -> dict[str, Any]:
    decision = _bounded_gate_event(event)
    decision.setdefault("node_id", node_id)
    decision.setdefault("mode", "legacy")
    if decision.get("action") is not None:
        decision.setdefault("proposed_action", decision["action"])
        decision.setdefault("actual_action", decision["action"])
    return decision


def latest_debug_gate(node: Node) -> dict[str, Any] | None:
    """Expose cold-start repair outcomes without creating synthetic Brain plans."""

    info = getattr(getattr(node, "metric", None), "info", {}) or {}
    if not isinstance(info, dict):
        return None
    event = next(
        (event for event in reversed(info.get("debug_gate_events") or []) if _model_visible_gate_event(event)),
        info.get("debug_gate"),
    )
    return (
        _model_gate_payload(_node_gate_event(event, str(node.id)))
        if _model_visible_gate_event(event) and event else None
    )


def _debug_gate_decisions(nodes: list[Node]) -> list[dict[str, Any]]:
    decisions = []
    seen_ids: set[str] = set()
    seen_payloads: set[str] = set()
    for node in nodes:
        info = getattr(getattr(node, "metric", None), "info", {}) or {}
        if not isinstance(info, dict):
            continue
        events = list(info.get("debug_gate_events") or [])
        if isinstance(info.get("debug_gate"), dict) and info["debug_gate"]:
            events.append(info["debug_gate"])
        for event in events:
            if not _model_visible_gate_event(event):
                continue
            decision = _node_gate_event(event, str(node.id))
            identity = str(decision.get("event_id") or "")
            payload = json.dumps(
                {key: value for key, value in decision.items() if key != "event_id"},
                sort_keys=True,
            )
            # The latest event is also mirrored under the legacy singular key.
            if (identity and identity in seen_ids) or (not identity and payload in seen_payloads):
                continue
            if identity:
                seen_ids.add(identity)
            seen_payloads.add(payload)
            decisions.append(_model_gate_payload(decision))
    return decisions


def _node_order(node: Node, fallback: int = 0) -> tuple[int, float, str]:
    step = getattr(node, "step", None)
    return (
        int(step) if isinstance(step, int) else int(fallback),
        float(getattr(node, "ctime", 0.0) or 0.0),
        str(getattr(node, "id", "") or ""),
    )


def _terminal_debug_result(
    generated_node: Node,
    debug_children: dict[str, list[Node]],
) -> tuple[Node, list[Node]]:
    current = generated_node
    path: list[Node] = []
    visited = {str(generated_node.id)}
    while candidates := debug_children.get(str(current.id), []):
        next_node = max(candidates, key=_node_order)
        if str(next_node.id) in visited:
            break
        path.append(next_node)
        visited.add(str(next_node.id))
        current = next_node
    return current, path


def _direction_id(node: Node, registry: dict[str, Any]) -> str | None:
    indexed = dict(registry.get("node_index") or {}).get(str(node.id))
    return str(indexed.get("direction_id")) if indexed else None


def _parent_roles(
    operation: str,
    mode: str | None,
    parents: list[Node],
    registry: dict[str, Any],
) -> list[dict[str, str]]:
    roles = []
    for index, parent in enumerate(parents):
        direction_id = _direction_id(parent, registry)
        if direction_id is None:
            continue
        if mode == "pipeline_fusion":
            role = "source"
        elif mode == "component_transfer":
            role = "parent" if index == 0 else "donor"
        elif operation in {"improve_direction", "cross_improve"}:
            role = "parent" if index == 0 else "donor"
        else:
            role = "source"
        roles.append(
            {
                "node_id": str(parent.id),
                "direction_id": direction_id,
                "role": role,
            }
        )
    return roles


def _baseline(
    operation: str,
    mode: str | None,
    parents: list[Node],
    *,
    lower_is_better: bool,
) -> tuple[str | None, float | None]:
    if operation in {"new_direction", "draft_new_direction"}:
        return None, None
    scored = [(parent, _node_score(parent)) for parent in parents]
    scored = [(parent, score) for parent, score in scored if score is not None]
    if not scored:
        return None, None
    if mode == "pipeline_fusion":
        baseline_node, baseline_score = (
            min(scored, key=lambda item: item[1])
            if lower_is_better
            else max(scored, key=lambda item: item[1])
        )
    else:
        baseline_node, baseline_score = scored[0]
    return str(baseline_node.id), baseline_score


def _outcome(
    *,
    valid: bool,
    baseline_score: float | None,
    score_delta: float | None,
) -> str:
    if not valid:
        return "invalid"
    if baseline_score is None:
        return "new_result"
    if score_delta is not None and score_delta > 0:
        return "improved"
    if score_delta is not None and score_delta < 0:
        return "regressed"
    return "unchanged"


def _direction_roles(
    parent_roles: list[dict[str, str]],
    *,
    primary_direction_id: str | None,
    result_direction_id: str | None,
) -> dict[str, list[str]]:
    roles: dict[str, set[str]] = {}
    for parent in parent_roles:
        roles.setdefault(parent["direction_id"], set()).add(parent["role"])
    if primary_direction_id is not None:
        roles.setdefault(primary_direction_id, set()).add("primary")
    if result_direction_id is not None:
        roles.setdefault(result_direction_id, set()).add("result")
    return {
        direction_id: sorted(direction_roles)
        for direction_id, direction_roles in roles.items()
    }


def build_search_brain_attempt_history(
    nodes: list[Node],
    *,
    registry: dict[str, Any],
    lower_is_better: bool,
) -> list[dict[str, Any]]:
    """Build chronological advice/outcome records without storing a second ledger."""

    history = []
    debug_children: dict[str, list[Node]] = {}
    for node in nodes:
        if generation_operator(node) != "debug":
            continue
        parents = list(getattr(node, "parents", None) or [])
        if parents:
            debug_children.setdefault(str(parents[0].id), []).append(node)
    for fallback_step, generated_node in enumerate(nodes):
        proposal = getattr(generated_node, "direction_proposal", None)
        if not isinstance(proposal, dict):
            continue
        operation = str(proposal.get("operation") or proposal.get("action") or "")
        if not operation or operation == "stop_or_defer":
            continue
        mode = str(proposal.get("mode") or "") or None
        parents = list(getattr(generated_node, "parents", None) or [])
        result_node, debug_path = _terminal_debug_result(generated_node, debug_children)
        parent_roles = _parent_roles(operation, mode, parents, registry)
        result_direction_id = _direction_id(result_node, registry) or _direction_id(
            generated_node,
            registry,
        )
        if operation in {"improve_direction", "cross_improve"} or mode == "component_transfer":
            primary_direction_id = parent_roles[0]["direction_id"] if parent_roles else result_direction_id
        else:
            primary_direction_id = result_direction_id

        baseline_node_id, baseline_score = _baseline(
            operation,
            mode,
            parents,
            lower_is_better=lower_is_better,
        )

        result_score = _node_score(result_node)
        score_delta = None
        if baseline_score is not None and result_score is not None:
            score_delta = (
                baseline_score - result_score
                if lower_is_better
                else result_score - baseline_score
            )
        runtime_values = [
            value
            for node in [generated_node, *debug_path]
            if (value := _finite_number(getattr(node, "exec_time", None))) is not None
        ]
        valid = _node_valid(result_node)
        history_entry = {
                "operation": operation,
                "mode": mode,
                "model_families": list(proposal.get("model_families") or []),
                "primary_mechanism": str(proposal.get("primary_mechanism") or ""),
                "optimization_plan": str(proposal.get("optimization_plan") or ""),
                "preserve": list(proposal.get("preserve") or []),
                "required_checks": list(proposal.get("required_checks") or []),
                "generated_node_id": str(generated_node.id),
                "generated_step": _node_order(generated_node, fallback_step)[0],
                "result_node_id": str(result_node.id),
                "result_step": _node_order(result_node, fallback_step)[0],
                "parent_node_ids": [str(parent.id) for parent in parents],
                "parent_directions": parent_roles,
                "baseline_node_id": baseline_node_id,
                "baseline_score": baseline_score,
                "initial_score": _node_score(generated_node),
                "result_score": result_score,
                "score_delta": score_delta,
                "initial_valid": _node_valid(generated_node),
                "valid": valid,
                "debug_attempts": len(debug_path),
                "failure_signatures": [
                    signature
                    for node in [generated_node, *debug_path]
                    if (signature := node_failure_signature(node))
                ],
                "debug_gate_decisions": _debug_gate_decisions([generated_node, *debug_path]),
                "runtime_seconds": sum(runtime_values) if runtime_values else None,
                "outcome": _outcome(
                    valid=valid,
                    baseline_score=baseline_score,
                    score_delta=score_delta,
                ),
                "analysis": str(getattr(result_node, "analysis", "") or ""),
                "primary_direction_id": primary_direction_id,
                "result_direction_id": result_direction_id,
                "direction_roles": _direction_roles(
                    parent_roles,
                    primary_direction_id=primary_direction_id,
                    result_direction_id=result_direction_id,
                ),
            }
        for key in ("experiment_id", "repeat_count", "sample_index", "execution_slot"):
            if proposal.get(key) is not None:
                history_entry[key] = proposal[key]
        history.append(history_entry)
    history.sort(key=lambda attempt: (attempt["generated_step"], attempt["generated_node_id"]))
    valid_nodes = [node for node in nodes if _node_valid(node)]
    for attempt in history:
        generated_step = int(attempt["generated_step"])
        prior_scores = [
            score
            for node in valid_nodes
            if _node_order(node)[0] < generated_step
            and (score := _node_score(node)) is not None
        ]
        result_score = _finite_number(attempt.get("result_score"))
        frontier_score_before = None
        frontier_delta = None
        if prior_scores:
            frontier_score_before = min(prior_scores) if lower_is_better else max(prior_scores)
        if frontier_score_before is not None and result_score is not None:
            frontier_delta = (
                frontier_score_before - result_score
                if lower_is_better
                else result_score - frontier_score_before
            )
        attempt["frontier_score_before"] = frontier_score_before
        attempt["frontier_delta"] = frontier_delta
        attempt["frontier_hit"] = bool(frontier_delta is not None and frontier_delta > 0)
    return history


def _rate(attempts: list[dict[str, Any]], field: str, expected: Any = True) -> float:
    if not attempts:
        return 0.0
    return sum(attempt.get(field) == expected for attempt in attempts) / len(attempts)


def _median_finite(attempts: list[dict[str, Any]], field: str) -> float | None:
    values = [
        number
        for attempt in attempts
        if (number := _finite_number(attempt.get(field))) is not None
    ]
    return statistics.median(values) if values else None


def build_search_brain_evidence_summary(
    nodes: list[Node],
    *,
    registry: dict[str, Any],
    lower_is_better: bool,
) -> dict[str, Any]:
    """Summarize realized Search Brain quality for the current task-run only."""

    attempts = build_search_brain_attempt_history(
        nodes,
        registry=registry,
        lower_is_better=lower_is_better,
    )
    consecutive_non_frontier_attempts = 0
    for attempt in reversed(attempts):
        if attempt["frontier_hit"]:
            break
        consecutive_non_frontier_attempts += 1

    by_operation = {}
    for operation in sorted({str(attempt["operation"]) for attempt in attempts}):
        operation_attempts = [
            attempt for attempt in attempts if attempt["operation"] == operation
        ]
        by_operation[operation] = {
            "attempts": len(operation_attempts),
            "valid_rate": _rate(operation_attempts, "valid"),
            "improve_rate": _rate(operation_attempts, "outcome", "improved"),
            "frontier_hit_rate": _rate(operation_attempts, "frontier_hit"),
            "median_score_delta": _median_finite(operation_attempts, "score_delta"),
            "median_runtime_seconds": _median_finite(operation_attempts, "runtime_seconds"),
        }

    attempt_count = len(attempts)
    if attempt_count < 5:
        evidence_stage = "cold_start"
    elif attempt_count < 15:
        evidence_stage = "developing"
    else:
        evidence_stage = "mature"
    return {
        "evidence_stage": evidence_stage,
        "attempt_count": attempt_count,
        "valid_direction_count": sum(
            direction.get("best_node_id") is not None
            for direction in registry.get("directions") or []
        ),
        "valid_rate": _rate(attempts, "valid"),
        "improve_rate": _rate(attempts, "outcome", "improved"),
        "frontier_hit_rate": _rate(attempts, "frontier_hit"),
        "consecutive_non_frontier_attempts": consecutive_non_frontier_attempts,
        "by_operation": by_operation,
    }


def compact_search_brain_attempt(attempt: dict[str, Any]) -> dict[str, Any]:
    """Return the bounded fields shown on every global direction card."""

    plan = str(attempt.get("optimization_plan") or "")
    if len(plan) > PLAN_SUMMARY_MAX_CHARS:
        plan = plan[: PLAN_SUMMARY_MAX_CHARS - 1].rstrip() + "…"
    compact = {
        key: attempt.get(key)
        for key in (
            "operation",
            "mode",
            "generated_node_id",
            "result_node_id",
            "baseline_score",
            "result_score",
            "score_delta",
            "initial_valid",
            "valid",
            "debug_attempts",
            "runtime_seconds",
            "outcome",
            "frontier_score_before",
            "frontier_delta",
            "frontier_hit",
        )
    }
    for key in ("experiment_id", "repeat_count", "sample_index", "execution_slot"):
        if attempt.get(key) is not None:
            compact[key] = attempt[key]
    return compact | {
        "plan_summary": plan,
        "failure_signatures": list(dict.fromkeys(attempt.get("failure_signatures") or []))[-COMPACT_FAILURE_LIMIT:],
        "debug_gate_decisions": [
            _model_gate_payload(event)
            for event in (attempt.get("debug_gate_decisions") or [])
            if _model_visible_gate_event(event)
        ][-COMPACT_GATE_EVENT_LIMIT:],
    }


def attach_search_brain_attempts(
    registry: dict[str, Any],
    nodes: list[Node],
    *,
    lower_is_better: bool,
) -> None:
    """Attach only the latest primary attempt to each compact direction card."""

    history = build_search_brain_attempt_history(
        nodes,
        registry=registry,
        lower_is_better=lower_is_better,
    )
    primary_attempts: dict[str, list[dict[str, Any]]] = {}
    for attempt in history:
        direction_id = attempt.get("primary_direction_id")
        if direction_id:
            primary_attempts.setdefault(str(direction_id), []).append(attempt)
    for direction in registry.get("directions") or []:
        attempts = primary_attempts.get(str(direction["direction_id"]), [])
        direction["brain_attempt_count"] = len(attempts)
        direction["last_brain_attempt"] = (
            compact_search_brain_attempt(attempts[-1]) if attempts else None
        )
