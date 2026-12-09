"""Route V7 Search Brain decisions to the existing code-generation operators."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from dojo.core.solvers.utils.journal import Journal, Node
from dojo.solvers.evo.direction_registry import resolve_direction_key


SEARCH_BRAIN_OPERATIONS = {
    "improve_direction",
    "crossover",
    "new_direction",
    "stop_or_defer",
}
CROSSOVER_MODES = {"component_transfer", "pipeline_fusion"}


@dataclass(frozen=True)
class RoutedBrainDecision:
    """An operation-ready view of one validated Search Brain decision."""

    operator: Literal["draft", "improve", "crossover", "skip"]
    mode: str | None
    nodes: tuple[Node, ...]
    planner_guidance: str
    decision: dict[str, Any]

    @property
    def skip_generation(self) -> bool:
        return self.operator == "skip"


def _decision_object(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("type") == "final_decision":
        decision = payload.get("decision")
    else:
        decision = payload
    if not isinstance(decision, dict):
        raise ValueError("Search Brain payload must contain a decision object")
    return dict(decision)


def is_search_brain_decision(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    try:
        decision = _decision_object(payload)
    except ValueError:
        return False
    return decision.get("operation") in SEARCH_BRAIN_OPERATIONS


def _direction_keys(decision: dict[str, Any], field: str) -> list[str]:
    values = decision.get(field) or []
    if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{field} must be a list of direction keys")
    return values


def _resolve_nodes(
    keys: list[str],
    *,
    registry: dict[str, Any],
    journal: Journal,
) -> tuple[Node, ...]:
    journal_nodes = {str(node.id): node for node in journal.nodes}
    resolved = []
    for key in keys:
        direction = resolve_direction_key(registry, key)
        node_id = str(direction.get("best_node_id") or "")
        if not node_id:
            raise ValueError(f"direction {key} has no valid best node")
        node = journal_nodes.get(node_id)
        if node is None:
            raise ValueError(f"direction {key} best node {node_id} is missing from the journal")
        resolved.append(node)
    return tuple(resolved)


def route_search_brain_decision(
    payload: dict[str, Any],
    *,
    registry: dict[str, Any],
    journal: Journal,
) -> RoutedBrainDecision:
    """Validate a V7 decision and resolve its direction aliases to journal nodes."""

    decision = _decision_object(payload)
    operation = str(decision.get("operation") or "")
    if operation not in SEARCH_BRAIN_OPERATIONS:
        raise ValueError(f"unsupported Search Brain operation: {operation}")

    mode = decision.get("mode")
    parent_key = decision.get("parent_key")
    donor_keys = _direction_keys(decision, "donor_keys")
    source_keys = _direction_keys(decision, "source_keys")

    if operation == "improve_direction":
        if mode is not None or not isinstance(parent_key, str) or donor_keys or source_keys:
            raise ValueError("improve_direction requires one parent and no donor or source")
        operator = "improve"
        keys = [parent_key]
    elif operation == "new_direction":
        if mode is not None or parent_key is not None or donor_keys or source_keys:
            raise ValueError("new_direction cannot select an existing direction")
        operator = "draft"
        keys = []
    elif operation == "stop_or_defer":
        if mode is not None or parent_key is not None or donor_keys or source_keys:
            raise ValueError("stop_or_defer cannot select an existing direction")
        operator = "skip"
        keys = []
    elif mode == "component_transfer":
        if not isinstance(parent_key, str) or len(donor_keys) != 1 or source_keys:
            raise ValueError("component_transfer requires one parent and exactly one donor")
        if donor_keys[0] == parent_key:
            raise ValueError("component_transfer parent and donor must be different")
        operator = "crossover"
        keys = [parent_key, donor_keys[0]]
    elif mode == "pipeline_fusion":
        if parent_key is not None or donor_keys or not 2 <= len(source_keys) <= 3:
            raise ValueError("pipeline_fusion requires two or three sources and no parent or donor")
        if len(set(source_keys)) != len(source_keys):
            raise ValueError("pipeline_fusion sources must be different")
        operator = "crossover"
        keys = source_keys
    else:
        raise ValueError(f"unsupported crossover mode: {mode}")

    nodes = _resolve_nodes(keys, registry=registry, journal=journal)
    guidance = json.dumps(
        {"type": "final_decision", "decision": decision},
        ensure_ascii=False,
        sort_keys=True,
    )
    return RoutedBrainDecision(
        operator=operator,
        mode=mode if mode in CROSSOVER_MODES else None,
        nodes=nodes,
        planner_guidance=guidance,
        decision=decision,
    )
