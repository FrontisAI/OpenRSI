"""Transport-agnostic tools for agentic Search Brain inspection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from dojo.core.solvers.utils.journal import Journal
from dojo.solvers.evo.direction_registry import (
    build_direction_registry,
    canonical_model_families,
    resolve_direction_key,
)
from dojo.solvers.evo.search_brain_history import (
    SEARCH_BRAIN_HISTORY_NOTE,
    build_search_brain_attempt_history,
)


MAX_HISTORY_ATTEMPTS = 20
COMPARE_DIRECTIONS = "compare_directions"
INSPECT_DIRECTION_HISTORY = "inspect_direction_history"
GET_EXEMPLAR_CODE = "get_exemplar_code"
CHECK_MECHANISM_HISTORY = "check_mechanism_history"
CHECK_DIRECTION_NOVELTY = "check_direction_novelty"
ESTIMATE_EXECUTION_COST = "estimate_execution_cost"

SEARCH_BRAIN_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": COMPARE_DIRECTIONS,
            "description": "Compare two or three compact direction cards without revealing code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction_keys": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 3,
                        "items": {"type": "string"},
                    }
                },
                "required": ["direction_keys"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": INSPECT_DIRECTION_HISTORY,
            "description": (
                "Read recent Search Brain advice and evaluated outcomes for one algorithm direction. "
                "This tool does not return source code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "direction_key": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_HISTORY_ATTEMPTS,
                    },
                    "include_related": {"type": "boolean"},
                },
                "required": ["direction_key"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": GET_EXEMPLAR_CODE,
            "description": "Read the complete code of one direction's current best valid exemplar.",
            "parameters": {
                "type": "object",
                "properties": {"direction_key": {"type": "string"}},
                "required": ["direction_key"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": CHECK_MECHANISM_HISTORY,
            "description": (
                "Check whether a proposed mechanism overlaps recent Search Brain attempts in one direction. "
                "The result reports textual overlap, not a causal effect."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "direction_key": {"type": "string"},
                    "mechanism": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_HISTORY_ATTEMPTS},
                },
                "required": ["direction_key", "mechanism"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": CHECK_DIRECTION_NOVELTY,
            "description": "Deterministically check whether a proposed model-family set is absent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_families": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string"},
                    }
                },
                "required": ["model_families"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ESTIMATE_EXECUTION_COST,
            "description": (
                "Estimate relative execution risk from selected directions' observed runtimes and remaining time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {"type": "string"},
                    "direction_keys": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 3,
                        "items": {"type": "string"},
                    },
                },
                "required": ["operation", "direction_keys"],
                "additionalProperties": False,
            },
        },
    },
]


def _semantic_terms(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9_]+", str(value or "").lower())
        if len(token) >= 3
    }


@dataclass
class SearchBrainToolbox:
    """Resolve current direction keys and derive tool results from a journal snapshot."""

    journal: Journal
    lower_is_better: bool
    registry: dict[str, Any] | None = None
    remaining_time_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.registry is None:
            self.registry = build_direction_registry(
                list(self.journal.nodes),
                lower_is_better=self.lower_is_better,
            )

    def compare_directions(self, direction_keys: list[str]) -> dict[str, Any]:
        if not 2 <= len(direction_keys) <= 3 or len(set(direction_keys)) != len(direction_keys):
            raise ValueError("compare_directions requires two or three distinct direction keys")
        cards = []
        for direction_key in direction_keys:
            direction = resolve_direction_key(self.registry or {}, direction_key)
            cards.append(
                {
                    key: direction.get(key)
                    for key in (
                        "direction_key",
                        "direction_id",
                        "rank",
                        "pipeline",
                        "model_families",
                        "ensemble",
                        "attempt_count",
                        "valid_count",
                        "valid_rate",
                        "variant_count",
                        "best_node_id",
                        "best_score",
                        "best_runtime_seconds",
                        "last_brain_attempt",
                    )
                }
            )
        return {
            "lower_is_better": self.lower_is_better,
            "directions": cards,
        }

    def inspect_direction_history(
        self,
        direction_key: str,
        limit: int = 5,
        include_related: bool = True,
    ) -> dict[str, Any]:
        direction = resolve_direction_key(self.registry or {}, direction_key)
        direction_id = str(direction["direction_id"])
        history = build_search_brain_attempt_history(
            list(self.journal.nodes),
            registry=self.registry or {},
            lower_is_better=self.lower_is_better,
        )
        selected = []
        for attempt in reversed(history):
            roles = list(dict(attempt.get("direction_roles") or {}).get(direction_id) or [])
            if not roles or (not include_related and "primary" not in roles):
                continue
            selected.append(
                {
                    key: value
                    for key, value in attempt.items()
                    if key != "direction_roles"
                }
                | {"roles": roles}
            )
        bounded_limit = max(1, min(int(limit), MAX_HISTORY_ATTEMPTS))
        return {
            "direction_key": direction["direction_key"],
            "direction_id": direction_id,
            "history_note": SEARCH_BRAIN_HISTORY_NOTE,
            "attempt_count": len(selected),
            "returned_count": min(len(selected), bounded_limit),
            "attempts": selected[:bounded_limit],
        }

    def get_exemplar_code(self, direction_key: str) -> dict[str, Any]:
        direction = resolve_direction_key(self.registry or {}, direction_key)
        node_id = str(direction.get("best_node_id") or "")
        if not node_id:
            raise ValueError(f"direction {direction_key} has no valid exemplar")
        node = next(node for node in self.journal.nodes if str(node.id) == node_id)
        return {
            "direction_key": direction["direction_key"],
            "direction_id": direction["direction_id"],
            "node_id": node_id,
            "score": direction.get("best_score"),
            "runtime_seconds": direction.get("best_runtime_seconds"),
            "model_families": list(direction.get("model_families") or []),
            "code": str(node.code or ""),
        }

    def check_mechanism_history(
        self,
        direction_key: str,
        mechanism: str,
        limit: int = 5,
    ) -> dict[str, Any]:
        query_terms = _semantic_terms(mechanism)
        if not query_terms:
            raise ValueError("mechanism must contain a meaningful textual signature")
        history = self.inspect_direction_history(
            direction_key,
            limit=limit,
            include_related=False,
        )
        matches = []
        for attempt in history["attempts"]:
            attempted_text = " ".join(
                str(attempt.get(key) or "")
                for key in ("primary_mechanism", "optimization_plan", "plan_summary")
            )
            attempted_terms = _semantic_terms(attempted_text)
            union = query_terms | attempted_terms
            similarity = len(query_terms & attempted_terms) / len(union) if union else 0.0
            if similarity < 0.2:
                continue
            matches.append(
                {
                    "generated_node_id": attempt.get("generated_node_id"),
                    "outcome": attempt.get("outcome"),
                    "score_delta": attempt.get("score_delta"),
                    "similarity": round(similarity, 4),
                    "plan_summary": attempt.get("plan_summary"),
                }
            )
        return {
            "direction_key": history["direction_key"],
            "mechanism": mechanism,
            "matching_attempt_count": len(matches),
            "matches": matches,
            "causal_warning": "Textual overlap does not prove that a mechanism caused the recorded delta.",
        }

    def check_direction_novelty(self, model_families: list[str]) -> dict[str, Any]:
        families = canonical_model_families(model_families)
        proposed = set(families)
        covered_by = []
        for direction in (self.registry or {}).get("directions", []):
            existing = set(direction.get("model_families") or [])
            if proposed.issubset(existing):
                covered_by.append(
                    {
                        "direction_key": direction.get("direction_key"),
                        "direction_id": direction.get("direction_id"),
                        "model_families": direction.get("model_families"),
                        "best_node_id": direction.get("best_node_id"),
                        "best_score": direction.get("best_score"),
                    }
                )
        return {
            "model_families": families,
            "is_genuinely_absent": not covered_by,
            "covered_by": covered_by,
        }

    def estimate_execution_cost(
        self,
        operation: str,
        direction_keys: list[str],
    ) -> dict[str, Any]:
        if not direction_keys or len(direction_keys) > 3:
            raise ValueError("estimate_execution_cost requires one to three directions")
        directions = [
            resolve_direction_key(self.registry or {}, direction_key)
            for direction_key in direction_keys
        ]
        runtimes = [
            float(direction["best_runtime_seconds"])
            for direction in directions
            if isinstance(direction.get("best_runtime_seconds"), (int, float))
        ]
        known_runtime = sum(runtimes)
        remaining = self.remaining_time_seconds
        ratio = (
            known_runtime / float(remaining)
            if known_runtime and isinstance(remaining, (int, float)) and remaining > 0
            else None
        )
        if not runtimes:
            risk = "unknown"
        elif ratio is None or ratio > 0.6:
            risk = "high"
        elif ratio > 0.2 or operation == "pipeline_fusion":
            risk = "medium"
        else:
            risk = "low"
        return {
            "operation": operation,
            "direction_keys": [direction["direction_key"] for direction in directions],
            "known_runtime_seconds": known_runtime,
            "directions_with_runtime": len(runtimes),
            "remaining_time_seconds": remaining,
            "known_runtime_ratio": ratio,
            "runtime_risk": risk,
        }

    def call(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name == COMPARE_DIRECTIONS:
            return self.compare_directions(**arguments)
        if tool_name == INSPECT_DIRECTION_HISTORY:
            return self.inspect_direction_history(**arguments)
        if tool_name == GET_EXEMPLAR_CODE:
            return self.get_exemplar_code(**arguments)
        if tool_name == CHECK_MECHANISM_HISTORY:
            return self.check_mechanism_history(**arguments)
        if tool_name == CHECK_DIRECTION_NOVELTY:
            return self.check_direction_novelty(**arguments)
        if tool_name == ESTIMATE_EXECUTION_COST:
            return self.estimate_execution_cost(**arguments)
        raise ValueError(f"unsupported Search Brain tool: {tool_name}")
