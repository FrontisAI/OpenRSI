"""One-call global planner for deterministic cross-improve search."""

from __future__ import annotations

import json
from typing import Any

from dojo.core.solvers.llm_helpers.generic_llm import GenericLLM
from dojo.solvers.evo.direction_registry import (
    ALLOWED_CHANGED_COMPONENTS,
    render_direction_registry,
    supported_model_families,
    validate_cross_improve_proposals,
)
from dojo.utils.code_parsing import parse_json_output


def _cross_improve_config(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, dict):
        value = cfg.get("cross_improve")
    else:
        value = getattr(cfg, "cross_improve", None)
    return dict(value or {})


def _planner_schema(expected_count: int) -> str:
    proposal = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["cross_improve", "draft_new_direction"],
            },
            "parent_node_id": {"type": ["string", "null"]},
            "model_families": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string", "minLength": 1},
            },
            "target_direction": {"type": "string", "minLength": 1},
            "optimization_plan": {"type": "string", "minLength": 1},
            "changed_components": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string", "minLength": 1},
            },
            "expected_runtime_ratio": {
                "type": "number",
                "exclusiveMinimum": 0,
            },
        },
        "required": [
            "action",
            "parent_node_id",
            "model_families",
            "target_direction",
            "optimization_plan",
            "changed_components",
            "expected_runtime_ratio",
        ],
        "additionalProperties": False,
    }
    return json.dumps(
        {
            "type": "object",
            "properties": {
                "proposals": {
                    "type": "array",
                    "minItems": int(expected_count),
                    "maxItems": int(expected_count),
                    "items": proposal,
                }
            },
            "required": ["proposals"],
            "additionalProperties": False,
        }
    )


def _aggregate_metrics(attempt_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    if not attempt_metrics:
        return {}
    aggregated = dict(attempt_metrics[-1])
    aggregated_usage: dict[str, Any] = {}
    usage_keys = {key for metrics in attempt_metrics for key in dict(metrics.get("usage") or {})}
    for key in usage_keys:
        values = [dict(metrics.get("usage") or {}).get(key) for metrics in attempt_metrics]
        numeric = [value for value in values if isinstance(value, (int, float))]
        if not numeric:
            aggregated_usage[key] = next(
                (value for value in reversed(values) if value is not None),
                None,
            )
        elif key == "cumulative_num_llm_calls":
            aggregated_usage[key] = max(numeric)
        else:
            aggregated_usage[key] = sum(numeric)
    aggregated["usage"] = aggregated_usage
    return aggregated


def cross_improve_planner_op(
    planner_llm: GenericLLM,
    cfg: Any,
    *,
    task_description: str,
    registry: dict[str, Any],
    expected_count: int,
    remaining_time: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config = _cross_improve_config(cfg)
    registry_text = render_direction_registry(
        registry,
        max_chars=int(config.get("max_registry_chars", 60_000)),
        max_code_chars_per_direction=int(config.get("max_code_chars_per_direction", 5_000)),
    )
    max_attempts = max(1, int(config.get("max_planner_retries", 3)))
    errors = []
    attempt_metrics: list[dict[str, Any]] = []
    for attempt in range(1, max_attempts + 1):
        query_data = {
            "task_description": task_description,
            "direction_registry": registry_text,
            "proposal_count": int(expected_count),
            "remaining_time_seconds": max(0, int(remaining_time)),
            "validation_feedback": "\n".join(errors[-3:]),
            "supported_model_families": ", ".join(supported_model_families()),
            "allowed_changed_components": ", ".join(sorted(ALLOWED_CHANGED_COMPONENTS)),
        }
        response, metrics = planner_llm(
            query_data=query_data,
            json_schema=_planner_schema(expected_count),
            function_name="plan_cross_improve_batch",
            function_description=(
                "Choose scored parent nodes for cross-improve or propose genuinely unexplored model-family directions."
            ),
        )
        attempt_metrics.append(dict(metrics or {}))
        payload = parse_json_output(response)
        try:
            if not isinstance(payload, dict) or set(payload) != {"proposals"}:
                raise ValueError("planner response must contain exactly the proposals key")
            proposals = validate_cross_improve_proposals(
                payload["proposals"],
                registry,
                expected_count=int(expected_count),
                top_parent_directions=int(config.get("top_parent_directions", 8)),
                max_changed_components=int(config.get("max_changed_components", 1)),
                max_expected_runtime_ratio=float(config.get("max_expected_runtime_ratio", 1.5)),
                unavailable_families=list(config.get("unavailable_families") or ["tabnet"]),
                remaining_time_seconds=float(remaining_time),
            )
        except ValueError as error:
            errors.append(str(error))
            continue
        last_metrics = _aggregate_metrics(attempt_metrics)
        last_metrics["planner_validation_attempts"] = attempt
        last_metrics["planner_validation_errors"] = errors
        last_metrics["direction_registry_chars"] = len(registry_text)
        return proposals, last_metrics
    raise RuntimeError(
        "cross-improve planner could not produce a valid proposal batch after "
        f"{max_attempts} attempts: {errors[-1] if errors else 'unknown error'}"
    )
