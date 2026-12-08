"""Deterministic algorithm-direction registry and cross-improve contracts."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from typing import Any

from dojo.solvers.evo.task_memory_manager import (
    MODEL_PATTERNS,
    REPRESENTATION_PATTERNS,
    extract_deterministic_recipe,
)
from dojo.solvers.evo.search_brain_history import (
    SEARCH_BRAIN_HISTORY_NOTE,
    attach_search_brain_attempts,
    generation_operator,
    latest_debug_gate,
    node_failure_signature,
)


PROPOSAL_KEYS = {
    "action",
    "parent_node_id",
    "model_families",
    "target_direction",
    "optimization_plan",
    "changed_components",
    "expected_runtime_ratio",
}
ALLOWED_ACTIONS = {"cross_improve", "draft_new_direction"}
ALLOWED_CHANGED_COMPONENTS = {
    "augmentation",
    "calibration",
    "ensemble",
    "feature_engineering",
    "loss",
    "model",
    "postprocessing",
    "preprocessing",
    "runtime",
    "training",
    "validation",
}
DEFAULT_UNAVAILABLE_FAMILIES = {"tabnet"}


def _canonical_family(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def _canonical_families(values: Any) -> list[str]:
    if not isinstance(values, list):
        raise ValueError("model_families must be a JSON list")
    families = sorted({_canonical_family(value) for value in values if _canonical_family(value)})
    if not families:
        raise ValueError("model_families must contain at least one model family")
    return families


def canonical_model_families(values: Any) -> list[str]:
    """Normalize model-family labels using the registry's canonical contract."""

    return _canonical_families(values)


def supported_model_families() -> list[str]:
    return sorted({_canonical_family(value) for value in MODEL_PATTERNS} | {"generic"})


def _finite_metric(node: Any) -> float | None:
    metric = getattr(node, "metric", None)
    value = getattr(metric, "value", None)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _direction_recipe(code: str) -> tuple[dict[str, Any], str]:
    recipe = extract_deterministic_recipe(code)
    macro = {
        "pipeline": str(recipe.get("pipeline") or "generic"),
        "model_families": _canonical_families(list(recipe.get("core_models") or ["generic"])),
        "ensemble": bool(recipe.get("ensemble", False)),
    }
    variant = {
        "representations": sorted(map(str, recipe.get("representations") or [])),
        "validation": sorted(map(str, recipe.get("validation") or [])),
        "strategy_signals": sorted(map(str, recipe.get("strategy_signals") or [])),
    }
    variant_payload = json.dumps(variant, sort_keys=True, separators=(",", ":"))
    variant_id = f"V_{hashlib.sha256(variant_payload.encode('utf-8')).hexdigest()[:8]}"
    return macro, variant_id


def _direction_id(recipe: dict[str, Any]) -> str:
    payload = json.dumps(recipe, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return f"D_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:8]}"


def build_direction_registry(nodes: list[Any], *, lower_is_better: bool) -> dict[str, Any]:
    """Group all executable nodes by deterministic macro model direction."""
    grouped: dict[str, dict[str, Any]] = {}
    node_index: dict[str, dict[str, Any]] = {}
    for node in nodes:
        code = str(getattr(node, "code", "") or "")
        node_id = str(getattr(node, "id", "") or "")
        if not code.strip() or not node_id:
            continue
        recipe, variant_id = _direction_recipe(code)
        direction_id = _direction_id(recipe)
        score = _finite_metric(node)
        is_valid = bool(score is not None and not bool(getattr(node, "is_buggy", False)))
        attempt = {
            "node_id": node_id,
            "score": score,
            "valid": is_valid,
            "is_buggy": bool(getattr(node, "is_buggy", False)),
            "runtime_seconds": _finite_number(getattr(node, "exec_time", None)),
            "plan": str(getattr(node, "plan", "") or ""),
            "analysis": str(getattr(node, "analysis", "") or ""),
            "code": code,
            "step": getattr(node, "step", None),
            "variant_id": variant_id,
            "error_signature": node_failure_signature(node),
            "status": str(
                (getattr(getattr(node, "metric", None), "info", {}) or {}).get("status") or ""
            ),
            "operator": generation_operator(node),
            "latest_debug_gate": latest_debug_gate(node),
        }
        node_index[node_id] = {**attempt, "direction_id": direction_id, **recipe}
        direction = grouped.setdefault(
            direction_id,
            {
                "direction_id": direction_id,
                **recipe,
                "attempts": [],
            },
        )
        direction["attempts"].append(attempt)

    directions = []
    for direction in grouped.values():
        attempts = sorted(
            direction.pop("attempts"),
            key=lambda item: (
                item.get("step") is None,
                item.get("step") if item.get("step") is not None else 0,
                item["node_id"],
            ),
        )
        valid_attempts = [attempt for attempt in attempts if attempt["valid"]]
        valid_attempts.sort(
            key=lambda item: item["score"],
            reverse=not lower_is_better,
        )
        representative = valid_attempts[0] if valid_attempts else attempts[-1]
        error_counts = {}
        for attempt in attempts:
            signature = attempt.get("error_signature")
            if signature:
                error_counts[signature] = error_counts.get(signature, 0) + 1
        runtimes = [
            float(attempt["runtime_seconds"])
            for attempt in attempts
            if isinstance(attempt.get("runtime_seconds"), (int, float))
        ]
        debug_attempts = sum(attempt.get("operator") == "debug" for attempt in attempts)
        directions.append(
            {
                **direction,
                "attempt_count": len(attempts),
                "valid_count": len(valid_attempts),
                "failed_count": len(attempts) - len(valid_attempts),
                "valid_rate": len(valid_attempts) / len(attempts),
                "variant_count": len({attempt["variant_id"] for attempt in attempts}),
                "best_node_id": representative["node_id"] if valid_attempts else None,
                "best_score": representative["score"] if valid_attempts else None,
                "best_runtime_seconds": representative["runtime_seconds"] if valid_attempts else None,
                "best_plan": representative["plan"] if valid_attempts else "",
                "best_analysis": representative["analysis"] if valid_attempts else "",
                "best_code": representative["code"] if valid_attempts else "",
                "error_counts": error_counts,
                "timeout_rate": error_counts.get("timeout", 0) / len(attempts),
                "debug_count": debug_attempts,
                "debug_recovery_rate": (
                    sum(attempt.get("operator") == "debug" and attempt.get("valid") for attempt in attempts)
                    / debug_attempts
                    if debug_attempts
                    else 0.0
                ),
                "runtime_p50_seconds": (
                    sorted(runtimes)[(len(runtimes) - 1) // 2] if runtimes else None
                ),
                "recent_attempts": [
                    {
                        key: attempt[key]
                        for key in (
                            "node_id", "score", "valid", "is_buggy", "runtime_seconds", "error_signature",
                            "operator", "latest_debug_gate",
                        )
                    }
                    for attempt in attempts[-5:]
                ],
            }
        )

    def rank_key(direction: dict[str, Any]) -> tuple[Any, ...]:
        score = direction["best_score"]
        missing = score is None
        ordered_score = score if lower_is_better else (-score if score is not None else None)
        return (missing, ordered_score if ordered_score is not None else float("inf"), direction["direction_id"])

    directions.sort(key=rank_key)
    for rank, direction in enumerate(directions, start=1):
        direction["rank"] = rank
        direction["direction_key"] = f"D{rank:02d}"
    registry = {
        "schema_version": 1,
        "lower_is_better": bool(lower_is_better),
        "node_count": len(node_index),
        "direction_count": len(directions),
        "directions": directions,
        "node_index": node_index,
    }
    attach_search_brain_attempts(
        registry,
        nodes,
        lower_is_better=lower_is_better,
    )
    return registry


def resolve_direction_key(
    registry: dict[str, Any],
    direction_key: str,
) -> dict[str, Any]:
    """Resolve a current rank alias or canonical ID to one direction card."""

    key = str(direction_key or "").strip()
    for direction in registry.get("directions") or []:
        if key in {
            str(direction.get("direction_key") or ""),
            str(direction.get("direction_id") or ""),
        }:
            return direction
    raise ValueError(f"unknown direction key: {direction_key}")


def render_direction_registry(
    registry: dict[str, Any],
    *,
    max_chars: int,
    max_code_chars_per_direction: int,
) -> str:
    """Render every direction header and add best code in rank order while budget permits."""
    headers = []
    for direction in registry.get("directions", []):
        header = {
            key: direction.get(key)
            for key in (
                "direction_id",
                "direction_key",
                "rank",
                "pipeline",
                "model_families",
                "ensemble",
                "attempt_count",
                "valid_count",
                "failed_count",
                "valid_rate",
                "variant_count",
                "best_node_id",
                "best_score",
                "best_runtime_seconds",
                "recent_attempts",
                "brain_attempt_count",
                "last_brain_attempt",
                "error_counts",
                "timeout_rate",
                "debug_count",
                "debug_recovery_rate",
                "runtime_p50_seconds",
            )
        }
        headers.append(json.dumps(header, ensure_ascii=False, sort_keys=True))
    text = (
        f"Search Brain advice-outcome note: {SEARCH_BRAIN_HISTORY_NOTE}\n\n"
        "Explored algorithm directions (all headers). Representative code blocks are "
        "budget-limited; when a scored header has no code block, absence means it was omitted:\n" + "\n".join(headers)
    )
    if len(text) > int(max_chars):
        raise ValueError(f"direction registry headers exceed max_chars: {len(text)} > {int(max_chars)}")

    parts = [text]
    for direction in registry.get("directions", []):
        code = str(direction.get("best_code") or "")[: max(0, int(max_code_chars_per_direction))]
        if not code:
            continue
        exemplar = (
            f"\n\nRepresentative {direction['direction_id']} node={direction['best_node_id']} "
            f"score={direction['best_score']}:\n"
            f"Plan: {str(direction.get('best_plan') or '')[:500]}\n"
            f"Execution analysis: {str(direction.get('best_analysis') or '')[:500]}\n"
            f"```python\n{code}\n```"
        )
        if len("".join(parts)) + len(exemplar) > int(max_chars):
            continue
        parts.append(exemplar)
    return "".join(parts)


def _covered_direction(
    proposed_families: set[str],
    registry: dict[str, Any],
) -> dict[str, Any] | None:
    for direction in registry.get("directions", []):
        existing = set(direction.get("model_families") or [])
        if proposed_families and proposed_families.issubset(existing):
            return direction
    return None


def validate_cross_improve_proposals(
    proposals: Any,
    registry: dict[str, Any],
    *,
    expected_count: int,
    top_parent_directions: int = 8,
    max_changed_components: int = 1,
    max_expected_runtime_ratio: float = 1.5,
    unavailable_families: list[str] | None = None,
    remaining_time_seconds: float | None = None,
) -> list[dict[str, Any]]:
    if not isinstance(proposals, list) or len(proposals) != int(expected_count):
        raise ValueError(f"expected exactly {int(expected_count)} proposals")
    unavailable = {
        _canonical_family(value) for value in (unavailable_families or sorted(DEFAULT_UNAVAILABLE_FAMILIES))
    }
    representations = {_canonical_family(value) for value in REPRESENTATION_PATTERNS}
    supported_families = set(supported_model_families())
    node_index = dict(registry.get("node_index") or {})
    directions = {str(direction["direction_id"]): direction for direction in registry.get("directions", [])}
    validated = []
    seen = set()
    for index, raw in enumerate(proposals):
        if not isinstance(raw, dict) or set(raw) != PROPOSAL_KEYS:
            raise ValueError(f"proposal {index} must contain exactly {sorted(PROPOSAL_KEYS)}")
        action = str(raw["action"] or "").strip()
        if action not in ALLOWED_ACTIONS:
            raise ValueError(f"proposal {index} has unsupported action {action!r}")
        families = _canonical_families(raw["model_families"])
        if set(families) & representations:
            raise ValueError("model families cannot contain representation labels")
        if set(families) & unavailable:
            raise ValueError(f"proposal uses unavailable model family: {sorted(set(families) & unavailable)}")
        if not set(families).issubset(supported_families):
            raise ValueError(f"proposal uses unsupported model family: {sorted(set(families) - supported_families)}")
        changed = raw["changed_components"]
        if not isinstance(changed, list) or not changed or len(changed) > int(max_changed_components):
            raise ValueError(f"changed_components must contain at most {int(max_changed_components)} item(s)")
        changed = [_canonical_family(value) for value in changed]
        if any(value not in ALLOWED_CHANGED_COMPONENTS for value in changed):
            raise ValueError("changed_components contains an unsupported component")
        if isinstance(raw["expected_runtime_ratio"], bool):
            raise ValueError("expected runtime ratio must be numeric")
        try:
            runtime_ratio = float(raw["expected_runtime_ratio"])
        except (TypeError, ValueError) as error:
            raise ValueError("expected runtime ratio must be numeric") from error
        if not math.isfinite(runtime_ratio) or runtime_ratio <= 0 or runtime_ratio > float(max_expected_runtime_ratio):
            raise ValueError(f"expected runtime ratio must be in (0, {float(max_expected_runtime_ratio)}]")
        plan = str(raw["optimization_plan"] or "").strip()
        target = str(raw["target_direction"] or "").strip()
        if not plan or not target:
            raise ValueError("target_direction and optimization_plan must be non-empty")
        parent_id = raw["parent_node_id"]
        if action == "cross_improve":
            parent_id = str(parent_id or "")
            parent = node_index.get(parent_id)
            if parent is None or not parent.get("valid") or parent.get("score") is None:
                raise ValueError("cross_improve parent must be an existing valid scored node")
            if families != list(parent.get("model_families") or []):
                raise ValueError("cross_improve model_families must exactly match parent model families")
            parent_direction = directions[str(parent["direction_id"])]
            if int(parent_direction["rank"]) > int(top_parent_directions):
                raise ValueError(f"cross_improve parent must come from top {int(top_parent_directions)} directions")
            if parent_id != str(parent_direction.get("best_node_id") or ""):
                raise ValueError("cross_improve parent must be the direction's best representative node")
            parent_runtime = parent.get("runtime_seconds")
            if (
                remaining_time_seconds is not None
                and isinstance(parent_runtime, (int, float))
                and math.isfinite(float(parent_runtime))
                and float(parent_runtime) * runtime_ratio > max(0.0, float(remaining_time_seconds))
            ):
                raise ValueError("cross_improve estimated runtime exceeds remaining search time")
        else:
            if parent_id is not None:
                raise ValueError("draft_new_direction parent_node_id must be null")
            if families == ["generic"]:
                raise ValueError("draft_new_direction must name a concrete model family")
            covered = _covered_direction(set(families), registry)
            if covered is not None:
                raise ValueError(
                    "draft model family is already covered by "
                    f"{covered['direction_id']}; use cross_improve with its best node or propose a truly new family"
                )
        identity = (action, str(parent_id), tuple(families), target, plan)
        if identity in seen:
            raise ValueError("duplicate proposal in planner batch")
        seen.add(identity)
        validated.append(
            {
                "action": action,
                "parent_node_id": parent_id,
                "model_families": families,
                "target_direction": target,
                "optimization_plan": plan,
                "changed_components": changed,
                "expected_runtime_ratio": runtime_ratio,
            }
        )
    return validated


def _static_integer_assignments(tree: ast.AST) -> dict[str, int]:
    assignments = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        value = node.value
        if not isinstance(value, ast.Constant) or not isinstance(value.value, int):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                assignments[target.id.lower()] = int(value.value)
    return assignments


def validate_generated_code(
    code: str,
    proposal: dict[str, Any],
    *,
    forbidden_code_patterns: list[str] | None = None,
    unavailable_pretrained_models: list[str] | None = None,
    max_static_compute_units: int = 100,
    allow_family_drift: bool = False,
) -> dict[str, Any]:
    try:
        tree = ast.parse(str(code or ""))
    except SyntaxError as error:
        raise ValueError(f"generated code has invalid Python syntax: {error.msg}") from error
    if "DATA_DIR" not in code:
        raise ValueError("generated code must use DATA_DIR")
    if "submission.csv" not in code:
        raise ValueError("generated code must write submission.csv")
    for pattern in forbidden_code_patterns or []:
        if pattern and pattern in code:
            raise ValueError(f"forbidden code pattern found: {pattern}")
    unavailable_models = {
        str(value).strip().lower() for value in (unavailable_pretrained_models or []) if str(value).strip()
    }
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        function_name = (
            call.func.attr
            if isinstance(call.func, ast.Attribute)
            else call.func.id
            if isinstance(call.func, ast.Name)
            else ""
        )
        if function_name != "create_model" or not call.args:
            continue
        model_arg = call.args[0]
        model_name = (
            str(model_arg.value).strip().lower()
            if isinstance(model_arg, ast.Constant) and isinstance(model_arg.value, str)
            else ""
        )
        pretrained = any(
            keyword.arg == "pretrained" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
            for keyword in call.keywords
        )
        if pretrained and model_name in unavailable_models:
            raise ValueError(f"unavailable pretrained model requested: {model_name}")
    recipe = extract_deterministic_recipe(code)
    actual = _canonical_families(list(recipe.get("core_models") or ["generic"]))
    expected = _canonical_families(proposal.get("model_families"))
    family_drift = actual != expected
    if family_drift and not allow_family_drift:
        raise ValueError(f"generated code family drift: expected {expected}, got {actual}")
    assignments = _static_integer_assignments(tree)
    folds = max(
        [value for name, value in assignments.items() if any(token in name for token in ("fold", "split"))] or [1]
    )
    epochs = max([value for name, value in assignments.items() if "epoch" in name] or [1])
    if folds * epochs > int(max_static_compute_units):
        raise ValueError(
            f"static compute envelope exceeded: folds({folds}) * epochs({epochs}) > {int(max_static_compute_units)}"
        )
    return {
        **recipe,
        "preflight_family_drift": family_drift,
        "preflight_expected_model_families": expected,
        "preflight_actual_model_families": actual,
    }
