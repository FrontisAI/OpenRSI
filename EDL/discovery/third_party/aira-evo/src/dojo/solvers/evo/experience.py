from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

DEFAULT_PARENT_UTILITY_WEIGHTS = {
    "score": 1.0,
    "delta": 0.4,
    "novelty": 0.25,
    "offspring_history": 0.0,
    "best_hit": 0.0,
    "required_gain": 0.0,
    "validity": 0.0,
    "lineage_trend": 0.0,
    "attempt_saturation": 0.0,
    "failure_streak": 0.0,
    "expected_cost": 0.0,
    "official_score_missing_penalty": 2.0,
}
DEFAULT_PARENT_COMPONENT_NORMALIZATION = {
    "score": "minmax",
    "delta": "minmax",
    "hybrid_minmax_weight": 0.5,
}
DEFAULT_OFFSPRING_HISTORY_CONFIG = {
    "task_prior_strength": 5.0,
    "global_prior_strength": 20.0,
    "family_prior_strength": 2.0,
    "default_mean_gain": 0.0,
    "default_valid_rate": 0.5,
    "default_best_hit_rate": 0.1,
    "default_cost_seconds": 0.0,
    "best_hit_epsilon": 0.0,
    "recent_lineage_window": 3.0,
    "attempt_saturation_scale": 4.0,
    "failure_streak_scale": 2.0,
    "gain_weight": 1.0,
    "exploration_weight": 0.0,
}
DEFAULT_OPERATION_ROUTER_WEIGHTS = {
    "expected_quality": 1.0,
    "current_score": 0.0,
    "expected_gain": 0.0,
    "validity": 0.5,
    "attempt_saturation": 0.25,
    "family_complementarity": 0.25,
    "recent_operator_outcome": 0.25,
    "expected_cost": 0.1,
}
DEFAULT_OPERATION_ROUTER_CONFIG = {
    "enabled": False,
    "mode": "shadow",
    "mix_alpha": 0.25,
    # None preserves the v1 mode semantics: shadow controls neither layer and
    # mixed controls both. Explicit booleans enable v2 operation/action
    # ablations without changing existing configs.
    "operation_control_enabled": None,
    "action_control_enabled": None,
    "action_mix_alpha": 1.0,
    "minimum_probability": 0.15,
    "temperature": 1.0,
    "opportunity_top_k": 4,
    "attempt_saturation_scale": 4.0,
    "recent_window": 16,
    "anchor_top_k": 8,
    "partners_per_anchor": 4,
    "max_crossover_pairs": 32,
}

FAILED_STATUSES = {
    "buggy",
    "code_execution_error",
    "execution_error",
    "error",
    "failed",
    "failure",
    "invalid",
    "network_error",
    "download_error",
    "out_of_memory",
    "service_error",
    "sandbox_error",
    "scoring_failed",
    "submission_missing",
    "timeout",
}
SUCCESS_STATUSES = {"ok", "passed", "success", "successful", "valid"}
MEMORY_GENERATION_OPERATORS = {"draft", "debug", "improve", "crossover"}


def _finite_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _metric_value(node: Any) -> float | None:
    metric = getattr(node, "metric", None)
    return _finite_float(getattr(metric, "value", None))


def _metric_info(node: Any) -> dict[str, Any]:
    info = getattr(getattr(node, "metric", None), "info", {}) or {}
    if isinstance(info, dict):
        return dict(info)
    return {}


def _official_status(node: Any) -> str:
    return _normalized_status(_metric_info(node).get("status"))


def _official_score_value(node: Any) -> float | None:
    info = _metric_info(node)
    score = _finite_float(info.get("score"))
    if score is not None:
        return score

    if "score" not in info and _status_indicates_success(info.get("status"), info.get("status_code")):
        return _metric_value(node)
    return None


def _has_official_score(node: Any) -> bool:
    if bool(getattr(node, "is_buggy", False)):
        return False
    info = _metric_info(node)
    if not _status_indicates_success(info.get("status"), info.get("status_code")):
        return False
    return _official_score_value(node) is not None


def _normalize_minmax_values(values: list[float | None], lower_is_better: bool) -> list[float]:
    finite_values = [value for value in values if value is not None and math.isfinite(value)]
    if not finite_values:
        return [0.0 for _ in values]
    min_value = min(finite_values)
    max_value = max(finite_values)
    if min_value == max_value:
        return [0.5 if value is not None else 0.0 for value in values]

    normalized = []
    for value in values:
        if value is None or not math.isfinite(value):
            normalized.append(0.0)
        elif lower_is_better:
            normalized.append((max_value - value) / (max_value - min_value))
        else:
            normalized.append((value - min_value) / (max_value - min_value))
    return [float(max(0.0, min(1.0, value))) for value in normalized]


def _normalize_rank_values(values: list[float | None], lower_is_better: bool) -> list[float]:
    finite_items = [
        (idx, float(value))
        for idx, value in enumerate(values)
        if value is not None and math.isfinite(value)
    ]
    if not finite_items:
        return [0.0 for _ in values]
    if len(finite_items) == 1:
        normalized = [0.0 for _ in values]
        normalized[finite_items[0][0]] = 0.5
        return normalized

    finite_items.sort(key=lambda item: item[1], reverse=not lower_is_better)
    normalized = [0.0 for _ in values]
    index = 0
    while index < len(finite_items):
        end = index + 1
        while end < len(finite_items) and finite_items[end][1] == finite_items[index][1]:
            end += 1
        average_position = (index + end - 1) / 2.0
        component = 1.0 - average_position / (len(finite_items) - 1)
        for item_index in range(index, end):
            normalized[finite_items[item_index][0]] = float(max(0.0, min(1.0, component)))
        index = end
    return normalized


def _normalization_mode(value: Any, default: str = "minmax") -> str:
    mode = str(value or default).strip().lower()
    if mode in {"minmax", "linear"}:
        return "minmax"
    if mode in {"rank", "percentile"}:
        return "rank"
    if mode == "hybrid":
        return "hybrid"
    return default


def _hybrid_minmax_weight(value: Any, default: float = 0.5) -> float:
    try:
        weight = float(value)
    except (TypeError, ValueError):
        weight = default
    return float(max(0.0, min(1.0, weight)))


def _component_normalization_config(config: dict[str, Any] | None) -> dict[str, Any]:
    config = {**DEFAULT_PARENT_COMPONENT_NORMALIZATION, **dict(config or {})}
    return {
        "score": _normalization_mode(config.get("score"), "minmax"),
        "delta": _normalization_mode(config.get("delta"), "minmax"),
        "hybrid_minmax_weight": _hybrid_minmax_weight(config.get("hybrid_minmax_weight"), 0.5),
    }


def offspring_history_config(config: dict[str, Any] | None = None) -> dict[str, float]:
    merged = {**DEFAULT_OFFSPRING_HISTORY_CONFIG, **dict(config or {})}

    def nonnegative(key: str) -> float:
        value = _finite_float(merged.get(key))
        return max(0.0, value if value is not None else DEFAULT_OFFSPRING_HISTORY_CONFIG[key])

    default_mean_gain = _finite_float(merged.get("default_mean_gain"))
    default_valid_rate = _finite_float(merged.get("default_valid_rate"))
    default_best_hit_rate = _finite_float(merged.get("default_best_hit_rate"))
    return {
        "task_prior_strength": nonnegative("task_prior_strength"),
        "global_prior_strength": nonnegative("global_prior_strength"),
        "family_prior_strength": nonnegative("family_prior_strength"),
        "default_mean_gain": float(
            max(
                -1.0,
                min(
                    1.0,
                    default_mean_gain
                    if default_mean_gain is not None
                    else DEFAULT_OFFSPRING_HISTORY_CONFIG["default_mean_gain"],
                ),
            )
        ),
        "default_valid_rate": float(
            max(
                0.0,
                min(
                    1.0,
                    default_valid_rate
                    if default_valid_rate is not None
                    else DEFAULT_OFFSPRING_HISTORY_CONFIG["default_valid_rate"],
                ),
            )
        ),
        "default_best_hit_rate": float(
            max(
                0.0,
                min(
                    1.0,
                    default_best_hit_rate
                    if default_best_hit_rate is not None
                    else DEFAULT_OFFSPRING_HISTORY_CONFIG["default_best_hit_rate"],
                ),
            )
        ),
        "best_hit_epsilon": nonnegative("best_hit_epsilon"),
        "default_cost_seconds": nonnegative("default_cost_seconds"),
        "recent_lineage_window": max(1.0, nonnegative("recent_lineage_window")),
        "attempt_saturation_scale": max(
            1e-12,
            nonnegative("attempt_saturation_scale"),
        ),
        "failure_streak_scale": max(
            1e-12,
            nonnegative("failure_streak_scale"),
        ),
        "gain_weight": nonnegative("gain_weight"),
        "exploration_weight": nonnegative("exploration_weight"),
    }


class OffspringOutcomeStats:
    def __init__(self) -> None:
        self.attempts = 0.0
        self.valid_count = 0.0
        self.gain_count = 0.0
        self.gain_sum = 0.0
        self.best_hit_attempts = 0.0
        self.best_hit_count = 0.0
        self.cost_count = 0.0
        self.cost_sum = 0.0
        self.recent_gains: list[float] = []
        self.failure_streak = 0

    def observe(
        self,
        *,
        valid: bool,
        gain: float | None,
        best_hit: bool | None = None,
        cost_seconds: float | None = None,
    ) -> None:
        self.attempts += 1.0
        if valid:
            self.valid_count += 1.0
            self.failure_streak = 0
        else:
            self.failure_streak += 1
        if valid and gain is not None and math.isfinite(gain):
            gain = float(max(-1.0, min(1.0, gain)))
            self.gain_count += 1.0
            self.gain_sum += gain
            self.recent_gains.append(gain)
        if best_hit is not None:
            self.best_hit_attempts += 1.0
            if best_hit:
                self.best_hit_count += 1.0
        if cost_seconds is not None and math.isfinite(cost_seconds):
            self.cost_count += 1.0
            self.cost_sum += max(0.0, float(cost_seconds))


def _offspring_gain(
    card: dict[str, Any],
    candidate: dict[str, Any],
    trace_candidates: list[dict[str, Any]],
    *,
    lower_is_better: bool,
) -> float | None:
    child_fitness = _finite_float(card.get("fitness"))
    parent_quality = _finite_float(candidate.get("score_component"))
    if child_fitness is None or parent_quality is None:
        return None

    candidate_fitnesses = [
        value
        for item in trace_candidates
        if (value := _finite_float(item.get("fitness"))) is not None
    ]
    if len(candidate_fitnesses) >= 2 and max(candidate_fitnesses) > min(candidate_fitnesses):
        minimum = min(candidate_fitnesses)
        maximum = max(candidate_fitnesses)
        if lower_is_better:
            child_quality = (maximum - child_fitness) / (maximum - minimum)
        else:
            child_quality = (child_fitness - minimum) / (maximum - minimum)
        child_quality = float(max(0.0, min(1.0, child_quality)))
    else:
        raw_delta = _finite_float(card.get("delta_vs_parent"))
        if raw_delta is None or raw_delta == 0.0:
            child_quality = parent_quality
        else:
            direction = 0.5 if raw_delta > 0.0 else -0.5
            child_quality = float(max(0.0, min(1.0, parent_quality + direction)))
    return float(max(-1.0, min(1.0, child_quality - parent_quality)))


def _offspring_observations(
    previous_cards: list[dict[str, Any]],
    *,
    lower_is_better: bool,
    best_hit_epsilon: float = 0.0,
) -> list[dict[str, Any]]:
    cards_by_node_id = {
        str(card.get("node_id")): card
        for card in previous_cards
        if card.get("node_id") is not None
    }
    observations: list[dict[str, Any]] = []
    incumbent_fitness: float | None = None
    best_hit_epsilon = max(0.0, float(best_hit_epsilon))
    for card in previous_cards:
        child_fitness = _finite_float(card.get("fitness"))
        valid = not _card_indicates_failure(card) and child_fitness is not None
        trace = card.get("parent_selection_trace")
        if isinstance(trace, dict):
            trace_candidates = [
                candidate
                for candidate in list(trace.get("candidates") or [])
                if isinstance(candidate, dict)
            ]
            candidates_by_id = {
                str(candidate.get("node_id")): candidate
                for candidate in trace_candidates
                if candidate.get("node_id") is not None
            }
            parent_node_ids = [
                str(node_id)
                for node_id in (
                    list(card.get("parent_node_ids") or [])
                    or list(trace.get("selected_node_ids") or [])
                )
            ]
            operator = str(
                card.get("operator") or trace.get("operator") or "unknown"
            ).lower()
            best_hit = (
                None
                if incumbent_fitness is None
                else bool(
                    valid
                    and child_fitness is not None
                    and (
                        child_fitness < incumbent_fitness - best_hit_epsilon
                        if lower_is_better
                        else child_fitness > incumbent_fitness + best_hit_epsilon
                    )
                )
            )
            cost_seconds = _finite_float(card.get("model_plus_sandbox_time_used"))
            if cost_seconds is None:
                model_time = _finite_float(card.get("model_time_used"))
                sandbox_time = _finite_float(card.get("sandbox_time_used"))
                if model_time is not None or sandbox_time is not None:
                    cost_seconds = float((model_time or 0.0) + (sandbox_time or 0.0))
            for parent_node_id in parent_node_ids:
                candidate = candidates_by_id.get(parent_node_id)
                if candidate is None:
                    continue
                parent_card = cards_by_node_id.get(parent_node_id, {})
                family = str(
                    parent_card.get("method_family_auto")
                    or candidate.get("method_family_auto")
                    or "unknown"
                )
                gain = (
                    _offspring_gain(
                        card,
                        candidate,
                        trace_candidates,
                        lower_is_better=lower_is_better,
                    )
                    if valid
                    else None
                )
                observations.append(
                    {
                        "operator": operator,
                        "parent_node_id": parent_node_id,
                        "family": family,
                        "valid": valid,
                        "gain": gain,
                        "best_hit": best_hit,
                        "cost_seconds": cost_seconds,
                    }
                )

        if (
            valid
            and child_fitness is not None
            and (
                incumbent_fitness is None
                or (
                    child_fitness < incumbent_fitness
                    if lower_is_better
                    else child_fitness > incumbent_fitness
                )
            )
        ):
            incumbent_fitness = child_fitness
    return observations


def _offspring_posteriors(
    node_ids: list[str],
    families: list[str],
    *,
    operator: str,
    previous_cards: list[dict[str, Any]],
    lower_is_better: bool,
    config: dict[str, Any] | None,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    normalized_config = offspring_history_config(config)
    global_stats_by_operator: dict[str, OffspringOutcomeStats] = {}
    family_stats_by_key: dict[tuple[str, str], OffspringOutcomeStats] = {}
    node_stats_by_key: dict[tuple[str, str], OffspringOutcomeStats] = {}
    for observation in _offspring_observations(
        previous_cards,
        lower_is_better=lower_is_better,
        best_hit_epsilon=normalized_config["best_hit_epsilon"],
    ):
        observed_operator = str(observation["operator"])
        family = str(observation["family"])
        parent_node_id = str(observation["parent_node_id"])
        global_stats = global_stats_by_operator.setdefault(
            observed_operator,
            OffspringOutcomeStats(),
        )
        family_stats = family_stats_by_key.setdefault(
            (family, observed_operator),
            OffspringOutcomeStats(),
        )
        node_stats = node_stats_by_key.setdefault(
            (parent_node_id, observed_operator),
            OffspringOutcomeStats(),
        )
        for stats in (global_stats, family_stats, node_stats):
            stats.observe(
                valid=bool(observation["valid"]),
                gain=_finite_float(observation["gain"]),
                best_hit=observation["best_hit"],
                cost_seconds=_finite_float(observation["cost_seconds"]),
            )

    operator = str(operator or "unknown").lower()
    global_stats = global_stats_by_operator.get(operator, OffspringOutcomeStats())
    task_strength = normalized_config["task_prior_strength"]
    global_mean_gain = (
        global_stats.gain_sum
        + task_strength * normalized_config["default_mean_gain"]
    ) / max(1e-12, global_stats.gain_count + task_strength)
    global_valid_rate = (
        global_stats.valid_count
        + task_strength * normalized_config["default_valid_rate"]
    ) / max(1e-12, global_stats.attempts + task_strength)
    global_best_hit_rate = (
        global_stats.best_hit_count
        + task_strength * normalized_config["default_best_hit_rate"]
    ) / max(1e-12, global_stats.best_hit_attempts + task_strength)
    global_expected_cost = (
        global_stats.cost_sum
        + task_strength * normalized_config["default_cost_seconds"]
    ) / max(1e-12, global_stats.cost_count + task_strength)

    posteriors: list[dict[str, float]] = []
    global_strength = normalized_config["global_prior_strength"]
    family_strength = normalized_config["family_prior_strength"]
    for node_id, family in zip(node_ids, families):
        family_stats = family_stats_by_key.get(
            (family, operator),
            OffspringOutcomeStats(),
        )
        node_stats = node_stats_by_key.get(
            (node_id, operator),
            OffspringOutcomeStats(),
        )
        family_mean_gain = (
            family_stats.gain_sum + global_strength * global_mean_gain
        ) / max(1e-12, family_stats.gain_count + global_strength)
        family_valid_rate = (
            family_stats.valid_count + global_strength * global_valid_rate
        ) / max(1e-12, family_stats.attempts + global_strength)
        family_best_hit_rate = (
            family_stats.best_hit_count + global_strength * global_best_hit_rate
        ) / max(1e-12, family_stats.best_hit_attempts + global_strength)
        family_expected_cost = (
            family_stats.cost_sum + global_strength * global_expected_cost
        ) / max(1e-12, family_stats.cost_count + global_strength)
        node_mean_gain = (
            node_stats.gain_sum + family_strength * family_mean_gain
        ) / max(1e-12, node_stats.gain_count + family_strength)
        node_valid_rate = (
            node_stats.valid_count + family_strength * family_valid_rate
        ) / max(1e-12, node_stats.attempts + family_strength)
        node_best_hit_rate = (
            node_stats.best_hit_count + family_strength * family_best_hit_rate
        ) / max(1e-12, node_stats.best_hit_attempts + family_strength)
        node_expected_cost = (
            node_stats.cost_sum + family_strength * family_expected_cost
        ) / max(1e-12, node_stats.cost_count + family_strength)
        recent_gains = node_stats.recent_gains[
            -int(normalized_config["recent_lineage_window"]) :
        ]
        recency_weights = range(1, len(recent_gains) + 1)
        recent_lineage_gain = (
            sum(weight * gain for weight, gain in zip(recency_weights, recent_gains))
            / sum(recency_weights)
            if recent_gains
            else normalized_config["default_mean_gain"]
        )
        uncertainty = math.sqrt(
            math.log1p(max(1.0, global_stats.attempts))
            / max(1e-12, node_stats.attempts + family_strength)
        )
        posteriors.append(
            {
                "mean_gain": float(max(-1.0, min(1.0, node_mean_gain))),
                "valid_rate": float(max(0.0, min(1.0, node_valid_rate))),
                "best_hit_rate": float(max(0.0, min(1.0, node_best_hit_rate))),
                "uncertainty": float(uncertainty),
                "node_attempts": float(node_stats.attempts),
                "family_attempts": float(family_stats.attempts),
                "global_attempts": float(global_stats.attempts),
                "node_best_hits": float(node_stats.best_hit_count),
                "node_best_hit_attempts": float(node_stats.best_hit_attempts),
                "node_cost_count": float(node_stats.cost_count),
                "node_failure_streak": float(node_stats.failure_streak),
                "recent_lineage_gain": float(
                    max(-1.0, min(1.0, recent_lineage_gain))
                ),
                "expected_cost_seconds": float(max(0.0, node_expected_cost)),
                "family_best_hits": float(family_stats.best_hit_count),
                "family_best_hit_attempts": float(family_stats.best_hit_attempts),
                "family_cost_count": float(family_stats.cost_count),
                "global_best_hits": float(global_stats.best_hit_count),
                "global_best_hit_attempts": float(global_stats.best_hit_attempts),
                "global_cost_count": float(global_stats.cost_count),
                "family_mean_gain": float(max(-1.0, min(1.0, family_mean_gain))),
                "global_mean_gain": float(max(-1.0, min(1.0, global_mean_gain))),
                "family_best_hit_rate": float(
                    max(0.0, min(1.0, family_best_hit_rate))
                ),
                "global_best_hit_rate": float(
                    max(0.0, min(1.0, global_best_hit_rate))
                ),
                "family_expected_cost_seconds": float(
                    max(0.0, family_expected_cost)
                ),
                "global_expected_cost_seconds": float(
                    max(0.0, global_expected_cost)
                ),
            }
        )
    return posteriors, normalized_config


def _normalize_values(
    values: list[float | None],
    lower_is_better: bool,
    *,
    mode: str = "minmax",
    hybrid_minmax_weight: float = 0.5,
) -> list[float]:
    mode = _normalization_mode(mode)
    minmax_values = _normalize_minmax_values(values, lower_is_better)
    if mode == "minmax":
        return minmax_values

    rank_values = _normalize_rank_values(values, lower_is_better)
    if mode == "rank":
        return rank_values

    weight = _hybrid_minmax_weight(hybrid_minmax_weight)
    return [
        float(weight * minmax_value + (1.0 - weight) * rank_value)
        for minmax_value, rank_value in zip(minmax_values, rank_values)
    ]


def _normalize_positive_deltas(
    positive_deltas: list[float],
    *,
    mode: str = "minmax",
    hybrid_minmax_weight: float = 0.5,
) -> list[float]:
    max_positive_delta = max([delta for delta in positive_deltas if delta > 0.0] or [0.0])
    minmax_values = [
        float(delta / max_positive_delta) if max_positive_delta > 0.0 and delta > 0.0 else 0.0
        for delta in positive_deltas
    ]
    mode = _normalization_mode(mode)
    if mode == "minmax":
        return minmax_values

    rank_values = _normalize_rank_values(positive_deltas, lower_is_better=False)
    rank_values = [
        float(rank_value) if delta > 0.0 else 0.0
        for rank_value, delta in zip(rank_values, positive_deltas)
    ]
    if mode == "rank":
        return rank_values

    weight = _hybrid_minmax_weight(hybrid_minmax_weight)
    return [
        float(weight * minmax_value + (1.0 - weight) * rank_value)
        for minmax_value, rank_value in zip(minmax_values, rank_values)
    ]


def _positive_delta(child_score: float | None, parent_score: float | None, lower_is_better: bool) -> float | None:
    if child_score is None or parent_score is None:
        return None
    delta = parent_score - child_score if lower_is_better else child_score - parent_score
    return float(delta)


def _parent_steps(node: Any) -> list[int | str]:
    parent_ids = []
    for parent in list(getattr(node, "parents", None) or []):
        parent_step = getattr(parent, "step", None)
        if parent_step is not None:
            step = int(parent_step)
            if step > 0:
                parent_ids.append(step - 1)
        else:
            parent_ids.append(str(getattr(parent, "id", "")))
    return parent_ids


def _status_is_failure(status: str) -> bool:
    return str(status or "").strip().lower() in FAILED_STATUSES


def _compact_text(value: Any, max_chars: int = 240) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _format_value(value: Any) -> str:
    numeric = _finite_float(value)
    if numeric is not None:
        return f"{numeric:.6g}"
    if value is None:
        return "n/a"
    return str(value)


def _format_list(values: Iterable[Any], *, empty: str = "none") -> str:
    items = [str(value) for value in values if str(value)]
    return ", ".join(items) if items else empty


def extract_imports(code: str) -> list[str]:
    imports: set[str] = set()
    try:
        tree = ast.parse(code or "")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".", 1)[0])
    except SyntaxError:
        for match in re.finditer(r"^\s*(?:import|from)\s+([A-Za-z_][\w]*)", code or "", flags=re.MULTILINE):
            imports.add(match.group(1))
    return sorted(imports)


def detect_method_family(code: str, imports: Iterable[str] | None = None) -> str:
    imports_set = {item.lower() for item in (imports or [])}
    text = (code or "").lower()
    families: list[str] = []

    def add(name: str) -> None:
        if name not in families:
            families.append(name)

    if any(token in text for token in ["votingclassifier", "votingregressor", "stacking", "blend", "ensemble"]):
        add("ensemble")
    if "catboost" in imports_set or "catboost" in text:
        add("catboost")
    if "lightgbm" in imports_set or re.search(r"\blgbm?\b", text) or "lightgbm" in text:
        add("lightgbm")
    if "xgboost" in imports_set or re.search(r"\bxgb\b", text) or "xgboost" in text:
        add("xgboost")
    if any(name in imports_set for name in ["transformers", "datasets", "tokenizers", "sentence_transformers"]):
        add("transformers")
    if any(name in imports_set for name in ["torch", "tensorflow", "keras"]) or any(
        token in text for token in ["neuralnetwork", "nn.module", "sequential("]
    ):
        add("neural_net")
    if any(name in imports_set for name in ["cv2", "torchvision", "timm", "albumentations", "PIL".lower()]):
        add("cv")
    if any(name in imports_set for name in ["nltk", "spacy", "sentencepiece", "textblob"]):
        add("nlp")
    if "sklearn" in imports_set and not families:
        add("sklearn")

    return "+".join(families) if families else "unknown"


def detect_error_signature(
    status: str | None,
    status_code: int | None,
    raw_run_log: str,
    clear_run_log: str,
) -> str | None:
    return extract_failure_evidence(status, status_code, raw_run_log, clear_run_log)["signature"]


def _clean_failure_log(value: Any) -> str:
    text = str(value or "").replace("\\n", "\n")
    # The sandbox repeats this harmless wrapper even after a terminal error.
    # It must not turn every code failure into a no_change_timeout diagnosis.
    text = re.sub(r"\[HB\].*?\[/?HB\]", "", text, flags=re.DOTALL)
    lines = [
        line for line in text.splitlines()
        if "this is heart beat to avoid no_change_timeout" not in line.lower()
    ]
    return "\n".join(lines).strip()


_TERMINAL_EXCEPTION = re.compile(
    r"(?m)^\s*(?P<type>(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception|Timeout|TimeoutExpired)"
    r"|SystemExit|KeyboardInterrupt)(?::[^\n]*)?$"
)


def _terminal_failure(text: str) -> tuple[str, str, str]:
    exceptions = list(_TERMINAL_EXCEPTION.finditer(text))
    if not exceptions:
        return "", "", ""
    terminal = exceptions[-1]
    # Keep the function/file, not line numbers or temporary run roots. This
    # distinguishes the same exception during fit versus prediction.
    frames = re.findall(r'File "([^"]+)", line \d+, in ([^\n]+)', text[:terminal.start()])
    context = f"{Path(frames[-1][0]).name}:{frames[-1][1].strip()}" if frames else ""
    return terminal.group(0).strip(), terminal.group("type").split(".")[-1], context


def _failure_class(status: str, code: int | None, message: str, exception: str, context: str) -> str:
    text = message.lower()
    if status in {"scoring_failed", "submission_missing"}:
        return status
    if status in {"sandbox_error", "service_error"} or (code is not None and code >= 500):
        return "sandbox_error"
    network_context = any(token in (text + " " + context.lower()) for token in (
        "download", "http://", "https://", "httpsconnectionpool", "httpconnectionpool",
        "urllib", "requests", "huggingface", "urlopen", "connection refused", "connection reset",
        "name resolution", "network is unreachable",
    ))
    timeout = bool(re.search(r"\b(?:timeout|timed? out)\b", text))
    if status in {"network_error", "download_error"} or exception in {
        "ConnectionError", "ConnectionRefusedError", "ConnectionResetError", "HTTPError", "URLError",
        "ReadTimeout", "ReadTimeoutError", "ConnectTimeout", "ConnectTimeoutError", "ProxyError", "SSLError",
    } or (network_context and (timeout or exception in {"OSError", "RuntimeError", "TimeoutError", "TimeoutExpired"})):
        return "network_error"
    if status in {"out_of_memory", "oom"} or exception.endswith("MemoryError"):
        return "out_of_memory"
    if status in {"timeout", "execution_timeout", "training_timeout"} or exception in {"TimeoutError", "TimeoutExpired"}:
        return "timeout"
    if "submission.csv" in text and any(token in text for token in ("missing", "not found", "no such file")):
        return "submission_missing"
    if any(token in text for token in ("column", "columns")) and any(
        token in text for token in ("mismatch", "missing", "extra", "wrong")
    ):
        return "column_mismatch"
    exception_signatures = {
        "NameError": "name_error", "UnboundLocalError": "name_error",
        "ValueError": "value_error", "TypeError": "type_error", "KeyError": "key_error",
        "IndexError": "index_error", "AttributeError": "attribute_error",
        "ImportError": "import_error", "ModuleNotFoundError": "import_error",
        "FileNotFoundError": "file_not_found", "ParserError": "parser_error",
        "SyntaxError": "syntax_error", "IndentationError": "syntax_error",
        "AssertionError": "assertion_error", "PermissionError": "permission_error",
    }
    if exception in exception_signatures:
        return exception_signatures[exception]
    if status in set(exception_signatures.values()):
        return status
    if any(token in text for token in ("out of memory", "cuda oom", "cannot allocate memory")):
        return "out_of_memory"
    if timeout:
        return "timeout"
    if "no module named" in text:
        return "import_error"
    if any(token in text for token in ("score parser", "metric parse", "scoring failed")):
        return "metric_parse_failed"
    if exception:
        return "runtime_error"
    if code is not None and code >= 400:
        return "sandbox_error"
    return "unknown_failure"


def extract_failure_evidence(
    status: str | None,
    status_code: int | None,
    raw_run_log: str,
    clear_run_log: str,
) -> dict[str, Any]:
    """Parse one terminal outcome for memory, history and Debug gating.

    Transport success is not execution success. Unknown failures remain
    explicit, but never get a fingerprint suitable for repeated-error stops.
    """
    if _status_indicates_success(status, status_code):
        return {"signature": None, "message": "", "fingerprint": None, "is_resource_failure": False}

    raw = _clean_failure_log(raw_run_log)
    clear = _clean_failure_log(clear_run_log)
    normalized_status = _normalized_status(status)
    message, exception, context = _terminal_failure(clear)
    precise_outcome = normalized_status in {
        "timeout", "execution_timeout", "training_timeout", "scoring_failed", "submission_missing",
        "sandbox_error", "service_error", "out_of_memory", "oom",
    }
    if not exception and not (clear and precise_outcome):
        message, exception, context = _terminal_failure(raw)
    if not message:
        # Prefer the concise terminal feedback over verbose execution output.
        message = (clear or raw)[-2000:].strip()
    signature = _failure_class(normalized_status, _coerce_status_code(status_code), message, exception, context)

    fingerprint = None
    if message and signature != "unknown_failure" and not (exception and ":" not in message):
        normalized = re.sub(r"0x[0-9a-fA-F]+", "<address>", message)
        normalized = re.sub(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b", "<request-id>", normalized)
        normalized = re.sub(r"/(?:tmp|private/tmp)/(?:run|job|tmp)[\w.\-]+", "<run-path>", normalized)
        normalized = re.sub(r"(?:/[\w.\-]+)+/([\w.\-]+)", r"<path>/\1", normalized)
        normalized = re.sub(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b", "<time>", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        # Preserve identifiers, numeric shape/class facts and execution phase.
        digest = hashlib.sha256(f"{signature}|{context}|{normalized}".encode("utf-8")).hexdigest()[:16]
        fingerprint = f"{signature}:{digest}"
    return {
        "signature": signature,
        "message": _compact_text(message, 1000),
        "fingerprint": fingerprint,
        "is_resource_failure": signature in {"timeout", "out_of_memory"},
    }


def _coerce_status_code(status_code: Any) -> int | None:
    if status_code is None:
        return None
    try:
        return int(status_code)
    except (TypeError, ValueError):
        return None


def _normalized_status(status: str | None) -> str:
    return str(status or "").strip().lower()


def _status_indicates_success(status: str | None, status_code: Any) -> bool:
    normalized_status = _normalized_status(status)
    code = _coerce_status_code(status_code)
    return normalized_status in SUCCESS_STATUSES and (code is None or code < 400)


def _card_indicates_failure(card: dict[str, Any]) -> bool:
    if bool(card.get("is_buggy", False)):
        return True

    if _status_is_failure(card.get("status")):
        return True

    code = _coerce_status_code(card.get("status_code"))
    return code is not None and code >= 400


def _family_count_before(method_family: str, previous_cards: list[dict[str, Any]], node_id: str | None = None) -> int:
    count = 0
    for card in previous_cards:
        if node_id and str(card.get("node_id")) == str(node_id):
            continue
        if str(card.get("method_family_auto") or "unknown") == method_family:
            count += 1
    return count


def build_experience_card(
    *,
    node: Any,
    step_index: int,
    generation_id: int,
    lower_is_better: bool,
    previous_cards: list[dict[str, Any]],
    step_stat: dict[str, Any],
    usage: dict[str, Any] | None = None,
    clear_run_log: str = "",
    raw_run_log: str = "",
) -> dict[str, Any]:
    usage = dict(usage or {})
    code = str(getattr(node, "code", "") or "")
    imports = extract_imports(code)
    method_family = detect_method_family(code, imports)
    node_id = str(getattr(node, "id", ""))
    family_count_before = _family_count_before(method_family, previous_cards, node_id=node_id)
    novelty_score = 1.0 / math.sqrt(1.0 + family_count_before)

    fitness = _metric_value(node)
    parent_scores = [_metric_value(parent) for parent in list(getattr(node, "parents", None) or [])]
    finite_parent_scores = [score for score in parent_scores if score is not None]
    if finite_parent_scores:
        parent_score = min(finite_parent_scores) if lower_is_better else max(finite_parent_scores)
    else:
        parent_score = None
    delta_vs_parent = _positive_delta(fitness, parent_score, lower_is_better)

    status = str(step_stat.get("status") or "")
    status_code = step_stat.get("status_code")
    card = {
        "schema_version": 1,
        "node_id": node_id,
        "step_id": int(step_index),
        "operator": str(step_stat.get("operator") or step_stat.get("mode") or ""),
        "parents": _parent_steps(node),
        "parent_node_ids": [str(getattr(parent, "id", "")) for parent in list(getattr(node, "parents", None) or [])],
        "generation_id": int(generation_id),
        "score": step_stat.get("score"),
        "fitness": fitness,
        "reward": step_stat.get("reward"),
        "status": status,
        "status_code": status_code,
        "is_buggy": bool(getattr(node, "is_buggy", False)),
        "sandbox_time_used": step_stat.get("sandbox_time_used"),
        "model_time_used": step_stat.get("model_time_used"),
        "model_plus_sandbox_time_used": step_stat.get("model_plus_sandbox_time_used"),
        "cost": float(usage.get("cost") or step_stat.get("cost") or 0.0),
        "prompt_tokens": int(usage.get("prompt_tokens") or step_stat.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or step_stat.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or step_stat.get("total_tokens") or 0),
        "imports": imports,
        "method_family_auto": method_family,
        "family_count_before": family_count_before,
        "is_new_direction": family_count_before == 0,
        "novelty_score": novelty_score,
        "delta_vs_parent": delta_vs_parent,
        "error_signature": detect_error_signature(status, status_code, raw_run_log, clear_run_log),
        "debug_gate": _metric_info(node).get("debug_gate"),
        "rank": None,
        "current_best": None,
        "selection_utility": None,
        "plan": str(getattr(node, "plan", "") or ""),
        "analysis": str(getattr(node, "analysis", "") or ""),
    }
    rich_summary = getattr(node, "rich_summary", None)
    if isinstance(rich_summary, dict):
        card["rich_summary"] = rich_summary
    return card


def build_strategy_board(cards: list[dict[str, Any]], lower_is_better: bool) -> dict[str, Any]:
    cards = list(cards)
    valid_cards = [
        card
        for card in cards
        if _finite_float(card.get("fitness")) is not None and not bool(card.get("is_buggy", False))
    ]
    sorted_valid_cards = sorted(
        valid_cards,
        key=lambda card: _finite_float(card.get("fitness")),
        reverse=not lower_is_better,
    )
    best_card = sorted_valid_cards[0] if sorted_valid_cards else None

    method_family_stats: dict[str, dict[str, Any]] = {}
    status_count: dict[str, int] = {}
    operator_counts: dict[str, int] = {}
    repeated_errors: dict[str, int] = {}
    score_history: list[dict[str, Any]] = []
    parent_graph: dict[str, list[Any]] = {}
    deltas: list[float] = []
    family_seen: dict[str, int] = {}
    novelty_by_node: dict[str, float] = {}

    for card in cards:
        family = str(card.get("method_family_auto") or "unknown")
        node_id = str(card.get("node_id") or "")
        novelty_by_node[node_id] = 1.0 / math.sqrt(1.0 + family_seen.get(family, 0))
        family_seen[family] = family_seen.get(family, 0) + 1

        status = str(card.get("status") or "unknown")
        operator = str(card.get("operator") or "unknown")
        status_count[status] = status_count.get(status, 0) + 1
        operator_counts[operator] = operator_counts.get(operator, 0) + 1
        parent_graph[node_id] = list(card.get("parents") or [])

        error_signature = card.get("error_signature")
        if error_signature and _card_indicates_failure(card):
            repeated_errors[str(error_signature)] = repeated_errors.get(str(error_signature), 0) + 1

        score_history.append(
            {
                "step_id": card.get("step_id"),
                "node_id": node_id,
                "score": card.get("score"),
                "fitness": card.get("fitness"),
            }
        )

        delta = _finite_float(card.get("delta_vs_parent"))
        if delta is not None:
            deltas.append(delta)

        stats = method_family_stats.setdefault(
            family,
            {
                "count": 0,
                "valid_count": 0,
                "fail_count": 0,
                "best": None,
                "best_node": None,
                "fail_rate": 0.0,
            },
        )
        stats["count"] += 1
        fitness = _finite_float(card.get("fitness"))
        failed = bool(card.get("is_buggy")) or _status_is_failure(status) or fitness is None
        if failed:
            stats["fail_count"] += 1
        else:
            stats["valid_count"] += 1
            previous_best = _finite_float(stats.get("best"))
            is_better = previous_best is None or (fitness < previous_best if lower_is_better else fitness > previous_best)
            if is_better:
                stats["best"] = fitness
                stats["best_node"] = node_id

    for stats in method_family_stats.values():
        count = int(stats["count"])
        stats["fail_rate"] = float(stats["fail_count"]) / count if count else 0.0

    rank_by_node = {
        str(card.get("node_id")): rank for rank, card in enumerate(sorted_valid_cards, start=1)
    }
    family_best_nodes = {
        family: stats.get("best_node") for family, stats in method_family_stats.items() if stats.get("best_node")
    }
    underexplored_families = sorted(
        [
            family
            for family, stats in method_family_stats.items()
            if family != "unknown" and int(stats["count"]) <= 2 and float(stats["fail_rate"]) < 1.0
        ]
    )
    sandbox_times = [_finite_float(card.get("sandbox_time_used")) for card in cards]
    model_times = [_finite_float(card.get("model_time_used")) for card in cards]
    sandbox_times = [value for value in sandbox_times if value is not None]
    model_times = [value for value in model_times if value is not None]

    return {
        "schema_version": 1,
        "num_nodes": len(cards),
        "best_node": best_card.get("node_id") if best_card else None,
        "best_score": best_card.get("fitness") if best_card else None,
        "current_best_family": best_card.get("method_family_auto") if best_card else None,
        "method_family_stats": method_family_stats,
        "underexplored_families": underexplored_families,
        "repeated_errors": repeated_errors,
        "novelty_by_node": novelty_by_node,
        "rank_by_node": rank_by_node,
        "current_best_by_node": {
            str(card.get("node_id")): bool(best_card and card.get("node_id") == best_card.get("node_id"))
            for card in cards
        },
        "family_best_nodes": family_best_nodes,
        "recent_delta_trend": sum(deltas[-5:]) / len(deltas[-5:]) if deltas else None,
        "status_count": status_count,
        "operator_counts": operator_counts,
        "parent_graph": parent_graph,
        "score_history": score_history,
        "runtime_stats": {
            "sandbox_total": sum(sandbox_times),
            "sandbox_avg": sum(sandbox_times) / len(sandbox_times) if sandbox_times else 0.0,
            "model_total": sum(model_times),
            "model_avg": sum(model_times) / len(model_times) if model_times else 0.0,
        },
        "parent_selection_weights": [
            card.get("parent_selection_trace")
            for card in cards
            if card.get("parent_selection_trace") is not None
        ],
    }


def _node_card(node: Any) -> dict[str, Any] | None:
    card = getattr(node, "experience_card", None)
    if isinstance(card, dict):
        return card
    return None


def _has_memory_evidence(node: Any) -> bool:
    """Exclude empty initialization sentinels, not unscored/legacy attempts."""
    card = _node_card(node) or {}
    if (
        str(getattr(node, "code", "") or "").strip()
        or MEMORY_GENERATION_OPERATORS.intersection(getattr(node, "operators_used", None) or [])
        or card.get("operator") in MEMORY_GENERATION_OPERATORS
    ):
        return True

    info = _metric_info(node)
    output = getattr(node, "term_out", "") or "".join(getattr(node, "_term_out", None) or [])
    # absorb_exec_result(None) initializes the root with runtime=exit_code=0
    # and whitespace output. Those defaults (or HTTP 200) are not execution
    # evidence. A real zero score or an explicit task outcome still qualifies.
    return any(
        (
            _metric_value(node) is not None,
            _finite_float(card.get("fitness")) is not None,
            _normalized_status(info.get("status")) in SUCCESS_STATUSES | FAILED_STATUSES,
            _normalized_status(card.get("status")) in SUCCESS_STATUSES | FAILED_STATUSES,
            (_finite_float(getattr(node, "exec_time", None)) or 0.0) > 0.0,
            getattr(node, "exit_code", None) not in (None, 0),
            bool(output.strip()),
            bool(str(info.get("raw_run_log") or info.get("clear_run_log") or "").strip()),
        )
    )


def _collect_attached_cards(
    journal: Any | None,
    nodes: Iterable[Any] | None = None,
) -> list[dict[str, Any]]:
    cards_by_id: dict[str, dict[str, Any]] = {}
    for node in list(getattr(journal, "nodes", []) or []) + list(nodes or []):
        if not _has_memory_evidence(node):
            continue
        card = _node_card(node)
        if not card:
            continue
        node_id = str(card.get("node_id") or getattr(node, "id", ""))
        if node_id:
            cards_by_id[node_id] = card
    return list(cards_by_id.values())


def _node_id(node: Any) -> str:
    return str(getattr(node, "id", "") or "")


def _dedupe_nodes(nodes: Iterable[Any]) -> list[Any]:
    seen: set[str] = set()
    deduped = []
    for node in nodes:
        node_id = _node_id(node)
        if not node_id or node_id in seen:
            continue
        seen.add(node_id)
        deduped.append(node)
    return deduped


def _journal_nodes(journal: Any | None, extra_nodes: Iterable[Any] | None = None) -> list[Any]:
    return _dedupe_nodes(
        node
        for node in list(getattr(journal, "nodes", []) or []) + list(extra_nodes or [])
        if _has_memory_evidence(node)
    )


def _rank_nodes_by_utility(
    nodes: list[Any],
    *,
    lower_is_better: bool,
    cards: list[dict[str, Any]],
    weights: dict[str, float] | None = None,
) -> list[Any]:
    if not nodes:
        return []
    utilities = compute_parent_utilities(
        nodes,
        lower_is_better=lower_is_better,
        previous_cards=cards,
        weights=weights,
    )
    utility_by_id = {str(item.get("node_id")): float(item.get("utility") or 0.0) for item in utilities}
    return sorted(nodes, key=lambda node: utility_by_id.get(_node_id(node), 0.0), reverse=True)


def _recent_ancestors(node: Any, max_depth: int) -> list[Any]:
    if max_depth <= 0:
        return []

    ancestors: list[Any] = []
    frontier = list(getattr(node, "parents", None) or [])
    seen: set[str] = {_node_id(node)}
    while frontier and len(ancestors) < max_depth:
        parent = frontier.pop(0)
        parent_id = _node_id(parent)
        if not parent_id or parent_id in seen:
            continue
        seen.add(parent_id)
        # Traverse through sentinels, but never let them consume ancestry slots.
        if _has_memory_evidence(parent):
            ancestors.append(parent)
        frontier.extend(list(getattr(parent, "parents", None) or []))
    return ancestors


def _horizontal_siblings(
    node: Any,
    journal: Any | None,
    *,
    lower_is_better: bool,
    cards: list[dict[str, Any]],
    max_siblings: int,
    sibling_rank_weights: dict[str, float] | None = None,
) -> list[Any]:
    if max_siblings <= 0:
        return []
    parent_ids = {
        _node_id(parent)
        for parent in list(getattr(node, "parents", None) or [])
        if _node_id(parent)
    }
    if not parent_ids:
        return []

    node_id = _node_id(node)
    siblings = []
    for candidate in _journal_nodes(journal):
        candidate_id = _node_id(candidate)
        if not candidate_id or candidate_id == node_id:
            continue
        candidate_parent_ids = {
            _node_id(parent)
            for parent in list(getattr(candidate, "parents", None) or [])
            if _node_id(parent)
        }
        if parent_ids.intersection(candidate_parent_ids):
            siblings.append(candidate)

    return _rank_nodes_by_utility(
        _dedupe_nodes(siblings),
        lower_is_better=lower_is_better,
        cards=cards,
        weights=sibling_rank_weights,
    )[:max_siblings]


def collect_operator_memory_nodes(
    operator: str,
    parent_nodes: list[Any],
    *,
    journal: Any | None,
    lower_is_better: bool,
    current_node: Any | None = None,
    ancestor_k: int | None = None,
    sibling_k: int | None = None,
    sibling_rank_weights: dict[str, float] | None = None,
    max_related_cards: int = 8,
) -> dict[str, list[Any]]:
    """Select the small targeted memory set used by one operator call.

    IMPROVE uses the selected parent, its recent ancestry, and top horizontal
    siblings. CROSSOVER applies the same logic to both parents with smaller
    per-parent budgets. DEBUG prioritizes previous nodes with the same error
    signature, then recent nodes.
    """
    normalized_operator = str(operator or "").lower()
    parent_nodes = _dedupe_nodes(parent_nodes)
    cards = _collect_attached_cards(journal, parent_nodes + ([current_node] if current_node is not None else []))
    sections: dict[str, list[Any]] = {
        "primary": [],
        "vertical": [],
        "horizontal": [],
        "debug_related": [],
    }

    if normalized_operator == "improve":
        if not parent_nodes:
            return sections
        parent = parent_nodes[0]
        use_ancestor_k = 3 if ancestor_k is None else max(0, int(ancestor_k))
        use_sibling_k = 3 if sibling_k is None else max(0, int(sibling_k))
        sections["primary"] = [parent]
        sections["vertical"] = _recent_ancestors(parent, use_ancestor_k)
        sections["horizontal"] = _horizontal_siblings(
            parent,
            journal,
            lower_is_better=lower_is_better,
            cards=cards,
            max_siblings=use_sibling_k,
            sibling_rank_weights=sibling_rank_weights,
        )
        return sections

    if normalized_operator == "crossover":
        use_ancestor_k = 2 if ancestor_k is None else max(0, int(ancestor_k))
        use_sibling_k = 2 if sibling_k is None else max(0, int(sibling_k))
        sections["primary"] = parent_nodes[:2]
        all_vertical: list[Any] = []
        all_horizontal: list[Any] = []
        for index, parent in enumerate(parent_nodes[:2], start=1):
            vertical = _recent_ancestors(parent, use_ancestor_k)
            horizontal = _horizontal_siblings(
                parent,
                journal,
                lower_is_better=lower_is_better,
                cards=cards,
                max_siblings=use_sibling_k,
                sibling_rank_weights=sibling_rank_weights,
            )
            sections[f"parent_{index}_vertical"] = vertical
            sections[f"parent_{index}_horizontal"] = horizontal
            all_vertical.extend(vertical)
            all_horizontal.extend(horizontal)
        sections["vertical"] = _dedupe_nodes(all_vertical)
        sections["horizontal"] = _dedupe_nodes(all_horizontal)
        return sections

    if normalized_operator == "debug":
        focus_node = current_node or (parent_nodes[0] if parent_nodes else None)
        sections["primary"] = [focus_node] if focus_node is not None else []
        signature = _current_error_signature(focus_node)
        related = []
        recent = []
        for candidate in reversed(_journal_nodes(journal)):
            if focus_node is not None and _node_id(candidate) == _node_id(focus_node):
                continue
            card = _card_for_node(candidate, cards)
            if signature and str(card.get("error_signature") or "") == signature:
                related.append(candidate)
            else:
                recent.append(candidate)
        cap = max(1, int(max_related_cards or 8))
        sections["debug_related"] = _dedupe_nodes(related + recent)[:cap]
        return sections

    return sections


def _card_for_node(node: Any, cards: list[dict[str, Any]]) -> dict[str, Any]:
    card = _node_card(node)
    if card:
        return card

    node_id = str(getattr(node, "id", ""))
    for candidate in cards:
        if str(candidate.get("node_id")) == node_id:
            return candidate

    code = str(getattr(node, "code", "") or "")
    imports = extract_imports(code)
    return {
        "node_id": node_id,
        "method_family_auto": detect_method_family(code, imports),
        "fitness": _metric_value(node),
        "status": str((getattr(getattr(node, "metric", None), "info", {}) or {}).get("status") or ""),
        "is_buggy": bool(getattr(node, "is_buggy", False)),
        "error_signature": None,
        "analysis": str(getattr(node, "analysis", "") or ""),
    }


def _rich_summary_lines(prefix: str, card: dict[str, Any]) -> list[str]:
    rich_summary = card.get("rich_summary")
    if isinstance(rich_summary, dict):
        method_overview = _compact_text(rich_summary.get("method_overview"), max_chars=420)
        parent_experience = _compact_text(
            rich_summary.get("parent_comparison_experience"),
            max_chars=420,
        )
        lines = []
        if method_overview:
            lines.append(f"- {prefix}_method_overview: {method_overview}")
        if parent_experience:
            lines.append(f"- {prefix}_parent_comparison_experience: {parent_experience}")
        if lines:
            return lines

    analysis = _compact_text(card.get("analysis"), max_chars=360)
    if analysis:
        return [f"- {prefix}_legacy_analysis: {analysis}"]
    return []


def _memory_node_lines(prefix: str, card: dict[str, Any]) -> list[str]:
    lines = [
        (
            f"- {prefix}_node_id: {card.get('node_id')} "
            f"(family={card.get('method_family_auto') or 'unknown'}, "
            f"score={_format_value(card.get('fitness'))}, "
            f"delta_vs_parent={_format_value(card.get('delta_vs_parent'))}, "
            f"runtime_seconds={_format_value(card.get('sandbox_time_used'))})"
        ),
        f"- {prefix}_rank: {_format_value(card.get('rank'))}",
        f"- {prefix}_current_best: {bool(card.get('current_best', False))}",
        f"- {prefix}_is_new_direction: {bool(card.get('is_new_direction', False))}",
    ]
    lines.extend(_rich_summary_lines(prefix, card))
    return lines


def _append_memory_node_section(
    lines: list[str],
    title: str,
    prefix: str,
    nodes: list[Any],
    cards: list[dict[str, Any]],
) -> None:
    if not nodes:
        return
    lines.extend(["", title + ":"])
    for index, node in enumerate(nodes, start=1):
        card = _card_for_node(node, cards)
        item_prefix = prefix if len(nodes) == 1 else f"{prefix}_{index}"
        lines.extend(_memory_node_lines(item_prefix, card))


def _family_stats_line(label: str, family: str, board: dict[str, Any]) -> str:
    stats = dict(board.get("method_family_stats", {}).get(family) or {})
    if not stats:
        return f"- {label}: unavailable"
    return (
        f"- {label}: count={int(stats.get('count') or 0)}, "
        f"best={_format_value(stats.get('best'))}, "
        f"fail_rate={_format_value(stats.get('fail_rate'))}, "
        f"best_node={stats.get('best_node') or 'n/a'}"
    )


def _format_repeated_errors(repeated_errors: dict[str, Any]) -> str:
    items = [
        f"{signature}={count}"
        for signature, count in sorted(repeated_errors.items(), key=lambda item: str(item[0]))
    ]
    return ", ".join(items) if items else "none"


def _current_error_signature(current_node: Any | None) -> str | None:
    if current_node is None:
        return None
    info = dict(getattr(getattr(current_node, "metric", None), "info", {}) or {})
    status_code = info.get("status_code")
    try:
        status_code = int(status_code) if status_code is not None else None
    except (TypeError, ValueError):
        status_code = None
    return detect_error_signature(
        str(info.get("status") or ""),
        status_code,
        str(info.get("raw_run_log") or ""),
        str(info.get("clear_run_log") or getattr(current_node, "term_out", "") or ""),
    )


def _build_improve_experience_memory(
    parent_nodes: list[Any],
    cards: list[dict[str, Any]],
    board: dict[str, Any],
    sections: dict[str, list[Any]],
) -> str:
    if not parent_nodes:
        return ""
    parent_card = _card_for_node(parent_nodes[0], cards)
    parent_family = str(parent_card.get("method_family_auto") or "unknown")
    lines = [
        "Targeted Memory Context for IMPROVE",
        "",
        "Use this memory as evidence about the selected parent, its recent evolution path, and nearby sibling attempts. Do not treat it as a complete history.",
    ]
    _append_memory_node_section(lines, "Selected parent memory", "parent", sections.get("primary") or parent_nodes[:1], cards)
    _append_memory_node_section(lines, "Vertical ancestor memory (recent evolution path)", "ancestor", sections.get("vertical") or [], cards)
    _append_memory_node_section(lines, "Horizontal sibling memory (nearby alternative attempts)", "sibling", sections.get("horizontal") or [], cards)
    lines.extend(
        [
            "",
            "Related board stats:",
            f"- current_best_node: {board.get('best_node') or 'n/a'}",
            f"- current_best_score: {_format_value(board.get('best_score'))}",
            f"- current_best_family: {board.get('current_best_family') or 'unknown'}",
            _family_stats_line("parent_family_stats", parent_family, board),
            f"- underexplored_families: {_format_list(board.get('underexplored_families') or [])}",
            f"- repeated_errors: {_format_repeated_errors(dict(board.get('repeated_errors') or {}))}",
            f"- recent_delta_trend: {_format_value(board.get('recent_delta_trend'))}",
        ]
    )
    return "\n".join(lines)


def _build_crossover_experience_memory(
    parent_nodes: list[Any],
    cards: list[dict[str, Any]],
    board: dict[str, Any],
    sections: dict[str, list[Any]],
) -> str:
    if len(parent_nodes) < 2:
        return ""
    card_a = _card_for_node(parent_nodes[0], cards)
    card_b = _card_for_node(parent_nodes[1], cards)
    family_a = str(card_a.get("method_family_auto") or "unknown")
    family_b = str(card_b.get("method_family_auto") or "unknown")
    if family_a != family_b:
        complementarity = "different_method_families"
        crossover_hint = f"combine {family_a} with {family_b}"
    else:
        complementarity = "same_method_family"
        crossover_hint = f"combine complementary implementation details within {family_a}"

    lines = [
        "Targeted Memory Context for CROSSOVER",
        "",
        "Use this memory to identify compatible strengths and conflicts between the two selected parent branches. Do not mechanically merge all code.",
        "",
        "Selected parent memories:",
    ]
    lines.extend(_memory_node_lines("parent_1", card_a))
    lines.extend(_memory_node_lines("parent_2", card_b))
    _append_memory_node_section(lines, "Parent 1 vertical ancestor memory", "parent_1_ancestor", sections.get("parent_1_vertical") or [], cards)
    _append_memory_node_section(lines, "Parent 1 horizontal sibling memory", "parent_1_sibling", sections.get("parent_1_horizontal") or [], cards)
    _append_memory_node_section(lines, "Parent 2 vertical ancestor memory", "parent_2_ancestor", sections.get("parent_2_vertical") or [], cards)
    _append_memory_node_section(lines, "Parent 2 horizontal sibling memory", "parent_2_sibling", sections.get("parent_2_horizontal") or [], cards)
    lines.extend(
        [
            "",
            "Complementarity:",
            f"- family_complementarity: {complementarity}",
            f"- crossover_hint: {crossover_hint}",
            _family_stats_line("parent_1_family_stats", family_a, board),
            _family_stats_line("parent_2_family_stats", family_b, board),
            f"- repeated_errors_to_avoid: {_format_repeated_errors(dict(board.get('repeated_errors') or {}))}",
        ]
    )
    return "\n".join(lines)


def _build_debug_experience_memory(
    parent_nodes: list[Any],
    cards: list[dict[str, Any]],
    board: dict[str, Any],
    current_node: Any | None,
    max_related_cards: int,
    sections: dict[str, list[Any]],
) -> str:
    current_node = current_node or (parent_nodes[0] if parent_nodes else None)
    signature = _current_error_signature(current_node)
    related_nodes = sections.get("debug_related") or []

    lines = [
        "Targeted Memory Context for DEBUG",
        "",
        "Current error:",
        f"- current_error_signature: {signature or 'unknown'}",
        f"- repeated_errors: {_format_repeated_errors(dict(board.get('repeated_errors') or {}))}",
    ]
    _append_memory_node_section(
        lines,
        "Current buggy node memory",
        "current_buggy",
        sections.get("primary") or ([current_node] if current_node is not None else []),
        cards,
    )
    if related_nodes:
        lines.append("")
        lines.append("Related previous debug/error memories:")
        for node in related_nodes[:max_related_cards]:
            card = _card_for_node(node, cards)
            lines.append(
                f"- related_error_node: {card.get('node_id')}, "
                f"operator={card.get('operator') or 'unknown'}, "
                f"family={card.get('method_family_auto') or 'unknown'}, "
                f"status={card.get('status') or 'unknown'}, "
                f"score={_format_value(card.get('fitness'))}, "
                f"delta_vs_parent={_format_value(card.get('delta_vs_parent'))}, "
                f"runtime_seconds={_format_value(card.get('sandbox_time_used'))}"
            )
            lines.extend(_rich_summary_lines("related_error", card))
    return "\n".join(lines)


def build_operator_experience_memory(
    operator: str,
    parent_nodes: list[Any],
    *,
    journal: Any | None,
    lower_is_better: bool,
    current_node: Any | None = None,
    max_related_cards: int = 3,
    ancestor_k: int | None = None,
    sibling_k: int | None = None,
    sibling_rank_weights: dict[str, float] | None = None,
) -> str:
    cards = _collect_attached_cards(journal, parent_nodes)
    if not cards and not current_node:
        return ""

    board = build_strategy_board(cards, lower_is_better=lower_is_better)
    normalized_operator = str(operator or "").lower()
    sections = collect_operator_memory_nodes(
        normalized_operator,
        parent_nodes,
        journal=journal,
        lower_is_better=lower_is_better,
        current_node=current_node,
        ancestor_k=ancestor_k,
        sibling_k=sibling_k,
        sibling_rank_weights=sibling_rank_weights,
        max_related_cards=max_related_cards,
    )
    if normalized_operator == "improve":
        return _build_improve_experience_memory(parent_nodes, cards, board, sections)
    if normalized_operator == "crossover":
        return _build_crossover_experience_memory(parent_nodes, cards, board, sections)
    if normalized_operator == "debug":
        return _build_debug_experience_memory(
            parent_nodes,
            cards,
            board,
            current_node,
            max_related_cards=max_related_cards,
            sections=sections,
        )
    return ""


def append_experience_memory(memory: str | None, experience_memory: str) -> str:
    experience_memory = str(experience_memory or "").strip()
    base_memory = str(memory or "").strip()
    if not experience_memory:
        return base_memory
    if not base_memory or base_memory == "(No memory available.)":
        return experience_memory
    return f"{base_memory}\n\n---\n\n{experience_memory}"


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def prompt_memory_enabled(cfg: Any) -> bool:
    experience_cfg = _config_get(cfg, "experience", {}) or {}
    if not bool(_config_get(experience_cfg, "enabled", False)):
        return False
    prompt_memory_cfg = _config_get(experience_cfg, "prompt_memory", {}) or {}
    return bool(_config_get(prompt_memory_cfg, "enabled", True))


def prompt_memory_max_related_cards(cfg: Any, operator: str | None = None) -> int:
    experience_cfg = _config_get(cfg, "experience", {}) or {}
    prompt_memory_cfg = _config_get(experience_cfg, "prompt_memory", {}) or {}
    if operator:
        operator_cfg = _config_get(prompt_memory_cfg, str(operator or "").lower(), {}) or {}
        value = _config_get(operator_cfg, "max_related_cards", None)
        if value is not None:
            try:
                return max(1, int(value))
            except (TypeError, ValueError):
                pass
    try:
        return max(1, int(_config_get(prompt_memory_cfg, "max_related_cards", 3)))
    except (TypeError, ValueError):
        return 3


def prompt_memory_use_base_memory(cfg: Any) -> bool:
    experience_cfg = _config_get(cfg, "experience", {}) or {}
    prompt_memory_cfg = _config_get(experience_cfg, "prompt_memory", {}) or {}
    return bool(_config_get(prompt_memory_cfg, "use_base_memory", False))


def prompt_memory_operator_k(cfg: Any, operator: str, key: str, default: int) -> int:
    experience_cfg = _config_get(cfg, "experience", {}) or {}
    prompt_memory_cfg = _config_get(experience_cfg, "prompt_memory", {}) or {}
    operator_cfg = _config_get(prompt_memory_cfg, str(operator or "").lower(), {}) or {}
    try:
        return max(0, int(_config_get(operator_cfg, key, default)))
    except (TypeError, ValueError):
        return default


def prompt_memory_sibling_rank_weights(cfg: Any) -> dict[str, float] | None:
    experience_cfg = _config_get(cfg, "experience", {}) or {}
    prompt_memory_cfg = _config_get(experience_cfg, "prompt_memory", {}) or {}
    sibling_ranking_cfg = _config_get(prompt_memory_cfg, "sibling_ranking", {}) or {}
    weights = _config_get(sibling_ranking_cfg, "weights", None)
    if weights is None:
        return None
    try:
        return {str(key): float(value) for key, value in dict(weights).items()}
    except (TypeError, ValueError):
        return None


def compute_parent_utilities(
    nodes: list[Any],
    *,
    lower_is_better: bool,
    previous_cards: list[dict[str, Any]] | None = None,
    weights: dict[str, float] | None = None,
    component_normalization: dict[str, Any] | None = None,
    offspring_history: dict[str, Any] | None = None,
    operator: str = "improve",
    temperature: float = 1.0,
) -> list[dict[str, Any]]:
    weights = {**DEFAULT_PARENT_UTILITY_WEIGHTS, **dict(weights or {})}
    component_normalization = _component_normalization_config(component_normalization)
    previous_cards = list(previous_cards or [])
    metric_scores = [_metric_value(node) for node in nodes]
    # Parent selection must follow the same self-validation metric used by the
    # journal and final node selection.  The sandbox/raw score is kept in the
    # trace for diagnostics only; using it here would leak test feedback into
    # the search controller.
    official_scores = [
        _official_score_value(node) if _has_official_score(node) else None
        for node in nodes
    ]
    selection_scores = metric_scores
    score_components = _normalize_values(
        selection_scores,
        lower_is_better,
        mode=str(component_normalization["score"]),
        hybrid_minmax_weight=float(component_normalization["hybrid_minmax_weight"]),
    )
    finite_incumbent_scores = [
        score for score in selection_scores if score is not None
    ]
    finite_incumbent_scores.extend(
        fitness
        for card in previous_cards
        if not _card_indicates_failure(card)
        and (fitness := _finite_float(card.get("fitness"))) is not None
    )
    incumbent_score = (
        min(finite_incumbent_scores)
        if lower_is_better and finite_incumbent_scores
        else max(finite_incumbent_scores)
        if finite_incumbent_scores
        else None
    )
    required_gains = [
        None
        if score is None or incumbent_score is None
        else max(
            0.0,
            score - incumbent_score if lower_is_better else incumbent_score - score,
        )
        for score in selection_scores
    ]
    required_gain_components = _normalize_values(
        required_gains,
        lower_is_better=True,
    )

    raw_deltas: list[float | None] = []
    families: list[str] = []
    candidate_family_counts: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        imports = extract_imports(str(getattr(node, "code", "") or ""))
        family = detect_method_family(str(getattr(node, "code", "") or ""), imports)
        families.append(family)
        candidate_family_counts[family] = candidate_family_counts.get(family, 0) + 1

        parent_scores = [
            _metric_value(parent)
            for parent in list(getattr(node, "parents", None) or [])
        ]
        finite_parent_scores = [score for score in parent_scores if score is not None]
        if finite_parent_scores:
            parent_score = min(finite_parent_scores) if lower_is_better else max(finite_parent_scores)
            raw_deltas.append(_positive_delta(selection_scores[idx], parent_score, lower_is_better))
        else:
            raw_deltas.append(0.0)

    positive_deltas = [max(0.0, raw_delta or 0.0) for raw_delta in raw_deltas]
    delta_components = _normalize_positive_deltas(
        positive_deltas,
        mode=str(component_normalization["delta"]),
        hybrid_minmax_weight=float(component_normalization["hybrid_minmax_weight"]),
    )
    node_ids = [str(getattr(node, "id", "")) for node in nodes]
    offspring_posteriors, normalized_offspring_config = _offspring_posteriors(
        node_ids,
        families,
        operator=operator,
        previous_cards=previous_cards,
        lower_is_better=lower_is_better,
        config=offspring_history,
    )
    expected_cost_components = _normalize_values(
        [posterior["expected_cost_seconds"] for posterior in offspring_posteriors],
        lower_is_better=True,
    )
    utilities: list[dict[str, Any]] = []
    for idx, node in enumerate(nodes):
        node_id = node_ids[idx]
        family = families[idx]
        score_component = score_components[idx]
        delta_component = delta_components[idx]
        previous_family_count = _family_count_before(family, previous_cards, node_id=node_id)
        if not previous_cards:
            previous_family_count = max(0, candidate_family_counts.get(family, 1) - 1)
        novelty_component = 1.0 / math.sqrt(1.0 + previous_family_count)
        official_score = official_scores[idx]
        official_score_missing = False
        official_score_missing_penalty = 0.0
        offspring_posterior = offspring_posteriors[idx]
        offspring_expected_quality = float(
            max(
                0.0,
                min(
                    1.0,
                    score_component
                    + normalized_offspring_config["gain_weight"]
                    * offspring_posterior["mean_gain"],
                ),
            )
        )
        offspring_history_component = float(
            max(
                0.0,
                min(
                    1.0,
                    offspring_posterior["valid_rate"] * offspring_expected_quality
                    + normalized_offspring_config["exploration_weight"]
                    * offspring_posterior["uncertainty"],
                ),
            )
        )
        best_hit_component = float(offspring_posterior["best_hit_rate"])
        required_gain_component = required_gain_components[idx]
        validity_component = float(offspring_posterior["valid_rate"])
        lineage_trend_component = float(
            max(
                0.0,
                min(1.0, 0.5 + 0.5 * offspring_posterior["recent_lineage_gain"]),
            )
        )
        attempt_saturation = float(
            offspring_posterior["node_attempts"]
            / (
                offspring_posterior["node_attempts"]
                + normalized_offspring_config["attempt_saturation_scale"]
            )
        )
        attempt_saturation_component = 1.0 - attempt_saturation
        failure_streak_component = float(
            normalized_offspring_config["failure_streak_scale"]
            / (
                offspring_posterior["node_failure_streak"]
                + normalized_offspring_config["failure_streak_scale"]
            )
        )
        expected_cost_component = expected_cost_components[idx]
        utility = (
            float(weights["score"]) * score_component
            + float(weights["delta"]) * delta_component
            + float(weights["novelty"]) * novelty_component
            + float(weights["offspring_history"]) * offspring_history_component
            + float(weights["best_hit"]) * best_hit_component
            + float(weights["required_gain"]) * required_gain_component
            + float(weights["validity"]) * validity_component
            + float(weights["lineage_trend"]) * lineage_trend_component
            + float(weights["attempt_saturation"]) * attempt_saturation_component
            + float(weights["failure_streak"]) * failure_streak_component
            + float(weights["expected_cost"]) * expected_cost_component
            - official_score_missing_penalty
        )
        utilities.append(
            {
                "node_id": node_id,
                "method_family_auto": family,
                "fitness": metric_scores[idx],
                "official_score": official_score,
                "score_source": "self_validation",
                "component_normalization": dict(component_normalization),
                "official_score_used": False,
                "official_status": _official_status(node),
                "official_score_missing": official_score_missing,
                "official_score_missing_penalty": official_score_missing_penalty,
                "score_component": score_component,
                "delta_component": delta_component,
                "novelty_component": novelty_component,
                "offspring_history_component": offspring_history_component,
                "best_hit_component": best_hit_component,
                "current_best_fitness": incumbent_score,
                "required_gain_to_best": required_gains[idx],
                "required_gain_component": required_gain_component,
                "validity_component": validity_component,
                "lineage_trend_component": lineage_trend_component,
                "attempt_saturation_component": attempt_saturation_component,
                "failure_streak_component": failure_streak_component,
                "expected_cost_component": expected_cost_component,
                "offspring_expected_quality": offspring_expected_quality,
                "offspring_posterior_gain": offspring_posterior["mean_gain"],
                "offspring_valid_rate": offspring_posterior["valid_rate"],
                "offspring_best_hit_posterior": offspring_posterior["best_hit_rate"],
                "offspring_uncertainty": offspring_posterior["uncertainty"],
                "offspring_node_attempts": offspring_posterior["node_attempts"],
                "offspring_family_attempts": offspring_posterior["family_attempts"],
                "offspring_global_attempts": offspring_posterior["global_attempts"],
                "offspring_node_best_hits": offspring_posterior["node_best_hits"],
                "offspring_node_best_hit_attempts": offspring_posterior[
                    "node_best_hit_attempts"
                ],
                "offspring_node_cost_count": offspring_posterior["node_cost_count"],
                "offspring_recent_lineage_gain": offspring_posterior[
                    "recent_lineage_gain"
                ],
                "offspring_attempt_saturation": attempt_saturation,
                "offspring_failure_streak": offspring_posterior[
                    "node_failure_streak"
                ],
                "offspring_expected_cost_seconds": offspring_posterior[
                    "expected_cost_seconds"
                ],
                "offspring_family_best_hits": offspring_posterior[
                    "family_best_hits"
                ],
                "offspring_family_best_hit_attempts": offspring_posterior[
                    "family_best_hit_attempts"
                ],
                "offspring_family_cost_count": offspring_posterior[
                    "family_cost_count"
                ],
                "offspring_global_best_hits": offspring_posterior[
                    "global_best_hits"
                ],
                "offspring_global_best_hit_attempts": offspring_posterior[
                    "global_best_hit_attempts"
                ],
                "offspring_global_cost_count": offspring_posterior[
                    "global_cost_count"
                ],
                "offspring_family_gain": offspring_posterior["family_mean_gain"],
                "offspring_global_gain": offspring_posterior["global_mean_gain"],
                "offspring_family_best_hit_rate": offspring_posterior[
                    "family_best_hit_rate"
                ],
                "offspring_global_best_hit_rate": offspring_posterior[
                    "global_best_hit_rate"
                ],
                "offspring_family_expected_cost_seconds": offspring_posterior[
                    "family_expected_cost_seconds"
                ],
                "offspring_global_expected_cost_seconds": offspring_posterior[
                    "global_expected_cost_seconds"
                ],
                "utility": utility,
                "probability": 0.0,
            }
        )

    probabilities = softmax([item["utility"] for item in utilities], temperature=temperature)
    for item, probability in zip(utilities, probabilities):
        item["probability"] = probability
    return utilities


def softmax(values: list[float], temperature: float = 1.0) -> list[float]:
    if not values:
        return []
    temperature = max(float(temperature or 1.0), 1e-8)
    finite_values = [value if math.isfinite(value) else 0.0 for value in values]
    max_value = max(finite_values)
    exp_values = [math.exp((value - max_value) / temperature) for value in finite_values]
    total = sum(exp_values)
    if total <= 0.0 or not math.isfinite(total):
        return [1.0 / len(values) for _ in values]
    return [float(value / total) for value in exp_values]


def operation_router_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = dict(config or {})
    merged = {**DEFAULT_OPERATION_ROUTER_CONFIG, **raw}
    mode = str(merged.get("mode") or "shadow").strip().lower()
    if mode not in {"shadow", "mixed"}:
        mode = "shadow"

    def bounded_float(key: str, lower: float, upper: float) -> float:
        value = _finite_float(merged.get(key))
        default = float(DEFAULT_OPERATION_ROUTER_CONFIG[key])
        return float(max(lower, min(upper, value if value is not None else default)))

    def positive_int(key: str) -> int:
        try:
            value = int(merged.get(key, DEFAULT_OPERATION_ROUTER_CONFIG[key]))
        except (TypeError, ValueError):
            value = int(DEFAULT_OPERATION_ROUTER_CONFIG[key])
        return max(1, value)

    raw_weights = {
        **DEFAULT_OPERATION_ROUTER_WEIGHTS,
        **dict(raw.get("weights") or {}),
    }
    weights = {}
    for key, default in DEFAULT_OPERATION_ROUTER_WEIGHTS.items():
        value = _finite_float(raw_weights.get(key))
        weights[key] = float(max(0.0, value if value is not None else default))

    minimum_probability = raw.get(
        "minimum_probability",
        raw.get("min_probability", DEFAULT_OPERATION_ROUTER_CONFIG["minimum_probability"]),
    )
    minimum_numeric = _finite_float(minimum_probability)

    def control_enabled(key: str, legacy_default: bool) -> bool:
        value = raw.get(key)
        if value is None:
            return legacy_default
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1", "yes", "on"}:
                return True
            if normalized in {"false", "0", "no", "off"}:
                return False
        return bool(value)

    legacy_mixed = mode == "mixed"
    return {
        "enabled": bool(merged.get("enabled", False)),
        "mode": mode,
        "mix_alpha": bounded_float("mix_alpha", 0.0, 1.0),
        "operation_control_enabled": control_enabled(
            "operation_control_enabled",
            legacy_mixed,
        ),
        "action_control_enabled": control_enabled(
            "action_control_enabled",
            legacy_mixed,
        ),
        "action_mix_alpha": bounded_float("action_mix_alpha", 0.0, 1.0),
        "minimum_probability": float(
            max(
                0.0,
                min(
                    0.5,
                    minimum_numeric
                    if minimum_numeric is not None
                    else DEFAULT_OPERATION_ROUTER_CONFIG["minimum_probability"],
                ),
            )
        ),
        "temperature": bounded_float("temperature", 1e-8, float("inf")),
        "opportunity_top_k": positive_int("opportunity_top_k"),
        "attempt_saturation_scale": bounded_float(
            "attempt_saturation_scale",
            1e-8,
            float("inf"),
        ),
        "recent_window": positive_int("recent_window"),
        "anchor_top_k": positive_int("anchor_top_k"),
        "partners_per_anchor": positive_int("partners_per_anchor"),
        "max_crossover_pairs": positive_int("max_crossover_pairs"),
        "weights": weights,
    }


def top_k_mean(values: list[float], *, k: int) -> float:
    finite_values = sorted(
        (float(value) for value in values if math.isfinite(float(value))),
        reverse=True,
    )
    if not finite_values:
        return float("-inf")
    selected = finite_values[: max(1, int(k))]
    return float(sum(selected) / len(selected))


def family_complementarity(family_a: str, family_b: str) -> float:
    tags_a = {tag for tag in str(family_a or "unknown").split("+") if tag}
    tags_b = {tag for tag in str(family_b or "unknown").split("+") if tag}
    # Missing family metadata is not evidence of complementarity.
    if "unknown" in tags_a or "unknown" in tags_b:
        return 0.0
    union = tags_a | tags_b
    return float(1.0 - len(tags_a & tags_b) / len(union)) if union else 0.0


def _operation_probabilities(
    probabilities: dict[str, float],
    eligible_operations: list[str],
) -> dict[str, float]:
    eligible = set(eligible_operations)
    normalized = {"improve": 0.0, "crossover": 0.0}
    values = {
        operation: max(0.0, float(probabilities.get(operation, 0.0)))
        for operation in normalized
        if operation in eligible
    }
    total = sum(values.values())
    if not values:
        return normalized
    if total <= 0.0:
        probability = 1.0 / len(values)
        for operation in values:
            normalized[operation] = probability
        return normalized
    for operation, value in values.items():
        normalized[operation] = float(value / total)
    return normalized


def mix_operation_probabilities(
    *,
    current_policy: dict[str, float],
    router_probabilities: dict[str, float],
    eligible_operations: list[str],
    alpha: float,
    minimum_probability: float,
) -> dict[str, float]:
    eligible = [
        operation
        for operation in ("improve", "crossover")
        if operation in set(eligible_operations)
    ]
    if len(eligible) == 1:
        return {
            "improve": 1.0 if eligible[0] == "improve" else 0.0,
            "crossover": 1.0 if eligible[0] == "crossover" else 0.0,
        }

    base = _operation_probabilities(current_policy, eligible)
    routed = _operation_probabilities(router_probabilities, eligible)
    alpha = float(max(0.0, min(1.0, alpha)))
    mixed = {
        operation: (1.0 - alpha) * base[operation] + alpha * routed[operation]
        for operation in ("improve", "crossover")
    }
    floor = float(max(0.0, min(0.5, minimum_probability)))
    crossover_probability = float(max(floor, min(1.0 - floor, mixed["crossover"])))
    return {
        "improve": 1.0 - crossover_probability,
        "crossover": crossover_probability,
    }


def _recent_operation_state(
    previous_cards: list[dict[str, Any]],
    *,
    lower_is_better: bool,
    window: int,
) -> dict[str, dict[str, Any]]:
    history: dict[str, list[dict[str, float | bool | None]]] = {
        "improve": [],
        "crossover": [],
    }
    for card in previous_cards:
        trace = card.get("parent_selection_trace")
        trace = trace if isinstance(trace, dict) else {}
        operation = str(card.get("operator") or trace.get("operator") or "").lower()
        if operation not in history:
            continue

        trace_candidates = [
            candidate
            for candidate in list(trace.get("candidates") or [])
            if isinstance(candidate, dict)
        ]
        selected_ids = {
            str(node_id)
            for node_id in (
                list(card.get("parent_node_ids") or [])
                or list(trace.get("selected_node_ids") or [])
            )
        }
        selected_candidates = [
            candidate
            for candidate in trace_candidates
            if str(candidate.get("node_id")) in selected_ids
        ]
        valid = not _card_indicates_failure(card) and _finite_float(card.get("fitness")) is not None
        gains = [
            gain
            for candidate in selected_candidates
            if (
                gain := _offspring_gain(
                    card,
                    candidate,
                    trace_candidates,
                    lower_is_better=lower_is_better,
                )
            )
            is not None
        ] if valid else []
        mean_gain = float(sum(gains) / len(gains)) if gains else None
        outcome = (
            float(max(0.0, min(1.0, 0.5 + 0.5 * mean_gain)))
            if valid and mean_gain is not None
            else (0.5 if valid else 0.0)
        )
        history[operation].append(
            {
                "valid": valid,
                "outcome": outcome,
                "gain": mean_gain,
                "cost": _finite_float(card.get("model_plus_sandbox_time_used")),
            }
        )

    state: dict[str, dict[str, Any]] = {}
    for operation in ("improve", "crossover"):
        recent = history[operation][-max(1, int(window)) :]
        costs = [float(item["cost"]) for item in recent if item["cost"] is not None]
        gains = [float(item["gain"]) for item in recent if item["gain"] is not None]
        state[operation] = {
            "attempts": len(recent),
            "recent_outcome": float(
                sum(float(item["outcome"]) for item in recent) / len(recent)
            ) if recent else 0.5,
            "recent_valid_rate": float(
                sum(bool(item["valid"]) for item in recent) / len(recent)
            ) if recent else 0.5,
            "recent_mean_gain": float(sum(gains) / len(gains)) if gains else None,
            "expected_cost_seconds": float(sum(costs) / len(costs)) if costs else None,
            "normalized_expected_cost": 0.0,
        }

    known_costs = [
        float(item["expected_cost_seconds"])
        for item in state.values()
        if item["expected_cost_seconds"] is not None
    ]
    if len(known_costs) >= 2 and max(known_costs) > min(known_costs):
        minimum = min(known_costs)
        maximum = max(known_costs)
        for item in state.values():
            cost = item["expected_cost_seconds"]
            if cost is not None:
                item["normalized_expected_cost"] = float((float(cost) - minimum) / (maximum - minimum))
    return state


def _router_action(
    candidate: dict[str, Any],
    *,
    operation: str,
    task_state: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    expected_quality = float(candidate.get("offspring_expected_quality") or 0.0)
    current_score = float(candidate.get("score_component") or 0.0)
    expected_gain = float(candidate.get("offspring_posterior_gain") or 0.0)
    validity = float(candidate.get("offspring_valid_rate") or 0.0)
    attempts = max(0.0, float(candidate.get("offspring_node_attempts") or 0.0))
    saturation = attempts / (attempts + float(config["attempt_saturation_scale"]))
    weights = config["weights"]
    logit = (
        weights["expected_quality"] * expected_quality
        + weights["current_score"] * current_score
        + weights["expected_gain"] * expected_gain
        + weights["validity"] * validity
        - weights["attempt_saturation"] * saturation
        + weights["recent_operator_outcome"] * float(task_state["recent_outcome"])
        - weights["expected_cost"] * float(task_state["normalized_expected_cost"])
    )
    return {
        "action_id": f"{operation}:{candidate['node_id']}",
        "operation": operation,
        "node_ids": [str(candidate["node_id"])],
        "method_families": [str(candidate.get("method_family_auto") or "unknown")],
        "expected_quality": expected_quality,
        "current_score": current_score,
        "expected_gain": expected_gain,
        "validity": validity,
        "attempt_saturation": float(saturation),
        "family_complementarity": 0.0,
        "recent_operator_outcome": float(task_state["recent_outcome"]),
        "normalized_expected_cost": float(task_state["normalized_expected_cost"]),
        "expected_cost_seconds": task_state["expected_cost_seconds"],
        "logit": float(logit),
        "probability": 0.0,
    }


def _crossover_pair_actions(
    marginal_actions: list[dict[str, Any]],
    *,
    task_state: dict[str, Any],
    config: dict[str, Any],
    temperature: float,
) -> list[dict[str, Any]]:
    weights = config["weights"]
    ranked_anchors = sorted(
        marginal_actions,
        key=lambda action: (-float(action["logit"]), str(action["node_ids"][0])),
    )[: int(config["anchor_top_k"])]
    proposals: dict[tuple[str, str], dict[str, Any]] = {}
    for anchor_rank, anchor in enumerate(ranked_anchors):
        partner_candidates = []
        for partner in marginal_actions:
            if partner["node_ids"][0] == anchor["node_ids"][0]:
                continue
            complementarity = family_complementarity(
                anchor["method_families"][0],
                partner["method_families"][0],
            )
            expected_quality = (float(anchor["expected_quality"]) + float(partner["expected_quality"])) / 2.0
            current_score = (float(anchor["current_score"]) + float(partner["current_score"])) / 2.0
            expected_gain = (float(anchor["expected_gain"]) + float(partner["expected_gain"])) / 2.0
            validity = (float(anchor["validity"]) + float(partner["validity"])) / 2.0
            saturation = (
                float(anchor["attempt_saturation"])
                + float(partner["attempt_saturation"])
            ) / 2.0
            logit = (
                weights["expected_quality"] * expected_quality
                + weights["current_score"] * current_score
                + weights["expected_gain"] * expected_gain
                + weights["validity"] * validity
                - weights["attempt_saturation"] * saturation
                + weights["family_complementarity"] * complementarity
                + weights["recent_operator_outcome"] * float(task_state["recent_outcome"])
                - weights["expected_cost"] * float(task_state["normalized_expected_cost"])
            )
            partner_candidates.append(
                {
                    "action_id": "crossover:"
                    + "+".join(sorted([anchor["node_ids"][0], partner["node_ids"][0]])),
                    "operation": "crossover",
                    "node_ids": [anchor["node_ids"][0], partner["node_ids"][0]],
                    "method_families": [
                        anchor["method_families"][0],
                        partner["method_families"][0],
                    ],
                    "expected_quality": float(expected_quality),
                    "current_score": float(current_score),
                    "expected_gain": float(expected_gain),
                    "validity": float(validity),
                    "attempt_saturation": float(saturation),
                    "family_complementarity": float(complementarity),
                    "recent_operator_outcome": float(task_state["recent_outcome"]),
                    "normalized_expected_cost": float(task_state["normalized_expected_cost"]),
                    "expected_cost_seconds": task_state["expected_cost_seconds"],
                    "logit": float(logit),
                    "probability": 0.0,
                    "anchor_rank": anchor_rank,
                    "partner_rank": 0,
                }
            )
        ranked_partners = sorted(
            partner_candidates,
            key=lambda action: (-float(action["logit"]), tuple(sorted(action["node_ids"]))),
        )[: int(config["partners_per_anchor"])]
        for partner_rank, action in enumerate(ranked_partners):
            action["partner_rank"] = partner_rank
            pair_key = tuple(sorted(action["node_ids"]))
            proposals.setdefault(pair_key, action)

    actions = sorted(
        proposals.values(),
        key=lambda action: (-float(action["logit"]), tuple(sorted(action["node_ids"]))),
    )[: int(config["max_crossover_pairs"])]
    probabilities = softmax([float(action["logit"]) for action in actions], temperature=temperature)
    for action, probability in zip(actions, probabilities):
        action["probability"] = probability
    return actions


def build_operation_router_trace(
    nodes: list[Any],
    *,
    lower_is_better: bool,
    previous_cards: list[dict[str, Any]],
    parent_selection_config: dict[str, Any],
    router_config: dict[str, Any],
    current_crossover_probability: float,
    base_operation: str,
    random_value: float,
    crossover_eligible: bool,
    temperature: float,
) -> dict[str, Any]:
    config = operation_router_config(router_config)
    parent_config = dict(parent_selection_config or {})
    component_normalization = dict(parent_config.get("component_normalization") or {})
    offspring_config = offspring_history_config(dict(parent_config.get("offspring_history") or {}))
    task_state = _recent_operation_state(
        previous_cards,
        lower_is_better=lower_is_better,
        window=int(config["recent_window"]),
    )
    parent_candidates = {
        operation: compute_parent_utilities(
            nodes,
            lower_is_better=lower_is_better,
            previous_cards=previous_cards,
            weights=dict(parent_config.get("weights") or {}),
            component_normalization=component_normalization,
            offspring_history=offspring_config,
            operator=operation,
            temperature=temperature,
        )
        for operation in ("improve", "crossover")
        if operation == "improve" or crossover_eligible
    }
    parent_candidates.setdefault("crossover", [])

    improve_actions = [
        _router_action(
            candidate,
            operation="improve",
            task_state=task_state["improve"],
            config=config,
        )
        for candidate in parent_candidates["improve"]
    ]
    improve_probabilities = softmax(
        [float(action["logit"]) for action in improve_actions],
        temperature=float(config["temperature"]),
    )
    for action, probability in zip(improve_actions, improve_probabilities):
        action["probability"] = probability

    crossover_marginals = [
        _router_action(
            candidate,
            operation="crossover",
            task_state=task_state["crossover"],
            config=config,
        )
        for candidate in parent_candidates["crossover"]
    ]
    crossover_actions = _crossover_pair_actions(
        crossover_marginals,
        task_state=task_state["crossover"],
        config=config,
        temperature=float(config["temperature"]),
    ) if crossover_eligible else []
    eligible_operations = ["improve"]
    if crossover_eligible and crossover_actions:
        eligible_operations.append("crossover")

    crossover_probability = float(max(0.0, min(1.0, current_crossover_probability)))
    current_policy = {
        "improve": 1.0 - crossover_probability,
        "crossover": crossover_probability,
    }
    current_policy = _operation_probabilities(current_policy, eligible_operations)
    actions = {
        "improve": improve_actions,
        "crossover": crossover_actions,
    }
    router_scores = {
        operation: top_k_mean(
            [float(action["logit"]) for action in actions[operation]],
            k=int(config["opportunity_top_k"]),
        ) if operation in eligible_operations else None
        for operation in ("improve", "crossover")
    }
    eligible_scores = [float(router_scores[operation]) for operation in eligible_operations]
    eligible_probabilities = softmax(eligible_scores, temperature=float(config["temperature"]))
    router_probabilities = {"improve": 0.0, "crossover": 0.0}
    for operation, probability in zip(eligible_operations, eligible_probabilities):
        router_probabilities[operation] = probability

    mixed_probabilities = mix_operation_probabilities(
        current_policy=current_policy,
        router_probabilities=router_probabilities,
        eligible_operations=eligible_operations,
        alpha=float(config["mix_alpha"]),
        minimum_probability=float(config["minimum_probability"]),
    )
    final_probabilities = (
        mixed_probabilities
        if config["operation_control_enabled"]
        else current_policy
    )
    recommended_operation = max(
        eligible_operations,
        key=lambda operation: (
            router_probabilities[operation],
            operation == "improve",
        ),
    )
    base_operation = base_operation if base_operation in eligible_operations else "improve"
    actually_executed = (
        (
            "crossover"
            if "crossover" in eligible_operations
            and float(random_value) < final_probabilities["crossover"]
            else "improve"
        )
        if config["operation_control_enabled"]
        else base_operation
    )
    return {
        "enabled": True,
        "mode": config["mode"],
        "config": config,
        "operation_control_enabled": config["operation_control_enabled"],
        "action_control_enabled": config["action_control_enabled"],
        "action_mix_alpha": config["action_mix_alpha"],
        "eligible_operations": eligible_operations,
        "current_policy": current_policy,
        "router_scores": router_scores,
        "router_probabilities": router_probabilities,
        "mixed_probabilities": mixed_probabilities,
        "final_probabilities": final_probabilities,
        "recommended_operation": recommended_operation,
        "base_operation": base_operation,
        "actually_executed": actually_executed,
        "propensity": float(final_probabilities[actually_executed]),
        "operation_draw": float(random_value),
        "task_operator_state": task_state,
        "parent_candidates": parent_candidates,
        "actions": actions,
    }


def attach_operation_router_outcome(
    card: dict[str, Any],
    *,
    lower_is_better: bool,
) -> dict[str, Any] | None:
    parent_trace = card.get("parent_selection_trace")
    if not isinstance(parent_trace, dict):
        return None
    router_trace = parent_trace.get("operation_router")
    if not isinstance(router_trace, dict):
        return None

    candidates = [
        candidate
        for candidate in list(parent_trace.get("candidates") or [])
        if isinstance(candidate, dict)
    ]
    selected_ids = {str(node_id) for node_id in parent_trace.get("selected_node_ids", [])}
    valid = not _card_indicates_failure(card) and _finite_float(card.get("fitness")) is not None
    gains = [
        gain
        for candidate in candidates
        if str(candidate.get("node_id")) in selected_ids
        and (
            gain := _offspring_gain(
                card,
                candidate,
                candidates,
                lower_is_better=lower_is_better,
            )
        )
        is not None
    ] if valid else []
    outcome = {
        "actual_child_valid": valid,
        "actual_child_gain": float(sum(gains) / len(gains)) if gains else None,
        "actual_child_fitness": _finite_float(card.get("fitness")),
        "actual_child_status": str(card.get("status") or ""),
        "actual_child_cost_seconds": _finite_float(card.get("model_plus_sandbox_time_used")),
    }
    router_trace["outcome"] = outcome
    return outcome


def load_experience_cards(output_dir: Path) -> list[dict[str, Any]]:
    cards_path = output_dir / "experience_cards.jsonl"
    if cards_path.exists():
        cards = []
        for line in cards_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cards.append(json.loads(line))
        return cards

    cards = []
    for card_path in sorted(output_dir.glob("step_*/experience_card.json")):
        cards.append(json.loads(card_path.read_text(encoding="utf-8")))
    return cards
