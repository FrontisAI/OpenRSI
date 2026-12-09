"""Pure construction of compact, allowlisted search evidence."""

from __future__ import annotations

from typing import Any

from .experience import evaluation_facts
from .runtime_observations import reported_node_observations


def _bounded_value(value: Any, *, depth: int = 0) -> Any:
    """Keep metric-bearing JSON while excluding unbounded evaluator prose."""

    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= 500 else value[:499] + "…"
    if depth >= 3:
        return None
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            compact = _bounded_value(item, depth=depth + 1)
            if compact is not None:
                result[str(key)] = compact
        return result
    if isinstance(value, (list, tuple)):
        return [
            compact
            for item in value[:16]
            if (compact := _bounded_value(item, depth=depth + 1)) is not None
        ]
    return None


def compact_proxy_evidence(payload: Any) -> dict[str, Any]:
    """Return the score vector and bounded auxiliary metrics for model context."""

    if not isinstance(payload, dict):
        return {}
    excluded = {
        "stdout", "stderr", "log", "logs", "traceback", "raw_output",
        "samples", "predictions", "generations", "records",
    }
    result = {}
    for key, value in payload.items():
        if str(key).lower() in excluded:
            continue
        compact = _bounded_value(value)
        if compact is not None:
            result[str(key)] = compact
    return result


def evidence_record(owner: dict[str, Any], *, baseline: bool = False) -> dict[str, Any]:
    """Return the stable public summary for one baseline or candidate node."""

    evaluation = owner.get("evaluation") or owner.get("payload") or {}
    variance = evaluation_facts(owner)
    runs = evaluation.get("runs") if isinstance(evaluation, dict) else None
    evaluation_runs = (
        [
            {
                "index": item.get("index"),
                "seed": item.get("seed"),
                "metric": item.get("metric"),
                "valid": item.get("valid"),
                "errors": item.get("errors", []),
            }
            for item in runs
            if isinstance(item, dict)
        ]
        if isinstance(runs, list)
        else []
    )
    result = {
        "node_id": 0 if baseline else owner.get("node_id"),
        "operation": "baseline" if baseline else owner.get("mode"),
        "parent_ids": [] if baseline else owner.get("parent_ids", []),
        "valid": owner.get("valid"),
        "technical_valid": owner.get("technical_valid", owner.get("valid")),
        "scientific_valid": owner.get("scientific_valid", owner.get("valid")),
        "implementation_executed": owner.get("implementation_executed"),
        "implementation_review": owner.get("implementation_review"),
        "metric": owner.get("metric"),
        "selection_score": owner.get("selection_score"),
        "metric_variance": variance["metric_variance"],
        "metric_variance_status": variance["metric_variance_status"],
        "evaluation_run_count": variance["evaluation_run_count"],
        "run_metrics": variance["evaluation_metrics"],
        "evaluation_runs": evaluation_runs,
        "improved_global_best": owner.get("improved_global_best"),
        "proposal": owner.get("proposal"),
        "phase_seconds": {
            name: phase.get("elapsed_seconds")
            for name, phase in (owner.get("phases") or {}).items()
        },
        "errors": owner.get("errors", []),
        "diagnostics": owner.get("diagnostics", {}),
    }
    observations = reported_node_observations(owner)
    if observations:
        result["runtime_reported_observations"] = observations
    return result


def compact_execution_evidence(owner: dict[str, Any]) -> dict[str, Any]:
    """Return deterministic runtime facts without embedding unbounded timelines."""

    attempts: list[dict[str, Any]] = []
    for attempt in owner.get("attempts") or []:
        runtime = attempt.get("runtime_receipt") or {}
        raw_unit_times = runtime.get("unit_times") or []
        unit_times = sorted(
            float(value)
            for value in raw_unit_times
            if isinstance(value, (int, float))
        )
        unit_time_summary: dict[str, Any] = {"count": len(unit_times)}
        if unit_times:
            middle = len(unit_times) // 2
            median = (
                unit_times[middle]
                if len(unit_times) % 2
                else (unit_times[middle - 1] + unit_times[middle]) / 2
            )
            unit_time_summary.update(
                {
                    "min_seconds": unit_times[0],
                    "median_seconds": median,
                    "max_seconds": unit_times[-1],
                    "under_one_second": sum(value < 1.0 for value in unit_times),
                }
            )
        phases = {
            name: {
                key: phase.get(key)
                for key in (
                    "status",
                    "elapsed_seconds",
                    "exit_code",
                    "exit_reason",
                    "timed_out",
                )
            }
            for name, phase in (attempt.get("phases") or {}).items()
        }
        attempts.append(
            {
                "attempt": attempt.get("attempt"),
                "kind": attempt.get("kind"),
                "status": attempt.get("status"),
                "valid": attempt.get("valid"),
                "failure_stage": attempt.get("failure_stage"),
                "metric": attempt.get("metric"),
                "phases": phases,
                "runtime": {
                    "status": runtime.get("status"),
                    "exit_code": runtime.get("exit_code"),
                    "exit_reason": runtime.get("exit_reason"),
                    "completed_units": runtime.get("completed_units"),
                    "counters": runtime.get("counters"),
                    "checkpoint_progress": runtime.get("checkpoint_progress"),
                    "checkpoint_valid": runtime.get("checkpoint_valid"),
                    "artifact": runtime.get("artifact"),
                    "unit_time": unit_time_summary,
                },
                "errors": attempt.get("errors") or [],
                "warnings": attempt.get("warnings") or [],
            }
        )
    return {
        "node_id": owner.get("node_id"),
        "operation": owner.get("mode"),
        "parent_ids": owner.get("parent_ids") or [],
        "status": owner.get("status"),
        "valid": owner.get("valid"),
        "metric": owner.get("metric"),
        "selection_score": owner.get("selection_score"),
        "phase_seconds": {
            name: phase.get("elapsed_seconds")
            for name, phase in (owner.get("phases") or {}).items()
        },
        "attempts": attempts,
        "errors": owner.get("errors") or [],
        "diagnostics": owner.get("diagnostics") or {},
    }
