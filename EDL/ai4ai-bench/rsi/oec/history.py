"""Deterministic plan/source/outcome aggregation adapted from search_brain_history.

Source: Agentic-Brain f4ad1cc; attribution and license in third_party/oec.
No parallel journal is maintained: all records derive from controller state.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from statistics import median
from typing import Any

from ..experience import build_experience_card, attempt_failures
from ..runtime_observations import reported_node_observations


def number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def delta(value: Any, reference: Any, direction: str) -> float | None:
    a, b = number(value), number(reference)
    return None if a is None or b is None else (a - b) * (1 if direction == "max" else -1)


def direction_key(card: dict) -> str:
    family = card.get("method_family") or "unknown"
    if family not in {"unknown", "unclassified", "other_method"}:
        return str(family)
    components = card.get("changed_components") or ["unspecified"]
    component = re.sub(r"[^\w]+", "_", str(components[0]).lower()).strip("_")
    return "unclassified:" + (component or "unspecified")


def _completion_time(owner: dict) -> float | None:
    """Use finished stage receipts, including Repair and post-run review."""
    times = []
    for holder in [owner, *(owner.get("attempts") or [])]:
        if not isinstance(holder, dict):
            continue
        phases = holder.get("phases") or {}
        if not isinstance(phases, dict):
            continue
        for phase in phases.values():
            if isinstance(phase, dict):
                finished = number(phase.get("finished_unix"))
                if finished is not None:
                    times.append(finished)
    return max(times) if times else None


def _completed_nodes(state: dict) -> list[dict]:
    nodes = [node for node in state.get("nodes", []) if node.get("status") != "running"]
    timed = [(node, _completion_time(node)) for node in nodes]
    if all(finished is not None for _, finished in timed):
        return [
            node for node, _ in sorted(
                timed, key=lambda item: (item[1], item[0]["node_id"])
            )
        ]
    # Legacy/test states without complete timing evidence retain their order;
    # do not manufacture chronology from a subset of timestamps.
    return nodes


def build_history(state: dict, task: str, direction: str, patch_reader=lambda node_id: "") -> dict:
    from ..node_reports import node_report
    baseline = dict(state.get("baseline") or {}, node_id=0)
    owners = [baseline, *_completed_nodes(state)]
    cards, records, groups, reports = [], [], {}, {}
    best = None
    for owner in owners:
        if owner.get("status") == "running":
            continue
        card = build_experience_card(owner=owner, task=task, direction=direction,
                                     previous_cards=cards, baseline=owner["node_id"] == 0,
                                     patch_text=patch_reader(owner["node_id"]))
        cards.append(card)
        key = "shipped_baseline" if owner["node_id"] == 0 else direction_key(card)
        technical_valid = bool(owner.get("technical_valid", owner.get("valid")))
        scientific_valid = technical_valid
        valid = bool(scientific_valid and number(owner.get("metric")) is not None)
        plan = owner.get("action_plan") or {}
        operation = plan.get("operation") or card["operation"]
        primary_id = plan.get("primary_node", (owner.get("parent_ids") or [None])[0])
        primary = next((item for item in owners if item["node_id"] == primary_id), {})
        metric = number(owner.get("metric")) if valid else None
        phases = dict(card["phase_seconds"])
        phases["planning"] = number(owner.get("planning_seconds")) or 0.0
        phases["total"] += phases["planning"]
        secondary_id = plan.get("secondary_node")
        metric_variance = number(card.get("metric_variance"))
        metric_variance_status = card.get("metric_variance_status")
        evaluation_runs = list(card.get("evaluation_metrics") or [])
        record = dict(node_id=owner["node_id"], direction=key, valid=valid,
                      technical_valid=technical_valid,
                      scientific_valid=scientific_valid,
                      implementation_executed=(True if owner["node_id"] == 0 else owner.get("implementation_executed", False)),
                      implementation_review_status=(owner.get("implementation_review") or {}).get("review_status"),
                      score=metric, operation=operation, primary_node=primary_id,
                      secondary_node=secondary_id,
                      primary_direction=plan.get("primary_direction"),
                      secondary_direction=plan.get("secondary_direction"),
                      plan_id=plan.get("plan_id"), target_component=plan.get("target_component"),
                      research_question=plan.get("research_question"),
                      planned_hypothesis=plan.get("mechanism_hypothesis"),
                      evidence_basis=list(plan.get("evidence_basis") or []),
                      required_observations=list(plan.get("required_observations") or []),
                      hypothesis=card["hypothesis"], mechanism=card["mechanism"],
                      planned_method_family=card.get("planned_method_family"),
                      actual_method_family=card.get("method_family"),
                      actual_summary=card.get("actual_summary"),
                      plan_alignment=card.get("plan_alignment"),
                      baseline_equivalent=card.get("baseline_equivalent"),
                      method_tags=card.get("method_tags", []),
                      metric_variance=metric_variance,
                      metric_variance_status=metric_variance_status,
                      evaluation_run_count=len(evaluation_runs),
                      evaluation_metrics=evaluation_runs,
                      delta_vs_parent=None if operation == "new_direction" else delta(metric, primary.get("metric"), direction),
                      delta_vs_baseline=delta(metric, baseline.get("metric"), direction),
                      delta_vs_global_best=delta(metric, best, direction),
                      failures=attempt_failures(owner), phase_seconds=phases,
                      repair_attempts=int(owner.get("repair_attempts", 0)))
        observations = reported_node_observations(owner)
        if observations:
            record["runtime_reported_observations"] = observations
        # OEC parent improvement is undefined for a new direction.  Keep the
        # scientifically useful shipped-baseline comparison separate so it
        # cannot inflate parent-relative improve_rate.
        record["score_delta"] = (
            None if operation == "new_direction" else record["delta_vs_parent"]
        )
        record["beats_baseline"] = bool(
            valid
            and record["delta_vs_baseline"] is not None
            and record["delta_vs_baseline"] > 0
        )
        record["outcome"] = (
            "invalid" if not valid
            else "new_result" if operation == "new_direction"
            else "new_result" if record["score_delta"] is None
            else "improved" if record["score_delta"] > 0
            else "regressed" if record["score_delta"] < 0
            else "unchanged"
        )
        record["refreshed_best"] = valid and (best is None or delta(metric, best, direction) > 0)
        record["frontier_hit"] = bool(record["refreshed_best"])
        report = node_report(card, owner)
        # OEC compares crossover to its primary source; the generic experience
        # card compares to the better parent. Keep both explicitly, not conflated.
        report["delta_vs_primary_source"] = record["delta_vs_parent"]
        report["delta_vs_baseline"] = record["delta_vs_baseline"]
        reports[str(owner["node_id"])] = report
        if record["refreshed_best"]:
            best = metric
        records.append(record)
        groups.setdefault(key, []).append(record)
    directions = []
    for key, entries in sorted(groups.items()):
        valid = [entry for entry in entries if entry["valid"]]
        execution_judgments = [entry["implementation_executed"] for entry in entries
                               if isinstance(entry["implementation_executed"], bool)]
        representative = max(valid, key=lambda r: r["score"] * (1 if direction == "max" else -1)) if valid else None
        directions.append(dict(direction_key=key, unclassified=key.startswith("unclassified:"),
            representative_node=representative["node_id"] if representative else None,
            best_score=representative["score"] if representative else None,
            representative_proposal=({k: representative[k] for k in ("target_component", "hypothesis", "mechanism", "method_tags")}
                                     if representative else None),
            representative_implementation=({k: representative[k] for k in ("actual_summary", "implementation_executed", "plan_alignment", "baseline_equivalent")}
                                           if representative else None),
            implementation_execution_rate=(sum(execution_judgments) / len(execution_judgments)
                                           if execution_judgments else None),
            baseline_equivalent_count=sum(x["baseline_equivalent"] is True for x in entries),
            plan_alignment_counts=dict(Counter(
                x["plan_alignment"] for x in entries
                if x["plan_alignment"] in {"matched", "partial", "diverged"}
            )),
            attempts=len(entries), failures=sum(not x["valid"] for x in entries),
            global_best_hits=sum(x["refreshed_best"] for x in entries),
            median_seconds=median(x["phase_seconds"]["total"] for x in entries),
            repair_successes=sum(x["valid"] and bool(x["failures"]) for x in entries),
            repair_success_rate=(sum(x["valid"] for x in entries if x["failures"])/sum(bool(x["failures"]) for x in entries)
                                 if any(x["failures"] for x in entries) else None),
            error_counts=dict(Counter(f["error_type"] for x in entries for f in x["failures"] if not f.get("infrastructure_error"))),
            environment_failures=sum(bool(f.get("infrastructure_error")) for x in entries for f in x["failures"]),
            recent_results=[{k: x[k] for k in ("node_id", "score", "valid", "delta_vs_parent")} for x in entries[-5:]]))
        if representative and representative.get("runtime_reported_observations"):
            directions[-1]["representative_implementation"]["runtime_reported_observations"] = representative["runtime_reported_observations"]
    operations = {}
    for op in sorted({r["operation"] for r in records if r["node_id"] != 0}):
        rows = [r for r in records if r["operation"] == op]
        execution_judgments = [r["implementation_executed"] for r in rows
                               if isinstance(r["implementation_executed"], bool)]
        operations[op] = dict(attempts=len(rows), success_rate=sum(r["valid"] for r in rows)/len(rows),
                             best_hits=sum(r["refreshed_best"] for r in rows),
                             implementation_execution_rate=(sum(execution_judgments) / len(execution_judgments)
                                                            if execution_judgments else None),
                             baseline_equivalent_count=sum(r["baseline_equivalent"] is True for r in rows),
                             plan_alignment_counts=dict(Counter(r["plan_alignment"] for r in rows
                                                                if r["plan_alignment"] in {"matched", "partial", "diverged"})),
                             median_seconds=median(r["phase_seconds"]["total"] for r in rows),
                             parent_gains=[r["delta_vs_parent"] for r in rows if r["delta_vs_parent"] is not None],
                             global_best_gains=[r["delta_vs_global_best"] for r in rows if r["delta_vs_global_best"] is not None])
    return dict(directions=directions, records=records, operations=operations, reports=reports)


def _rate(rows: list[dict[str, Any]], predicate) -> float:
    return 0.0 if not rows else sum(bool(predicate(row)) for row in rows) / len(rows)


def _median_values(values: list[Any]) -> float | None:
    finite = [value for item in values if (value := number(item)) is not None]
    return median(finite) if finite else None


def _recorded_program_failure(row: dict[str, Any]) -> bool:
    """Include repaired execution failures, not terminal scientific invalidity."""
    return any(
        failure.get("failure_stage") in {"preflight", "training", "evaluation"}
        and not failure.get("infrastructure_error")
        and failure.get("error_type") != "framework_log_collection_race"
        for failure in row.get("failures") or []
    )


def build_search_evidence(
    history: dict[str, Any],
    *,
    remaining_seconds: float | None = None,
    fallback_node_seconds: float | None = None,
) -> dict[str, Any]:
    """Build the task-local global evidence summary used by OEC planning.

    All deltas are already direction aligned, so positive values mean improvement.
    This is descriptive evidence only; it never enforces an operation quota.
    """

    rows = [row for row in history.get("records", []) if int(row.get("node_id", 0)) != 0]
    attempted_repairs = [row for row in rows if int(row.get("repair_attempts", 0)) > 0]
    consecutive_non_frontier = 0
    for row in reversed(rows):
        if row.get("frontier_hit"):
            break
        consecutive_non_frontier += 1

    attempt_count = len(rows)
    evidence_stage = "cold_start" if attempt_count < 5 else "developing" if attempt_count < 15 else "mature"
    median_node_seconds = _median_values(
        [(row.get("phase_seconds") or {}).get("total") for row in rows]
    )
    estimate_basis = median_node_seconds or number(fallback_node_seconds)
    remaining = number(remaining_seconds)
    estimated_remaining_nodes = (
        int(remaining // estimate_basis)
        if remaining is not None and estimate_basis is not None and estimate_basis > 0
        else None
    )

    def implementation_quality(selected: list[dict[str, Any]]) -> dict[str, Any]:
        reviewed = [
            row
            for row in selected
            if row.get("implementation_review_status") in {"complete", "failed"}
        ]
        alignment_counts = Counter(
            str(row.get("plan_alignment"))
            for row in reviewed
            if row.get("plan_alignment") in {"matched", "partial", "diverged"}
        )
        executed_count = sum(row.get("implementation_executed") is True for row in reviewed)
        return {
            "reviewed_count": len(reviewed),
            "review_completion_rate": len(reviewed) / len(selected) if selected else None,
            "implementation_executed_count": executed_count,
            "implementation_execution_rate": (
                executed_count / len(reviewed) if reviewed else None
            ),
            "baseline_equivalent_count": sum(
                row.get("baseline_equivalent") is True for row in reviewed
            ),
            "plan_alignment_counts": dict(sorted(alignment_counts.items())),
        }

    by_operation: dict[str, Any] = {}
    for operation in sorted({str(row.get("operation")) for row in rows}):
        selected = [row for row in rows if str(row.get("operation")) == operation]
        by_operation[operation] = {
            "attempts": len(selected),
            "valid_rate": _rate(selected, lambda row: row.get("valid")),
            "improve_rate": _rate(selected, lambda row: row.get("outcome") == "improved"),
            "frontier_hit_rate": _rate(selected, lambda row: row.get("frontier_hit")),
            "median_score_delta": _median_values([row.get("score_delta") for row in selected]),
            "baseline_win_rate": _rate(selected, lambda row: row.get("beats_baseline")),
            "median_delta_vs_baseline": _median_values(
                [row.get("delta_vs_baseline") for row in selected]
            ),
            "median_runtime_seconds": _median_values(
                [(row.get("phase_seconds") or {}).get("total") for row in selected]
            ),
            "implementation_quality": implementation_quality(selected),
        }

    return {
        "evidence_stage": evidence_stage,
        "attempt_count": attempt_count,
        "valid_direction_count": sum(
            direction.get("representative_node") is not None
            for direction in history.get("directions", [])
        ),
        "valid_rate": _rate(rows, lambda row: row.get("valid")),
        "improve_rate": _rate(rows, lambda row: row.get("outcome") == "improved"),
        "frontier_hit_rate": _rate(rows, lambda row: row.get("frontier_hit")),
        "consecutive_non_frontier_attempts": consecutive_non_frontier,
        "program_failure_rate": _rate(rows, _recorded_program_failure),
        "repair_attempt_rate": _rate(rows, lambda row: int(row.get("repair_attempts", 0)) > 0),
        "repair_success_rate": _rate(attempted_repairs, lambda row: row.get("valid")),
        "median_node_seconds": median_node_seconds,
        "median_metric_variance": _median_values([row.get("metric_variance") for row in rows]),
        "remaining_seconds": remaining,
        "estimated_remaining_nodes": estimated_remaining_nodes,
        "implementation_quality": implementation_quality(rows),
        "recent_actual_implementations": [
            {
                "node_id": row["node_id"],
                "method_family": row.get("actual_method_family"),
                "summary": row.get("actual_summary"),
                "implementation_executed": row.get("implementation_executed"),
                "plan_alignment": row.get("plan_alignment"),
                "baseline_equivalent": row.get("baseline_equivalent"),
                **({"runtime_reported_observations": row["runtime_reported_observations"]}
                   if row.get("runtime_reported_observations") else {}),
            }
            for row in rows[-5:]
        ],
        "by_operation": by_operation,
        "interpretation": (
            "Task-local descriptive evidence. Positive deltas mean improvement. "
            "Small samples and proxy ties are not causal proof or operation quotas. "
            "Program failure rate includes recorded candidate preflight, training and "
            "evaluation failures even when repaired; marked infrastructure faults and "
            "post-run scientific classification are not program failures."
        ),
    }
