"""Lossless planner projections; canonical history remains an audit source.

Do not shorten free prose by slicing or invent a summary from a score. Reuse the
existing reviewed actual-method summary intact; full intent/implementation text
remains available in the node archive. This deliberately favors faithful
qualifications over a hard character target or another model call.
"""
from __future__ import annotations

from copy import deepcopy
from ..node_reports import failure_brief
from ..report_contract import without_judgments


def planner_evidence(history: dict, evidence: dict) -> dict:
    """One operation-statistics copy, with all existing numeric values retained."""
    result = deepcopy(evidence)
    for operation, values in history["operations"].items():
        # Keep the gain distributions and hit counts not already represented by
        # the shared meta signals; don't nest a second set of counts and rates.
        result["by_operation"][operation].update({
            key: deepcopy(values[key]) for key in
            ("best_hits", "parent_gains", "global_best_gains")
        })
    # Recent entries are navigation, not another copy of representative prose.
    for row in result["recent_actual_implementations"]:
        row.pop("summary", None)
        row.pop("runtime_reported_observations", None)
        row["details"] = f"/history/nodes/node-{row['node_id']:03d}/report.json"
    return without_judgments(result)


def direction_briefs(history: dict) -> list[dict]:
    """Separate one representative's evidence from whole-direction statistics."""
    records = {row["node_id"]: row for row in history["records"]}
    cards = []
    for direction in history["directions"]:
        card = deepcopy(direction)
        card.pop("representative_proposal", None)
        card.pop("representative_implementation", None)
        node_id = card.pop("representative_node")
        card.pop("best_score")  # The same score belongs to representative.result.
        if node_id is not None:
            row = records[node_id]
            science = {
                "actual_summary": row.get("actual_summary"),
                "implementation_executed": row["implementation_executed"],
                "review_status": row["implementation_review_status"],
                "plan_alignment": row["plan_alignment"],
                "baseline_equivalent": row["baseline_equivalent"],
                "method_tags": row["method_tags"],
            }
            # Unreviewed legacy/baseline methods must not be relabeled as actual.
            if not row.get("actual_summary"):
                science["proposed_mechanism"] = row.get("mechanism")
            result = {
                key: deepcopy(row[key]) for key in (
                    "score", "delta_vs_baseline", "metric_variance",
                    "metric_variance_status", "evaluation_metrics",
                    "technical_valid", "scientific_valid", "phase_seconds",
                )
            }
            card["representative"] = {
                "node_id": node_id,
                "science": science,
                "result": result,
                "details": f"/history/nodes/node-{node_id:03d}/report.json",
            }
        # Keep concrete failure facts/qualifiers, not copied traceback/diagnostic
        # bundles. Full reports remain in the node archive, including repaired
        # nodes' earlier failures. No paraphrase or global "method is fixed" claim.
        card["failure_evidence"] = [
            {"node_id": row["node_id"], "failures": [
                {key: deepcopy(value) for key, value in failure_brief(failure).items()
                 if key != "targeted_test_report"} for failure in row["failures"]
            ], "details": f"/history/nodes/node-{row['node_id']:03d}/details/"}
            for row in history["records"]
            if row["direction"] == card["direction_key"] and row["failures"]
        ]
        cards.append(card)
    return without_judgments(cards)


def planning_timing(controller) -> dict:
    """Use the same resolved Formal timing as the worker and execution path."""
    timing = controller.spec.timing_profile().payload()
    timing["formal_budget_seconds"] = controller.formal_budget_seconds
    timing["formal_max_wall_time_seconds"] = controller.formal_max_wall_time_seconds
    timing["formal_optimization_seconds"] = controller.formal_optimization_seconds
    return timing
