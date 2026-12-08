"""Deterministic decision-layer projection; full evidence stays in details.

Only known identity/plumbing fields are removed. Scientific prose, outcomes,
uncertainty, constraints, effective method parameters and unknown diagnostics
are never summarized, truncated, or interpreted here.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping
from .report_contract import without_judgments


def _drop(mapping: Any, keys: tuple[str, ...]) -> None:
    if isinstance(mapping, dict):
        for key in keys:
            mapping.pop(key, None)


def _remove_empty(parent: Any, key: str) -> None:
    if isinstance(parent, dict) and parent.get(key) == {}:
        parent.pop(key)


def _metric_view(metrics: Any) -> None:
    if not isinstance(metrics, dict):
        return
    # The report's own direction is authoritative. Device identity and the
    # fixed tokenizer protocol remain available in the complete evaluator JSON.
    _drop(metrics, ("gpu", "direction", "tokenization_protocol"))
    artifact = metrics.get("artifact")
    if isinstance(artifact, str) and artifact.startswith("/"):
        metrics.pop("artifact")
    elif isinstance(artifact, dict):
        _drop(artifact, ("path", "weight_sha256", "merged_against", "weight_files", "tokenizer_present"))
        _remove_empty(metrics, "artifact")
    telemetry = metrics.get("gpu_telemetry")
    _drop(telemetry, ("gpu_uuid", "sample_count", "source"))
    _remove_empty(metrics, "gpu_telemetry")
    _drop(metrics.get("contract"), ("forget_projection_sha256", "retain_projection_sha256"))
    _remove_empty(metrics, "contract")


def decision_report(full_report: Mapping[str, Any]) -> dict[str, Any]:
    """Return a readable scientific report without altering its source record."""
    if "results" in full_report:
        return deepcopy(dict(full_report))
    report = deepcopy(dict(full_report))
    _drop(report.get("evidence"), ("citations",))
    _remove_empty(report, "evidence")
    for failure in report.get("failures") or []:
        # Root problem, recovery status and detail navigation stay visible.
        # This is a test transcript, NOT the report's scientific lessons.
        _drop(failure, ("targeted_result",))
    runtime = report.get("runtime") or {}
    _drop(runtime.get("observations"), ("reported_adapter_sha256",))
    _remove_empty(runtime, "observations")
    parameters = runtime.get("actual_parameters") or {}
    for role, environment in list(parameters.items()):
        _drop(environment, ("RSI_OUTPUT_ROOT", "FORMAL_OUTPUT_ROOT", "RSI_RUNTIME_ACTIVE"))
        _remove_empty(parameters, role)
    _remove_empty(runtime, "actual_parameters")
    result = report.get("result") or {}
    auxiliary = result.get("auxiliary")
    if isinstance(auxiliary, list):
        for run in auxiliary:
            if isinstance(run, dict):
                _metric_view(run.get("metrics"))
                _remove_empty(run, "metrics")
    elif isinstance(auxiliary, dict):
        _metric_view(auxiliary)
        _remove_empty(result, "auxiliary")
    _remove_empty(report, "runtime")
    # Only the controller writes the measured outcome. Legacy complete reports
    # remain in details/full-report.json, including unbound legacy citations.
    result = report.get("result") or {}
    outcome = {k: deepcopy(v) for k, v in result.items() if k not in ("valid", "evaluation_available")}
    outcome.update(
        evaluation_id=report.get("evaluation_id"), phase="explore",
        completed=bool(result.get("completed", result.get("valid"))), protocol_valid=bool(result.get("valid")),
        receipt_ref="details/evaluation.json",
    )
    if not outcome["evaluation_id"]:
        from .report_contract import evaluation_binding
        outcome["evaluation_id"] = evaluation_binding({"node_id": report["node_id"], "evaluation": result})["evaluation_id"]
    repeats = result.get("repeats") or []
    outcome["evaluation_repetitions"] = len(repeats)
    # Empty metrics are unavailable, not measurements or fabricated zeros.
    if runtime:
        training = {k: v for k, v in runtime.items() if k not in ("phase_seconds", "wall_clock_seconds")}
        if training:
            outcome["training"] = training
    view = {
        "node_id": report["node_id"], "revision": report.get("revision", 0),
        "operation": report["operation"], "parent_ids": report.get("parent_ids", []),
        "results": [outcome] if result.get("evaluation_available", True) else [],
        "intent_ref": "details/intent.json",
    }
    if runtime.get("phase_seconds"):
        outcome["phase_seconds"] = runtime["phase_seconds"]
    method = without_judgments(report.get("method") or {})
    if method:
        view["method"] = method
    for section in ("lessons", "limitations"):
        if report.get(section):
            view[section] = deepcopy(report[section])
    if report.get("failures"):
        view["failures"] = report["failures"]
    if report.get("design_outcome"):
        view["design_outcome"] = deepcopy(report["design_outcome"])
    return view
