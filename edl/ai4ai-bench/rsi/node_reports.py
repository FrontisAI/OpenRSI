"""One deterministic decision view; controller state remains the audit source.

This module selects existing facts, never rewrites scientific prose or runs a
summarizer. Long native logs and review evidence are retrieved explicitly.
"""
from __future__ import annotations
from .report_contract import without_judgments

from copy import deepcopy
import re
from typing import Any, Mapping

from .runtime_observations import reported_runtime_observations, completed_work_receipt

REPORT_VERSION = "1"
_PRIVATE = re.compile(
    r"password|passwd|secret|credential|private_key|api_key|authorization|"
    r"^(?:token|hf_token|anthropic_auth_token)$|(?:access|auth|bearer)_token", re.I,
)
_SECRET_VALUE = re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")
_SECRET_ASSIGNMENT = re.compile(
    r"(?im)((?:[A-Z_]*(?:API_KEY|AUTH_TOKEN|PASSWORD|SECRET|PRIVATE_KEY)|"
    r"Authorization)\s*[:=]\s*)(?:Bearer\s+)?([^\s,;]+)", re.I,
)
_NON_SCIENTIFIC_ENV = {"PATH", "PYTHONPATH", "HOME", "OUTPUT_DIR", "ASSETS_DIR"}
_EVALUATOR_AUDIT_FIELDS = {
    "artifact_description", "checkpoint", "checkpoint_sha256", "model", "task_id",
    "image", "image_digest", "schema_version", "version", "provenance",
}


def safe_detail(value: Any) -> Any:
    """Credential-safe JSON, without silently shortening evidence."""
    if isinstance(value, Mapping):
        return {str(k): safe_detail(v) for k, v in value.items()
                if not _PRIVATE.search(str(k))}
    if isinstance(value, (list, tuple)):
        return [safe_detail(v) for v in value]
    if isinstance(value, str):
        return _SECRET_VALUE.sub("[REDACTED]", _SECRET_ASSIGNMENT.sub(r"\1[REDACTED]", value))
    return value


def runtime_receipt(owner: Mapping[str, Any]) -> dict:
    """Prefer the last replay over a possibly stale node-level copy."""
    for attempt in reversed(owner.get("attempts") or []):
        if isinstance(attempt.get("runtime_receipt"), Mapping):
            return completed_work_receipt(attempt["runtime_receipt"])
    value = owner.get("runtime_receipt")
    return completed_work_receipt(value) if isinstance(value, Mapping) else {}


def _present(mapping: Mapping[str, Any]) -> dict:
    # Keep false and zero. None is omitted unless explicitly scientific (variance).
    return {k: deepcopy(v) for k, v in mapping.items()
            if v is not None and v != [] and v != {} and v != ""}


def execution_facts(owner: Mapping[str, Any]) -> dict:
    receipt = runtime_receipt(owner)
    process = receipt.get("process") or {}
    metrics = receipt.get("metrics") or {}
    attempts = owner.get("attempts") or []
    phases = ((attempts[-1].get("phases") or {}) if attempts else
              (owner.get("historical_phases") if owner.get("cached") else owner.get("phases")) or {})
    training = phases.get("training") or {}
    seconds = process.get("elapsed_seconds")
    seconds_source = "runtime_receipt.process"
    if seconds is None:
        seconds = training.get("elapsed_seconds")
        seconds_source = "cached_training_phase" if owner.get("cached") else "training_phase"
    profile = owner.get("timing_profile") or {}
    facts = _present({
        "completed_units": receipt.get("completed_units"),
        "primary_work_unit": receipt.get("primary_work_unit"),
        "progress_source": receipt.get("progress_source"),
        "training_seconds": seconds,
        "training_seconds_source": seconds_source if seconds is not None else None,
        "training_seconds_status": "not_recorded" if seconds is None else None,
        "configured_training": _present({key: profile.get(key) for key in (
            "execution_mode", "optimization_seconds", "checkpoint_reserve_seconds", "training_seed",
        )}),
        "checkpoint_valid": receipt.get("checkpoint_valid"),
        "checkpoint_progress": receipt.get("checkpoint_progress"),
        "counters": receipt.get("counters"),
        "returncode": process.get("returncode"),
        "hard_killed": process.get("hard_killed"),
        "throughput": metrics.get("throughput"),
        "throughput_unit": metrics.get("throughput_unit"),
    })
    peak = metrics.get("peak_memory_mib")
    if isinstance(peak, (int, float)) and not isinstance(peak, bool) and peak > 0:
        facts["peak_memory_mib"] = peak
    configuration = {}
    for role in ("method_environment", "controller_environment"):
        env = process.get(role)
        if isinstance(env, Mapping):
            selected = {str(k): v for k, v in env.items()
                        if not _PRIVATE.search(str(k)) and str(k) not in _NON_SCIENTIFIC_ENV
                        and isinstance(v, (str, int, float, bool))}
            if selected:
                configuration[role] = safe_detail(selected)
    if configuration:
        facts["injected_configuration"] = configuration
    times = sorted(float(t) for t in receipt.get("unit_times") or []
                   if isinstance(t, (int, float)) and not isinstance(t, bool))
    if times:
        middle = len(times) // 2
        facts["unit_time"] = {
            "count": len(times), "min_seconds": times[0], "max_seconds": times[-1],
            "median_seconds": times[middle] if len(times) % 2 else (times[middle-1] + times[middle]) / 2,
            "under_one_second": sum(t < 1 for t in times),
        }
    observations = reported_runtime_observations(receipt)
    if observations:
        facts["process_reported_observations"] = observations
    return facts


def failure_brief(failure: Mapping[str, Any]) -> dict:
    """A concrete root error, not traceback/repair-report duplication."""
    exception = failure.get("exception_source") or {}
    report = failure.get("repair_report") or {}
    result = _present({
        "attempt_id": failure.get("attempt_id"),
        "failure_stage": failure.get("failure_stage"),
        "error_type": failure.get("error_type"),
        "exception_source": exception,
        "recovered": failure.get("recovered"),
        "repair_attempt_id": failure.get("repair_attempt_id"),
        "infrastructure_error": failure.get("infrastructure_error"),
    })
    # A root exception supersedes outer CalledProcessError wrappers. If absent,
    # keep original error messages intact; do not invent a causal explanation.
    if not exception:
        result.update(_present({"errors": failure.get("errors")}))
    if report:
        result["targeted_test_report"] = _present({
            "observed_before": report.get("observed_before"),
            "observed_after": report.get("observed_after"),
            "agent_reported_passed": report.get("passed"),
        })
    return result


def evaluation_evidence(payload: Any) -> dict:
    """Drop artifact identity, not measured diagnostics or evaluation boundaries."""
    from .evidence import compact_proxy_evidence
    if not isinstance(payload, Mapping):
        return {}
    return compact_proxy_evidence({k: v for k, v in payload.items()
                                   if k not in _EVALUATOR_AUDIT_FIELDS})


def node_report(card: Mapping[str, Any], owner: Mapping[str, Any] | None = None,
                *, metric_name: str | None = None) -> dict:
    """Common persisted card, node memory, and planner node-query projection."""
    # It is idempotent: projected cards may be copied into bounded node memory.
    if card.get("report_version") == REPORT_VERSION:
        return deepcopy(dict(card))
    report = _present({
        "report_version": REPORT_VERSION,
        "node_id": card.get("node_id"),
        "operation": card.get("operation"),
        "parent_ids": card.get("parent_ids"),
        "direction": card.get("direction"),
        "method_family": card.get("method_family", card.get("actual_method_family")),
        "hypothesis": card.get("hypothesis"),
        "actual_summary": card.get("actual_summary"),
        "method_tags": card.get("method_tags"),
        "implementation_executed": card.get("implementation_executed"),
        "implementation_review_status": card.get("implementation_review_status"),
        "plan_alignment": card.get("plan_alignment"),
        "baseline_equivalent": card.get("baseline_equivalent"),
        "valid": card.get("valid"),
        "technical_valid": card.get("technical_valid"),
        "scientific_valid": card.get("scientific_valid"),
        "score": card.get("score"),
        "metric": metric_name,
        "delta_vs_best_parent": card.get("delta_vs_parent"),
        "phase_seconds": card.get("phase_seconds"),
    })
    if not report.get("actual_summary") and card.get("mechanism"):
        report["proposed_mechanism"] = card["mechanism"]
        report["description_source"] = "proposal_not_verified_actual_behavior"
    elif report.get("actual_summary"):
        report["description_source"] = (
            "audited_baseline" if card.get("node_id") == 0 else "implementation_review"
        )
    report["metric_variance"] = card.get("metric_variance")
    report["metric_variance_status"] = card.get("metric_variance_status", "unavailable")
    # A failed result is explicitly unavailable, never fabricated as zero.
    report["score"] = card.get("score")
    evaluations = card.get("evaluation_metrics") or []
    if evaluations:
        report["evaluation_metrics"] = deepcopy(evaluations)
    facts = execution_facts(owner) if owner is not None else card.get("execution_facts") or {}
    if facts:
        report["execution_facts"] = facts
    failures = card.get("attempt_failures", card.get("failures")) or []
    if failures:
        report["failures"] = [failure_brief(f) for f in failures]
    if owner is not None:
        evaluation = owner.get("evaluation") or owner.get("payload") or {}
        runs = evaluation.get("runs") or []
        if runs:
            compact_runs = []
            for run in runs:
                item = _present({k: run.get(k) for k in ("index", "seed", "metric", "valid", "errors")})
                auxiliary = evaluation_evidence(run.get("payload"))
                for key in (metric_name, "score", "metric_mean", "metric", "primary_metric"):
                    if key is not None:
                        auxiliary.pop(key, None)
                if auxiliary:
                    item["auxiliary_metrics"] = auxiliary
                compact_runs.append(item)
            report.pop("evaluation_metrics", None)
            report["evaluation_runs"] = compact_runs
        elif evaluation:
            auxiliary = evaluation_evidence(evaluation)
            for key in (metric_name, "score", "metric_mean", "metric", "primary_metric"):
                if key is not None:
                    auxiliary.pop(key, None)
            if auxiliary:
                report["evaluation_evidence"] = auxiliary
    if isinstance(card.get("node_id"), int):
        report["details"] = f"/history/nodes/node-{card['node_id']:03d}/details/"
    return without_judgments(safe_detail(report))
