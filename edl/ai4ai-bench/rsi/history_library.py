"""Research archive for completed nodes. Sessions and mutable controller state stay outside it.

There is one report per completed experiment. JSONL and meta are deterministic
projections, not independently authored memories. Raw evidence is disclosed only
when a reader opens a node package's details directory.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Mapping
import json
import math
import os
import re
import shutil
import time
import uuid

from .experience import attempt_failures, baseline_method_profile, evaluation_facts
from .node_reports import evaluation_evidence, execution_facts
from .review_evidence import ImageSources, _archive_logs, _write_receipt, sanitize
from .storage import atomic_json, read_json, sha256_file
from .report_presentation import decision_report
from .report_contract import evaluation_binding


def present(values: Mapping[str, Any]) -> dict[str, Any]:
    """Omit unavailable prose and collections, never erase observed false or zero."""
    return {str(k): sanitize(v) for k, v in values.items()
            if v is not None and v != "" and v != [] and v != {}}


def number(value: Any) -> float | None:
    if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def delta(value: Any, reference: Any, direction: str) -> float | None:
    value, reference = number(value), number(reference)
    if value is None or reference is None:
        return None
    return value - reference if direction == "max" else reference - value


def original_intent(owner: Mapping[str, Any]) -> str | None:
    plan, proposal = owner.get("action_plan") or {}, owner.get("proposal") or {}
    # Keep the planned question even when the implementation took another path.
    question = plan.get("research_question") or proposal.get("hypothesis")
    hypothesis = plan.get("mechanism_hypothesis")
    return " ".join(dict.fromkeys(str(s).strip() for s in (question, hypothesis)
                                  if isinstance(s, str) and s.strip())) or None


def design_outcome(owner: Mapping[str, Any]) -> dict:
    """Controller supplies the stage; an Agent's feasibility claim stays attributed."""
    if owner.get("failure_stage") != "agent_design":
        return {}
    reason = (owner.get("proposal") or {}).get("infeasible_reason")
    return present({
        "stage": "agent_design",
        "status": "reported_infeasible" if reason else "delivery_failed",
        "reason": reason or owner.get("errors"),
        "reason_source": "agent_report" if reason else "controller",
        "evidence_ref": "details/intent/proposal.json" if reason else "details/full-report.json",
    })


def scientific_review_prompt(task: str, node_id: int, deadline: float) -> str:
    return f"""STAGE: POST-RUN REPORT — node-{node_id:03d}, {task}
Deadline {deadline:.0f} Unix. The experiment is finished. This stage replaces the
design/repair instructions: inspect only; do not edit code, train, score, or propose
another experiment. Read /review-evidence/index.json for the final source, original
intent, executed settings, all attempts, and official proxy evaluation.
Read the final attempt's diagnostics/index.json and relevant training summaries or
per-unit records before treating a measured diagnostic as unavailable.
Read only /review-evidence and /workspace. The review bundle already includes selected
parent source and existing family profiles; the global history is not mounted in this stage.

Write for a future independent researcher. Describe the actual signal, transformation,
and point of impact, with decisive observations and limitations. Trace the executed
branch and exported state; exit zero is not proof that the mechanism was realized.
Follow the proposed change to the objective actually backpropagated, the parameter update,
or the exported construction. Check whether later code overwrites, reverses or never uses
it. A function call or printed configuration alone is insufficient; if the connection
cannot be established, record the specific uncertainty rather than certifying execution.
Distinguish code execution, realization of the intended intervention, and retention
in the evaluated artifact. A training-only intervention need not survive as inference
code. Keep proposed-but-untested mechanisms explicit to avoid repeated experiments.
Use the official proxy results as measured outcomes, not training reward as a score.
The cached baseline/node-000 is the evaluated shipped method under this search's
protocol, not the untrained starting model. Keep that result distinct from any
fixed-model starting score and from the selected parent; use their actual identities.
Compare gains or efficiency only within the same evaluation protocol and resource
budget, using execution-facts.json and the selected parents' execution.json.
Missing runtime facts stay unknown; official reference times cannot fill them.
Explore scores and Formal references are different experiments, not efficiency controls.
Separate observed changes from causal explanations. Coupled changes cannot identify
which mechanism caused a gain; matching step count alone does not prove identical
sampling distributions. Keep the method summary consistent with its limitations.
Classify the actual method relative to existing families, not its name or numerical
hyperparameter changes. Missing observations are unknown, not false or zero.
Read evaluation-binding.json and copy only its evaluation_id. The controller binds
the final attempt, code revision, artifact and full evaluation group, including all
repeated evaluator seeds. It supplies scores, protocol status and workload itself.
Do not re-read unchanged source already understood in this conversation; verify the
final repaired source, actual settings and necessary comparison evidence.

Use Write to save one JSON object to /submission/report.json with the following scientific content (system-owned scores,
IDs other than evaluation_id, time, and file inventories must not be copied):
{{
  "evaluation_id": "copy the exact ID from evaluation-binding.json",
  "method": {{"family": "actual mechanism label", "summary": "concise standalone description of the actual learning method and change from its parent", "tags": ["discriminative mechanisms"]}},
  "lessons": [{{"observation": "new measured observation", "scope": "what this supports and does not establish", "evidence_refs": ["file:line"]}}],
  "limitations": [{{"observation": "experiment-specific untested, inactive, rejected, restored or uncertain part affecting interpretation", "evidence_refs": ["file:line"]}}]
}}
Omit lessons or limitations when none are warranted; no placeholder observations.
Every lesson or limitation needs an evidence_refs array of actual evidence paths;
citations embedded in observation prose do not replace that array. Use index.json
and the final attempt's diagnostics index for exact paths; do not guess parent layouts.
References name existing files relative to /review-evidence; line numbers or ranges
are helpful when precise, and file-wide or comma-separated ranges are accepted.
Scope may be omitted when already explicit in the observation. Do not add filler.
Comparisons must cite both current and reference evidence. File existence is not
proof that an interpretation is correct. No implementation_executed,
baseline_equivalent, plan_alignment or blanket certification judgments.
Keep routine startup/export checks and result tables out of the method summary.
State each finding once: method describes the mechanism, lessons add measured
observations, limitations qualify their interpretation. Do not repeat score tables,
inherited setup or evidence inventories in prose. Merge overlapping observations
and omit a separate scope when the observation already states the boundary.
Keep limitations specific to this experiment; do not restate universal restrictions
such as the absence of hidden Formal results or weights. Failed attempts are already
recorded by the controller: lessons should convey new observations,
not repeat the repair transcript, code diff, method summary or inherited conclusions.
Report a measured difference without certifying a mechanism as effective or necessary.
Do not infer causal dominance, family superiority or new recommendations. Repeated
evaluator scores do not measure training-seed variability or reward-model calibration. An executed
and rejected mechanism is a tested outcome, not an unexecuted idea. Preserve that
distinction in the concrete observation and necessary limitation.
Intent is an experimental question, not a conclusion; unsupported parts stay
explicitly untested. Cite existing files from the index,
using their listed names. Keep the report concise. Earlier failures can coexist with a valid final score; report
their targeted resolution without certifying the whole method as correct.
"""


def normalize_scientific_review(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize current reports and read earlier reports during resume."""
    if not isinstance(payload.get("method"), Mapping):
        from .implementation_review import validate_review_payload
        normalized = validate_review_payload(payload, [])
        normalized.setdefault("limitations", [])
        normalized.setdefault("lessons", [])
        return normalized
    method = payload["method"]
    def boolean(value: Any) -> bool | None:
        # Accept an unambiguous JSON string spelling without turning missing
        # evidence into false. Models can follow a quoted schema literally.
        if isinstance(value, str):
            spelling = value.strip().lower()
            if spelling in {"true", "false"}:
                return spelling == "true"
            if spelling in {"null", "unknown"}:
                return None
        return value
    executed = boolean(payload.get("implementation_executed"))
    if executed not in (True, False, None) or isinstance(executed, (int, float)) and not isinstance(executed, bool):
        raise ValueError("execution must be boolean or unknown")
    summary = method.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("actual method summary is missing")
    family = method.get("family")
    family = family.strip() if isinstance(family, str) else None
    baseline_equivalent = boolean(payload.get("baseline_equivalent"))
    if baseline_equivalent is not None and not isinstance(baseline_equivalent, bool):
        raise ValueError("baseline equivalence must be boolean or unknown")
    def items(value: Any) -> list:
        # Optional descriptive fields are not scientific gates; never turn a
        # single sentence into a list of individual characters.
        if isinstance(value, list):
            return value
        return [value] if isinstance(value, (str, Mapping)) and value else []
    alignment = payload.get("plan_alignment", "unknown")
    if alignment not in {"matched", "partial", "diverged", "unknown"}:
        alignment = "unknown"
    return {
        **({"evaluation_id": payload["evaluation_id"]} if payload.get("evaluation_id") else {}),
        "implementation_executed": executed, "plan_alignment": alignment,
        "implementation": {"summary": summary.strip(), "method_tags": items(method.get("tags")),
                           "changed_components": []},
        "family": present({"name": family, "baseline_equivalent": baseline_equivalent}),
        "limitations": items(payload.get("limitations")),
        "lessons": items(payload.get("lessons")),
        "evidence": items(payload.get("evidence")),
    }


def archive_citation(value: Any) -> Any:
    """Make reviewer citations resolvable relative to the immutable node P."""
    if not isinstance(value, str):
        return value
    if value.startswith("/workspace/"):
        return "source/" + value.removeprefix("/workspace/")
    if value.startswith("/history/"):
        return value
    value = value.removeprefix("/review-evidence/")
    parent_source = re.match(r"references/parent-(\d+)/source/(.*)", value)
    if parent_source:
        return f"../node-{int(parent_source[1]):03d}/source/{parent_source[2]}"
    if value.startswith(("source/", "details/")):
        return value
    for source, destination in (("proxy-evaluation.json", "evaluation.json"),
                                ("execution-facts.json", "execution.json")):
        if value.startswith(source):
            value = destination + value[len(source):]
    # The final node receipt and each attempt receipt use one canonical name
    # in P. Reviewers sometimes use the root receipt's name for an attempt;
    # both spellings identify that attempt's same official proxy payload.
    value = re.sub(r"^(attempts/attempt-\d+/)(?:proxy|proxy-evaluation)\.json(?=:|$)",
                   r"\1evaluation.json", value)
    return "details/" + value


def research_failure(failure: Mapping[str, Any]) -> dict:
    """Keep a concrete failure/recovery lesson; raw wrappers stay in details."""
    exception = failure.get("exception_source") or {}
    test = failure.get("repair_report") or {}
    problem = exception.get("exception") or test.get("observed_before") or failure.get("errors")
    attempt = failure.get("attempt_id")
    return present({
        "attempt_id": attempt, "failure_stage": failure.get("failure_stage"),
        "error_type": failure.get("error_type"), "problem": problem,
        "recovered": failure.get("recovered"),
        "targeted_result": test.get("observed_after") if test.get("passed") is True else None,
        "details": f"details/attempts/attempt-{attempt:03d}/" if isinstance(attempt, int) else "details/",
    })


def archive_observations(entries: Any) -> Any:
    return [dict(entry, evidence_refs=[archive_citation(ref) for ref in entry["evidence_refs"]])
            if isinstance(entry, dict) and "evidence_refs" in entry else entry
            for entry in entries or []]


def build_report(owner: Mapping[str, Any], *, task: str, metric: str, direction: str,
                 parents: Mapping[int, Mapping[str, Any]], baseline: Mapping[str, Any]) -> dict:
    node_id = int(owner.get("node_id", 0))
    root = node_id == 0
    review = owner.get("implementation_review") or {}
    method = review.get("implementation") or {}
    family = review.get("family") or {}
    if root:
        profile = baseline_method_profile(task)
        family = {"name": profile["family"], "baseline_equivalent": True}
        method = {"summary": profile["summary"], "method_tags": profile.get("tags", [])}
    plan = owner.get("action_plan") or {}
    parent_ids = list(owner.get("parent_ids") or [])
    operation = "baseline" if root else plan.get("operation") or owner.get("mode")
    scores = evaluation_facts(owner)
    measured = number(owner.get("metric"))
    payload = owner.get("evaluation") or owner.get("payload") or {}
    result = {
        "evaluation_available": bool(payload),
        "completed": bool(owner.get("technical_valid", owner.get("valid"))) or bool(payload.get("runs")) and len(payload["runs"]) == payload.get("expected_count", len(payload["runs"])) and all(
            isinstance(r.get("payload"), dict) and r["payload"].get("partial") is not True
            and r["payload"].get("status") not in {"failed", "error"}
            for r in payload.get("runs", [])),
        "metric": metric, "direction": "higher is better" if direction == "max" else "lower is better",
        "valid": measured is not None and bool(owner.get("technical_valid", owner.get("valid"))),
        "score": measured,
        "repeats": scores["evaluation_metrics"],
        "variance": scores["metric_variance"] if len(scores["evaluation_metrics"]) > 1 else None,
        "variance_status": "measured" if len(scores["evaluation_metrics"]) > 1 else "not_estimated",
    }
    references = [(i, parents[i]) for i in parent_ids if i in parents]
    parent_changes = {str(i): change for i, p in references
                      if (change := delta(measured, p.get("metric"), direction)) is not None}
    if parent_changes:
        result["delta_vs_parents"] = parent_changes
    change = delta(measured, baseline.get("metric"), direction)
    if not root and change is not None:
        result["delta_vs_baseline"] = change
    runs = payload.get("runs") or []
    auxiliary = []
    for run in runs:
        details = evaluation_evidence(run.get("payload") or {})
        for name in (metric, "metric", "metric_mean", "primary_metric", "score"):
            details.pop(name, None)
        if details:
            auxiliary.append(present({"seed": run.get("seed"), "metrics": details}))
    if auxiliary:
        result["auxiliary"] = auxiliary
    elif payload and not runs:
        details = evaluation_evidence(payload)
        for name in (metric, "metric", "metric_mean", "primary_metric", "score"):
            details.pop(name, None)
        if details:
            result["auxiliary"] = details
    facts = execution_facts(owner)
    runtime = present({
        "training_seconds": facts.get("training_seconds"),
        "completed_units": facts.get("completed_units"),
        "work_unit": facts.get("primary_work_unit"), "counters": facts.get("counters"),
        "throughput": facts.get("throughput"), "throughput_unit": facts.get("throughput_unit"),
        "peak_memory_mib": facts.get("peak_memory_mib"),
        "observations": facts.get("process_reported_observations"),
        "actual_parameters": facts.get("injected_configuration"),
    })
    phases = owner.get("phases") or {}
    attempts = owner.get("attempts") or []
    phase_names = set(phases) | {name for attempt in attempts for name in attempt.get("phases", {})}
    phase_costs = {}
    for name in sorted(phase_names):
        measured_phase = number((phases.get(name) or {}).get("elapsed_seconds"))
        if measured_phase is None:
            pieces = [number((attempt.get("phases", {}).get(name) or {}).get("elapsed_seconds"))
                      for attempt in attempts]
            observed = [piece for piece in pieces if piece is not None]
            measured_phase = sum(observed) if observed else None
        if measured_phase is not None:
            phase_costs[name] = measured_phase
    if phase_costs:
        runtime["phase_seconds"] = phase_costs
    if number(owner.get("elapsed_seconds")) is not None:
        runtime["wall_clock_seconds"] = number(owner["elapsed_seconds"])
    if root:
        runtime = present({"cache_reused": owner.get("cache_reused", owner.get("cached")),
                           "reference_training_seconds": runtime.get("training_seconds")})
    failures = [research_failure(f) for f in attempt_failures(owner)]
    report = present({
        **evaluation_binding(owner),
        "node_id": node_id, "operation": operation, "parent_ids": parent_ids,
        "intent": "Fixed shipped method under the same scientific protocol." if root else original_intent(owner),
        "method": present({"family": family.get("name"), "summary": method.get("summary"),
                           "tags": method.get("method_tags"),
                           "baseline_equivalent": family.get("baseline_equivalent")}),
        "implementation_executed": True if root else review.get("implementation_executed"),
        "plan_alignment": "matched" if root else review.get("plan_alignment", "unknown"),
        "limitations": archive_observations(review.get("limitations")), "result": result,
        "runtime": runtime, "failures": failures, "lessons": archive_observations(review.get("lessons")),
        "design_outcome": design_outcome(owner),
        "evidence": present({"code": "source/", "details": "details/",
                     "citations": [archive_citation(v) for v in review.get("evidence", [])]}),
    })
    # Unknown realization is explicit, not inferred from an available score.
    report["implementation_executed"] = True if root else review.get("implementation_executed")
    report["parent_ids"] = parent_ids
    return report


def _atomic_jsonl(path: Path, reports: list[dict]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                                 for r in reports), encoding="utf-8")
    os.replace(temporary, path)


def _aggregate(rows: list[dict], direction: str) -> dict:
    scored = [r for r in rows if r["result"]["valid"]]
    eligible = scored
    key = lambda r: r["result"]["score"]
    best = (max(eligible, key=key) if direction == "max" else min(eligible, key=key)) if eligible else None
    failed_attempts = [f for r in rows for f in r.get("failures", [])]
    node_count = len(rows)
    child_deltas = [r["result"]["delta_vs_parents"][str(r["parent_ids"][0])]
                    for r in eligible if r.get("parent_ids")
                    and r["operation"] not in {"new_direction", "draft"}
                    and str(r["parent_ids"][0]) in r["result"].get("delta_vs_parents", {})]
    baseline_deltas = [r["result"]["delta_vs_baseline"] for r in eligible
                       if "delta_vs_baseline" in r["result"]]
    return present({
        "nodes": len(rows), "scored": len(scored),
        "program_failures": sum(bool(r.get("failures")) for r in rows),
        "repaired_nodes": sum(any(f.get("recovered") is True for f in r.get("failures", [])) for r in rows),
        "score_valid_rate": len(scored) / node_count if node_count else None,
        "failed_attempts": len(failed_attempts),
        "targeted_recovery_rate": sum(f.get("recovered") is True for f in failed_attempts) / len(failed_attempts) if failed_attempts else None,
        "failure_types": dict(Counter(f.get("error_type", "unknown") for f in failed_attempts)),
        "parent_improvements": sum(v > 0 for v in child_deltas),
        "mean_parent_delta": sum(child_deltas) / len(child_deltas) if child_deltas else None,
        "mean_baseline_delta": sum(baseline_deltas) / len(baseline_deltas) if baseline_deltas else None,
        "best_node": best["node_id"] if best else None,
        "best_score": best["result"]["score"] if best else None,
        "phase_seconds": {phase: sum((r.get("runtime", {}).get("phase_seconds") or {}).get(phase, 0)
                                      for r in rows)
                          for phase in sorted({p for r in rows for p in r.get("runtime", {}).get("phase_seconds", {})})},
    })


def build_meta(reports: list[dict], *, direction: str, wall_clock: float, remaining: float) -> dict:
    # Accept the public results[] schema as well as complete audit records.
    reports = [dict(r, result=(dict(r["results"][-1], valid=r["results"][-1]["protocol_valid"])
                              if r["results"] else {"valid": False, "score": None}),
                    runtime={"phase_seconds": (r["results"][-1] if r["results"] else {}).get("phase_seconds", {})})
               if "results" in r else r for r in reports]
    candidates = [r for r in reports if r["node_id"] != 0]
    groups = {r.get("method", {}).get("family", "unclassified") for r in reports}
    operations = {r["operation"] for r in candidates}
    global_ = _aggregate(candidates, direction)
    overall = _aggregate(reports, direction)
    # Candidate counts/costs exclude the cached root, but the global best must
    # still be the root when all candidates degrade.
    for key in ("best_node", "best_score"):
        if key in overall:
            global_[key] = overall[key]
    # Global feedback routes to reports; scientific interpretations stay node-local.
    feedback = [present({
        "node_id": r["node_id"], "operation": r["operation"],
        "design_outcome": r.get("design_outcome"),
        "report_ref": f'nodes/node-{r["node_id"]:03d}/report.json',
    }) for r in candidates if r.get("design_outcome") or r.get("limitations")]
    return {
        "direction": "higher is better" if direction == "max" else "lower is better",
        "global": global_,
        "methods": {f: {**_aggregate([r for r in reports if r.get("method", {}).get("family", "unclassified") == f], direction),
                         "node_ids": [r["node_id"] for r in reports if r.get("method", {}).get("family", "unclassified") == f]}
                    for f in sorted(groups)},
        "operations": {op: _aggregate([r for r in candidates if r["operation"] == op], direction) for op in sorted(operations)},
        "score_history": [present({"node_id": r["node_id"], "score": r["result"]["score"],
                                   "valid": r["result"]["valid"],
                                   "delta_vs_baseline": r["result"].get("delta_vs_baseline")}) for r in candidates],
        # Phase totals represent work, not elapsed time: overlapping design is
        # intentionally NOT summed into this canonical wall-clock ledger.
        "budget": {"wall_clock_seconds": wall_clock, "remaining_seconds": remaining},
        **({"experiment_feedback": feedback} if feedback else {}),
    }


def _package_source(controller: Any, state: dict, owner: dict, target: Path) -> dict:
    target.mkdir(parents=True, exist_ok=True)
    node_id = int(owner.get("node_id", 0))
    if node_id and not owner.get("method_patch_path"):
        return {"available": False, "reason": "no validated candidate submission"}
    cache_root = controller.run_root / "archive-source-cache"
    source = ImageSources(controller, state, cache_root, time.time() + 120)
    source(node_id)
    stored = read_json(cache_root / f"node-{node_id:03d}.json", {})
    files = stored.get("files") or {}
    if not files:
        raise ValueError("archive source reconstruction returned no files")
    manifest = []
    for name, text in sorted(files.items()):
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe archive source path")
        destination = target / str(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")
        manifest.append({"path": name, "sha256": sha256_file(destination)})
    return {"available": True, "identity": stored.get("identity"), "files": manifest}


def _package_details(controller: Any, owner: dict, destination: Path) -> None:
    records = {
        "intent.json": {"research_plan": owner.get("action_plan"),
                        "proposal": owner.get("proposal")},
        "evaluation-binding.json": evaluation_binding(owner),
        "intent/research-plan.json": owner.get("action_plan"),
        "intent/proposal.json": owner.get("proposal"),
        "evaluation.json": owner.get("evaluation") or owner.get("payload"),
        "review.json": owner.get("implementation_review"),
        "execution.json": execution_facts(owner),
    }
    for name, record in records.items():
        if record:
            atomic_json(destination / name, sanitize(record))
    review_root = controller.nodes_dir / f"node-{int(owner.get('node_id', 0)):03d}" / "artifacts/review-evidence"
    if review_root.is_dir():
        for name in ("attempts", "intent"):
            if (review_root / name).is_dir():
                shutil.copytree(review_root / name, destination / name, dirs_exist_ok=True)
        for receipt in (destination / "attempts").glob("*/proxy.json"):
            os.replace(receipt, receipt.with_name("evaluation.json"))
            # Older review bundles had both the full proxy payload and this
            # derived status projection. The complete payload already keeps it.
            status = receipt.with_name("evaluation-status.json")
            if status.is_file():
                status.unlink()
        for reference in (review_root / "references").rglob("*.json"):
            if "source" not in reference.relative_to(review_root / "references").parts:
                atomic_json(destination / reference.relative_to(review_root),
                            sanitize(read_json(reference)))
        index = sanitize(read_json(review_root / "index.json", {}))
        index.update(source="../source/", execution_facts="execution.json", proxy_evaluation="evaluation.json")
        for parent in index.get("parents", []):
            parent["source"] = f"../../node-{int(parent['node_id']):03d}/source/"
        atomic_json(destination / "index.json", index)
    # Controller audit remains in the original state, outside research memory.
    for attempt in owner.get("attempts") or []:
        number_ = int(attempt.get("attempt", 0))
        out = destination / "attempts" / f"attempt-{number_:03d}"
        if not (out / "phases.json").is_file():
            atomic_json(out / "phases.json", sanitize(attempt.get("phases") or {}))
        if not (out / "runtime.json").is_file():
            _write_receipt(out, attempt.get("runtime_receipt") or {})
        if attempt.get("root"):
            root = Path(attempt["root"])
            for name in ("failure.json", "repair_report.json", "repair_test.sh", "preflight.json", "proxy.json"):
                file = root / "artifacts" / name
                target = out / ("evaluation.json" if name == "proxy.json" else name)
                if file.is_file() and not target.is_file():
                    if file.suffix == ".json": atomic_json(target, sanitize(read_json(file)))
                    else: target.write_text(sanitize(file.read_text()), encoding="utf-8")
            if not (out / "logs/archive").is_dir():
                _archive_logs(root / "execution-logs.tar.gz", out / "logs/archive")


def publish_history(controller: Any, state: dict) -> list[dict]:
    root = controller.run_root / "history"
    root.mkdir(parents=True, exist_ok=True)
    from .oec.capabilities import load_capability_index
    atomic_json(root / "scientific_capabilities.json", load_capability_index(controller.spec.name))
    baseline = dict(state.get("baseline") or {}, node_id=0)
    owners = ([baseline] if baseline.get("metric") is not None else []) + [
        o for o in state.get("nodes", []) if o.get("status") == "complete" and o.get("archive_ready")]
    parents = {int(o["node_id"]): o for o in owners}
    reports = []
    audit_reports = []
    for owner in sorted(owners, key=lambda o: int(o["node_id"])):
        node_id = int(owner["node_id"])
        package = root / "nodes" / f"node-{node_id:03d}"
        if not package.exists():
            temporary = root / "nodes" / f".node-{node_id:03d}-{uuid.uuid4().hex}.tmp"
            temporary.mkdir(parents=True)
            try:
                identity = _package_source(controller, state, owner, temporary / "source")
                _package_details(controller, owner, temporary / "details")
                atomic_json(temporary / "details/source-identity.json", identity)
                full_report = build_report(owner, task=controller.spec.name, metric=controller.spec.proxy_metric,
                                           direction=controller.spec.direction, parents=parents, baseline=baseline)
                atomic_json(temporary / "details/full-report.json", full_report)
                detail_index = read_json(temporary / "details/index.json", {}) or {}
                detail_index["full_report"] = {"path": "full-report.json", "paths_relative_to": ".."}
                atomic_json(temporary / "details/index.json", detail_index)
                report = decision_report(full_report)
                atomic_json(temporary / "report.json", report)
                os.replace(temporary, package)
            except BaseException:
                shutil.rmtree(temporary, ignore_errors=True)
                raise
        full = read_json(package / "details/full-report.json", {})
        if not full:
            full = build_report(owner, task=controller.spec.name, metric=controller.spec.proxy_metric,
                                direction=controller.spec.direction, parents=parents, baseline=baseline)
        audit_reports.append(full)
        # Re-project old report packages on explicit resume, without rewriting
        # their original review or evaluator receipts.
        projected = decision_report(full)
        if read_json(package / "report.json") != projected:
            atomic_json(package / "report.json", projected)
        if not (package / "details/intent.json").exists():
            atomic_json(package / "details/intent.json", sanitize({
                "research_plan": owner.get("action_plan"), "proposal": owner.get("proposal")}))
        reports.append(projected)
    _atomic_jsonl(root / "experience_cards.jsonl", reports)
    lessons = controller.reliable_failure_memory(
        state, before_node_id=max((int(n["node_id"]) for n in state.get("nodes", [])), default=0) + 1,
    )
    for key, lesson in lessons.items():
        node, attempt = key.split("-attempt-")
        lesson["evidence"] = {
            "failure": f"nodes/{node}/details/attempts/attempt-{attempt}/failure.json",
            "repair": f"nodes/{node}/details/attempts/attempt-{int(attempt)+1:03d}/repair_report.json",
        }
    atomic_json(root / "failure.json", lessons)
    atomic_json(root / "meta.json", build_meta(audit_reports, direction=controller.spec.direction,
                wall_clock=float(state.get("elapsed_seconds", 0)), remaining=controller.remaining(state)))
    state["history_library"] = {"path": "history", "completed_nodes": [r["node_id"] for r in reports]}
    from .stage_views import refresh_stage_views
    refresh_stage_views(controller.run_root, state, nodes_dir=controller.nodes_dir)
    return reports
