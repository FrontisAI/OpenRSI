"""Post-run scientific closure for a successfully evaluated candidate.

The controller proves that the candidate execution path completed.  A read-only
review model then describes the final, repaired implementation and assigns its
scientific family.  The review cannot edit code, retrain, evaluate, or see the
 hidden final data. Official proxy evidence is visible for scientific interpretation.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from .experience import baseline_method_profile
from .review_evidence import build_review_evidence
from .runtime_observations import latest_runtime_receipt as _runtime_receipt, reported_runtime_observations
from .storage import atomic_json, read_json, sha256_file


IMPLEMENTATION_REVIEW_VERSION = "6.9.6.report2"
IMPLEMENTATION_REVIEW_WATCHDOG_SECONDS = 480
_ALIGNMENTS = {"matched", "partial", "diverged"}
_CREDENTIAL_ENV_RE = re.compile(
    r"API_KEY|PASSWORD|PASSWD|SECRET|CREDENTIAL|PRIVATE_KEY|"
    r"^(?:TOKEN|HF_TOKEN|HUGGINGFACE_HUB_TOKEN|AUTHORIZATION)$|"
    r"(?:^|_)(?:ACCESS|AUTH|BEARER)_TOKEN(?:_|$)",
    re.IGNORECASE,
)


def _strings(value: Any, *, field: str, optional: bool = False) -> list[str]:
    if value is None and optional:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        if optional:
            return []
        raise ValueError(f"{field} must be a list")
    return list(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))


def normalize_review_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Canonicalize presentation differences without inventing scientific claims.

    Descriptive lists may be absent, null or a single string. Execution and
    alignment judgments remain required; only unambiguous spellings are fixed.
    Keep this at the runner boundary too, so already-running controllers receive
    canonical results without being restarted or weakening their validation.
    """
    result = dict(payload)
    for section, fields, text_field in (
        ("implementation", ("changed_components", "method_tags"), "summary"),
        ("family", ("closest",), "name"),
    ):
        value = result.get(section)
        value = dict(value) if isinstance(value, Mapping) else {
            text_field: value if isinstance(value, str) else None,
        }
        for field in (text_field, *fields, *(
            ("rationale", "baseline_equivalent") if section == "family" else ()
        )):
            if value.get(field) is None and field in result:
                value[field] = result[field]
        if section == "family" and "baseline_equivalent" in result:
            nested = value.get("baseline_equivalent")
            top_level = result["baseline_equivalent"]
            if nested is not None and str(nested).strip().lower() != str(top_level).strip().lower():
                raise ValueError("conflicting baseline_equivalent judgments")
        for field in fields:
            value[field] = _strings(
                value.get(field), field=f"{section}.{field}", optional=True,
            )
        result[section] = value
    if "evidence" in result:
        result["evidence"] = _strings(result["evidence"], field="evidence")
    for owner, field in ((result, "implementation_executed"), (result.get("family"), "baseline_equivalent")):
        if isinstance(owner, dict) and isinstance(owner.get(field), str):
            spelling = owner[field].strip().lower()
            if spelling in {"true", "false"}:
                owner[field] = spelling == "true"
    if isinstance(result.get("plan_alignment"), str):
        result["plan_alignment"] = result["plan_alignment"].strip().lower()
    family = result.get("family")
    if isinstance(family, dict) and isinstance(family.get("name"), str):
        family["name"] = re.sub(r"[^\w]+", "_", family["name"].strip().lower()).strip("_")
    return result


def validate_review_payload(
    payload: Mapping[str, Any], existing_families: list[str]
) -> dict[str, Any]:
    payload = normalize_review_payload(payload)
    executed = payload.get("implementation_executed")
    if not isinstance(executed, bool):
        raise ValueError("implementation_executed must be boolean")
    alignment = str(payload.get("plan_alignment") or "")
    if alignment not in _ALIGNMENTS:
        raise ValueError("plan_alignment must be matched, partial, or diverged")
    implementation = payload.get("implementation")
    family_payload = payload.get("family")
    if not isinstance(implementation, Mapping):
        raise ValueError("implementation must be an object")
    if not isinstance(family_payload, Mapping):
        raise ValueError("family must be an object")
    family = str(family_payload.get("name") or "").strip()
    if not family:
        raise ValueError("review must identify the actual method family")
    baseline_equivalent = family_payload.get("baseline_equivalent")
    if baseline_equivalent is not None and not isinstance(baseline_equivalent, bool):
        raise ValueError("family.baseline_equivalent must be boolean")
    summary = str(implementation.get("summary") or "").strip()
    rationale = str(family_payload.get("rationale") or "").strip()
    if not summary:
        raise ValueError("review must describe the actual implementation")
    evidence = _strings(payload.get("evidence"), field="evidence")
    if not evidence:
        raise ValueError("review must provide execution evidence")
    return {
        "implementation_executed": executed,
        "plan_alignment": alignment,
        "implementation": {
            "summary": summary,
            "changed_components": _strings(
                implementation.get("changed_components"),
                field="implementation.changed_components",
            ),
            "method_tags": _strings(
                implementation.get("method_tags"),
                field="implementation.method_tags",
            ),
        },
        "family": {
            "name": family,
            "closest": _strings(
                family_payload.get("closest"),
                field="family.closest",
            ),
            "rationale": rationale,
            "baseline_equivalent": baseline_equivalent,
        },
        "evidence": evidence,
    }


def _review_environment(value: Any) -> dict[str, Any]:
    """Expose executed scientific settings, never authentication settings."""
    if not isinstance(value, Mapping):
        return {}
    return {
        str(key): item
        for key, item in value.items()
        if not _CREDENTIAL_ENV_RE.search(str(key))
        and isinstance(item, (str, int, float, bool, type(None)))
    }


def controller_execution_facts(node: Mapping[str, Any], patch: Path) -> dict[str, Any]:
    """Return execution facts plus explicitly process-reported observations."""

    receipt = _runtime_receipt(node)
    metrics = receipt.get("metrics") if isinstance(receipt, Mapping) else {}
    if not isinstance(metrics, Mapping):
        metrics = {}
    process = receipt.get("process") if isinstance(receipt, Mapping) else {}
    if not isinstance(process, Mapping):
        process = {}
    facts = {
        "candidate_admitted": bool((node.get("candidate_admission") or {}).get("accepted")),
        "candidate_patch_nonempty": patch.is_file() and patch.stat().st_size > 0,
        "candidate_patch_sha256": sha256_file(patch) if patch.is_file() else None,
        "runtime_status": receipt.get("status") if isinstance(receipt, Mapping) else None,
        "runtime_baseline": receipt.get("baseline") if isinstance(receipt, Mapping) else None,
        "runtime_source": receipt.get("source") if isinstance(receipt, Mapping) else None,
        "completed_units": receipt.get("completed_units") if isinstance(receipt, Mapping) else None,
        "checkpoint_valid": receipt.get("checkpoint_valid") if isinstance(receipt, Mapping) else None,
        "implementation_path": metrics.get("implementation_path"),
        "runtime_controller_environment": _review_environment(
            process.get("controller_environment")
        ),
        "runtime_method_environment": _review_environment(
            process.get("method_environment")
        ),
    }
    facts["controller_execution_proven"] = bool(
        facts["candidate_admitted"]
        and facts["candidate_patch_nonempty"]
        and facts["runtime_status"] == "success"
        and facts["runtime_baseline"] is False
        and facts["runtime_source"] == "controller_continuous_process_protocol"
        and isinstance(facts["completed_units"], int)
        and facts["completed_units"] > 0
        and facts["checkpoint_valid"] is True
        and facts["implementation_path"] == "/workspace/rsi_method/method.py"
    )
    observations = reported_runtime_observations(receipt)
    if observations:
        facts["runtime_reported_observations"] = observations
    return facts


def _existing_families(state: Mapping[str, Any], task: str) -> list[str]:
    names = {baseline_method_profile(task)["family"]}
    for node in state.get("nodes") or []:
        review = node.get("implementation_review") or {}
        nested = review.get("family") if isinstance(review.get("family"), Mapping) else {}
        family = nested.get("name") or review.get("actual_method_family")
        if review.get("review_status") == "complete" and isinstance(family, str):
            names.add(family)
    return sorted(names)


def _existing_family_profiles(
    state: Mapping[str, Any], task: str, parent_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Keep a stable family example and the actual selected parents, score-blind."""
    selected_ids = set(parent_ids or [])
    baseline = baseline_method_profile(task)
    profiles = {
        baseline["family"]: {
            "name": baseline["family"], "node_id": 0,
            "summary": baseline["summary"], "method_tags": baseline["tags"],
            "profile_role": "family_anchor_and_parent" if 0 in selected_ids else "family_anchor",
        }
    }
    selected_parents = {}
    for node in state.get("nodes") or []:
        review = node.get("implementation_review") or {}
        if review.get("review_status") != "complete":
            continue
        family = review.get("family") or {}
        name = family.get("name") or review.get("actual_method_family")
        if not isinstance(name, str) or name == baseline["family"]:
            continue
        implementation = review.get("implementation") or {}
        profile = {
            "name": name, "node_id": node.get("node_id"),
            "profile_role": "family_anchor",
            "summary": implementation.get("summary") or review.get("actual_summary"),
            "changed_components": implementation.get("changed_components") or review.get("actual_changed_components") or [],
            "method_tags": implementation.get("method_tags") or review.get("actual_method_tags") or [],
        }
        observations = reported_runtime_observations(_runtime_receipt(node))
        if observations:
            profile["runtime_reported_observations"] = observations
        profiles.setdefault(name, profile)
        if node.get("node_id") in selected_ids:
            selected_parents[(name, node["node_id"])] = dict(profile, profile_role="selected_parent")
    result = [profiles[name] for name in sorted(profiles)]
    for (name, node_id), profile in sorted(selected_parents.items()):
        if profiles[name]["node_id"] == node_id:
            profiles[name]["profile_role"] = "family_anchor_and_parent"
        else:
            result.append(profile)
    return result


def run_cc_review(controller: Any, evidence: Path, artifacts: Path,
                  task: str, node_id: int, deadline: float) -> dict[str, Any]:
    from .history_library import scientific_review_prompt
    prompt = artifacts / "implementation-review-prompt.md"
    prompt.write_text(scientific_review_prompt(task, node_id, deadline), encoding="utf-8")
    output = artifacts / "review-agent"
    agent_root = artifacts.parent / "worker-logs" / "agent"
    saved = read_json(agent_root / "state.json", {})
    if not saved.get("session_id"):
        raise RuntimeError("design conversation missing; cannot replace it with a new review session")
    command = [
        sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/research_stage_runner.py"),
        "--stage", "review", "--history", str(controller.run_root / "history"),
        "--resume-home", str(agent_root / "claude-home"), "--resume-id", saved["session_id"],
        "--ai4ai-root", str(controller.ai4ai_root), "--evidence", str(evidence),
        "--output", str(output), "--instruction", str(prompt), "--image", controller.image,
        "--model", controller.model, "--effort", controller.effort,
        "--docker-runtime", controller.docker_runtime, "--deadline-unix", str(deadline),
    ]
    with (artifacts / "implementation-review-runner.log").open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                timeout=max(1, deadline-time.time()) + 30)
    if result.returncode:
        raise RuntimeError("Claude Code implementation review failed; inspect implementation-review-runner.log")
    return json.loads((output / "result.json").read_text())


def review_completed_implementation(
    controller: Any,
    state: dict[str, Any],
    node: dict[str, Any],
    artifacts: Path,
    patch: Path,
) -> dict[str, Any]:
    """Run one post-score, non-mutating closure and persist its audited result."""

    started = time.time()
    deadline = started + IMPLEMENTATION_REVIEW_WATCHDOG_SECONDS
    facts = controller_execution_facts(node, patch)
    families = _existing_families(state, controller.spec.name)
    errors: list[str] = []
    reviewed: dict[str, Any] | None = None
    evidence_seconds = 0.0
    agent_seconds = 0.0
    agent_started: float | None = None

    if facts["controller_execution_proven"]:
        try:
            evidence = build_review_evidence(
                controller, state, node, artifacts, facts, deadline,
                _existing_family_profiles(state, controller.spec.name, node.get("parent_ids") or []),
                include_proxy=True,
            )
            evidence_seconds = time.time() - started
            agent_started = time.time()
            try:
                from .history_library import normalize_scientific_review
                raw_review = run_cc_review(
                    controller, evidence, artifacts, controller.spec.name,
                    int(node["node_id"]), deadline,
                )
                from .report_contract import normalize_report_payload
                raw_review, _ = normalize_report_payload(raw_review, evidence)
                reviewed = normalize_scientific_review(raw_review)
            finally:
                agent_seconds = time.time() - agent_started
        except Exception as exc:  # stored as a scientific closure failure, not a trainer failure
            if agent_started is None:
                evidence_seconds = time.time() - started
            errors.append(f"{type(exc).__name__}: {exc}")
    else:
        errors.append("controller could not prove that candidate-specific runtime path completed")

    if reviewed is not None and reviewed["family"].get("name"):
        family_name = reviewed["family"]["name"]
        reviewed["family"]["novelty"] = (
            "existing" if family_name in families else "new"
        )
    finished = time.time()
    result = {
        "review_version": IMPLEMENTATION_REVIEW_VERSION,
        "review_status": "complete" if reviewed is not None else "incomplete",
        "task": controller.spec.name,
        "node_id": int(node["node_id"]),
        "elapsed_seconds": finished - started,
        "backend": "claude_code_read_only",
        "timing": {
            "evidence_seconds": evidence_seconds,
            "agent_seconds": agent_seconds,
            "total_seconds": finished - started,
        },
    }
    if reviewed is not None:
        result.update({key: reviewed[key] for key in (
            "evaluation_id", "implementation", "family", "evidence", "limitations", "lessons",
        ) if key in reviewed})
    if errors:
        result["errors"] = errors
    atomic_json(artifacts / "implementation_review.json", result)
    node["implementation_review"] = result
    node.pop("implementation_executed", None)
    node.setdefault("phases", {})["implementation_review"] = {
        "allocated_seconds": IMPLEMENTATION_REVIEW_WATCHDOG_SECONDS,
        "started_unix": started,
        "deadline_unix": deadline,
        "finished_unix": finished,
        "elapsed_seconds": finished - started,
        "exit_code": 0 if not errors else 1,
        "exit_reason": "normal" if not errors else "review_incomplete",
        "timed_out": finished >= deadline,
        "status": "complete" if not errors else "incomplete",
        "evidence_seconds": evidence_seconds,
        "agent_seconds": agent_seconds,
    }
    controller.charge(state, "implementation_review", finished - started)
    return result
