"""Evidence and prompts for Formal design."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Iterable

from .storage import atomic_json, copy_small, sha256_file
from .prompting import search_proxy_note
from .report_contract import without_judgments


FORMAL_DESIGN_TARGET_SECONDS = 1_500
FORMAL_DESIGN_WATCHDOG_SECONDS = 1_800
FORMAL_DESIGN_POLICY_VERSION = "6.9.0"

_EVIDENCE_SUFFIXES = {".json", ".jsonl", ".patch", ".txt"}
_EVIDENCE_NAMES = {
    "proposal.json",
    "worker-proposal.json",
    "manifest.json",
    "method.patch",
    "candidate.patch",
    "action_plan.json",
    "research_intent.json",
    "implementation.json",
    "implementation_review.json",
    "run_outcome.json",
    "proxy.json",
    "attempts.json",
    "experience_card.json",
    "failure.json",
    "preflight.json",
    "training_metrics.json",
    "schedule_plan.json",
    "selection_receipt.json",
}


def explore_admission_budget(total_budget_seconds: int) -> int:
    """Reserve one independent half-hour stage for Formal synthesis."""

    return max(0, int(total_budget_seconds) - FORMAL_DESIGN_WATCHDOG_SECONDS)


def _phase_seconds(owner: dict[str, Any]) -> dict[str, float | None]:
    return {
        name: phase.get("elapsed_seconds")
        for name, phase in (owner.get("phases") or {}).items()
        if isinstance(phase, dict)
    }


def compact_node_result(owner: dict[str, Any]) -> dict[str, Any]:
    """Keep scientific and execution facts while dropping host-only bulk."""

    return {
        "node_id": owner.get("node_id"),
        "operation": owner.get("mode"),
        "parent_ids": list(owner.get("parent_ids") or []),
        "status": owner.get("status"),
        "valid": bool(owner.get("valid")),
        "technical_valid": bool(owner.get("technical_valid")),
        "metric": owner.get("metric"),
        "selection_score": owner.get("selection_score"),
        "metric_variance": (owner.get("evaluation") or {}).get("metric_variance"),
        "implementation_review": without_judgments(owner.get("implementation_review")),
        "action_plan": owner.get("action_plan"),
        "proposal": owner.get("proposal"),
        "evaluation": owner.get("evaluation"),
        "errors": list(owner.get("errors") or []),
        "failure_stage": owner.get("failure_stage"),
        "repair_attempts": int(owner.get("repair_attempts") or 0),
        "phase_seconds": _phase_seconds(owner),
        "attempts": list(owner.get("attempts") or []),
    }


def _copy_selected_files(source: Path, destination: Path) -> list[dict[str, Any]]:
    copied: list[dict[str, Any]] = []
    if not source.is_dir():
        return copied
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if path.name not in _EVIDENCE_NAMES and path.suffix not in _EVIDENCE_SUFFIXES:
            continue
        relative = path.relative_to(source)
        # Scientific records only: nested review sandboxes duplicate the same
        # evidence and may contain old conversations or session configuration.
        if any(part in {"review-agent", "review-evidence", "claude-home",
                        "worker-out", "worker-logs", "controller-prep",
                        "checkpoints", "checkpoint", "cache", "session-env"}
               for part in relative.parts):
            continue
        target = destination / relative
        copy_small(path, target)
        copied.append(
            {
                "path": str(target),
                "bytes": target.stat().st_size,
                "sha256": sha256_file(target),
            }
        )
    return copied


def _copy_attempt_artifacts(node_root: Path, destination: Path) -> list[dict[str, Any]]:
    copied: list[dict[str, Any]] = []
    attempts = node_root / "attempts"
    if not attempts.is_dir():
        return copied
    for attempt in sorted(attempts.glob("attempt-*")):
        artifacts = attempt / "artifacts"
        copied.extend(
            _copy_selected_files(
                artifacts,
                destination / attempt.name / "artifacts",
            )
        )
    return copied


def build_formal_design_evidence(
    *,
    run_root: Path,
    nodes_dir: Path,
    state: dict[str, Any],
    destination: Path,
    task: str,
    proxy_metric: str,
    direction: str,
    source_node_id: int,
    formal_timing: dict[str, int],
) -> Path:
    """Freeze all lightweight Explore results for one Formal-design Agent.

    Checkpoints, generated samples, caches, raw model weights and hidden/final data
    are intentionally excluded. Every retained score, proposal, patch, review,
    failure receipt and timing record remains available on demand.
    """

    if (destination / "context.json").is_file():
        return destination
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    copied: list[dict[str, Any]] = []

    for name in ("strategy_board.json", "experience_cards.jsonl"):
        source = run_root / name
        if source.is_file():
            target = temporary / name
            copy_small(source, target)
            copied.append(
                {"path": str(target), "bytes": target.stat().st_size, "sha256": sha256_file(target)}
            )

    baseline = state.get("baseline") or {}
    atomic_json(temporary / "baseline" / "result.json", compact_node_result(baseline))
    copied.extend(
        _copy_selected_files(
            run_root / "baseline" / "artifacts",
            temporary / "baseline" / "artifacts",
        )
    )

    node_index: list[dict[str, Any]] = []
    for owner in sorted(state.get("nodes") or [], key=lambda item: int(item["node_id"])):
        node_id = int(owner["node_id"])
        node_name = f"node-{node_id:03d}"
        source_root = nodes_dir / node_name
        target_root = temporary / "nodes" / node_name
        atomic_json(target_root / "result.json", compact_node_result(owner))
        copied.extend(_copy_selected_files(source_root / "artifacts", target_root / "artifacts"))
        copied.extend(_copy_attempt_artifacts(source_root, target_root / "attempts"))
        node_index.append(
            {
                "node_id": node_id,
                "operation": owner.get("mode"),
                "parent_ids": list(owner.get("parent_ids") or []),
                "valid": bool(owner.get("valid")),
                "metric": owner.get("metric"),
                "errors": list(owner.get("errors") or []),
                "root": f"/evidence/nodes/{node_name}",
            }
        )

    context = {
        "schema_version": 1,
        "formal_design_policy_version": FORMAL_DESIGN_POLICY_VERSION,
        "task": task,
        "history_host": str(run_root / "history"),
        "proxy_metric": proxy_metric,
        "direction": direction,
        "source_workspace_node_id": source_node_id,
        "formal_timing": formal_timing,
        "baseline": compact_node_result(baseline),
        "nodes": node_index,
        "strategy_board": "/history/meta.json",
        "experience_cards": "/history/experience_cards.jsonl",
        "policy": {
            "scope": "all_completed_explore_results",
            "read_only": True,
            "excluded": [
                "checkpoints and model weights",
                "generated samples and caches",
                "hidden or Formal evaluation data",
                "Agent conversation history and credentials",
            ],
        },
    }
    atomic_json(temporary / "context.json", context)
    atomic_json(
        temporary / "inventory.json",
        {
            "schema_version": 1,
            "files": [
                {
                    **item,
                    "path": str(Path(item["path"]).relative_to(temporary)),
                }
                for item in copied
            ],
        },
    )
    os.replace(temporary, destination)
    return destination


def formal_design_prompt(
    *,
    scientific_brief: str,
    task: str,
    proxy_metric: str,
    direction: str,
    source_node_id: int,
    target_deadline_unix: int,
    hard_deadline_unix: int,
    formal_budget_seconds: int,
    formal_max_wall_time_seconds: int,
    formal_optimization_seconds: int,
    formal_reserve_seconds: int,
    stable_entries: Iterable[str],
    execution_mode: str,
    task_method_contract: str,
    artifact_evaluation_contract: str = "",
) -> str:
    entries = "\n".join(f"- /workspace/{path}" for path in stable_entries)
    if execution_mode == "fixed_time_training":
        lifecycle = (
            "Formal is fixed-time training. Continue effective optimization in one continuous trainer until the "
            "injected optimization deadline, then export through the official task path. Steps, "
            "epochs and rounds are safety ceilings, never the primary stopping rule."
        )
    else:
        lifecycle = (
            "Formal is a finite construction workflow. It may finish before H only after the "
            "complete construction algorithm has produced its valid final artifact."
        )
    return f"""# RSI FORMAL DESIGN TIME CARD — READ THIS FIRST

Submit the complete Formal-oriented method by Unix {target_deadline_unix}. The emergency watchdog
ends at Unix {hard_deadline_unix}; do not treat it as additional research time. You have no
GPU in this design session. Start editing once the evidence supports a focused synthesis.

{scientific_brief.rstrip()}

# FORMAL-HORIZON SYNTHESIS

## 1. OBJECTIVE
Design the single implementation most likely to perform well when retrained from pristine inputs
for the configured Formal horizon H. H is injected by the controller: outer watchdog
{formal_budget_seconds}s, effective task wall-clock {formal_max_wall_time_seconds}s, approximately
{formal_optimization_seconds}s useful optimization, and {formal_reserve_seconds}s reserved for
native artifact export. The official final evaluator runs only after training and is unavailable
to you now.

Explore used proxy metric {proxy_metric!r} ({direction}). Treat proxy scores as experimental
evidence, not as permission to overfit a short horizon. Compare mechanisms, implementation reviews,
failures, throughput and time-scale behavior across every completed experiment. You may retain the
best branch, combine compatible mechanisms, or reject a proxy winner when evidence indicates it
will not transfer to H. State the causal reason in proposal.json.
Distinguish observed facts, horizon adaptations and untested hypotheses. A short-run plateau
does not establish long-run saturation; descriptive standard errors alone do not establish
equivalence between candidates. Keep the existing implementation when no change is justified.
For fixed-time training, waiting, repeated saving or keeping a process alive is not effective
optimization. Retaining the best weights is allowed, but does not justify idle time.
The search proxy, an official fast headline and the final metric are not interchangeable.
{search_proxy_note(task)}

## 2. COMPLETE READ-ONLY EXPLORE EVIDENCE
Read /evidence/context.json first. It indexes the baseline and every Explore node.
The final decision report and complete scientific source are /history/nodes/node-NNN/report.json
and source/; relevant original records are in that package's details/.
Full controller proposal, plan, review, evaluation and attempts remain in
/evidence/nodes/node-NNN/result.json for compatibility and detailed audit.
Global summaries are /history/meta.json and /history/experience_cards.jsonl; verified targeted
repair lessons are /history/failure.json. Read reports before relevant source and raw sections.
Weights, generated samples, hidden data and Formal results are deliberately absent.

Your workspace is already seeded from node {source_node_id}, the strongest valid starting point
after comparing it with the shipped baseline. This is only an editable starting state. Inspect the
other experiments before deciding; do not assume that copying the proxy champion unchanged is the
best H-hour design.

## 3. RESPONSIBILITY AND EDITABLE METHOD
You own the final scientific implementation: formulas, objective, initialization, optimizer,
scheduler, batching, sampling, regularization, capacity, caching and internal helper structure.
The framework owns hardware, data, seed, absolute deadlines, process lifecycle, checkpoint
publication and evaluation. Do not create another lifecycle supervisor or publication directory.

Edit only /workspace/rsi_method/candidate_solution/ and /workspace/rsi_method/overrides/. The
controller has copied the shipped scientific solution there and already applied the starting
branch. Required stable entries are:
{entries}
You may add, remove or rename internal helpers if a stable entry explicitly imports or calls them.
Do not modify rsi_method/method.py, rsi_method/rsi_api.py, rsi_method/helpers.py, run.sh, official
task source, installed packages or /workspace/_rsi_runtime.

{lifecycle}
{task_method_contract}
{artifact_evaluation_contract}
Read MAX_WALL_TIME_SECONDS, RSI_OPTIMIZATION_SECONDS, DEADLINE_RESERVE_SECONDS and the injected
deadline file at runtime. For iterative training, scale warmup, checkpoint cadence and work scheduling from H or observed
progress; never hard-code this particular trial horizon so the same patch remains valid for later H.
Formal starts from pristine model/data state and must not read any Explore checkpoint.
Implementation exceptions must fail the run with their original traceback. Catching them to log
or clean up is allowed only if the error is re-raised or the process exits non-zero. Never turn an
exception into a successful baseline or parent artifact export, even if the error is logged.
Planned algorithmic rejection is allowed after the method actually completes its comparison;
record why the update was rejected and which artifact was retained.

## 4. DESIGN-SESSION BOUNDARY
Do not train, score, create weights or call fast_eval.py. CPU syntax/import checks and the fixed
self-test may total at most 60 seconds. Use the Explore results already supplied instead of
re-running them. Call the actual submitted implementation with compatible objects, tensor dimensions
and batch settings, not a separately rewritten mock algorithm. The controller records timing, exit
status, checkpoint and official evaluator outputs; record special algorithm behavior in existing
logs yourself. Read scientific evidence only from the official workspace, /history and /evidence.
Do not read secrets or hidden evaluation inputs.

## 5. SUBMISSION
Write /out/proposal.json with non-empty hypothesis, mechanism, changed_components,
change_categories and run_params. Also include selected_source_nodes, formal_horizon_strategy and
why the design should transfer from Explore to H. Describe the code actually submitted, not an
aspirational plan. Run /opt/harness/submit.sh exactly once as the final workspace action.

Before submission verify:
- the stable entry really invokes the chosen algorithm;
- the applicable timing and completion rule above is obeyed;
- export remains on the official task path;
- `python3 -m _rsi_runtime.protocol --task {task} --self-test` passes;
  this proves only entry, import and contract connectivity, not algorithm correctness or that the
  intended mechanism actually executed;
Check the submission files and command described above; do not replace them with a verbal promise.
"""


def audit_formal_design_prompt(text: str, *, task: str, metric: str) -> None:
    required = (
        "# RSI FORMAL DESIGN TIME CARD — READ THIS FIRST",
        "# FORMAL-HORIZON SYNTHESIS",
        "/evidence/context.json",
        "every Explore node",
        "Formal horizon H",
        "MAX_WALL_TIME_SECONDS",
        "Do not train, score, create weights",
        "not algorithm correctness",
        "actual submitted implementation",
        "record special algorithm behavior",
        "Implementation exceptions must fail the run",
        "Planned algorithmic rejection is allowed",
        "/opt/harness/submit.sh",
        task,
        metric,
    )
    missing = [item for item in required if item not in text]
    banned = (
        "/out/checkpoints/checkpoint-",
        "Everything under `/workspace` is editable",
        "inherit Explore checkpoint",
    )
    conflicts = [item for item in banned if item in text]
    if missing or conflicts:
        raise ValueError(
            f"invalid Formal-design prompt: missing={missing}, conflicts={conflicts}"
        )
