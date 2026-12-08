"""Controller-owned execution for protocol v6.

Training methods run as one long-lived process so model, optimizer, scheduler and
data-loader state cannot be accidentally reset between controller calls.  Finite
construction methods use the same launcher but are allowed to finish early.
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .api import ExecutionPlan, ProtocolError, TaskContext


PROTECTED_ENVIRONMENT = {
    "SEED",
    "CUDA_VISIBLE_DEVICES",
    "OUTPUT_DIR",
    "FORMAL_OUTPUT_ROOT",
    "CKPT_DIR",
    "CHECKPOINT_NAME",
    "MAX_WALL_TIME_SECONDS",
    "DEADLINE_RESERVE_SECONDS",
    "RSI_RUNTIME_ACTIVE",
    "RSI_OUTPUT_ROOT",
    "RSI_DEADLINE_FILE",
    "RSI_NODE_KIND",
    "SAVE_UNIT",
    "SAVE_INTERVAL",
    "SAVE_FREQ",
    "SAVE_STEPS",
    "SAVE_TOTAL_LIMIT",
    "NUM_CHECKPOINT_LIMIT",
    "DDPO_MODEL",
    "DDPO_CLIP_PATH",
    "DDPO_PROFILE",
    "QM9_DATA",
    "POLICY_START",
    "TRAIN_DATA",
    "STUDENT_MODEL",
    "TEACHER_MODEL",
    "VAL_DATA",
    "TRAINING_START",
    "BASE_MODEL",
    "NNODES",
    "NGPUS_PER_NODE",
    "TEACHER_WORLD_SIZE",
    "ROLLOUT_TP",
    "TEACHER_TP",
    "RSI_DATASET_NUM_PROC",
    "PRUNE_METHOD",
}


@dataclass(frozen=True)
class ExecutionResult:
    started_unix: float
    finished_unix: float
    returncode: int
    hard_killed: bool
    command: tuple[str, ...]
    method_environment: Mapping[str, str]
    controller_environment: Mapping[str, str]
    progress: float | None
    progress_source: str | None
    log_tail: str
    diagnostic_log_tails: Mapping[str, str]
    training_clock: Mapping[str, Any] = field(default_factory=dict)

    @property
    def elapsed_seconds(self) -> float:
        return self.finished_unix - self.started_unix


def _number(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        numbers = re.findall(r"\d+", value)
        return float(numbers[-1]) if numbers else None
    return None


def _json_documents(root: Path):
    if not root.exists():
        return
    for current, directories, files in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        directories[:] = [name for name in directories if not (current_path / name).is_symlink()]
        for name in files:
            if not name.endswith(".json"):
                continue
            path = current_path / name
            try:
                if path.stat().st_size > 8 * 1024 * 1024:
                    continue
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict):
                yield path, payload


def authoritative_progress(root: Path, contract: Mapping[str, Any]) -> tuple[float | None, str | None]:
    """Read progress written by the fixed task trainer, never candidate counters."""

    fields = tuple(contract.get("progress_fields") or contract.get("summary_fields") or ())
    summary_observed: list[tuple[float, str]] = []
    for path, payload in _json_documents(root):
        for key in fields:
            value = _number(payload.get(str(key)))
            if value is not None and value >= 0:
                summary_observed.append((value, f"{path}:{key}"))
    # A task's declared summary fields define the scientific work unit.  Do
    # not compare them with unrelated numbers embedded in native filenames
    # (for example DiGress epoch 59 versus global step 9550).
    if summary_observed:
        return max(summary_observed, key=lambda item: item[0])

    artifact_observed: list[tuple[float, str]] = []
    for pattern in contract.get("artifact_globs", ()):  # checkpoint names are fixed-writer evidence
        for path in root.glob(str(pattern)):
            # Some native formats put progress in the checkpoint directory
            # (checkpoint-32/model.ckpt), not in the payload filename.
            value = None
            current = path
            while current != root and root in current.parents:
                value = _number(current.name)
                if value is not None:
                    break
                current = current.parent
            if value is not None and value >= 0:
                artifact_observed.append((value, str(path)))
    if not artifact_observed:
        if contract.get("execution_mode") == "finite_construction":
            for pattern in contract.get("artifact_globs", ()):
                if any(root.glob(str(pattern))):
                    return 1.0, f"complete finite artifact matching {pattern}"
        return None, None
    return max(artifact_observed, key=lambda item: item[0])


def validate_plan(method: object, context: TaskContext) -> ExecutionPlan:
    provider = getattr(method, "execution_plan", None)
    if not callable(provider):
        raise ProtocolError("CandidateMethod must implement execution_plan()")
    if getattr(method, "execution_mode", None) != context.execution_mode:
        raise ProtocolError("candidate execution_mode differs from the task contract")
    plan = provider()
    if not isinstance(plan, ExecutionPlan):
        raise ProtocolError("execution_plan() must return ExecutionPlan")
    if not plan.command or any(not isinstance(item, str) or not item for item in plan.command):
        raise ProtocolError("ExecutionPlan.command must contain non-empty strings")
    environment: dict[str, str] = {}
    for key, value in plan.environment.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ProtocolError("ExecutionPlan.environment must map strings to strings")
        if (key in PROTECTED_ENVIRONMENT or key in context.contract.get("schedule_caps", {})
                or key in context.contract.get("schedule_horizons", {})):
            raise ProtocolError(f"method attempted to set controller-owned environment {key}")
        environment[key] = value
    return ExecutionPlan(tuple(plan.command), environment)


def _schedule_environment(context: TaskContext) -> dict[str, str]:
    seconds = context.deadline.optimization_unix - context.deadline.started_unix
    initial = max(float(context.contract.get("initial_unit_seconds", 1.0)), 0.001)
    result: dict[str, str] = {}
    rules = {**context.contract.get("schedule_caps", {}),
             **context.contract.get("schedule_horizons", {})}
    for name, rule in rules.items():
        if "constant" in rule:
            value = int(rule["constant"])
        else:
            headroom = float(rule.get("headroom", 4.0))
            minimum = int(rule.get("minimum", 1))
            value = max(minimum, math.ceil(seconds / initial * headroom))
        result[str(name)] = str(value)
    return result


def _controlled_pythonpath(
    context: TaskContext,
    inherited_environment: Mapping[str, str],
) -> str | None:
    """Build the task-owned import path without discarding method helpers.

    Some official tasks keep importable training packages below a nested source
    tree rather than ``/workspace``.  Runtime hooks are imported at Python
    startup, before the entry-point script can amend ``sys.path``, so those
    roots must be present in the child environment from process creation.
    """

    official_roots = [
        str(value) for value in context.contract.get("python_import_roots", ())
    ]
    entries = ["/workspace/rsi_method", *official_roots, "/workspace"]
    entries.extend(
        value
        for value in inherited_environment.get("PYTHONPATH", "").split(os.pathsep)
        if value
    )
    return os.pathsep.join(dict.fromkeys(entries))


def controller_environment(
    context: TaskContext,
    run_root: Path,
    inherited_environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    reserve = max(1, int(context.deadline.checkpoint_unix - context.deadline.optimization_unix))
    requested_publication_guard = max(
        1, int(context.contract.get("publication_guard_seconds", 30))
    )
    # The publication guard belongs to the framework side of the already
    # allocated checkpoint reserve.  Keep at least one second for the native
    # trainer's own finalizer, and do not shorten the scientific optimization
    # window.
    publication_guard = min(max(1, reserve - 1), requested_publication_guard)
    maximum_wall = max(
        2,
        int(context.deadline.checkpoint_unix - context.deadline.started_unix) - publication_guard,
    )
    maximum_wall += int(context.contract.get("native_wall_clock_overhead_seconds", 0))
    child_reserve = max(1, reserve - publication_guard)
    values = {
        "RSI_RUNTIME_ACTIVE": "1",
        "RSI_OUTPUT_ROOT": str(run_root),
        "OUTPUT_DIR": str(run_root),
        "FORMAL_OUTPUT_ROOT": str(run_root),
        "MAX_WALL_TIME_SECONDS": str(maximum_wall),
        "DEADLINE_RESERVE_SECONDS": str(child_reserve),
        "SEED": str(context.seed),
        "SAVE_TOTAL_LIMIT": "3",
    }
    values.update(_schedule_environment(context))
    values.update(
        {
            str(key): str(value).format(native_root=run_root)
            for key, value in context.contract.get("native_environment", {}).items()
        }
    )
    values.update(
        {
            str(key): str(value).format(native_root=run_root)
            for key, value in context.contract.get("fixed_environment", {}).items()
        }
    )
    pythonpath = _controlled_pythonpath(
        context, inherited_environment if inherited_environment is not None else os.environ
    )
    if pythonpath is not None:
        values["PYTHONPATH"] = pythonpath
    return values


def _terminate_group(process: subprocess.Popen[bytes], grace: int = 30) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=grace)


def execute(method: object, context: TaskContext, run_root: Path) -> ExecutionResult:
    plan = validate_plan(method, context)
    environment = os.environ.copy()
    environment.update(plan.environment)
    lifecycle = controller_environment(context, run_root, environment)
    environment.update(lifecycle)  # lifecycle always wins over method choices
    log = run_root / "process.log"
    run_root.mkdir(parents=True, exist_ok=False)
    started = time.time()
    hard_killed = False
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            list(plan.command),
            cwd=os.environ.get("RSI_WORKSPACE_ROOT", "/workspace"),
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        remaining = max(0.0, context.deadline.hard_unix - time.time())
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            hard_killed = True
            _terminate_group(process)
        returncode = process.returncode if process.returncode is not None else 124
    finished = time.time()
    progress, source = authoritative_progress(run_root, context.contract)
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
        log_tail = text[-64 * 1024 :]
    except OSError:
        log_tail = ""
    diagnostic_log_tails: dict[str, str] = {}
    for nested_log in sorted(run_root.rglob("*.log")):
        if nested_log == log or not nested_log.is_file():
            continue
        try:
            if nested_log.stat().st_size > 64 * 1024 * 1024:
                with nested_log.open("rb") as handle:
                    handle.seek(-64 * 1024, os.SEEK_END)
                    nested = handle.read().decode("utf-8", "replace")
            else:
                nested = nested_log.read_text(encoding="utf-8", errors="replace")[-64 * 1024 :]
        except OSError:
            continue
        diagnostic_log_tails[str(nested_log.relative_to(run_root))] = nested
        if len(diagnostic_log_tails) >= 12:
            break
    training_clock = {}
    if context.contract.get('ddpo_deadline_policy'):
        clock_path = run_root / 'ddpo-training-clock.json'
        if clock_path.exists():
            training_clock = json.loads(clock_path.read_text())
        # Explicit exhaustion is never normal completion, even inside time tolerance.
        if any(payload.get('stop_reason') == 'epoch_ceiling'
               for _, payload in _json_documents(run_root)):
            training_clock['stop_reason'] = 'epoch_ceiling'
    return ExecutionResult(
        started_unix=started,
        finished_unix=finished,
        returncode=returncode,
        hard_killed=hard_killed,
        command=tuple(plan.command),
        method_environment=dict(plan.environment),
        controller_environment=lifecycle,
        progress=progress,
        progress_source=source,
        log_tail=log_tail,
        diagnostic_log_tails=diagnostic_log_tails,
        training_clock=training_clock,
    )
