"""Immutable SuperRSI v6 lifecycle.

The controller starts exactly one long-lived task process. Training state therefore
lives in one trainer for the whole optimization window; it is never reconstructed
between synthetic ``run_one_unit`` calls. Finite construction tasks use the same
launcher, but may finish as soon as their complete artifact is ready.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import secrets
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

from .api import Deadline, ExternalTermination, ProtocolError, TaskContext
from .artifacts import atomic_publish, publish_official_checkpoint, validate_artifact
from .executor import ExecutionResult, controller_environment, execute, validate_plan


RUNTIME_VERSION = "6.0.15"
OUTPUT = Path(os.environ.get("RSI_OUTPUT_ROOT", "/out"))


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ProtocolError(f"expected a JSON object: {path}")
    return value


def load_deadline(path: Path) -> Deadline:
    """Load Explore deadlines or derive the one Formal deadline from trusted env."""

    if path.is_file():
        return Deadline.from_mapping(read_json(path))
    wall = int(os.environ.get("MAX_WALL_TIME_SECONDS", "0"))
    reserve = int(os.environ.get("DEADLINE_RESERVE_SECONDS", "0"))
    hard_guard = int(os.environ.get("RSI_FORMAL_HARD_GUARD_SECONDS", "300"))
    if wall <= reserve or reserve <= 0 or hard_guard <= 0:
        raise ProtocolError(
            "missing absolute deadline and invalid Formal wall-clock environment"
        )
    started = time.time()
    payload = {
        "phase": "formal",
        "stage": "training-runtime",
        "started_unix": started,
        "optimization_deadline_unix": started + wall - reserve,
        "checkpoint_deadline_unix": started + wall,
        "hard_deadline_unix": started + wall + hard_guard,
        "source": "official_formal_environment",
    }
    atomic_json(path, payload)
    return Deadline.from_mapping(payload)


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    if os.environ.get("RSI_SKIP_OPTIONAL_RUNTIME_IMPORTS") == "1":
        return
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def peak_memory_mib() -> float | None:
    if os.environ.get("RSI_SKIP_OPTIONAL_RUNTIME_IMPORTS") == "1":
        return None
    try:
        import torch

        if torch.cuda.is_available():
            value = float(torch.cuda.max_memory_allocated() / 1024**2)
            return value if value > 0 else None
    except Exception:
        pass
    return None


def load_method(context: TaskContext) -> object:
    module = importlib.import_module("rsi_method.method")
    method_type = getattr(module, "CandidateMethod", None)
    if not isinstance(method_type, type):
        raise ProtocolError("rsi_method.method must define class CandidateMethod")
    return method_type(context)


def private_staging_path() -> Path:
    """Reserve an unpredictable controller-only path without exposing it to methods."""

    for _ in range(100):
        candidate = OUTPUT / f".rsi-private-{secrets.token_hex(12)}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    raise ProtocolError("could not reserve a private checkpoint staging path")


def _progress_from_path(path: Path) -> int:
    import re

    current = path
    while current != current.parent:
        numbers = re.findall(r"\d+", current.name)
        if numbers:
            return int(numbers[-1])
        current = current.parent
    return 0


def _artifact_candidates(native_root: Path, contract: Mapping[str, Any]) -> list[Path]:
    """Locate only artifacts produced by the one trusted training process."""

    rows: list[Path] = []
    alias = native_root / "checkpoint"
    if alias.exists() or alias.is_symlink():
        rows.append(alias)
    final_model = native_root / "final-model"
    if final_model.exists():
        rows.append(final_model)
    for pattern in contract.get("artifact_globs", ()):
        rows.extend(native_root.glob(str(pattern)))
    unique: dict[str, Path] = {}
    for row in rows:
        try:
            resolved = row.resolve(strict=True)
        except OSError:
            continue
        unique[str(resolved)] = resolved
    return list(unique.values())


def locate_artifact(native_root: Path, contract: Mapping[str, Any]) -> Path:
    kind = str(contract["checkpoint_kind"])
    valid: list[tuple[int, float, Path]] = []
    errors: list[str] = []
    for path in _artifact_candidates(native_root, contract):
        try:
            validate_artifact(path, kind)
        except BaseException as exc:
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
            continue
        valid.append((_progress_from_path(path), path.stat().st_mtime, path))
    if not valid:
        suffix = "; ".join(errors[-5:]) if errors else "no candidate paths existed"
        raise ProtocolError(f"no valid task artifact was produced: {suffix}")
    return max(valid, key=lambda item: (item[0], item[1]))[2]


def publish_official_metadata(
    native_root: Path,
    output_root: Path,
    contract: Mapping[str, Any],
) -> None:
    """Publish controller-declared audit records outside the method workspace.

    Candidate processes remain confined to ``native_root``.  Some official host
    checks consume non-model records from fixed paths below ``/out`` after the
    container exits; only the immutable task contract may nominate those paths.
    """

    for value in contract.get("official_metadata_paths", ()):
        relative = Path(str(value))
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ProtocolError(f"invalid official metadata path: {value!r}")
        source = native_root / relative
        if not source.exists():
            continue
        if source.is_symlink():
            raise ProtocolError(f"official metadata source must not be a symlink: {source}")
        destination = output_root / relative
        if destination.exists() or destination.is_symlink():
            raise ProtocolError(f"official metadata destination already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination, symlinks=False)
        elif source.is_file():
            shutil.copy2(source, destination)
        else:
            raise ProtocolError(f"unsupported official metadata source: {source}")


def _validate_runtime(result: ExecutionResult, context: TaskContext) -> None:
    if result.hard_killed:
        raise ProtocolError("task process crossed the controller hard deadline")
    if result.returncode != 0:
        raise ProtocolError(f"task process exited with code {result.returncode}")
    if result.progress is None or result.progress <= 0:
        raise ProtocolError("trainer produced no authoritative learning/construction progress")
    if context.execution_mode == "fixed_time_training":
        if context.contract.get('ddpo_deadline_policy'):
            from .ddpo_clock import validate_clock
            try:
                validate_clock(dict(result.training_clock), context.deadline.optimization_unix)
            except ValueError as exc:
                raise ProtocolError(str(exc)) from exc
            return
        tolerance = float(
            context.contract.get(
                "early_finish_tolerance_seconds",
                context.contract.get("initial_unit_seconds", 1.0),
            )
        )
        earliest = context.deadline.optimization_unix - max(1.0, tolerance)
        if result.finished_unix < earliest:
            raise ProtocolError(
                "fixed-time trainer ended before its optimization window; "
                "steps/epochs must be safety ceilings rather than normal endpoints"
            )


def _prepare_local_runtime_directories(contract: Mapping[str, Any]) -> None:
    """Create controller-owned tmpfs paths before any task process starts."""

    root = Path("/dev/shm").resolve()
    for value in contract.get("local_runtime_directories", ()):
        path = Path(str(value))
        if not path.is_absolute():
            raise ProtocolError(f"local runtime directory is not absolute: {path}")
        resolved = path.resolve()
        if resolved != root and root not in resolved.parents:
            raise ProtocolError(
                f"local runtime directory must stay below /dev/shm: {path}"
            )
        resolved.mkdir(parents=True, exist_ok=True)


def run(task: str) -> int:
    contract = read_json(Path(__file__).with_name("contract.json"))
    if contract.get("task") != task:
        raise ProtocolError("runtime contract belongs to another task")
    execution_mode = str(contract.get("execution_mode", ""))
    if execution_mode not in {"fixed_time_training", "finite_construction"}:
        raise ProtocolError(f"unsupported execution mode: {execution_mode!r}")
    _prepare_local_runtime_directories(contract)

    deadline_file = Path(os.environ.get("RSI_DEADLINE_FILE", "/out/runtime-deadline.json"))
    deadline = load_deadline(deadline_file)
    baseline = os.environ.get("RSI_NODE_KIND") == "baseline"
    work = OUTPUT / "method-work"
    native_root = work / "native-run"
    publication = OUTPUT / "checkpoint"
    official_publications = OUTPUT / "checkpoints"
    for forbidden in (work, publication, official_publications):
        if forbidden.exists() or forbidden.is_symlink():
            raise ProtocolError(f"output is not clean before method setup: {forbidden}")
    work.mkdir(parents=True)
    context = TaskContext(
        task=task,
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        assets_dir=Path("/assets"),
        work_dir=work,
        seed=int(os.environ.get("SEED", contract.get("training_seed", 0))),
        deadline=deadline,
        execution_mode=execution_mode,
        primary_work_unit=str(contract["primary_work_unit"]),
        contract=contract,
    )
    seed_everything(context.seed)
    method = load_method(context)
    started = time.time()
    status = "failed"
    error: str | None = None
    result: ExecutionResult | None = None
    artifact_receipt: dict[str, object] | None = None
    checkpoint_root: Path | None = None
    checkpoint_source: Path | None = None
    private_staging: Path | None = None

    def on_signal(number: int, _frame: object) -> None:
        raise ExternalTermination(f"received signal {signal.Signals(number).name}")

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        result = execute(method, context, native_root)
        publish_official_metadata(native_root, OUTPUT, contract)
        _validate_runtime(result, context)
        if time.time() >= deadline.checkpoint_unix:
            raise ProtocolError("no time remains for artifact validation and publication")
        exported = locate_artifact(native_root, contract)
        artifact_receipt = validate_artifact(exported, str(contract["checkpoint_kind"]))
        staging = private_staging_path()
        private_staging = staging
        atomic_publish(exported, staging)
        if time.time() > deadline.checkpoint_unix:
            raise ProtocolError("artifact validation finished after checkpoint deadline")
        progress = max(1, int(result.progress or _progress_from_path(staging) or 1))
        checkpoint_root, checkpoint_source = publish_official_checkpoint(
            staging,
            OUTPUT,
            progress=progress,
            payload=str(contract["official_checkpoint_payload"]),
        )
        private_staging = None
        status = "success"
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        if private_staging is not None and (
            private_staging.exists() or private_staging.is_symlink()
        ):
            if private_staging.is_dir() and not private_staging.is_symlink():
                shutil.rmtree(private_staging, ignore_errors=True)
            else:
                private_staging.unlink(missing_ok=True)
        finished = time.time()
        actual_progress = float(result.progress) if result and result.progress is not None else 0.0
        process_elapsed = result.elapsed_seconds if result else 0.0
        receipt = {
            "schema_version": 4,
            "overlay_version": RUNTIME_VERSION,
            "task": task,
            "source": "controller_continuous_process_protocol",
            "status": status,
            "baseline": baseline,
            "execution_mode": execution_mode,
            "started_unix": started,
            "process_finished_unix": finished,
            "exit_code": 0 if status == "success" else 1,
            "exit_reason": "normal" if status == "success" else "protocol_failure",
            "error": error,
            "completed_units": max(0, int(actual_progress)),
            "authoritative_progress": result.progress if result else None,
            "progress_source": result.progress_source if result else None,
            "primary_work_unit": context.primary_work_unit,
            "unit_times": [],
            "counters": {context.primary_work_unit: actual_progress},
            "last_update_unix": (result.training_clock.get('last_update_unix', result.finished_unix)
                                 if result else None),
            **({'training_clock': dict(result.training_clock)}
               if result and context.contract.get('ddpo_deadline_policy') else {}),
            "checkpoint_finished_unix": publication.stat().st_mtime
            if publication.exists()
            else None,
            "checkpoint": str(publication),
            "checkpoint_candidate": str(checkpoint_root) if checkpoint_root else None,
            "checkpoint_source": str(checkpoint_source) if checkpoint_source else None,
            "checkpoint_progress": max(1, int(actual_progress or 1)),
            "checkpoint_valid": status == "success",
            "checkpoint_errors": [] if status == "success" else [error],
            "artifact": artifact_receipt,
            "optimization_deadline_unix": deadline.optimization_unix,
            "checkpoint_deadline_unix": deadline.checkpoint_unix,
            "hard_deadline_unix": deadline.hard_unix,
            "process": {
                "command": list(result.command) if result else None,
                "method_environment": dict(result.method_environment) if result else None,
                "controller_environment": dict(result.controller_environment) if result else None,
                "elapsed_seconds": process_elapsed,
                "returncode": result.returncode if result else None,
                "hard_killed": result.hard_killed if result else None,
                "log_tail": result.log_tail if result else None,
                "diagnostic_log_tails": dict(result.diagnostic_log_tails)
                if result
                else None,
            },
            "metrics": {
                "schema_version": 4,
                "source": "controller_continuous_process_protocol",
                "execution_mode": execution_mode,
                "primary_work_unit": context.primary_work_unit,
                "work_units": {context.primary_work_unit: actual_progress},
                "throughput": actual_progress / max(process_elapsed, 0.001),
                "throughput_unit": f"{context.primary_work_unit}_per_second",
                "peak_memory_mib": peak_memory_mib(),
                "last_update_unix": (result.training_clock.get('last_update_unix', result.finished_unix)
                                     if result else None),
                "checkpoint_finished_unix": publication.stat().st_mtime
                if publication.exists()
                else None,
                "implementation_path": "/workspace/rsi_method/method.py",
            },
        }
        atomic_json(OUTPUT / "rsi_runtime_receipt.json", receipt)
        atomic_json(OUTPUT / "training_metrics.json", receipt["metrics"])
        atomic_json(
            OUTPUT / "training_completion.json",
            {
                "status": status,
                "run_exit_code": receipt["exit_code"],
                "started_unix": started,
                "finished_unix": finished,
                "error": error,
            },
        )
        if status != "success":
            if publication.is_symlink() or publication.is_file():
                publication.unlink(missing_ok=True)
            else:
                shutil.rmtree(publication, ignore_errors=True)
            shutil.rmtree(official_publications, ignore_errors=True)
    return 0 if status == "success" else 1


def _opd_ray_worker_probe(environment: Mapping[str, str], work_dir: Path) -> dict[str, Any]:
    """Prove the candidate hook is imported in an actual fresh Ray worker."""

    propagated = {
        key: value
        for key, value in environment.items()
        if key == "PYTHONPATH"
        or key == "DISTILLATION_LOSS_MODE"
        or key.startswith(("OPD_", "SRPO_"))
    }
    probe_dir = work_dir / ".opd-ray-probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    script = probe_dir / "probe.py"
    script.write_text(
        f"""import json, os, pathlib, shutil
import ray

propagated = {propagated!r}
ray_root = pathlib.Path('/dev/shm/opd-rsi/preflight-ray') / str(os.getpid())
ray_root.mkdir(parents=True, exist_ok=True)
ray.init(
    num_cpus=1,
    include_dashboard=False,
    _temp_dir=str(ray_root),
    runtime_env={{'env_vars': propagated}},
)

@ray.remote
def inspect_worker():
    import sitecustomize
    from verl.trainer.distillation import losses
    mode = os.environ.get('DISTILLATION_LOSS_MODE', '')
    registry = getattr(losses, 'DISTILLATION_LOSS_REGISTRY', {{}})
    return {{
        'sitecustomize': str(pathlib.Path(sitecustomize.__file__).resolve()),
        'mode': mode,
        'registered': (not mode or mode in registry),
    }}

try:
    result = ray.get(inspect_worker.remote(), timeout=60)
    print(json.dumps(result, sort_keys=True))
finally:
    ray.shutdown()
    shutil.rmtree(ray_root, ignore_errors=True)
""",
        encoding="utf-8",
    )
    try:
        probe = subprocess.run(
            [sys.executable, str(script)],
            cwd="/workspace",
            env=dict(environment),
            capture_output=True,
            text=True,
            timeout=90,
        )
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)
    if probe.returncode != 0:
        detail = (probe.stderr or probe.stdout).strip()[-4096:]
        raise ProtocolError(f"OPD Ray-worker candidate probe failed: {detail}")
    try:
        result = json.loads(probe.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as error:
        raise ProtocolError("OPD Ray-worker probe produced no JSON receipt") from error
    expected = Path("/workspace/rsi_method/sitecustomize.py")
    if Path(str(result.get("sitecustomize", ""))) != expected:
        raise ProtocolError(
            "OPD Ray worker did not import the framework candidate bridge: "
            f"{result.get('sitecustomize')!r}"
        )
    if result.get("registered") is not True:
        raise ProtocolError(
            "OPD Ray worker did not register the requested candidate loss "
            f"{result.get('mode')!r}"
        )
    return result


def self_test(task: str) -> int:
    contract = read_json(Path(__file__).with_name("contract.json"))
    required = {
        "task",
        "primary_work_unit",
        "execution_mode",
        "checkpoint_kind",
        "official_checkpoint_payload",
        "initial_unit_seconds",
    }
    missing = sorted(required - contract.keys())
    if contract.get("task") != task or missing:
        raise ProtocolError(f"invalid runtime contract; missing={missing}")
    _prepare_local_runtime_directories(contract)
    module = importlib.import_module("rsi_method.method")
    method_type = getattr(module, "CandidateMethod", None)
    if not isinstance(method_type, type):
        raise ProtocolError("method plugin has no CandidateMethod class")
    started = time.time()
    deadline = Deadline(
        started_unix=started,
        optimization_unix=started + 60,
        checkpoint_unix=started + 120,
        hard_unix=started + 180,
    )
    context = TaskContext(
        task=task,
        gpu="",
        assets_dir=Path("/assets"),
        work_dir=Path("/out/preflight-method-work"),
        seed=int(contract.get("training_seed", 0)),
        deadline=deadline,
        execution_mode=str(contract["execution_mode"]),
        primary_work_unit=str(contract["primary_work_unit"]),
        contract=contract,
    )
    plan = validate_plan(method_type(context), context)
    environment = os.environ.copy()
    environment.update(plan.environment)
    environment.update(controller_environment(context, context.work_dir, environment))
    startup_imports = [str(value) for value in contract.get("startup_imports", ())]
    hook_probe = contract.get("runtime_hook_probe")
    runtime_hook_checked = False
    probe_source = [
        "import importlib, inspect, json",
        f"modules = {startup_imports!r}",
        "for name in modules: importlib.import_module(name)",
    ]
    if isinstance(hook_probe, dict):
        trigger = Path("/workspace") / str(hook_probe.get("when_file", ""))
        if trigger.is_file():
            runtime_hook_checked = True
            module_name = str(hook_probe["module"])
            attribute_path = str(hook_probe["attribute"])
            expected_root = str(hook_probe["expected_source_root"])
            probe_source.extend(
                [
                    f"target = importlib.import_module({module_name!r})",
                    f"attribute_path = {attribute_path!r}",
                    "for part in attribute_path.split('.'): target = getattr(target, part)",
                    "source = inspect.getsourcefile(target) or ''",
                    f"expected_root = {expected_root!r}",
                    "assert source.startswith(expected_root + '/'), "
                    "f'runtime hook inactive: {attribute_path} resolves to {source!r}, ' "
                    "f'expected a callable below {expected_root!r}'",
                ]
            )
    if startup_imports or isinstance(hook_probe, dict):
        probe_dir = context.work_dir / ".startup-probe"
        probe_dir.mkdir(parents=True, exist_ok=True)
        probe_script = probe_dir / "train.py"
        probe_script.write_text("\n".join(probe_source) + "\n", encoding="utf-8")
        try:
            probe = subprocess.run(
                [sys.executable, str(probe_script)],
                cwd="/workspace",
                env=environment,
                capture_output=True,
                text=True,
                timeout=60,
            )
        finally:
            shutil.rmtree(probe_dir, ignore_errors=True)
        if probe.returncode != 0:
            detail = (probe.stderr or probe.stdout).strip()[-4096:]
            raise ProtocolError(f"candidate startup probe failed: {detail}")
    ray_worker_probe = None
    if contract.get("opd_ray_worker_probe") is True:
        ray_worker_probe = _opd_ray_worker_probe(environment, context.work_dir)
    print(
        json.dumps(
            {
                "ok": True,
                "task": task,
                "version": RUNTIME_VERSION,
                "execution_plan_valid": True,
                "startup_imports_valid": bool(startup_imports),
                "runtime_hook_checked": runtime_hook_checked,
                "opd_ray_worker_probe": ray_worker_probe,
                "command": list(plan.command),
            }
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    return self_test(args.task) if args.self_test else run(args.task)


if __name__ == "__main__":
    raise SystemExit(main())
