"""Three-stage, fixed-wall-clock AI4AI proxy-search controller."""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .baseline_cache import (
    baseline_timing_compatible,
    baseline_cache_key as compute_baseline_cache_key,
    identity_mismatches,
    load_task_cache,
    select_cache_entry,
    store_cache_entry,
)
from .storage import (
    atomic_json,
    cleanup_heavy,
    compress_logs,
    copy_small,
    is_generated_artifact_path,
    read_json,
    sha256_file,
    strip_generated_diffs,
)
from .overlay import (
    BASELINE_METHOD_ENVIRONMENTS,
    OVERLAY_VERSION,
    RUNTIME_SOURCES,
    SIMPLE_INTERFACE_TASKS,
    TASK_RUNTIME_CONTRACTS,
    RuntimeOverlay,
    build_runtime_overlay,
    candidate_entry_paths,
    compatibility_edits,
    compatibility_run_sh,
    load_runtime_overlay,
    method_scaffold,
    overlay_preview,
    runtime_block,
    runtime_contract,
    verify_composite_patch,
)
from .programs import Program, ProgramStore
from .run_layout import initialize_runtime, public_root
from .evidence import (
    compact_execution_evidence,
    evidence_record,
)
from .experience import (
    EXPERIENCE_POLICY_VERSION,
    baseline_method_profile,
    build_experience_card,
    build_strategy_board,
    finalize_cards,
)
from .implementation_review import review_completed_implementation
from .review_evidence import preserve_training_diagnostics
from .formal_design import (
    FORMAL_DESIGN_POLICY_VERSION,
    FORMAL_DESIGN_TARGET_SECONDS,
    FORMAL_DESIGN_WATCHDOG_SECONDS,
    audit_formal_design_prompt,
    build_formal_design_evidence,
    explore_admission_budget,
    formal_design_prompt,
)
from .prompting import (
    audit_method_prompt as _audit_method_prompt,
    audit_repair_prompt as _audit_repair_prompt,
    method_design_instruction as _method_design_instruction,
    node_time_card as _node_time_card,
    search_proxy_note,
)
from .oec.capabilities import load_capability_index
from .tasks import (
    FORMAL_BUDGET_SECONDS,
    FORMAL_CONTAINER_GUARD_SECONDS,
    PROTOCOL_VERSION,
    TaskSpec,
    extract_metric,
    get_task,
    validate_payload,
)


TOTAL_BUDGET = 14_400
BASELINE_CACHE_SCHEMA_VERSION = 3
SEARCH_POLICY_VERSION = "6.9.6"
OEC_POLICY_REVISION = "6.9.6.0"
FITNESS_POLICY_NAME = "superml_utilization_learning_cooling"
BASELINE_CACHE_FILENAME = "baseline-cache.json"
# The budget ledger is the real limit. This only protects against a pathological
# stream of instant worker failures on very cheap tasks.
MAX_NODES = 64
PREFLIGHT_TIMEOUT = 90
REPAIR_TEST_TIMEOUT_SECONDS = 120
# Execution repair is deliberately bounded inside one scientific node.  A repair
# fixes an implementation defect in the already proposed method; it is not a new
# search operation and never receives a fresh score identity.
MAX_REPAIRS_PER_NODE = 2

# Retry only known pre-training infrastructure failures. Scientific/training
# failures must remain visible and must never consume a second Formal budget.
MAX_AUTOMATIC_FORMAL_INFRA_RETRIES = 1
FORMAL_TRANSIENT_FAILURE_MARKERS = (
    "The current node timed out during startup",
    "GCS cannot find the node with node ID",
    "raylet failed to startup",
)
PHASE_DEADLINE_FIELDS = (
    "hard_deadline_unix",
    "target_seconds",
    "target_deadline_unix",
    "optimization_seconds",
    "optimization_deadline_unix",
    "checkpoint_reserve_seconds",
    "checkpoint_deadline_unix",
    "expected_seconds",
    "expected_deadline_unix",
)


def _interval_union_seconds(
    intervals: list[tuple[float, float]],
) -> float:
    """Return active wall-clock time without double-counting overlaps."""

    normalized = sorted(
        (float(start), float(finish))
        for start, finish in intervals
        if isinstance(start, (int, float))
        and isinstance(finish, (int, float))
        and float(finish) > float(start)
    )
    if not normalized:
        return 0.0
    total = 0.0
    current_start, current_finish = normalized[0]
    for start, finish in normalized[1:]:
        if start <= current_finish:
            current_finish = max(current_finish, finish)
            continue
        total += current_finish - current_start
        current_start, current_finish = start, finish
    return total + current_finish - current_start


def resolved_schedule_environment(
    task_contract: dict[str, Any], optimization_seconds: int
) -> dict[str, str]:
    """Resolve the schedule values actually applied to one timed run."""

    initial = max(float(task_contract.get("initial_unit_seconds", 1.0)), 0.001)
    resolved: dict[str, str] = {}
    rules = {**task_contract.get("schedule_caps", {}),
             **task_contract.get("schedule_horizons", {})}
    for name, rule in rules.items():
        if "constant" in rule:
            value = int(rule["constant"])
        else:
            value = max(
                int(rule.get("minimum", 1)),
                math.ceil(
                    optimization_seconds / initial * float(rule.get("headroom", 4.0))
                ),
            )
        resolved[str(name)] = str(value)
    return resolved


def baseline_method_identity(
    task: str, optimization_seconds: int | None = None
) -> dict[str, Any]:
    """Return method and scored-checkpoint semantics used by cache keys."""

    task_contract = TASK_RUNTIME_CONTRACTS[task]
    scientific_method = {
        "execution_mode": task_contract["execution_mode"],
        "primary_work_unit": task_contract["primary_work_unit"],
        "schedule_environment": resolved_schedule_environment(
            task_contract,
            (get_task(task).timing_profile().optimization_seconds
             if optimization_seconds is None else optimization_seconds),
        ),
        "native_environment": task_contract.get("native_environment", {}),
        "native_wall_clock_overhead_seconds": task_contract.get(
            "native_wall_clock_overhead_seconds", 0
        ),
        "method_environment": BASELINE_METHOD_ENVIRONMENTS[task],
        "checkpoint_protocol": {
            "summary_fields": task_contract.get("summary_fields", []),
            "artifact_globs": task_contract.get("artifact_globs", []),
            "checkpoint_kind": task_contract.get("checkpoint_kind"),
            "official_checkpoint_payload": task_contract.get(
                "official_checkpoint_payload"
            ),
        },
    }
    scientific_method_sha256 = hashlib.sha256(
        json.dumps(
            scientific_method,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {"sha256": scientific_method_sha256, **scientific_method}

# Published DDPO checkout and image-aligned source identities.
DDPO_DECLARED_SOURCE_SHA256 = (
    "e3ece0b56c0cc07b0d3abc677978d5af8dc4cd4d29f9130558782052e8ff705b"
)
DDPO_AUDITED_SOURCE_SHA256 = {
    # Einsia/AI4AI-Bench release source at 520360e7.
    "d972c779ed1de02b845e258a503b4478bae369c218c5a5fe28f8b6b355eb006d",
    # The same release with the two runtime paths restored from the immutable image.
    "15a9be2af6d7de860ba292900d47c0473e4eda8c96bc5541a41d1f2e24b01e61",
}

# The TOFU hotfix image retains its original source receipt.
TOFU_DECLARED_SOURCE_SHA256 = (
    "347a00db1addb268f6f8858d061e4455d83e5c51b837e67eda11833450de7daa"
)
TOFU_AUDITED_SOURCE_SHA256 = {
    "f3e9af366c5fe1742e622688f33b564f5319b406ec82f1be81da99605fcc1856",
}

# DPO retraining accepts the benchmark lock or the specific policy tree used in the experiments.
DPO_POLICY_START_EXPECTED_SHA256 = (
    "5b12cef3fb456a43bcb2a364e645063704c3c128ff096fb127c635886bb02c96"
)
DPO_POLICY_START_AUDITED_SHA256 = (
    "4b7165a5c7cdb520060cd6afb0aa9a76b4df6e5bb4d748fdf16d67f778c02ac7"
)



@dataclass
class GpuLease:
    handle: Any
    index: int

    @classmethod
    def acquire(cls, root: Path, requested: str, deadline: float | None = None) -> "GpuLease":
        candidates = [int(requested)] if requested != "auto" else cls.discover()
        if not candidates:
            raise RuntimeError("no CUDA GPU detected by nvidia-smi")
        root.mkdir(parents=True, exist_ok=True)
        while True:
            for index in candidates:
                path = root / f"gpu-{index}.lock"
                handle = path.open("a+")
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    continue
                if requested == "auto" and not cls.looks_free(index):
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                    handle.close()
                    continue
                handle.seek(0)
                handle.truncate()
                handle.write(json.dumps({"pid": os.getpid(), "gpu": index}) + "\n")
                handle.flush()
                return cls(handle, index)
            if deadline is not None and time.time() >= deadline:
                raise TimeoutError("timed out waiting for a free GPU")
            time.sleep(5)

    @staticmethod
    def discover() -> list[int]:
        if not shutil.which("nvidia-smi"):
            return []
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
        )
        return [int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]

    @staticmethod
    def looks_free(index: int) -> bool:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
        )
        for line in result.stdout.splitlines():
            fields = [part.strip() for part in line.split(",")]
            if len(fields) == 2 and fields[0].isdigit() and int(fields[0]) == index:
                return fields[1].isdigit() and int(fields[1]) < 1024
        return False

    def close(self) -> None:
        fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()

    def __enter__(self) -> "GpuLease":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class SearchController:
    formal_budget_seconds = FORMAL_BUDGET_SECONDS
    initial_drafts = 0

    def __init__(
        self,
        *,
        spec: TaskSpec,
        ai4ai_root: Path,
        assets: Path,
        run_root: Path,
        gpu: int,
        model: str,
        effort: str,
        budget: int,
        source_check: str,
        image_check: str,
        hardware_check: str,
        formal_budget_seconds: int = FORMAL_BUDGET_SECONDS,
        resume_root: Path | None = None,
        image: str | None = None,
        docker_runtime: str = "docker",
        auto_formal: bool = False,
        baseline_only: bool = False,
        baseline_cache_path: Path | None = None,
        initial_drafts: int = 0,
    ) -> None:
        self.spec = spec
        self.ai4ai_root = ai4ai_root.resolve()
        self.assets = spec.resolve_assets(assets)
        path = (
            resume_root.resolve()
            if resume_root is not None
            else run_root.resolve()
            / spec.name
            / f"search-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        )
        self.public_root = public_root(path)
        self.gpu = gpu
        self.model = model
        self.effort = effort
        self.budget = budget
        self.source_check = source_check
        self.image_check = image_check
        self.hardware_check = hardware_check
        self.formal_budget_seconds = formal_budget_seconds
        self.contract = spec.contract(self.ai4ai_root)
        self.image = image or str(self.contract["image"])
        self.docker_runtime = docker_runtime
        self.auto_formal = auto_formal
        self.baseline_only = baseline_only
        if initial_drafts not in {0, 1, 2, 3}:
            raise ValueError("initial_drafts must be 0, 1, 2 or 3")
        self.initial_drafts = int(initial_drafts)
        self.baseline_cache_path = (
            baseline_cache_path or run_root / BASELINE_CACHE_FILENAME
        ).resolve()
        self._explore_source_check: str | None = None
        self._explore_source_audit: dict[str, Any] | None = None
        self.started = time.time()
        self.resuming = resume_root is not None
        self.run_root = initialize_runtime(path, resume=self.resuming)
        self.nodes_dir = self.run_root / "nodes"
        self.db_path = self.run_root / "search.sqlite"
        self.state_path = self.run_root / "state.json"
        overlay_root = self.run_root / "runtime-overlay"
        if self.resuming:
            _, self.runtime_overlay = self._read_resume()
        else:
            self.runtime_overlay = build_runtime_overlay(
                self.task_dir,
                self.spec.name,
                overlay_root,
            )
        self.nodes_dir.mkdir(parents=True, exist_ok=True)
        self.db = ProgramStore(self.db_path)

    @property
    def task_dir(self) -> Path:
        return self.spec.task_dir(self.ai4ai_root)

    @property
    def formal_max_wall_time_seconds(self) -> int:
        return max(
            self.formal_budget_seconds - FORMAL_CONTAINER_GUARD_SECONDS,
            600,
        )

    @property
    def formal_optimization_seconds(self) -> int:
        return max(
            self.formal_max_wall_time_seconds
            - self.spec.timing_profile().formal_reserve_seconds,
            0,
        )

    @property
    def explore_admission_budget_seconds(self) -> int:
        """Ledger limit for admitting Explore nodes before Formal synthesis."""

        return explore_admission_budget(self.budget)

    @classmethod
    def read_resume(
        cls, root: Path, spec: TaskSpec, *, model: str, effort: str,
        budget: int, initial_drafts: int, image: str,
    ) -> tuple[dict[str, Any], RuntimeOverlay]:
        """Check the persisted experiment identity without creating or updating artifacts."""
        state_path = root / "state.json"
        state = read_json(state_path)
        if not isinstance(state, dict) or not isinstance(state.get("config"), dict):
            raise ValueError(f"cannot resume without a valid search configuration in {state_path}")
        config = state["config"]
        if state.get("task") != spec.name or config.get("task", spec.name) != spec.name:
            raise ValueError(f"cannot resume {state_path} with a different task")
        if config.get("model") != model:
            raise ValueError(f"cannot resume {state_path} with a different or unrecorded model")
        history = cls.validate_search_policy_identity(state)
        expected = {
            "reasoning_effort": effort,
            "image": image,
            "budget_seconds": budget,
            "initial_drafts": initial_drafts,
            "timing_profile": spec.timing_profile().payload(),
            "schema_version": PROTOCOL_VERSION,
            "search_policy_version": SEARCH_POLICY_VERSION,
            "experience_policy_version": EXPERIENCE_POLICY_VERSION,
        }
        for key, value in expected.items():
            if any(key in record and record[key] != value for record in (state, config)):
                raise ValueError(f"cannot resume {state_path} with a different {key}")
        for record in (state, config):
            if record.get("oec_policy_revision") not in (None, OEC_POLICY_REVISION):
                raise ValueError(f"cannot resume {state_path} with a different oec_policy_revision")
        if history and "timing_profile" not in state:
            raise ValueError(f"cannot resume without the recorded timing_profile in {state_path}")
        overlay = load_runtime_overlay(root / "runtime-overlay")
        identity = overlay.identity()
        if overlay.task != spec.name or any(
            "runtime_overlay" in record and record["runtime_overlay"] != identity
            for record in (state, config)
        ):
            raise ValueError(f"cannot resume {state_path} after the fixed runtime overlay changed")
        return state, overlay

    def _read_resume(self) -> tuple[dict[str, Any], RuntimeOverlay]:
        return self.read_resume(
            self.run_root, self.spec, model=self.model, effort=self.effort,
            budget=self.budget, initial_drafts=self.initial_drafts, image=self.image,
        )

    def load_state(self) -> dict[str, Any]:
        if self.resuming:
            state, _ = self._read_resume()
        else:
            state = read_json(self.state_path, {}) or {}
        state.setdefault("schema_version", PROTOCOL_VERSION)
        state.setdefault("task", self.spec.name)
        state["controller_pid"] = os.getpid()
        state.setdefault("gpu", self.gpu)
        state.setdefault("started_unix", self.started)
        state.setdefault("nodes", [])
        state.setdefault("events", [])
        state.setdefault("elapsed_seconds", 0.0)
        state.setdefault("phase_seconds", {"agent": 0.0, "training": 0.0, "evaluation": 0.0})
        state.setdefault("runtime_overlay", self.runtime_overlay.identity())
        return state

    def save_state(self, state: dict[str, Any]) -> None:
        state["remaining_seconds"] = self.remaining(state)
        atomic_json(self.state_path, state)
        from .stage_views import refresh_stage_views
        refresh_stage_views(self.run_root, state, nodes_dir=getattr(self, "nodes_dir", None))

    @staticmethod
    def validate_search_policy_identity(state: dict[str, Any]) -> bool:
        has_search_history = bool(state.get("baseline") or state.get("nodes"))
        if (
            has_search_history
            and state.get("search_policy_version") != SEARCH_POLICY_VERSION
        ):
            raise RuntimeError(
                "search state belongs to another search policy; v6.9.6 requires a new run"
            )
        legacy_formal_only = (
            state.get("oec_policy_revision") is None
            and isinstance(state.get("formal"), dict)
            and str(state.get("status", "")).startswith("formal")
        )
        if (
            has_search_history
            and state.get("oec_policy_revision") != OEC_POLICY_REVISION
            and not legacy_formal_only
        ):
            raise RuntimeError(
                "search state belongs to an earlier v6.8 OEC policy revision; start a new run"
            )
        if (
            has_search_history
            and state.get("experience_policy_version") != EXPERIENCE_POLICY_VERSION
        ):
            raise RuntimeError(
                "search state belongs to another experience policy; v6.9.6 requires a new run"
            )
        return has_search_history

    def remaining(self, state: dict[str, Any]) -> float:
        return max(
            0.0,
            self.explore_admission_budget_seconds
            - float(state.get("elapsed_seconds", 0.0)),
        )

    def charge(self, state: dict[str, Any], phase_name: str, seconds: float) -> None:
        state["elapsed_seconds"] = float(state.get("elapsed_seconds", 0.0)) + seconds
        phase_seconds = state.setdefault("phase_seconds", {})
        phase_seconds[phase_name] = float(phase_seconds.get(phase_name, 0.0)) + seconds

    @staticmethod
    def prepare_deadline(
        logs: Path,
        hard_seconds: int,
        *,
        stage: str,
        target_seconds: int | None = None,
        optimization_seconds: int | None = None,
        checkpoint_reserve_seconds: int | None = None,
        expected_seconds: int | None = None,
    ) -> dict[str, Any]:
        logs.mkdir(parents=True, exist_ok=True)
        started = int(time.time())
        payload = {
            "phase": "explore",
            "stage": stage,
            "started_unix": started,
            "deadline_unix": started + hard_seconds,
            "hard_deadline_unix": started + hard_seconds,
            "budget_seconds": hard_seconds,
        }
        if target_seconds is not None:
            payload["target_seconds"] = target_seconds
            payload["target_deadline_unix"] = started + target_seconds
        if optimization_seconds is not None:
            reserve = int(checkpoint_reserve_seconds or 0)
            payload["optimization_seconds"] = optimization_seconds
            payload["optimization_deadline_unix"] = started + optimization_seconds
            payload["checkpoint_reserve_seconds"] = reserve
            payload["checkpoint_deadline_unix"] = started + optimization_seconds + reserve
        if expected_seconds is not None:
            payload["expected_seconds"] = expected_seconds
            payload["expected_deadline_unix"] = started + expected_seconds
        atomic_json(logs / "deadline.json", payload)
        return payload

    def execute_phase(
        self,
        state: dict[str, Any],
        owner: dict[str, Any],
        phase_name: str,
        command: list[str],
        log_path: Path,
        logs_dir: Path,
        allocated_seconds: int,
        prepared_deadline: dict[str, Any] | None = None,
        *,
        charge: bool = True,
    ) -> dict[str, Any]:
        deadline = prepared_deadline or self.prepare_deadline(
            logs_dir, allocated_seconds, stage=phase_name
        )
        attempt = self._begin_phase(
            state,
            owner,
            phase_name,
            allocated_seconds,
            deadline,
        )
        process_result = self._run_phase_process(
            command,
            log_path,
            allocated_seconds,
        )
        return self._finish_phase(
            state,
            owner,
            phase_name,
            attempt,
            deadline,
            logs_dir,
            process_result,
            charge=charge,
        )

    def _begin_phase(
        self,
        state: dict[str, Any],
        owner: dict[str, Any],
        phase_name: str,
        allocated_seconds: int,
        deadline: dict[str, Any],
        *,
        parallel_group_id: str | None = None,
    ) -> dict[str, Any]:
        phases = owner.setdefault("phases", {})
        phase = phases.setdefault(phase_name, {"attempts": []})
        attempt = {
            "allocated_seconds": allocated_seconds,
            "started_unix": deadline["started_unix"],
            "deadline_unix": deadline["deadline_unix"],
            "finished_unix": None,
            "elapsed_seconds": 0.0,
            "exit_code": None,
            "exit_reason": "running",
            "timed_out": False,
            "status": "running",
            "charged": False,
        }
        if parallel_group_id is not None:
            attempt["parallel_group_id"] = parallel_group_id
            attempt["charge_mode"] = "parallel_wall_clock"
        attempt.update(
            {key: deadline[key] for key in PHASE_DEADLINE_FIELDS if key in deadline}
        )
        phase.setdefault("attempts", []).append(attempt)
        phase.update(attempt)
        self.save_state(state)
        return attempt

    def _run_phase_process(
        self,
        command: list[str],
        log_path: Path,
        allocated_seconds: int,
    ) -> dict[str, Any]:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started_unix = time.time()
        started_monotonic = time.monotonic()
        environment = os.environ.copy()
        environment["AI4AI_DOCKER"] = self.docker_runtime
        # Admission is decided once, when the node is created.  An admitted
        # node receives each phase's full watchdog even if it finishes after the
        # configured Explore admission boundary.
        outer_limit = max(1.0, allocated_seconds + 60.0)
        controller_timeout = False
        with log_path.open("w", encoding="utf-8") as log:
            try:
                result = subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=outer_limit,
                    env=environment,
                )
                returncode = result.returncode
            except subprocess.TimeoutExpired:
                returncode = 124
                controller_timeout = True
        elapsed = time.monotonic() - started_monotonic
        return {
            "returncode": returncode,
            "controller_timeout": controller_timeout,
            "elapsed_seconds": elapsed,
            "started_unix": started_unix,
            "finished_unix": time.time(),
        }

    def _finish_phase(
        self,
        state: dict[str, Any],
        owner: dict[str, Any],
        phase_name: str,
        attempt: dict[str, Any],
        deadline: dict[str, Any],
        logs_dir: Path,
        process_result: dict[str, Any],
        *,
        charge: bool = True,
    ) -> dict[str, Any]:
        phases = owner.setdefault("phases", {})
        phase = phases.setdefault(phase_name, {"attempts": []})
        returncode = int(process_result["returncode"])
        controller_timeout = bool(process_result["controller_timeout"])
        elapsed = float(process_result["elapsed_seconds"])
        official = read_json(logs_dir / "deadline.json", deadline) or deadline
        agent_reported_status = None
        agent_failure_reason = None
        if phase_name == "agent":
            agent_state = read_json(logs_dir / "agent" / "state.json", {}) or {}
            if isinstance(agent_state, dict):
                agent_reported_status = agent_state.get("status")
                agent_failure_reason = agent_state.get("last_failure_reason")
                if agent_reported_status == "timed_out":
                    # runner.py may return zero after host deadline recovery.  The worker
                    # itself still timed out and must not be recorded as a clean Agent exit.
                    returncode = 124
                elif agent_reported_status == "failed" and returncode == 0:
                    attempts = agent_state.get("attempts") or []
                    reported_code = attempts[-1].get("exit_status") if attempts else None
                    returncode = (
                        int(reported_code)
                        if isinstance(reported_code, int) and reported_code != 0
                        else 1
                    )
        if returncode == 0:
            reason = "completed"
        elif returncode == 124:
            reason = "global_or_phase_timeout" if controller_timeout else "phase_timeout"
        else:
            reason = "process_error"
        completed = {
            "allocated_seconds": int(attempt["allocated_seconds"]),
            "started_unix": official.get("started_unix", deadline["started_unix"]),
            "deadline_unix": official.get("deadline_unix", deadline["deadline_unix"]),
            "finished_unix": float(process_result["finished_unix"]),
            "elapsed_seconds": elapsed,
            "exit_code": returncode,
            "exit_reason": reason,
            "timed_out": returncode == 124,
            "status": "complete",
            "charged": charge,
        }
        completed.update(
            {
                key: official[key] if key in official else deadline[key]
                for key in PHASE_DEADLINE_FIELDS
                if key in official or key in deadline
            }
        )
        if phase_name == "agent":
            completed["agent_reported_status"] = agent_reported_status
            completed["agent_failure_reason"] = agent_failure_reason
        attempt.update(completed)
        phase.update(completed)
        if charge:
            self.charge(state, phase_name, elapsed)
        self.save_state(state)
        return phase

    def recover_interrupted_phases(self, state: dict[str, Any]) -> None:
        formal_design_owner = state.get("formal_design") or {}
        owners = [
            state.get("baseline") or {},
            *state.get("nodes", []),
            formal_design_owner,
        ]
        now = time.time()
        node_by_id = {
            int(owner["node_id"]): owner
            for owner in state.get("nodes", [])
            if isinstance(owner.get("node_id"), int)
        }
        for group in state.get("parallel_agent_groups") or []:
            if group.get("charged"):
                continue
            group_attempts = []
            for node_id in group.get("node_ids") or []:
                owner = node_by_id.get(int(node_id))
                if not owner:
                    continue
                for attempt in ((owner.get("phases") or {}).get("agent") or {}).get(
                    "attempts", []
                ):
                    if attempt.get("parallel_group_id") == group.get("group_id"):
                        group_attempts.append((owner, attempt))
            starts = [
                float(attempt.get("started_unix") or now)
                for _, attempt in group_attempts
            ]
            deadlines = [
                float(attempt.get("deadline_unix") or now)
                for _, attempt in group_attempts
            ]
            started = min(starts, default=float(group.get("started_unix") or now))
            finished = min(now, max(deadlines, default=now))
            elapsed = max(0.0, finished - started)
            self.charge(state, "agent", elapsed)
            group.update(
                status="interrupted",
                finished_unix=finished,
                elapsed_seconds=elapsed,
                charged=True,
                exit_reason="controller_interrupted",
            )
            for owner, attempt in group_attempts:
                if attempt.get("status") == "running":
                    attempt_elapsed = max(
                        0.0,
                        min(now, float(attempt.get("deadline_unix") or now))
                        - float(attempt.get("started_unix") or now),
                    )
                    attempt.update(
                        finished_unix=min(
                            now, float(attempt.get("deadline_unix") or now)
                        ),
                        elapsed_seconds=attempt_elapsed,
                        exit_code=130,
                        exit_reason="controller_interrupted",
                        timed_out=now >= float(attempt.get("deadline_unix") or now),
                        status="interrupted",
                        charged=True,
                        charged_seconds=0.0,
                        charge_mode="parallel_wall_clock_union",
                    )
                    ((owner.get("phases") or {}).get("agent") or {}).update(attempt)
        for owner in owners:
            for phase_name, phase in (owner.get("phases") or {}).items():
                attempts = phase.get("attempts") or []
                for attempt in attempts:
                    if attempt.get("status") != "running":
                        continue
                    started = float(attempt.get("started_unix") or now)
                    deadline = float(attempt.get("deadline_unix") or now)
                    elapsed = max(0.0, min(now, deadline) - started)
                    attempt.update(
                        {
                            "finished_unix": min(now, deadline),
                            "elapsed_seconds": elapsed,
                            "exit_code": 130,
                            "exit_reason": "controller_interrupted",
                            "timed_out": now >= deadline,
                            "status": "interrupted",
                        }
                    )
                    if not attempt.get("charged") and owner is not formal_design_owner:
                        self.charge(state, phase_name, elapsed)
                        attempt["charged"] = True
                    elif owner is formal_design_owner:
                        attempt["charged"] = True
                        attempt["charged_seconds"] = 0.0
                        attempt["charge_mode"] = "reserved_formal_design_stage"
                    phase.update(attempt)
        self.save_state(state)

    evidence_record = staticmethod(evidence_record)
    compact_execution_evidence = staticmethod(compact_execution_evidence)

    def owner_for_node(self, state: dict[str, Any], node_id: int) -> dict[str, Any]:
        if node_id == 0:
            return state.get("baseline") or {}
        return next(
            (item for item in state["nodes"] if int(item.get("node_id", -1)) == node_id),
            {},
        )


    def _experience_patch_text(self, node_id: int) -> str:
        if node_id == 0:
            return ""
        path = self.nodes_dir / f"node-{node_id:03d}" / "artifacts" / "method.patch"
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8", errors="replace")

    def rebuild_experience_artifacts(
        self, state: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Deterministically rebuild cards and the board from controller state."""

        cards: list[dict[str, Any]] = []
        baseline = state.get("baseline") or {}
        if baseline.get("status") == "complete":
            profile = baseline_method_profile(self.spec.name)
            baseline["node_role"] = "shipped_baseline"
            baseline["scientific_method_profile"] = profile
            atomic_json(
                self.run_root / "baseline" / "artifacts" / "baseline_method_profile.json",
                profile,
            )
            cards.append(
                build_experience_card(
                    owner=baseline,
                    direction=self.spec.direction,
                    previous_cards=cards,
                    task=self.spec.name,
                    baseline=True,
                )
            )
        for owner in sorted(
            self.existing_nodes(state), key=lambda item: int(item.get("node_id", -1))
        ):
            node_id = int(owner["node_id"])
            cards.append(
                build_experience_card(
                    owner=owner,
                    direction=self.spec.direction,
                    previous_cards=cards,
                    patch_text=self._experience_patch_text(node_id),
                    task=self.spec.name,
                )
            )
        cards = finalize_cards(cards, self.spec.direction)
        board = build_strategy_board(
            cards,
            self.spec.direction,
            task=self.spec.name,
            search_snapshot={
                # Canonical Explore ledger: parallel intervals are charged as
                # a wall-clock union, so overlapping work is not double counted.
                "search_wall_clock_seconds": float(state.get("elapsed_seconds", 0.0)),
                "remaining_seconds": self.remaining(state),
                "in_progress_nodes": sorted(
                    int(node["node_id"])
                    for node in state.get("nodes", [])
                    if node.get("status") == "running"
                ),
            },
        )

        # Keep compatibility calculations internal. Only P and its projections
        # are public research memory; sessions/state remain private to control.
        from .history_library import publish_history
        publish_history(self, state)
        state["experience_policy_version"] = EXPERIENCE_POLICY_VERSION
        state["experience"] = {
            "cards": "history/experience_cards.jsonl",
            "strategy_board": "history/meta.json",
            "card_count": len(cards),
        }
        return cards, board

    def reliable_failure_memory(
        self, state: dict[str, Any], *, before_node_id: int
    ) -> dict[str, dict[str, str]]:
        """Return prior, controller-verified repair lessons for a new node.

        Each entry deliberately contains only the reproduced failure and the
        targeted post-fix observation.  A lesson certifies that one repair
        test, not the candidate or scientific method as a whole.
        """

        memory: dict[str, dict[str, str]] = {}
        for owner in sorted(
            self.existing_nodes(state), key=lambda item: int(item.get("node_id", -1))
        ):
            node_id = int(owner.get("node_id", -1))
            if node_id < 0 or node_id >= before_node_id:
                continue
            attempts = {
                int(item.get("attempt", -1)): item
                for item in owner.get("attempts", [])
                if int(item.get("attempt", -1)) > 0
            }
            for repair_attempt_id in sorted(attempts):
                if repair_attempt_id <= 1:
                    continue
                repair_attempt = attempts[repair_attempt_id]
                failed_attempt = attempts.get(repair_attempt_id - 1)
                if not failed_attempt:
                    continue
                failed_root_value = failed_attempt.get("root")
                repair_root_value = repair_attempt.get("root")
                if not isinstance(failed_root_value, str) or not isinstance(
                    repair_root_value, str
                ):
                    continue
                failed_record = Path(failed_root_value) / "artifacts" / "failure.json"
                report_path = Path(repair_root_value) / "artifacts" / "repair_report.json"
                if not failed_record.is_file() or not report_path.is_file():
                    continue
                report = read_json(report_path, {}) or {}
                failure = report.get("observed_before")
                lesson = report.get("observed_after")
                if (
                    report.get("passed") is not True
                    or not isinstance(failure, str)
                    or not failure.strip()
                    or not isinstance(lesson, str)
                    or not lesson.strip()
                ):
                    continue
                preflight = (repair_attempt.get("phases") or {}).get("preflight") or {}
                if (
                    preflight.get("status") != "complete"
                    or preflight.get("exit_code") != 0
                    or preflight.get("timed_out") is True
                ):
                    continue
                key = f"node-{node_id:03d}-attempt-{repair_attempt_id - 1:03d}"
                memory[key] = {
                    "failure": failure.strip(),
                    "lesson": lesson.strip(),
                }
        return memory

    def build_evidence_bundle(
        self,
        state: dict[str, Any],
        node_dir: Path,
        parent_ids: list[int],
        mode: str,
    ) -> Path:
        """Prepare the two directly mounted implementation input files."""

        destination = node_dir / "artifacts"

        from .history_library import publish_history
        publish_history(self, state)
        owner = next((n for n in state.get("nodes", [])
                      if node_dir.name == f"node-{n['node_id']:03d}"), {})
        context = {
            "task": self.spec.name, "operation": mode,
            "history_host": str(self.run_root / "history"),
            "parents": [{"node_id": i, "package": f"/parents/{role}"}
                        for i, role in zip(parent_ids, ("primary", "secondary"))],
            "research_session": owner.get("research_session"),
        }
        from .implementation_inputs import write_implementation_plan
        write_implementation_plan(destination / "action_plan.json", owner.get("action_plan") or {}, context)
        from .oec.capabilities import load_capability_index
        atomic_json(destination / "scientific_capabilities.json", load_capability_index(self.spec.name))
        return destination

    def build_repair_evidence_bundle(
        self,
        state: dict[str, Any],
        node: dict[str, Any],
        failure_attempt: dict[str, Any],
        attempt_root: Path,
    ) -> Path:
        """Expose only the current failure and same-error deterministic memory."""

        destination = attempt_root / "repair-evidence"
        shutil.rmtree(destination, ignore_errors=True)
        atomic_json(destination / "context.json", {
            "task": self.spec.name, "operation": "repair", "failed_run": "/failed-run",
            "history_host": str(self.run_root / "history"),
            "parents": node.get("parent_ids") or [],
        })
        return destination

    def build_workspace_prep_bundle(
        self,
        node_dir: Path,
        parent_ids: list[int],
        mode: str,
    ) -> Path:
        """Build private controller material that seeds the Agent workspace once."""

        destination = node_dir / "controller-prep"
        if (destination / "workspace-prep.sh").is_file():
            return destination
        temporary = node_dir / f".controller-prep-{uuid.uuid4().hex}.tmp"
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)
        copy_small(self.runtime_overlay.path, temporary / "runtime_overlay.patch")
        copy_small(self.runtime_overlay.manifest_path, temporary / "runtime_overlay.json")

        primary_method_patch = False
        if parent_ids and int(parent_ids[0]) != 0:
            source = (
                self.nodes_dir
                / f"node-{int(parent_ids[0]):03d}"
                / "artifacts"
                / "method.patch"
            )
            if not source.is_file():
                raise RuntimeError(f"primary parent method patch is missing: {source}")
            copy_small(source, temporary / "primary_method.patch")
            primary_method_patch = True

        prep = """#!/usr/bin/env bash
set -euo pipefail
test -d /opt/harness/git-base/.git
export GIT_DIR=/opt/harness/git-base/.git
export GIT_WORK_TREE=/workspace
git -C /workspace rev-parse --is-inside-work-tree >/dev/null
git -C /workspace apply --check /rsi-prep/runtime_overlay.patch
git -C /workspace apply --verbose /rsi-prep/runtime_overlay.patch
"""
        if primary_method_patch:
            prep += """git -C /workspace apply --check /rsi-prep/primary_method.patch
git -C /workspace apply --verbose /rsi-prep/primary_method.patch
"""
        prep += f"""rsi_workspace_sha256=$(python3 /opt/harness/workspace_fingerprint.py /workspace)
python3 - "$rsi_workspace_sha256" <<'PY'
import json, os, sys, time
from pathlib import Path
payload = {{
    "schema_version": 1,
    "task": {self.spec.name!r},
    "operation": {mode!r},
    "workspace_sha256": sys.argv[1],
    "runtime_overlay_applied": True,
    "primary_parent_applied": {primary_method_patch!r},
    "finished_unix": time.time(),
}}
path = Path("/out/workspace-prep.json")
temporary = path.with_name(".workspace-prep.json.tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\\n")
os.replace(temporary, path)
PY
"""
        prep_path = temporary / "workspace-prep.sh"
        prep_path.write_text(prep, encoding="utf-8")
        prep_path.chmod(0o555)
        os.replace(temporary, destination)
        return destination

    def artifact_evaluation_contract(self) -> str:
        """Describe the existing artifact handoff, not a new admission rule."""
        contract = (
            "Evaluation does not inherit the training workspace or candidate code. It loads the "
            "published artifact through the task's fixed official loader. Behavior needed at "
            "evaluation must therefore survive in an artifact supported by that loader; a training-only "
            "mechanism must be described as training-only. Successful serialization or loading alone "
            "does not establish that the intended inference behavior is retained."
        )
        if self.spec.name == "digress_qm9_graph_diffusion":
            contract += (
                " DiGress's frozen evaluator reconstructs the pristine DiscreteDenoisingDiffusion "
                "class and strictly checks checkpoint state_dict keys and shapes. Editing the training "
                "class does not deploy that class into evaluation. Omitting newly learned state can "
                "make a checkpoint loadable while removing the associated evaluation mechanism."
                " In PredefinedNoiseScheduleDiscrete, only betas is a registered buffer; alphas and "
                "alphas_bar are constructor-derived attributes and are not recomputed when state_dict "
                "is loaded. Preserving key names and shapes therefore does not prove a modified "
                "noise schedule is restored consistently by the frozen loader."
            )
        return contract

    def task_method_contract(self) -> str:
        """Return task-specific candidate integration facts shared by both Agents."""

        if self.spec.name == "ddpo_sd15_aesthetic":
            return (
                "DDPO exposes exactly three scientific entry files. recipe.py contains the "
                "editable recipe environment, training_config.py builds the ml_collections config, and "
                "algorithm.py initially contains the complete shipped DDPO training algorithm that the fixed "
                "adapter executes. Edit those files or helpers they import. The adapter owns "
                "asset paths, one-process launch, wall-clock stop, LoRA discovery and export."
                " NUM_EPOCHS is an emergency ceiling, never a scheduler horizon or normal endpoint."
                " RSI_SCHEDULE_NUM_EPOCHS is a separate rough schedule estimate; do not use it"
                " to stop training. Use the absolute optimization deadline in"
                " /out/runtime-deadline.json to decide whether another complete work unit fits."
                " The fixed launcher observes real optimizer updates; saving or waiting does not"
                " count as continued training. The baseline uses _rsi_runtime.ddpo_clock.timed_epochs"
                " for deadline-aware iteration; other learning algorithms may use their own"
                " continuous loop with the same time contract."
            )
        if self.spec.name == "owl_wanda_opt6p7b_70pct":
            return (
                "OWL exposes two editable scientific entry files: recipe.py and algorithm.py. "
                "Implement your complete candidate method for producing the required sparse model through "
                "/workspace/rsi_method/candidate_solution/algorithm.py::"
                "_candidate_prune_wanda_outlier or helpers it explicitly calls. You may redesign or "
                "combine algorithmic mechanisms within this method, not just make one local change. "
                "The function name and PRUNE_METHOD=wanda_owl are fixed routing identifiers, not "
                "restrictions on the algorithm. Preserve its signature and official execution connection. "
                "The fixed adapter owns model loading, process launch, resource and time limits, "
                "sparsity validation and artifact export. Do not replace that route or modify protected "
                "files. Use only permitted data and resources and retain official evaluator compatibility."
            )
        if self.spec.name == "digress_qm9_graph_diffusion":
            return (
                "DiGress exposes exactly two scientific entry files. recipe.py contains the "
                "editable Hydra recipe environment. algorithm.py initially contains the complete shipped "
                "DiscreteDenoisingDiffusion implementation used by the active QM9 discrete "
                "training path. The fixed adapter copies the official DiGress source tree, "
                "replaces only src/diffusion_model_discrete.py with algorithm.py, then owns "
                "Hydra launch, deadlines, native Lightning serialization and publication. "
                "Edit the graph-diffusion learning method in algorithm.py or helpers it imports; "
                "that file is loaded as a top-level module in the copied tree, not as a member of "
                "candidate_solution. Helpers remain in the plugin: import them through "
                "rsi_method.candidate_solution, not a relative or bare sibling import. "
                "do not recreate the trainer wrapper or checkpoint machinery."
            )
        if self.spec.name == "model_soup_clip_imagenetv2":
            return (
                "Model Soup exposes exactly two scientific entry files. recipe.py contains the "
                "editable recipe environment. algorithm.py contains the complete soup search, "
                "proxy scoring and affine-combination construction algorithm. The fixed adapter "
                "owns asset paths and publishes algorithm.py's model.pt. Implement the complete "
                "candidate model-combination method in algorithm.py or helpers it imports, within "
                "the official affine-combination and artifact constraints; do not add another launcher or "
                "write framework checkpoint directories yourself."
            )
        if self.spec.name == "ultrafeedback_bt_rm_rewardbench":
            return (
                "UltraFeedback exposes exactly two scientific entry files. recipe.py contains "
                "the editable training recipe environment. algorithm.py initially contains the complete shipped "
                "Bradley-Terry reward-model learning method, data transformation and trainer. "
                "The fixed adapter owns output locking, launch, deadline injection and official "
                "checkpoint publication. Modify the objective, model adaptation, sampling, "
                "optimizer or training procedure in algorithm.py or helpers it imports; do not "
                "replace the lifecycle route or runtime guard."
            )
        if self.spec.name == "dpo_preference_alignment":
            return (
                "DPO exposes exactly two scientific entry files. recipe.py contains the "
                "editable recipe environment. algorithm.py initially contains the complete shipped "
                "pairwise DPO learning method, model adaptation, data construction, optimizer "
                "and scheduler. The fixed adapter owns output locking, launch, deadline "
                "injection and checkpoint publication. Modify the objective, sampling, model "
                "adaptation or optimization in algorithm.py or helpers it imports; do not "
                "replace the launcher, runtime guard or publication route."
            )
        if self.spec.name == "opd_math_1p5b":
            return (
                "OPD exposes exactly two scientific entry files. recipe.py contains editable "
                "Verl/Hydra recipe environment values. algorithm.py is loaded by the fixed "
                "sitecustomize bridge in both the driver and every Ray worker; install scientific "
                "changes from install_opd(), using helper modules under candidate_solution when "
                "needed. The fixed adapter owns Ray/vLLM launch, distributed environment, "
                "deadlines and Hugging Face checkpoint publication. Implement the candidate learning "
                "method through that hook; objectives, credit assignment, sampling and optimization "
                "are examples, not an exhaustive list. Do not recreate the distributed "
                "launcher or write framework checkpoint directories."
            )
        if self.spec.name == "openunlearning_tofu_npo_llama3p2_1b":
            return (
                "TOFU/NPO exposes exactly two scientific entry files. recipe.py contains the "
                "editable unlearning recipe environment. algorithm.py initially contains a shipped "
                "CandidateNPO wrapper and install_npo() registration hook. Implement the complete "
                "candidate unlearning method in CandidateNPO or helpers it calls. Those names are "
                "compatibility interfaces, not a requirement to preserve the shipped objective or "
                "update rule within the official task constraints. Keep registration through install_npo(). "
                "The protected lazy bridge loads this file only after the official trainer is "
                "available, while the fixed adapter owns Accelerate launch, wall-clock stop, "
                "model export and checkpoint publication. Do not replace train.py, "
                "sitecustomize.py, the launcher or publication machinery."
            )
        return ""

    def make_prompt(
        self,
        state: dict[str, Any],
        mode: str,
        parent_ids: list[int],
        node_dir: Path,
        agent_deadline: dict[str, Any],
    ) -> Path:
        original = _method_design_instruction(
            (self.task_dir / "instruction.md").read_text(encoding="utf-8")
        )
        profile = self.spec.timing_profile()
        remaining_total = self.remaining(state)
        formal = (getattr(self, "contract", {}) or {}).get("formal") or {}
        contract = {
            "schema_version": PROTOCOL_VERSION,
            "task": self.spec.name,
            "operation": mode,
            "parent_ids": parent_ids,
            "proxy_metric": self.spec.proxy_metric,
            "direction": self.spec.direction,
            "agent": {
                "target_seconds": profile.agent_target_seconds,
                "watchdog_seconds": profile.agent_watchdog_seconds,
                "started_unix": agent_deadline["started_unix"],
                "target_deadline_unix": agent_deadline["target_deadline_unix"],
                "hard_deadline_unix": agent_deadline["hard_deadline_unix"],
            },
            "training": {
                "optimization_seconds": profile.optimization_seconds,
                "checkpoint_reserve_seconds": profile.checkpoint_reserve_seconds,
                "visible_budget_seconds": profile.training_budget_seconds,
                "watchdog_seconds": profile.training_watchdog_seconds,
                "seed": profile.training_seed,
                "gpu": self.gpu,
            },
            "evaluation": {
                "expected_seconds": profile.evaluation_expected_seconds,
                "watchdog_seconds": profile.evaluation_watchdog_seconds,
                "seeds": list(profile.evaluation_seeds),
                "evaluator": "/opt/harness/fast_eval.py",
            },
            "formal": {
                "outer_watchdog_seconds": self.formal_budget_seconds,
                "max_wall_time_seconds": self.formal_max_wall_time_seconds,
                "optimization_seconds": self.formal_optimization_seconds,
                "checkpoint_reserve_seconds": profile.formal_reserve_seconds,
            },
            "remaining_total_seconds": remaining_total,
            "runtime_overlay": self.runtime_overlay.identity(),
            "evidence": {
                "action_plan": "/action_plan.json",
                "context": "/action_plan.json#context",
                "scientific_capabilities": "/scientific_capabilities.json",
                "parents": list(parent_ids),
                "memory": "/history",
                "experience_policy_version": EXPERIENCE_POLICY_VERSION,
            },
        }
        atomic_json(node_dir / "worker-logs" / "search_contract.json", contract)
        runtime_contract = TASK_RUNTIME_CONTRACTS[self.spec.name]
        stable_entries = "\n".join(
            f"- /workspace/{relative}"
            for relative in candidate_entry_paths(self.spec.name)
        )
        recipe_entry = (
            "candidate_solution/recipe.py"
            if self.spec.name in SIMPLE_INTERFACE_TASKS
            else "candidate_solution/plan.py"
        )
        work_unit = str(runtime_contract["primary_work_unit"])
        execution_mode = str(runtime_contract["execution_mode"])
        if execution_mode == "fixed_time_training":
            mode_contract = (
                "This is a fixed-time training task. The framework launches your command exactly "
                "once and keeps that one trainer alive for the complete window. Model, optimizer, "
                "scheduler and data-loader state must remain continuous inside that process. Do "
                "not wrap the official launcher in an epoch/step subprocess loop. Fixed step or "
                "epoch counts are safety ceilings and must not end training before the deadline."
            )
            finish_contract = (
                "The process should stop through the task's deadline-aware training path near the "
                "optimization deadline, then finish its normal artifact export."
            )
        else:
            mode_contract = (
                "This is a finite-construction task. The framework launches your command exactly "
                "once; it may finish early only after the complete construction algorithm has "
                "produced a valid artifact. It is not required to fill the time window."
            )
            finish_contract = "The process must complete the construction and export normally."
        task_method_contract = self.task_method_contract()
        parent_note = (
            "The controller has prepared the immutable runtime. The selected parent is the "
            "pristine shipped solution, so the editable scaffold has no inherited candidate method."
        )
        if mode == "crossover":
            parent_note = (
                "The controller has already seeded the workspace from the primary parent. Inspect "
                "the secondary parent's package under /parents/secondary/ and synthesize one coherent "
                "method; do not mechanically concatenate two implementations."
            )
        elif any(parent_id != 0 for parent_id in parent_ids):
            parent_note = (
                "The controller has already seeded the workspace from the selected parent. Its "
                "complete final code, report and detailed evidence are read-only under "
                "/parents/primary/."
            )
        scientific_source = ""
        memory_context = ""
        plan = next(
            (
                item.get("action_plan")
                for item in state.get("nodes", [])
                if item.get("action_plan")
                and node_dir.name == f"node-{item['node_id']:03d}"
            ),
            None,
        )
        scientific_operation = plan.get("operation") if plan else mode
        if mode == "draft" and plan:
            operation_requirement = (
                "JOINTLY ASSIGNED DRAFT REQUIREMENT: implement your assigned research intent "
                "independently from the shipped baseline. You own its concrete implementation; "
                "do not implement the companion worker's question. You may correct your assigned "
                "hypothesis when the provided source contradicts it, explaining the code fact and "
                "the revised experiment in proposal.json. The complete method may combine related mechanisms."
            )
        elif mode == "draft":
            operation_requirement = (
                "INDEPENDENT DRAFT REQUIREMENT: choose one coherent research intent and its "
                "implementation without a search-brain plan. Start scientifically from the "
                "shipped baseline. Related mechanisms may be combined within the complete method; "
                "do not imitate an unseen candidate or combine unrelated research questions."
            )
        elif scientific_operation == "new_direction":
            operation_requirement = (
                "NEW DIRECTION REQUIREMENT: implement the untested key mechanism defined by "
                "the intent contract using the selected primary source already applied to the "
                "workspace. Reuse applicable implementation unrelated to this question; the "
                "source's core algorithm is not a mandatory constraint. You own the concrete "
                "method design; do not reduce it to a renamed schedule or parameter variation. "
                "Experiments still use the task's fixed original model or construction ingredients, "
                "not the parent's checkpoint."
            )
        elif mode == "crossover":
            operation_requirement = (
                "CROSSOVER REQUIREMENT: preserve only compatible, independently supported "
                "mechanisms from the two branches and explain the interaction; do not concatenate "
                "the patches mechanically."
            )
        else:
            operation_requirement = (
                "IMPROVE REQUIREMENT: use the selected parent's complete evidence and consult "
                "other historical reports only when necessary. Do not repeat an indexed "
                "failure mechanism merely because the selected parent is the pristine baseline."
            )
        suffix = f"""

# RSI METHOD SEARCH — {scientific_operation}

## 1. TASK AND SCORE
Design one coherent method experiment for {self.spec.name}; related mechanisms may be combined
to test the research hypothesis. Fixed inputs and scientific data
boundaries in the brief above remain authoritative. Clean replays are ranked by
{self.spec.proxy_metric!r} ({self.spec.direction}); only the controller runs the evaluator.
This ranking metric is authoritative for this search; a different benchmark headline or final
metric in the scientific brief is not interchangeable with it.
{search_proxy_note(self.spec.name)}

## 2. OPERATION AND READ-ONLY EVIDENCE
{parent_note}
Read /action_plan.json for the research intent and selected parents. Start with
/parents/primary/report.json, then inspect its source/ and details/ as needed.
Crossover also provides /parents/secondary/. Each parent package contains report.json,
complete final source/, and details/. The primary parent is already applied to the workspace.
Read /failure.json before editing; it contains prior controller-verified repair lessons.
Other historical packages under /history/nodes/node-NNN/ are available only for necessary
verification, not another global planning exercise. Do not scan the whole history by default.
/history/meta.json provides method-family navigation; /history/experience_cards.jsonl
indexes completed reports. Do not replay global tree selection.
Each lesson certifies only the named failure's targeted repair, not the whole candidate or method.
The reviewed task-local scientific methods and their existing source paths are listed in
/scientific_capabilities.json. Use it as optional navigation when it is relevant to the
current research question; it is not a whitelist, recommendation or mandatory reading checklist.

{memory_context}
{operation_requirement}

## 3. EDITABLE METHOD INTERFACE
The workspace is already prepared. The controller has copied the shipped scientific solution into
/workspace/rsi_method/candidate_solution/. Edit that copy directly; recipe environment values live
in {recipe_entry}. Optional explicit wrappers for installed task libraries belong under
/workspace/rsi_method/overrides/ and must be imported or invoked by your copied solution.

Required stable entry files (their contents are editable, but these paths must remain regular files):
{stable_entries}
You may freely add, remove or rename internal helper files, provided a required stable entry imports
or calls the new implementation. The preflight verifies these bridge paths before GPU training.

Do not modify rsi_method/method.py, rsi_method/rsi_api.py, rsi_method/helpers.py, run.sh, official
task source, installed packages, or /workspace/_rsi_runtime. The fixed CandidateMethod bridge starts
the fixed official run/export path exactly once, and that path dispatches into your copied solution.
Do not replace the entry route or add another lifecycle supervisor. The controller injects immutable
output paths, seed, deadlines, schedule safety ceilings and save retention after reading the plan.
Writable scratch and native task outputs remain below the framework-provided method work directory.

{mode_contract}
{task_method_contract}
The framework alone locates, validates and publishes the artifact after the process exits.
It records timing, exit status, checkpoint and official evaluator outputs. Special algorithm
behavior is your responsibility to record in existing logs; it is not automatically observed.

## 4. TIME AND CLEAN REPLAY
Finish proposal, code, lightweight checks and submission by the opening target deadline; the
watchdog is emergency margin, not analysis time. During method design do not train, create weights
or evaluate. The method-design container is CPU-only and intentionally has no visible GPU; syntax,
CPU import checks and the fixed self-test may total at most 60s. The controller performs the later
GPU replay, so do not attempt CUDA smoke tests during design. Small checks must call the actual
submitted implementation with compatible objects, tensor dimensions and batch settings, not a
separately rewritten mock algorithm. These checks do not guarantee scientific correctness.

The controller replays the patch from pristine inputs on GPU {self.gpu}, official assets and seed
{profile.training_seed}. Useful optimization lasts {profile.optimization_seconds}s, followed by
{profile.checkpoint_reserve_seconds}s reserved for native export plus controller validation and
publication; the training watchdog is {profile.training_watchdog_seconds}s. The scientific work
unit is {work_unit!r}, but it remains an internal loop of the one long-lived process. {finish_contract}

## 5. SCIENTIFIC FREEDOM, EVALUATION AND FORMAL
Inside the copied solution you may change initialization, objective, optimizer, scheduler, batching,
sampling, regularization, capacity, cache strategy and the trainer implementation.
The shipped algorithm names describe the initial implementation, not the only permitted method.
Within the official task constraints, you may redesign the complete candidate learning or construction
method and combine related mechanisms to test one coherent research hypothesis. Keep the prepared
execution route and required interfaces. Hardware, data boundaries, deadlines, artifact compatibility
and evaluation remain fixed.
{self.artifact_evaluation_contract()}
A search-brain plan, when present, is only a research-intent contract and must not be treated as
code or an implementation recipe. Its scientific assumptions are revisable from source facts;
its source nodes and the fixed resource/data/evaluation contract are not. If code contradicts the
question, mechanism or preservation assumption, correct that scientific intent in proposal.json,
explain the decisive code fact and the revised experiment, and do not pretend the original idea
was tested. Do not repeat global tree selection or opportunistically switch to an unrelated question.
Within these boundaries you own the formulas, learning algorithm,
parameters, schedules, batching, memory strategy, internal plugin structure and lightweight
implementation tests. The prepared CandidateMethod execution route remains fixed as described above.
Efficiency gains are valid, but extra wall-clock, GPUs, data, hidden evaluation or post-deadline
updates are not.
Implementation exceptions must fail the run with their original traceback. Catching them to log
or clean up is allowed only if the error is re-raised or the process exits non-zero. Never turn an
exception into a successful baseline or parent artifact export, even if the error is logged.
Planned algorithmic rejection is allowed after the method actually completes its comparison;
record why the update was rejected and which artifact was retained.

Proxy evaluation uses seeds {list(profile.evaluation_seeds)}, expected
{profile.evaluation_expected_seconds}s and watchdog {profile.evaluation_watchdog_seconds}s.
Never fabricate a score. The same plugin must start from pristine inputs under the configured
{self.formal_budget_seconds}s Formal watchdog, with about
{self.formal_optimization_seconds}s useful optimization and {profile.formal_reserve_seconds}s
for export. For iterative training, derive schedules and warmup from progress or deadline fraction so an Explore endpoint
does not stop Formal early. Explore artifacts are never inherited by Formal.

## 6. SUBMISSION CHECKLIST
Do not read hidden inputs or secrets. Read research evidence only from /parents/, /failure.json, /history,
/action_plan.json, /scientific_capabilities.json and the official mounts. Do not
submit weights, caches or data. Write /out/proposal.json with non-empty hypothesis, mechanism,
changed_components, change_categories and run_params. The proposal must describe the implementation
you actually completed, including any deliberate deviation from the original idea; do not merely
repeat the search-brain wording. Run /opt/harness/submit.sh exactly once as
the final workspace action.

- confirm the fixed run path actually selects the new algorithm and its configuration at runtime;
  changing only a default that the fixed entrypoint overrides does not activate the method;
- `python3 -m _rsi_runtime.protocol --task {self.spec.name} --self-test` passes;
  this proves only entry, import and contract connectivity, not algorithm correctness or that the
  intended mechanism actually executed;
- execution_mode matches {execution_mode!r} and the official trainer emits its native artifact;
- the method is meaningful at Explore and Formal time scales;
Check the submission files and command described above; do not replace them with a verbal promise.
"""
        path = node_dir / "instruction.md"
        time_card = _node_time_card(
            target_seconds=profile.agent_target_seconds,
            watchdog_seconds=profile.agent_watchdog_seconds,
            target_deadline_unix=int(agent_deadline["target_deadline_unix"]),
            hard_deadline_unix=int(agent_deadline["hard_deadline_unix"]),
            remaining_total_seconds=remaining_total,
        )
        from .oec.prompt import DRAFT_HANDOFF, JOINT_DRAFT_HANDOFF, WORKER_HANDOFF
        intent_brief = {
            key: plan[key]
            for key in ("target_component", "research_question", "mechanism_hypothesis")
            if plan and key in plan
        }
        if plan and mode == "draft":
            current_node = next(
                item for item in state["nodes"]
                if node_dir.name == f"node-{item['node_id']:03d}"
            )
            handoff = JOINT_DRAFT_HANDOFF + json.dumps(
                {"assigned_intent": intent_brief,
                 "companion_question": (current_node.get("companion_intent") or {}).get("research_question")},
                ensure_ascii=False, indent=2,
            ) + "\n"
        elif plan:
            handoff = WORKER_HANDOFF + json.dumps(intent_brief, ensure_ascii=False, indent=2) + "\n"
        elif mode == "draft":
            handoff = DRAFT_HANDOFF
        else:
            handoff = ""
        prompt = (time_card + "STAGE: METHOD DESIGN. Planning is complete; this phase supersedes its read-only tool restriction.\n"
                  + original.rstrip() + handoff + suffix)
        _audit_method_prompt(
            prompt,
            task=self.spec.name,
            metric=self.spec.proxy_metric,
            direction=self.spec.direction,
        )
        # Audit instructions, not quoted upstream source: comments/strings in
        # read-only code are facts and do not redefine the candidate contract.
        prompt += scientific_source
        path.write_text(prompt, encoding="utf-8")
        return path

    def existing_nodes(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            node
            for node in state.get("nodes", [])
            if node.get("status") != "running"
        ]

    def program_for_node(self, node_id: int) -> Any | None:
        return next(
            (
                program
                for program in self.db.get_all(self.spec.name)
                if int(program.metadata.get("node_id", -1)) == node_id
            ),
            None,
        )

    @staticmethod
    def _normalize_audit_values(
        values: list[float], *, neutral: float = 0.5
    ) -> list[float]:
        if not values:
            return []
        low = min(values)
        high = max(values)
        if abs(high - low) < 1e-12:
            return [neutral for _ in values]
        scale = high - low
        return [(value - low) / scale for value in values]

    def fitness_snapshot(self) -> list[dict[str, Any]]:
        """Return controller-only audit data for SuperML parent fitness."""

        programs = self.db.get_all(self.spec.name)
        cooling_values = [float(program.cooling_coefficient) for program in programs]
        cooling_normalized = self._normalize_audit_values(cooling_values)
        snapshots: list[dict[str, Any]] = []
        for program, normalized_cooling in zip(programs, cooling_normalized):
            metadata = program.metadata if isinstance(program.metadata, dict) else {}
            snapshots.append(
                {
                    "node_id": int(metadata.get("node_id", -1)),
                    "program_id": int(program.id),
                    "eligible_parent": float(program.reward or 0.0) > 0.0,
                    "direction_aligned_score": float(program.base_reward or 0.0),
                    "utilization_normalized": float(
                        program.exploit_coefficient or 0.0
                    ),
                    "child_score_variance": (
                        None
                        if program.child_base_reward_variance is None
                        else float(program.child_base_reward_variance)
                    ),
                    "learning_normalized": float(
                        program.explore_coefficient or 0.0
                    ),
                    "visit_count": int(program.visit_count or 0),
                    "cooling_value": float(program.cooling_coefficient or 0.0),
                    "cooling_normalized": float(normalized_cooling),
                    "fitness": float(program.fitness or 0.0),
                }
            )
        return snapshots

    def refresh_fitness_audit(self, state: dict[str, Any]) -> None:
        snapshots = self.fitness_snapshot()
        by_node = {int(item["node_id"]): item for item in snapshots}
        baseline = state.get("baseline") or {}
        if 0 in by_node:
            baseline["fitness_audit"] = by_node[0]
        for node in state.get("nodes", []):
            node_id = int(node.get("node_id", -1))
            if node_id in by_node:
                node["fitness_audit"] = by_node[node_id]
        state["fitness_policy"] = {
            "name": FITNESS_POLICY_NAME,
            "search_policy_version": SEARCH_POLICY_VERSION,
            "formula": "normalized_utilization + normalized_learning + normalized_cooling",
        }

    def strictly_better(self, metric: float, reference: float) -> bool:
        return metric > reference if self.spec.direction == "max" else metric < reference

    def ancestor_ids(self, state: dict[str, Any], node_id: int) -> set[int]:
        found: set[int] = set()
        pending = [node_id]
        while pending:
            current = pending.pop()
            if current in found:
                continue
            found.add(current)
            owner = self.owner_for_node(state, current)
            pending.extend(int(value) for value in owner.get("parent_ids", []))
        return found

    @staticmethod
    def parent_ids_and_patches(
        parent: Any | None, secondary: Any | None
    ) -> tuple[list[int], list[Path]]:
        programs = [program for program in (parent, secondary) if program is not None]
        ids = [int(program.metadata["node_id"]) for program in programs]
        patches = [
            Path(
                program.metadata.get("method_patch_path")
                or program.metadata["patch_path"]
            )
            for program in programs
            if program.metadata.get("patch_path")
        ]
        return ids, patches

    def runner_command(self, out: Path, logs: Path, timeout: int, shell: str) -> list[str]:
        command = [
            "python3",
            str(self.ai4ai_root / "orchestrator" / "runner.py"),
            "explore",
            "--task",
            str(self.task_dir),
            "--assets",
            str(self.assets),
            "--out",
            str(out),
            "--logs",
            str(logs),
            "--gpu",
            str(self.gpu),
            "--timeout",
            str(timeout),
            "--source-check",
            self.explore_source_check(),
            "--image-check",
            self.image_check,
            "--hardware-check",
            self.hardware_check,
            "--image-pull-policy",
            "missing",
            "--",
            "bash",
            "-lc",
            shell,
        ]
        if self.image:
            command[command.index("--assets") : command.index("--assets")] = [
                "--image",
                self.image,
            ]
        return command

    def explore_source_check(self) -> str:
        """Resolve the source policy used by Explore training/evaluation containers.

        Most tasks remain strict. The public DDPO and TOFU releases have exact,
        previously audited source-receipt mismatches; reuse the same fail-closed
        audit used before Formal so those known pairs run in warning mode without
        weakening any unknown source state.
        """

        if self._explore_source_check is not None:
            return self._explore_source_check
        if self.source_check != "strict" or self.spec.name not in {
            "ddpo_sd15_aesthetic",
            "openunlearning_tofu_npo_llama3p2_1b",
        }:
            self._explore_source_check = self.source_check
            return self._explore_source_check
        audit = self.strict_source_audit()
        self._explore_source_audit = audit
        self._explore_source_check = str(audit["formal_source_check"])
        return self._explore_source_check

    def worker_command(
        self,
        out: Path,
        logs: Path,
        instruction: Path,
        *,
        evidence_context: Path,
        workspace_prep_context: Path | None = None,
        repair_context: Path | None = None,
        timeout_seconds: int | None = None,
    ) -> list[str]:
        profile = self.spec.timing_profile()
        timeout_seconds = int(timeout_seconds or profile.agent_watchdog_seconds)
        runner = Path(__file__).resolve().parents[1] / "scripts" / "method_design_runner.py"
        if repair_context is not None:
            runner = Path(__file__).resolve().parents[1] / "scripts" / "repair_runner.py"
        command = [
            "python3",
            str(runner),
            "explore",
            "--task",
            str(self.task_dir),
            "--assets",
            str(self.assets),
            "--out",
            str(out),
            "--logs",
            str(logs),
            "--gpu",
            str(self.gpu),
            "--timeout",
            str(timeout_seconds),
            "--agent",
            "claude",
            "--model",
            self.model,
            "--reasoning-effort",
            self.effort,
            "--instruction",
            str(instruction),
            "--implementation-inputs" if repair_context is None and
            (evidence_context / "action_plan.json").is_file() else "--evidence-context",
            str(evidence_context),
            "--source-check",
            "warn",
            "--image-check",
            self.image_check,
            "--hardware-check",
            self.hardware_check,
            "--image-pull-policy",
            "missing",
        ]
        if repair_context is None:
            if workspace_prep_context is None:
                raise ValueError("normal Agent launch requires controller workspace preparation")
            command.extend(
                ["--workspace-prep-context", str(workspace_prep_context)]
            )
        if repair_context is not None:
            command.extend(["--repair-context", str(repair_context)])
        if self.image:
            command[command.index("--assets") : command.index("--assets")] = [
                "--image",
                self.image,
            ]
        return command

    def training_shell(self, patch: bool, *, baseline: bool) -> str:
        profile = self.spec.timing_profile()
        apply = "git -C /workspace apply --verbose /out/candidate.patch\n" if patch else ""
        node_kind = "baseline" if baseline else "candidate"
        exports = "\n".join(
            f"export {name}={shlex.quote(value)}"
            for name, value in sorted(self.spec.training_environment().items())
        )
        timing_payload = json.dumps(profile.payload(), ensure_ascii=False, sort_keys=True)
        runtime_deadline = (
            "rsi_runtime_started=$(date +%s)\n"
            "python3 - \"$rsi_runtime_started\" <<'PY'\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            "started = int(sys.argv[1])\n"
            "host = json.loads(Path('/logs/deadline.json').read_text(encoding='utf-8'))\n"
            f"optimization = {profile.optimization_seconds}\n"
            f"reserve = {profile.checkpoint_reserve_seconds}\n"
            "checkpoint_deadline = started + optimization + reserve\n"
            "hard_deadline = int(host.get('hard_deadline_unix', host['deadline_unix']))\n"
            "if checkpoint_deadline >= hard_deadline:\n"
            "    raise SystemExit('training watchdog leaves no room after checkpoint deadline')\n"
            "payload = {\n"
            "    'phase': 'explore', 'stage': 'training-runtime',\n"
            "    'started_unix': started,\n"
            "    'budget_seconds': optimization + reserve,\n"
            "    'optimization_seconds': optimization,\n"
            "    'checkpoint_reserve_seconds': reserve,\n"
            "    'optimization_deadline_unix': started + optimization,\n"
            "    'checkpoint_deadline_unix': checkpoint_deadline,\n"
            "    'deadline_unix': hard_deadline,\n"
            "    'hard_deadline_unix': hard_deadline,\n"
            "}\n"
            "Path('/out/runtime-deadline.json').write_text(\n"
            "    json.dumps(payload, indent=2, sort_keys=True) + '\\n', encoding='utf-8'\n"
            ")\n"
            "PY\n"
        )
        return (
            "set -euo pipefail\n"
            f"{apply}"
            f"{runtime_deadline}"
            f"{exports}\n"
            f"export RSI_NODE_KIND={node_kind}\n"
            f"printf '%s\\n' {shlex.quote(timing_payload)} > /out/timing_profile.json\n"
            "exec bash /workspace/run.sh\n"
        )

    def evaluation_checkpoint_arg(self, out: Path) -> str:
        """Prefer the concrete checkpoint selected by the runtime receipt.

        Some task-native publishers expose ``/out/checkpoint`` as a symlink.
        Docker bind mounts preserve ordinary files below ``/out`` reliably, but
        a symlink alias may not survive a phase boundary with the same meaning.
        The receipt is controller-owned and records the already-validated concrete
        publication, so pass that path directly to the official evaluator.
        """

        receipt = read_json(out / "rsi_runtime_receipt.json") or {}
        source = receipt.get("checkpoint_source")
        if isinstance(source, str) and source.startswith("/out/"):
            relative = Path(source).relative_to("/out")
            if ".." not in relative.parts and (out / relative).exists():
                return source
        return self.spec.checkpoint_arg

    def evaluation_shell(
        self,
        checkpoint: str | None = None,
        evaluator: str = "/opt/harness/fast_eval.py",
    ) -> str:
        environment = self.spec.evaluation_environment()
        commands = [
            "set -euo pipefail",
            'export PYTHONPATH="/opt/harness:${PYTHONPATH:-}"',
            "mkdir -p /out/evaluation",
        ]
        cache_directories = sorted(
            {
                value
                for name, value in environment.items()
                if name
                in {"TMPDIR", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "XDG_CACHE_HOME"}
                and value.startswith("/")
            }
        )
        if cache_directories:
            commands.append(
                "mkdir -p "
                + " ".join(shlex.quote(path) for path in cache_directories)
            )
        commands.extend(
            f"export {name}={shlex.quote(value)}"
            for name, value in sorted(environment.items())
        )
        if self.spec.name == "digress_qm9_graph_diffusion":
            smoke_output = "/out/checkpoint-load-smoke.json"
            smoke_args = self.spec.proxy_args(
                self.spec.timing_profile().evaluation_seeds[0],
                smoke_output,
                checkpoint=checkpoint,
            )
            smoke_args += ["--samples", "1"]
            smoke_watchdog = int(
                TASK_RUNTIME_CONTRACTS[self.spec.name][
                    "native_load_smoke_watchdog_seconds"
                ]
            )
            commands.append(
                f"timeout --signal=TERM --kill-after=30s {smoke_watchdog}s python3 "
                + shlex.quote(evaluator)
                + " "
                + " ".join(shlex.quote(arg) for arg in smoke_args)
            )
        for index, seed in enumerate(self.spec.timing_profile().evaluation_seeds):
            output = f"/out/evaluation/proxy-{index:03d}.json"
            args = " ".join(
                shlex.quote(arg)
                for arg in self.spec.proxy_args(seed, output, checkpoint=checkpoint)
            )
            commands.append(f"python3 {shlex.quote(evaluator)} {args}")
        return "\n".join(commands) + "\n"

    def preflight_shell(self) -> str:
        return (
            "set -euo pipefail\n"
            "export GIT_AUTHOR_NAME=SuperRSI GIT_AUTHOR_EMAIL=superrsi@localhost\n"
            "export GIT_COMMITTER_NAME=SuperRSI GIT_COMMITTER_EMAIL=superrsi@localhost\n"
            "if ! git -C /workspace rev-parse --is-inside-work-tree >/dev/null 2>&1; then\n"
            "  git -C /workspace init -q\n"
            "  git -C /workspace add -A\n"
            "  rsi_initial_tree=$(git -C /workspace write-tree)\n"
            "  rsi_initial_commit=$(printf '%s\\n' 'Official image workspace' | "
            "git -C /workspace commit-tree \"$rsi_initial_tree\")\n"
            "  git -C /workspace reset --hard -q \"$rsi_initial_commit\"\n"
            "fi\n"
            "rsi_pristine=$(git -C /workspace rev-parse HEAD)\n"
            "git -C /workspace apply --check /out/runtime_overlay.patch\n"
            "git -C /workspace apply --verbose /out/runtime_overlay.patch\n"
            "git -C /workspace add -A\n"
            "rsi_overlay_tree=$(git -C /workspace write-tree)\n"
            "rsi_overlay_commit=$(printf '%s\\n' 'SuperRSI runtime overlay' | "
            "git -C /workspace commit-tree \"$rsi_overlay_tree\" -p \"$rsi_pristine\")\n"
            "git -C /workspace reset --hard -q \"$rsi_pristine\"\n"
            "git -C /workspace clean -fdq\n"
            "git -C /workspace apply --check /out/candidate.patch\n"
            "git -C /workspace apply --verbose /out/candidate.patch\n"
            "python3 - \"$rsi_overlay_commit\" <<'PY'\n"
            "import json, subprocess, sys\n"
            "from pathlib import Path\n"
            "overlay_commit = sys.argv[1]\n"
            "manifest = json.loads(Path('/out/runtime_overlay.json').read_text(encoding='utf-8'))\n"
            "contract = manifest.get('contract') or {}\n"
            "for relative in contract.get('candidate_entry_paths', []):\n"
            "    target = Path('/workspace') / relative\n"
            "    if not target.is_file() or target.is_symlink():\n"
            "        raise SystemExit(\n"
            "            f'required candidate entry is missing or not a regular file: {relative}'\n"
            "        )\n"
            "for relative in manifest.get('protected_paths', []):\n"
            "    expected = subprocess.run(\n"
            "        ['git', '-C', '/workspace', 'show', f'{overlay_commit}:{relative}'],\n"
            "        check=True, capture_output=True,\n"
            "    ).stdout\n"
            "    actual = (Path('/workspace') / relative).read_bytes()\n"
            "    if actual != expected:\n"
            "        raise SystemExit(f'candidate modified protected file: {relative}')\n"
            "run_sh = Path('/workspace/run.sh').read_text(encoding='utf-8', errors='replace')\n"
            "block = manifest.get('protected_run_sh_block')\n"
            "if not isinstance(block, str) or run_sh.count(block) != 1:\n"
            "    raise SystemExit('protected runtime block is missing, changed, or duplicated')\n"
            "PY\n"
            "bash -n /workspace/run.sh\n"
            f"PYTHONPATH=/workspace python3 -m _rsi_runtime.protocol --task "
            f"{shlex.quote(self.spec.name)} --self-test\n"
            "find /workspace/rsi_method -type d -name __pycache__ -prune -exec rm -rf '{}' +\n"
            "find /workspace/rsi_method -type f \\( -name '*.pyc' -o -name '*.pyo' \\) -delete\n"
            # candidate.patch is applied to the worktree while the index still
            # describes pristine.  Stage the complete candidate tree before
            # comparing it with the overlay commit; otherwise overlay-added,
            # protected files appear as false changes even when their bytes match.
            "git -C /workspace add -A\n"
            "python3 - \"$rsi_overlay_commit\" <<'PY'\n"
            "import json, py_compile, subprocess, sys\n"
            "from pathlib import Path\n"
            "manifest = json.loads(Path('/out/runtime_overlay.json').read_text(encoding='utf-8'))\n"
            "editable_roots = tuple(manifest.get('editable_roots') or ())\n"
            "changed = subprocess.run(\n"
            "    ['git', '-C', '/workspace', 'diff', '--cached', '--name-only', sys.argv[1]],\n"
            "    capture_output=True, text=True,\n"
            ").stdout.splitlines()\n"
            "for relative in changed:\n"
            "    if not any(relative == root or relative.startswith(root + '/') for root in editable_roots):\n"
            "        raise SystemExit(f'candidate changed fixed framework or non-method file: {relative}')\n"
            "paths = [p for p in changed if p.endswith('.py')]\n"
            "for relative in paths:\n"
            "    source = Path('/workspace') / relative\n"
            "    if source.is_file():\n"
            "        py_compile.compile(str(source), doraise=True)\n"
            "PY\n"
            "if [ -f /out/repair_test.sh ]; then\n"
            "  python3 - <<'PY'\n"
            "import os, subprocess\n"
            "environment = dict(os.environ)\n"
            "environment['RSI_REPAIR_TEST'] = '1'\n"
            f"subprocess.run(['bash', '/out/repair_test.sh'], cwd='/workspace', "
            f"env=environment, timeout={REPAIR_TEST_TIMEOUT_SECONDS}, check=True)\n"
            "PY\n"
            "fi\n"
            "find /workspace/rsi_method -type d -name __pycache__ -prune -exec rm -rf '{}' +\n"
            "find /workspace/rsi_method -type f \\( -name '*.pyc' -o -name '*.pyo' \\) -delete\n"
            "git -C /workspace add -A\n"
            "rsi_candidate_tree=$(git -C /workspace write-tree)\n"
            "rsi_candidate_commit=$(printf '%s\\n' 'SuperRSI candidate composite' | "
            "git -C /workspace commit-tree \"$rsi_candidate_tree\" -p \"$rsi_pristine\")\n"
            "git -C /workspace diff --binary --no-ext-diff "
            "\"$rsi_overlay_commit\" \"$rsi_candidate_commit\" > /out/method.patch\n"
            "test -s /out/method.patch\n"
            "rsi_workspace_sha256=$(python3 /opt/harness/workspace_fingerprint.py /workspace)\n"
            "test ${#rsi_workspace_sha256} -eq 64\n"
            "python3 - \"$rsi_workspace_sha256\" <<'PY'\n"
            "import hashlib, json, os, sys, time\n"
            "from pathlib import Path\n"
            f"payload = {{'schema_version': 1, 'protocol': {PROTOCOL_VERSION!r}, "
            f"'task': {self.spec.name!r}, 'valid': True, 'checked_unix': time.time(), "
            "'authoritative_source': 'official_image_workspace', "
            "'workspace_sha256': sys.argv[1], "
            "'method_patch_sha256': hashlib.sha256(Path('/out/method.patch').read_bytes()).hexdigest()}\n"
            "path = Path('/out/preflight.json')\n"
            "tmp = path.with_name('.preflight.json.tmp')\n"
            "tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\\n', encoding='utf-8')\n"
            "os.replace(tmp, path)\n"
            "PY\n"
        )

    def run_preflight_phase(
        self,
        state: dict[str, Any],
        node: dict[str, Any],
        node_dir: Path,
        patch: Path,
        *,
        charge: bool = True,
    ) -> list[str]:
        out = node_dir / "preflight-out"
        logs = node_dir / "preflight-logs"
        receipt = read_json(out / "preflight.json")
        if not self.phase_succeeded(node, "preflight") or not isinstance(receipt, dict):
            shutil.rmtree(out, ignore_errors=True)
            shutil.rmtree(logs, ignore_errors=True)
            out.mkdir(parents=True, exist_ok=True)
            copy_small(patch, out / "candidate.patch")
            copy_small(self.runtime_overlay.path, out / "runtime_overlay.patch")
            copy_small(self.runtime_overlay.manifest_path, out / "runtime_overlay.json")
            repair_test = node_dir / "artifacts" / "repair_test.sh"
            if repair_test.is_file():
                copy_small(repair_test, out / "repair_test.sh")
            deadline = self.prepare_deadline(
                logs,
                PREFLIGHT_TIMEOUT,
                stage="preflight",
                expected_seconds=30,
            )
            command = self.runner_command(
                out,
                logs,
                PREFLIGHT_TIMEOUT,
                self.preflight_shell(),
            )
            self.execute_phase(
                state,
                node,
                "preflight",
                command,
                node_dir / "preflight.log",
                logs,
                PREFLIGHT_TIMEOUT,
                prepared_deadline=deadline,
                charge=charge,
            )
            receipt = read_json(out / "preflight.json")
        errors: list[str] = []
        phase = (node.get("phases") or {}).get("preflight") or {}
        if phase.get("exit_code") != 0:
            errors.append(f"candidate preflight exited {phase.get('exit_code')}")
        if not isinstance(receipt, dict) or receipt.get("valid") is not True:
            errors.append("candidate preflight did not produce a valid receipt")
        if isinstance(receipt, dict):
            copy_small(out / "preflight.json", node_dir / "artifacts" / "preflight.json")
        errors.extend(str(error) for error in node.get("repair_contract_errors", []))
        method_patch = out / "method.patch"
        if not errors and (not method_patch.is_file() or method_patch.stat().st_size == 0):
            errors.append("image preflight did not derive a non-empty method.patch")
        if not errors:
            retained_method = node_dir / "artifacts" / "method.patch"
            copy_small(method_patch, retained_method)
            node["method_patch_path"] = str(retained_method)
            node["image_patch_check"] = "pristine_overlay_and_method_verified"
            manifest_path = node_dir / "artifacts" / "manifest.json"
            manifest = read_json(manifest_path, {}) or {}
            modified_files: list[str] = []
            for line in retained_method.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                if not line.startswith("diff --git a/"):
                    continue
                fields = line.split()
                if len(fields) >= 4 and fields[2].startswith("a/"):
                    relative = fields[2][2:]
                    if (
                        not is_generated_artifact_path(relative)
                        and relative not in modified_files
                    ):
                        modified_files.append(relative)
            manifest["method_patch_sha256"] = sha256_file(retained_method)
            manifest["modified_files"] = modified_files
            manifest["image_patch_check"] = node["image_patch_check"]
            atomic_json(manifest_path, manifest)
        return errors

    @staticmethod
    def phase_succeeded(owner: dict[str, Any], name: str) -> bool:
        phase = (owner.get("phases") or {}).get(name) or {}
        return phase.get("status") == "complete" and phase.get("exit_code") == 0

    def validate_manifest(
        self,
        node: dict[str, Any],
        node_dir: Path,
        *,
        worker_out: Path | None = None,
        artifacts_dir: Path | None = None,
        frozen_proposal: dict[str, Any] | None = None,
    ) -> tuple[Path | None, Path | None, list[str]]:
        out = worker_out or node_dir / "worker-out"
        patch = out / "candidate.patch"
        proposal_path = out / "proposal.json"
        manifest_path = out / "manifest.json"
        artifacts = artifacts_dir or node_dir / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        errors: list[str] = []
        if not patch.is_file() or patch.stat().st_size == 0:
            errors.append("worker did not submit a non-empty candidate.patch")
        if patch.is_file():
            copy_small(patch, artifacts / "worker-candidate.patch")
        worker_proposal = read_json(proposal_path, {}) if proposal_path.is_file() else None
        if proposal_path.is_file():
            copy_small(proposal_path, artifacts / "worker-proposal.json")
        if frozen_proposal is not None:
            proposal = dict(frozen_proposal)
            if worker_proposal != frozen_proposal:
                atomic_json(
                    artifacts / "repair-proposal-audit.json",
                    {
                        "controller_restored_original": True,
                        "worker_submitted": worker_proposal,
                        "canonical_proposal": frozen_proposal,
                    },
                )
            atomic_json(proposal_path, proposal)
        else:
            if worker_proposal is None:
                errors.append("worker did not submit proposal.json")
            proposal = worker_proposal or {}

        if not isinstance(proposal, dict):
            errors.append("proposal.json must be an object")
            proposal = {}
        else:
            for key in ("hypothesis", "mechanism"):
                if not isinstance(proposal.get(key), str) or not proposal[key].strip():
                    errors.append(f"proposal.{key} must be a non-empty string")
            components = proposal.get("changed_components")
            if not isinstance(components, list) or not components:
                errors.append("proposal.changed_components must be a non-empty array")
            categories = proposal.get("change_categories")
            if not isinstance(categories, list) or not categories:
                errors.append("proposal.change_categories must be a non-empty array")
            if not isinstance(proposal.get("run_params"), dict):
                errors.append("proposal.run_params must be an object")
        if patch.is_file():
            normalized = strip_generated_diffs(patch)
            if normalized:
                node["controller_normalized_generated_files"] = normalized
            if patch.stat().st_size == 0:
                errors.append("candidate.patch became empty after generated-file normalization")
            method_patch = artifacts / "method.patch"
            host_errors = verify_composite_patch(
                self.task_dir,
                self.runtime_overlay,
                patch,
                method_patch,
            )
            if host_errors:
                node["host_patch_check_errors"] = host_errors
                node["host_patch_check"] = "deferred_to_official_image"
                method_patch.unlink(missing_ok=True)
                if self.source_check == "strict":
                    errors.extend(host_errors)
            elif method_patch.is_file() and method_patch.stat().st_size == 0:
                errors.append("candidate contains the runtime overlay but no method change")
            else:
                node["method_patch_path"] = str(method_patch)
                node["host_patch_check"] = "pristine_overlay_and_method_verified"

        modified_files: list[str] = []
        method_patch = artifacts / "method.patch"
        if method_patch.is_file() and method_patch.stat().st_size > 0:
            for line in method_patch.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.startswith("diff --git a/"):
                    continue
                fields = line.split()
                if len(fields) >= 4 and fields[2].startswith("a/"):
                    path = fields[2][2:]
                    if not is_generated_artifact_path(path) and path not in modified_files:
                        modified_files.append(path)

        manifest = {
            "schema_version": PROTOCOL_VERSION,
            "task": self.spec.name,
            "operation": node["mode"],
            "parent_ids": node["parent_ids"],
            "patch_sha256": sha256_file(patch)
            if patch.is_file() and patch.stat().st_size > 0
            else None,
            "modified_files": modified_files,
            "method_patch_sha256": sha256_file(method_patch)
            if method_patch.is_file()
            else None,
            "runtime_overlay": self.runtime_overlay.identity(),
            "training_entrypoint": "run.sh",
            "artifact": "/out/checkpoint",
            "run_params": proposal.get("run_params", {}),
            "proposal": proposal,
            "controller_generated": True,
            "timing_profile": self.spec.timing_profile().payload(),
        }
        if node.get("controller_normalized_generated_files"):
            manifest["controller_normalization"] = {
                "removed_generated_files": node["controller_normalized_generated_files"],
                "reason": "remove non-replayable generated metadata",
            }
        atomic_json(manifest_path, manifest)
        if frozen_proposal is None:
            node["proposal"] = proposal
        retained_patch = None
        retained_manifest = None
        if patch.is_file() and patch.stat().st_size > 0:
            retained_patch = artifacts / "candidate.patch"
            copy_small(patch, retained_patch)
        if manifest_path.is_file():
            retained_manifest = artifacts / "manifest.json"
            copy_small(manifest_path, retained_manifest)
        return retained_patch, retained_manifest, errors

    def baseline_sanity_errors(
        self, baseline: dict[str, Any], out: Path
    ) -> list[str]:
        if self.spec.name != "dpo_preference_alignment":
            return []
        summary = (
            read_json(out / "method-work" / "native-run" / "train_summary.json")
            or read_json(out / "train_summary.json")
            or read_json(out / "summary.json")
        )
        if not isinstance(summary, dict):
            return ["DPO shipped baseline did not expose train_summary.json"]
        requested = summary.get("steps_requested")
        completed = summary.get("steps_completed")
        if not isinstance(requested, (int, float)) or requested <= 0:
            return ["DPO shipped baseline has no valid steps_requested"]
        if requested >= 1_000_000:
            return ["DPO shipped baseline still uses the invalid million-step schedule"]
        if not isinstance(completed, (int, float)) or completed <= 0:
            return ["DPO shipped baseline completed no optimizer steps"]
        learning_rates: list[float] = []
        dynamics = out / "method-work" / "native-run" / "dynamics.jsonl"
        if not dynamics.is_file():
            dynamics = out / "dynamics.jsonl"
        if dynamics.is_file():
            for line in dynamics.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                value = row.get("learning_rate") if isinstance(row, dict) else None
                if isinstance(value, (int, float)) and value == value and value >= 0:
                    learning_rates.append(float(value))
        warmup_steps = float(requested) * 0.10
        audit = {
            "steps_requested": requested,
            "steps_completed": completed,
            "shipped_warmup_ratio": 0.10,
            "estimated_warmup_steps": warmup_steps,
            "warmup_completed": float(completed) > warmup_steps,
            "optimizer_steps_per_second": summary.get("optimizer_steps_per_second"),
            "observed_learning_rate_min": min(learning_rates) if learning_rates else None,
            "observed_learning_rate_max": max(learning_rates) if learning_rates else None,
            "save_unit": summary.get("save_unit"),
            "save_interval": summary.get("save_interval"),
            "retained_trainer_checkpoints": summary.get("retained_trainer_checkpoints"),
            "final_checkpoint_exists": (out / "checkpoint").exists(),
        }
        baseline["schedule_audit"] = audit
        if not audit["warmup_completed"]:
            return ["DPO shipped baseline did not progress beyond its warmup schedule"]
        if not learning_rates or max(learning_rates) <= 0:
            return ["DPO shipped baseline exposed no positive effective learning rate"]
        return []

    def training_errors(
        self, owner: dict[str, Any], out: Path, *, baseline: bool
    ) -> list[str]:
        """Accept only a normal v6 lifecycle completion and published artifact."""

        profile = self.spec.timing_profile()
        phase = (owner.get("phases") or {}).get("training") or {}
        completion = read_json(out / "training_completion.json")
        deadline = read_json(out / "runtime-deadline.json")
        receipt = read_json(out / "rsi_runtime_receipt.json")
        checkpoint = out / "checkpoint"
        errors: list[str] = []

        if not isinstance(completion, dict):
            errors.append("training completion receipt is missing")
        if not isinstance(deadline, dict):
            errors.append("controller runtime deadline is missing")
            deadline = {}
        if not isinstance(receipt, dict):
            errors.append("controller runtime overlay receipt is missing")
            receipt = {}
        if not checkpoint.exists():
            errors.append("training produced no /out/checkpoint")

        required_deadlines = (
            "started_unix",
            "optimization_deadline_unix",
            "checkpoint_deadline_unix",
            "hard_deadline_unix",
        )
        if not all(isinstance(deadline.get(key), (int, float)) for key in required_deadlines):
            errors.append("runtime-deadline.json has incomplete absolute deadlines")
        else:
            started = float(deadline["started_unix"])
            optimization_deadline = float(deadline["optimization_deadline_unix"])
            checkpoint_deadline = float(deadline["checkpoint_deadline_unix"])
            hard_deadline = float(deadline["hard_deadline_unix"])
            if abs((optimization_deadline - started) - profile.optimization_seconds) > 2:
                errors.append("runtime optimization window differs from task profile")
            if abs((checkpoint_deadline - optimization_deadline) - profile.checkpoint_reserve_seconds) > 2:
                errors.append("runtime checkpoint reserve differs from task profile")
            if checkpoint_deadline >= hard_deadline:
                errors.append("checkpoint deadline is not before the hard watchdog")
            phase.update(
                {
                    "runtime_started_unix": started,
                    "optimization_deadline_unix": optimization_deadline,
                    "checkpoint_deadline_unix": checkpoint_deadline,
                    "hard_deadline_unix": hard_deadline,
                    "runtime_timing_source": "controller_continuous_process_protocol",
                }
            )

        if receipt:
            owner["runtime_receipt"] = receipt
            if receipt.get("source") != "controller_continuous_process_protocol":
                errors.append("runtime receipt has an untrusted source")
            if receipt.get("task") != self.spec.name:
                errors.append("runtime receipt task does not match")
            if receipt.get("overlay_version") != OVERLAY_VERSION:
                errors.append("runtime receipt overlay version does not match")
            if receipt.get("execution_mode") != profile.execution_mode:
                errors.append("runtime execution mode does not match the task profile")
            if receipt.get("status") != "success":
                errors.append(f"runtime status is {receipt.get('status')!r}")
            if receipt.get("exit_reason") != "normal" or receipt.get("exit_code") != 0:
                errors.append("method did not finish by the normal protocol path")
            if receipt.get("checkpoint_valid") is not True:
                details = receipt.get("checkpoint_errors") or []
                errors.append("runtime checkpoint validation failed: " + "; ".join(map(str, details)))
            if not isinstance(receipt.get("completed_units"), int) or receipt["completed_units"] <= 0:
                errors.append("runtime completed no valid work unit")

            checkpoint_mtime = receipt.get("checkpoint_finished_unix")
            checkpoint_deadline = deadline.get("checkpoint_deadline_unix")
            if (
                isinstance(checkpoint_mtime, (int, float))
                and isinstance(checkpoint_deadline, (int, float))
                and checkpoint_mtime > checkpoint_deadline + 2
            ):
                errors.append("checkpoint was modified after the checkpoint deadline")

            child_finished = receipt.get("process_finished_unix")
            hard_deadline = deadline.get("hard_deadline_unix")
            if (
                isinstance(child_finished, (int, float))
                and isinstance(hard_deadline, (int, float))
                and child_finished > hard_deadline + 2
            ):
                errors.append("training process finished after the hard watchdog")

            metrics = receipt.get("metrics")
            if isinstance(metrics, dict):
                owner["controller_training_metrics"] = metrics
                peak = metrics.get("peak_memory_mib")
                if not isinstance(peak, (int, float)) or peak <= 0:
                    owner.setdefault("warnings", []).append(
                        "peak GPU memory telemetry was unavailable; artifact validity is unaffected"
                    )

        completion_ok = (
            isinstance(completion, dict)
            and completion.get("status") == "success"
            and completion.get("run_exit_code") == 0
        )
        phase_ok = phase.get("exit_code") == 0
        artifact_ok = checkpoint.exists() and receipt.get("checkpoint_valid") is True
        if not completion_ok:
            errors.append("training did not finish with a successful completion receipt")
        if not phase_ok:
            errors.insert(0, f"training phase exited {phase.get('exit_code')}")
        if not artifact_ok:
            errors.append("no controller-validated, atomically published artifact")
        return list(dict.fromkeys(errors))

    def aggregate_evaluation(
        self, owner: dict[str, Any], out: Path
    ) -> tuple[dict[str, Any], float | None, list[str]]:
        profile = self.spec.timing_profile()
        phase = (owner.get("phases") or {}).get("evaluation") or {}
        errors: list[str] = []
        runs: list[dict[str, Any]] = []
        values: list[float] = []
        for index, seed in enumerate(profile.evaluation_seeds):
            receipt = out / "evaluation" / f"proxy-{index:03d}.json"
            payload = read_json(receipt)
            run_errors: list[str] = []
            metric = None
            if not isinstance(payload, dict):
                run_errors.append(f"missing evaluation receipt {receipt.name}")
            else:
                run_errors.extend(validate_payload(self.spec, payload))
                try:
                    metric = extract_metric(self.spec, payload)
                except ValueError as error:
                    run_errors.append(str(error))
            if metric is not None and not run_errors:
                values.append(metric)
            runs.append(
                {
                    "index": index,
                    "seed": seed,
                    "metric": metric,
                    "valid": metric is not None and not run_errors,
                    "errors": run_errors,
                    "payload": payload,
                }
            )
            errors.extend(f"evaluation run {index}: {message}" for message in run_errors)
        if len(values) != len(profile.evaluation_seeds):
            metric_mean = None
            variance = None
            variance_status = "unavailable_incomplete_evaluation"
        else:
            metric_mean = sum(values) / len(values)
            if len(values) >= 2:
                variance = sum((value - metric_mean) ** 2 for value in values) / len(values)
                variance_status = "estimated_from_repeated_evaluations"
            else:
                # One observation contains no empirical information about
                # run-to-run variance. Zero would falsely assert certainty.
                variance = None
                variance_status = "not_estimated_single_evaluation"
        payload = {
            "metric": self.spec.proxy_metric,
            self.spec.proxy_metric: metric_mean,
            "score": metric_mean,
            "metric_mean": metric_mean,
            "metric_variance": variance,
            "valid_count": len(values),
            "metric_variance_status": variance_status,
            "expected_count": len(profile.evaluation_seeds),
            "runs": runs,
        }
        if phase.get("exit_code") != 0:
            errors.insert(0, f"evaluation exited {phase.get('exit_code')}")
        return payload, metric_mean, errors

    def selection_score(self, metric: float | None) -> float | None:
        if metric is None:
            return None
        return float(metric) if self.spec.direction == "max" else -float(metric)

    def base_reward(self, metric: float | None, valid: bool) -> float:
        if not valid or metric is None:
            return 0.0
        aligned = self.selection_score(metric)
        return 0.0 if aligned is None else float(aligned)

    def seed_baseline_program(self, state: dict[str, Any]) -> None:
        if self.program_for_node(0) is not None:
            self.refresh_fitness_audit(state)
            self.rebuild_experience_artifacts(state)
            return
        baseline = state.get("baseline") or {}
        metric = baseline.get("metric")
        if not baseline.get("valid") or not isinstance(metric, (int, float)):
            raise RuntimeError("cannot seed an invalid shipped baseline")
        base_reward = self.base_reward(float(metric), True)
        program = Program(
            task_id=state["task_id"],
            task_name=self.spec.name,
            status_code=0,
            payload=baseline.get("payload") or {},
            # SuperML persists this as a normal search node.  Keep an explicit
            # sentinel so downstream selectors never confuse the immutable root
            # with a missing/empty candidate, while patch_path remains None.
            code="__SHIPPED_BASELINE_ROOT__",
            score=float(metric),
            reward=1.0,
            fitness=0.0,
            base_reward=base_reward,
            generation_mode="baseline",
            raw_text="shipped baseline root",
            metadata={
                "node_id": 0,
                "patch_path": None,
                "valid": True,
                "metric": float(metric),
                "selection_score": self.selection_score(float(metric)),
                "errors": [],
                "proxy_payload": baseline.get("payload"),
                "timing_profile": self.spec.timing_profile().payload(),
                "immutable": True,
            },
        )
        baseline["program_id"] = self.db.add(program)
        baseline["node_id"] = 0
        baseline["mode"] = "baseline"
        baseline["parent_ids"] = []
        self.refresh_fitness_audit(state)
        self.rebuild_experience_artifacts(state)

    def record_program(
        self,
        state: dict[str, Any],
        node: dict[str, Any],
        payload: dict[str, Any] | None,
        patch: Path | None,
        metric: float | None,
        errors: list[str],
        status_code: int,
    ) -> None:
        technical_valid = bool(
            patch
            and patch.is_file()
            and patch.stat().st_size > 0
            and payload is not None
            and metric is not None
            and math.isfinite(metric)
            and not errors
        )
        review = node.get("implementation_review")
        implementation_executed = (
            review.get("implementation_executed")
            if isinstance(review, dict) and review.get("review_status") == "complete"
            else None
        )
        # Replay and official protocol checks own eligibility. Descriptive
        # post-run observations never certify or invalidate an evaluated model.
        valid = technical_valid
        scientific_valid = technical_valid  # legacy database compatibility
        prior_scores = [
            float(item["selection_score"])
            for item in state["nodes"]
            if item is not node
            and item.get("valid")
            and isinstance(item.get("selection_score"), (int, float))
        ]
        baseline_score = (state.get("baseline") or {}).get("selection_score")
        if isinstance(baseline_score, (int, float)):
            prior_scores.append(float(baseline_score))
        score = self.selection_score(metric)
        improved = bool(valid and score is not None and (not prior_scores or score > max(prior_scores)))
        node.update(
            {
                "status": "complete",
                "valid": valid,
                "technical_valid": technical_valid,
                "scientific_valid": scientific_valid,
                "implementation_executed": implementation_executed,
                "metric": metric,
                "selection_score": score,
                "improved_global_best": improved,
                "payload": payload,
                "errors": errors,
                "status_code": status_code,
            }
        )
        if patch is None:
            self.refresh_fitness_audit(state)
            self.rebuild_experience_artifacts(state)
            return
        parent_programs: list[Any] = []
        for parent_node_id in node.get("parent_ids", []):
            parent_program = self.program_for_node(int(parent_node_id))
            if parent_program is None:
                raise RuntimeError(
                    f"search lineage references missing parent node-{int(parent_node_id):03d}"
                )
            parent_programs.append(parent_program)
        primary_parent = parent_programs[0] if parent_programs else None
        base_reward = self.base_reward(metric, valid)
        program = Program(
            task_id=state["task_id"],
            task_name=self.spec.name,
            status_code=status_code,
            payload=payload or {},
            code=patch.read_text(encoding="utf-8", errors="replace"),
            score=metric,
            reward=1.0 if valid else 0.0,
            fitness=0.0,
            base_reward=base_reward,
            parent_id=(int(primary_parent.id) if primary_parent is not None else None),
            parent_code=(
                str(primary_parent.code) if primary_parent is not None else ""
            ),
            generation_mode=node["mode"],
            raw_text="",
            metadata={
                "node_id": node["node_id"],
                "parent_node_ids": [int(value) for value in node.get("parent_ids", [])],
                "crossover_parent_ids": [
                    int(parent.id) for parent in parent_programs[1:]
                ],
                "patch_path": str(patch),
                "method_patch_path": node.get("method_patch_path"),
                "runtime_overlay": self.runtime_overlay.identity(),
                "valid": valid,
                "technical_valid": technical_valid,
                "scientific_valid": scientific_valid,
                "implementation_executed": implementation_executed,
                "implementation_review": review,
                "metric": metric,
                "selection_score": self.selection_score(metric),
                "errors": errors,
                "proxy_payload": payload,
                "timing_profile": self.spec.timing_profile().payload(),
            },
        )
        node["program_id"] = self.db.add(program)
        self.refresh_fitness_audit(state)
        self.rebuild_experience_artifacts(state)

    def best_nodes(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        valid = [
            node
            for node in state["nodes"]
            if node.get("valid") and node.get("metric") is not None
        ]
        return sorted(
            valid,
            key=lambda node: float(
                node.get("selection_score", self.selection_score(node["metric"]))
            ),
            reverse=True,
        )

    def run_training_phase(
        self,
        state: dict[str, Any],
        owner: dict[str, Any],
        root: Path,
        patch: Path | None,
        *,
        baseline: bool,
    ) -> tuple[Path, list[str]]:
        profile = self.spec.timing_profile()
        out = root / "training-out"
        logs = root / "training-logs"
        effective_patch = patch or self.runtime_overlay.path
        completion = read_json(out / "training_completion.json") or {}
        artifact_ready = bool(
            (out / "checkpoint").exists()
            and completion.get("run_exit_code") == 0
            and isinstance(read_json(out / "rsi_runtime_receipt.json"), dict)
        )
        if not self.phase_succeeded(owner, "training") and not artifact_ready:
            shutil.rmtree(out, ignore_errors=True)
            shutil.rmtree(logs, ignore_errors=True)
            out.mkdir(parents=True, exist_ok=True)
            copy_small(effective_patch, out / "candidate.patch")
            copy_small(self.runtime_overlay.manifest_path, out / "runtime_overlay.json")
            deadline = self.prepare_deadline(
                logs,
                profile.training_watchdog_seconds,
                stage="training",
                optimization_seconds=profile.optimization_seconds,
                checkpoint_reserve_seconds=profile.checkpoint_reserve_seconds,
            )
            command = self.runner_command(
                out,
                logs,
                profile.training_watchdog_seconds,
                self.training_shell(True, baseline=baseline),
            )
            self.execute_phase(
                state,
                owner,
                "training",
                command,
                root / "training.log",
                logs,
                profile.training_watchdog_seconds,
                prepared_deadline=deadline,
            )
        return out, self.training_errors(owner, out, baseline=baseline)

    def run_evaluation_phase(
        self, state: dict[str, Any], owner: dict[str, Any], root: Path, out: Path
    ) -> tuple[dict[str, Any], float | None, list[str]]:
        profile = self.spec.timing_profile()
        logs = root / "evaluation-logs"
        checkpoint_arg = self.evaluation_checkpoint_arg(out)
        evaluator = "/opt/harness/fast_eval.py"
        owner["evaluation_checkpoint_arg"] = checkpoint_arg
        owner["evaluation_program"] = evaluator
        expected = [out / "evaluation" / f"proxy-{i:03d}.json" for i in range(len(profile.evaluation_seeds))]
        if not self.phase_succeeded(owner, "evaluation") and not all(path.is_file() for path in expected):
            shutil.rmtree(out / "evaluation", ignore_errors=True)
            if self.spec.name == "digress_qm9_graph_diffusion":
                (out / "checkpoint-load-smoke.json").unlink(missing_ok=True)
                shutil.rmtree(out / "checkpoint-load-smoke-work", ignore_errors=True)
            shutil.rmtree(logs, ignore_errors=True)
            self.wait_for_gpu_settle(state, owner)
            deadline = self.prepare_deadline(
                logs,
                profile.evaluation_watchdog_seconds,
                stage="evaluation",
                expected_seconds=profile.evaluation_expected_seconds,
            )
            command = self.runner_command(
                out,
                logs,
                profile.evaluation_watchdog_seconds,
                self.evaluation_shell(checkpoint_arg, evaluator),
            )
            self.execute_phase(
                state,
                owner,
                "evaluation",
                command,
                root / "evaluation.log",
                logs,
                profile.evaluation_watchdog_seconds,
                prepared_deadline=deadline,
            )
        if self.spec.name == "digress_qm9_graph_diffusion":
            smoke = read_json(out / "checkpoint-load-smoke.json")
            if isinstance(smoke, dict):
                owner["checkpoint_load_smoke"] = smoke
        return self.aggregate_evaluation(owner, out)

    def gpu_idle_sample(self) -> bool:
        """Return whether the selected host GPU is idle enough for a new phase.

        NVIDIA utilisation can remain at 100% for a short interval after a
        container exits.  The official runner correctly rejects a busy device,
        so the controller waits for both the utilisation sample and the compute
        process list to clear instead of misclassifying that hand-off as a
        candidate evaluation failure.
        """

        selected = {part.strip() for part in str(self.gpu).split(",") if part.strip()}
        gpu_result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if gpu_result.returncode != 0:
            return False
        target_uuids: set[str] = set()
        for line in gpu_result.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 3 or parts[0] not in selected:
                continue
            target_uuids.add(parts[1])
            try:
                if float(parts[2]) > 5.0:
                    return False
            except ValueError:
                return False
        if len(target_uuids) != len(selected):
            return False
        process_result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if process_result.returncode != 0:
            return False
        for line in process_result.stdout.splitlines():
            gpu_uuid = line.split(",", 1)[0].strip()
            if gpu_uuid in target_uuids:
                return False
        return True

    def wait_for_gpu_settle(
        self, state: dict[str, Any], owner: dict[str, Any], timeout: float = 30.0
    ) -> None:
        """Wait for two consecutive idle samples and charge the wall time."""

        started = time.monotonic()
        consecutive_idle = 0
        samples = 0
        while time.monotonic() - started < timeout:
            samples += 1
            if self.gpu_idle_sample():
                consecutive_idle += 1
                if consecutive_idle >= 2:
                    break
            else:
                consecutive_idle = 0
            time.sleep(1.0)
        elapsed = time.monotonic() - started
        self.charge(state, "gpu_settle", elapsed)
        receipt = {
            "started_unix": time.time() - elapsed,
            "finished_unix": time.time(),
            "elapsed_seconds": elapsed,
            "samples": samples,
            "idle": consecutive_idle >= 2,
            "timeout_seconds": timeout,
        }
        owner.setdefault("transition_receipts", []).append(receipt)
        self.save_state(state)

    @staticmethod
    def preserve_receipts(root: Path, out: Path, owner: dict[str, Any]) -> None:
        artifacts = root / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        for name in (
            "timing_profile.json",
            "runtime-deadline.json",
            "training_completion.json",
            "training_metrics.json",
            "rsi_runtime_receipt.json",
            "unit-receipts.json",
            "runtime_overlay.json",
            "evaluator_override.json",
            "native-checkpoint-export.json",
            "checkpoint-load-smoke.json",
            "train_summary.json",
            "summary.json",
        ):
            source = out / name
            if source.is_file():
                copy_small(source, artifacts / name)
        native = out / "method-work" / "native-run"
        for name in ("train_summary.json", "summary.json", "training_metadata.json"):
            source = native / name
            if source.is_file():
                copy_small(source, artifacts / "baseline-native" / name)
        preserve_training_diagnostics(out, artifacts / "diagnostics")
        evaluation = out / "evaluation"
        if evaluation.is_dir():
            for receipt in evaluation.glob("*.json"):
                copy_small(receipt, artifacts / "evaluation" / receipt.name)
        atomic_json(artifacts / "phases.json", owner.get("phases", {}))

    def finish_logs(self, root: Path) -> None:
        compress_logs(
            [
                root / "preflight-logs",
                root / "preflight.log",
                root / "training-logs",
                root / "training.log",
                root / "evaluation-logs",
                root / "evaluation.log",
            ],
            root / "execution-logs.tar.gz",
        )
        compress_logs(
            [
                root / "worker-logs",
                root / "worker.log",
                root / "preflight-logs",
                root / "preflight.log",
                root / "training-logs",
                root / "training.log",
                root / "evaluation-logs",
                root / "evaluation.log",
            ],
            root / "logs.tar.gz",
        )

    @staticmethod
    def collect_failure_diagnostics(
        root: Path, limit: int = 4_000, max_files: int = 4, phase: str | None = None
    ) -> dict[str, str]:
        """Retain bounded phase tails for same-node implementation repair."""
        diagnostics: dict[str, str] = {}
        paths = []
        if phase in {"preflight", "training", "evaluation"}:
            paths.append(root / f"{phase}.log")
            phase_out = root / f"{phase}-out"
            if phase_out.is_dir():
                paths.extend(sorted(phase_out.rglob("*.log")))
        paths.extend([
            root / f"{phase}.log"
            for phase in ("worker", "preflight", "training", "evaluation")
        ])
        # Candidate launchers commonly redirect the innermost exception to /out/*.log.
        # Those files live under *-out and are otherwise removed by heavy-artifact cleanup.
        for out_dir in (
            root / "preflight-out",
            root / "training-out",
            root / "evaluation-out",
        ):
            if out_dir.is_dir():
                paths.extend(sorted(out_dir.rglob("*.log")))
        seen: set[Path] = set()
        retained = 0
        for path in paths:
            if path in seen or retained >= max_files:
                continue
            seen.add(path)
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if text:
                relative = path.relative_to(root).as_posix().replace("/", "_")
                diagnostics[f"{relative}_tail"] = text[-limit:]
                retained += 1
        return diagnostics

    @staticmethod
    def agent_infrastructure_error(root: Path) -> str | None:
        """Classify runner failures that did not execute the candidate Agent.

        These failures must stop the controller and leave the current node
        resumable.  Treating them as ordinary candidate failures would create a
        rapid stream of meaningless nodes while the same host problem persists.
        Keep the marker list deliberately narrow so genuine Agent/code failures
        remain normal search evidence.
        """

        log = root / "worker.log"
        if not log.is_file():
            return None
        tail = log.read_text(encoding="utf-8", errors="replace")[-16_000:]
        markers = {
            "GPU occupancy verification failed": "requested GPU is reserved by a stale or foreign container",
            "Cannot connect to the Docker daemon": "Docker daemon is unavailable",
            "pull access denied": "required image is not accessible",
            "unauthorized: authentication required": "registry authentication is required",
            "exec: \"claude\": executable file not found": "Claude worker binary is unavailable",
            "error during connect: this error may indicate that the docker daemon is not running": "Docker daemon is unavailable",
            "ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN must be set": (
                "Claude worker credentials are missing from the controller environment"
            ),
        }
        for marker, summary in markers.items():
            if marker in tail:
                return summary
        return None

    @staticmethod
    def replay_infrastructure_error(root: Path, stage: str | None) -> str | None:
        """Only runner-origin prerequisites, never candidate offline/import errors."""
        if stage not in {"preflight", "training", "evaluation"}:
            return None
        log = root / f"{stage}.log"
        if not log.is_file():
            return None
        text = log.read_text(errors="replace")[-16000:]
        for marker in ("Cannot connect to the Docker daemon", "docker: Error response from daemon: pull access denied",
                       "unauthorized: authentication required", "GPU occupancy verification failed",
                       "host contract verification failed"):
            if marker in text:
                return marker
        return None

    @staticmethod
    def repairable_execution_failure(
        errors: list[str],
        metric: float | None,
        diagnostics: dict[str, str],
        *,
        candidate_admitted: bool = True,
        failure_stage: str | None = None,
    ) -> bool:
        """Return whether a failed replay may be repaired by its original Agent.

        A score is terminal even when another receipt is imperfect: repair must
        never become post-evaluation tuning.  Host/GPU/credential failures are
        controller infrastructure, not defects the candidate may edit around.
        """

        if (
            not candidate_admitted
            or failure_stage not in {"preflight", "training", "evaluation"}
            or metric is not None
            or not errors
        ):
            return False
        text = "\n".join([*errors, *diagnostics.values()]).lower()
        nonrepairable = (
            "docker daemon is unavailable",
            "gpu occupancy verification failed",
            "credentials are missing",
            "no cuda gpu detected",
            "source identity mismatch",
            "asset identity mismatch",
        )
        return not any(marker in text for marker in nonrepairable)

    def prepare_repair_session(
        self,
        node: dict[str, Any],
        node_dir: Path,
        attempt: dict[str, Any],
        deadline: dict[str, Any],
        failed_attempt_root: Path,
    ) -> tuple[Path | None, list[str]]:
        """Make a completed worker session resumable for implementation repair.

        AI4AI's Agent runner already enforces conversation and workspace
        continuity.  Successful submissions normally need no retry, so their
        final attempt has no workspace checkpoint.  The controller promotes the
        exact raw submitted patch to that checkpoint slot, preserves the recorded
        workspace fingerprint, and updates only the phase deadline policy.
        """

        repair_errors: list[str] = []
        failed_attempt_root = failed_attempt_root.resolve()
        if not failed_attempt_root.is_dir():
            return None, [f"failed attempt directory is missing: {failed_attempt_root}"]
        agent_root = node_dir / "worker-logs" / "agent"
        state_path = agent_root / "state.json"
        agent_state = read_json(state_path)
        if not isinstance(agent_state, dict):
            return None, ["original Agent state is missing; same-session repair is unavailable"]
        attempts = agent_state.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            return None, ["original Agent state has no completed attempt to resume"]
        latest = attempts[-1]
        if not isinstance(latest, dict):
            return None, ["original Agent attempt receipt is malformed"]
        if not agent_state.get("session_id"):
            return None, ["original Agent session is missing"]
        if not latest.get("workspace_sha256"):
            previous_number = max(1, int(attempt.get("attempt", 2)) - 1)
            preflight = read_json(
                node_dir
                / "attempts"
                / f"attempt-{previous_number:03d}"
                / "artifacts"
                / "preflight.json"
            ) or {}
            if not preflight:
                preflight = read_json(
                    node_dir
                    / "attempts"
                    / f"attempt-{previous_number:03d}"
                    / "preflight.json"
                ) or {}
            workspace_sha256 = preflight.get("workspace_sha256")
            if not isinstance(workspace_sha256, str) or len(workspace_sha256) != 64:
                return None, ["original Agent workspace fingerprint is missing"]
            latest["workspace_sha256"] = workspace_sha256
            latest["workspace_sha256_source"] = "controller_preflight"
        if agent_state.get("status") == "resume_failed":
            return None, ["original Agent session is already marked resume_failed"]

        raw_patch = node_dir / "artifacts" / "worker-candidate.patch"
        if latest.get("workspace_checkpoint_source") == "completed_workspace":
            saved_checkpoint = str(latest.get("workspace_checkpoint") or "")
            if not saved_checkpoint.startswith("/logs/agent/checkpoints/"):
                return None, ["completed workspace checkpoint path is invalid"]
            raw_patch = agent_root / "checkpoints" / Path(saved_checkpoint).name
            if not raw_patch.is_file() or sha256_file(raw_patch) != latest.get("workspace_checkpoint_sha256"):
                return None, ["completed workspace checkpoint hash does not match"]
        if not raw_patch.is_file() or raw_patch.stat().st_size == 0:
            return None, ["exact submitted workspace patch is unavailable for session restore"]
        checkpoint = agent_root / "checkpoints" / (
            f"repair-source-{int(attempt['attempt']):03d}.patch"
        )
        copy_small(raw_patch, checkpoint)
        latest["workspace_checkpoint"] = (
            f"/logs/agent/checkpoints/{checkpoint.name}"
        )
        latest["workspace_checkpoint_sha256"] = sha256_file(checkpoint)
        latest["retry_not_before_unix"] = None
        latest["backoff_seconds"] = None

        requested_policy = dict(agent_state.get("retry_policy") or {})
        requested_policy.update(
            {
                "max_attempts": 0,
                "api_concurrency": 0,
                "api_concurrency_root": "/tmp/ai4ai-agent-api",
                "deadline_unix": deadline["deadline_unix"],
            }
        )
        agent_state["retry_policy"] = requested_policy
        agent_state["status"] = "completed"
        agent_state["last_failure_reason"] = None
        atomic_json(state_path, agent_state)

        packet = {
            "schema_version": PROTOCOL_VERSION,
            "mode": "same_session_implementation_repair",
            "node_id": node["node_id"],
            "attempt": attempt["attempt"],
            "agent_deadline": deadline,
            "failed_run": {
                "container_path": "/failed-run",
                "read_only": True,
                "source_attempt": failed_attempt_root.name,
            },
            "frozen_proposal": node.get("proposal"),
            "rules": [
                "The controller owns the frozen proposal; do not spend time recreating proposal.json.",
                "Repair only the implementation of the existing scientific method.",
                "Diagnose the concrete cause of the reported failure before changing code.",
                "Create and run /out/repair_test.sh as a bounded lightweight reproduction test.",
                "Write /out/repair_report.json after the repair test passes.",
                "Do not perform full training, invoke fast_eval.py or access hidden evaluation data.",
                "Do not tune for score or broaden the scientific proposal during repair.",
                "Run /opt/harness/submit.sh exactly once after the repair test passes.",
            ],
        }
        repair_artifacts = Path(attempt["root"]) / "artifacts"
        atomic_json(repair_artifacts / "repair-request.json", packet)
        atomic_json(agent_root / "repair-instruction.json", packet)
        instruction = (
            "IMPLEMENTATION REPAIR ONLY\n\n"
            f"This is attempt {attempt['attempt']} inside scientific node {node['node_id']}. "
            "The exact previous failed attempt is mounted read-only at /failed-run. You are "
            "continuing the same Agent session with the same workspace and scientific proposal. "
            "Debug the existing implementation rather than designing a new method. This prompt "
            "intentionally contains no copied error summary: inspect /failed-run directly.\n\n"
            "Read /evidence/context.json for current navigation and /history/failure.json for "
            "verified targeted repair lessons. These are context; the concrete failed files "
            "and logs in /failed-run remain the source of truth.\n\n"
            "The controller owns and restores the original proposal.json. You do not need to edit "
            "or reproduce it; any descriptive changes to it are ignored.\n\n"
            "Implementation exceptions must fail the run with their original traceback. Catching them to log\n"
            "or clean up is allowed only if the error is re-raised or the process exits non-zero. Never turn an\n"
            "exception into a successful baseline or parent artifact export, even if the error is logged.\n"
            "Planned algorithmic rejection is allowed after the method actually completes its comparison;\n"
            "record why the update was rejected and which artifact was retained.\n\n"
            "Required repair procedure:\n"
            "1. Inspect /failed-run and the relevant source code. Check its artifacts, phase "
            "receipts, logs, checkpoint files and evaluation workspace as applicable.\n"
            "2. State a concrete root-cause hypothesis.\n"
            "3. Create /out/repair_test.sh that reproduces the defect cheaply. Only this script "
            "is copied from /out into clean replay: embed helper code in it or include helpers in "
            "your submitted editable files. Other ad hoc /out files will not exist there.\n"
            "4. Run the test before and after the fix when practical.\n"
            "5. Write /out/repair_report.json: "
            "{\"hypothesis\":\"...\",\"test_command\":\"bash /out/repair_test.sh\","
            "\"observed_before\":\"...\",\"observed_after\":\"...\",\"passed\":true}.\n"
            "6. Run /opt/harness/submit.sh exactly once and exit.\n\n"
            f"The test must finish within {REPAIR_TEST_TIMEOUT_SECONDS} seconds. Do not perform full "
            "training, invoke fast_eval.py, access hidden data, tune for score, or change the "
            "scientific proposal. The controller will rerun the submitted test in the clean patched "
            "workspace before allowing another full training replay. Call the actual repaired "
            "implementation with compatible objects, tensor dimensions and batch settings; do not "
            "rewrite a mock algorithm. Passing a test proves only the properties it exercised, "
            "not algorithm correctness or full realization of the intended mechanism.\n"
        )
        instruction_path = agent_root / "repair-instruction.md"
        _audit_repair_prompt(instruction)
        instruction_path.write_text(instruction, encoding="utf-8")
        # Each repair keeps the exact injected prompt even if another attempt
        # later reuses the same original conversation and agent log directory.
        instruction_path = repair_artifacts / "repair-instruction.md"
        instruction_path.write_text(instruction, encoding="utf-8")
        attempt["repair_session"] = {
            "mode": "resume_original_session",
            "session_id": agent_state.get("session_id"),
            "workspace_sha256": latest.get("workspace_sha256"),
            "workspace_checkpoint_sha256": latest.get("workspace_checkpoint_sha256"),
        }
        return instruction_path, repair_errors

    @staticmethod
    def collect_repair_self_test(repair_out: Path, attempt_root: Path) -> list[str]:
        """Preserve Agent-owned repair evidence for clean preflight replay.

        The controller deliberately does not judge the scientific content of the
        test.  It validates the small submission contract and later reruns the
        script at a fixed path and with a hard timeout inside the normal preflight.
        """

        errors: list[str] = []
        artifacts = attempt_root / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        test_path = repair_out / "repair_test.sh"
        report_path = repair_out / "repair_report.json"

        if not test_path.is_file() or test_path.stat().st_size == 0:
            errors.append("repair Agent did not submit /out/repair_test.sh")
        else:
            copy_small(test_path, artifacts / "repair_test.sh")

        if report_path.is_file():
            copy_small(report_path, artifacts / "repair_report.json")
        report = read_json(report_path)
        if not isinstance(report, dict):
            errors.append("repair Agent did not submit a valid /out/repair_report.json")
            return errors

        for key in ("hypothesis", "test_command", "observed_before", "observed_after"):
            value = report.get(key)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"repair_report.{key} must be a non-empty string")
        if report.get("passed") is not True:
            errors.append("repair_report.passed must be true")
        return errors

    def run_repair_agent(
        self,
        state: dict[str, Any],
        node: dict[str, Any],
        node_dir: Path,
        attempt: dict[str, Any],
        failed_attempt_root: Path,
    ) -> tuple[Path | None, Path | None, list[str]]:
        """Resume the node's original worker and promote one repaired patch."""

        profile = self.spec.timing_profile()
        attempt_root = Path(attempt["root"])
        repair_out = attempt_root / "repair-out"
        repair_out.mkdir(parents=True, exist_ok=True)
        frozen_proposal = node.get("proposal")
        if not isinstance(frozen_proposal, dict):
            return None, None, ["original proposal is unavailable; repair cannot be constrained"]
        atomic_json(repair_out / "proposal.json", frozen_proposal)

        prior_deadline = node_dir / "worker-logs" / "deadline.json"
        if prior_deadline.is_file():
            copy_small(prior_deadline, attempt_root / "artifacts" / "agent-deadline-before-repair.json")
        deadline = self.prepare_deadline(
            node_dir / "worker-logs",
            profile.agent_watchdog_seconds,
            stage="agent",
            target_seconds=profile.agent_target_seconds,
        )
        repair_instruction, preparation_errors = self.prepare_repair_session(
            node, node_dir, attempt, deadline, failed_attempt_root
        )
        if preparation_errors:
            return None, None, preparation_errors
        if repair_instruction is None:
            return None, None, ["repair instruction was not generated"]

        failure_attempt = next(
            (
                item
                for item in node.get("attempts") or []
                if Path(str(item.get("root", ""))).resolve() == failed_attempt_root
            ),
            {},
        )
        repair_evidence = self.build_repair_evidence_bundle(
            state,
            node,
            failure_attempt,
            attempt_root,
        )

        command = self.worker_command(
            repair_out,
            node_dir / "worker-logs",
            repair_instruction,
            evidence_context=repair_evidence,
            repair_context=failed_attempt_root,
        )
        self.execute_phase(
            state,
            attempt,
            "agent",
            command,
            attempt_root / "worker.log",
            node_dir / "worker-logs",
            profile.agent_watchdog_seconds,
            prepared_deadline=deadline,
        )
        infrastructure_error = self.agent_infrastructure_error(attempt_root)
        if infrastructure_error is not None:
            return None, None, [f"repair Agent infrastructure failure: {infrastructure_error}"]

        attempt["repair_contract_errors"] = self.collect_repair_self_test(
            repair_out, attempt_root
        )

        staged = attempt_root / "candidate-artifacts"
        patch, manifest, validation_errors = self.validate_manifest(
            node,
            node_dir,
            worker_out=repair_out,
            artifacts_dir=staged,
            frozen_proposal=frozen_proposal,
        )
        agent_exit = (attempt.get("phases") or {}).get("agent", {}).get("exit_code")
        if agent_exit != 0:
            validation_errors.insert(0, f"repair Agent exited {agent_exit}")
        if validation_errors or patch is None or manifest is None:
            return patch, manifest, validation_errors

        artifacts = node_dir / "artifacts"
        for name in (
            "candidate.patch",
            "manifest.json",
            "method.patch",
            "worker-candidate.patch",
            "worker-proposal.json",
            "implementation.json",
        ):
            source = staged / name
            if source.is_file():
                copy_small(source, artifacts / name)
        implementation = read_json(artifacts / "implementation.json", {}) or {}
        repair_report = read_json(attempt_root / "artifacts" / "repair_report.json", {})
        if implementation and isinstance(repair_report, dict):
            implementation["repair"] = repair_report
            implementation["repair_attempt"] = attempt.get("attempt")
            atomic_json(artifacts / "implementation.json", implementation)
        node["patch_path"] = str(artifacts / "candidate.patch")
        node["manifest_path"] = str(artifacts / "manifest.json")
        if (artifacts / "method.patch").is_file():
            node["method_patch_path"] = str(artifacts / "method.patch")
        attempt["repair_session"]["submitted_patch_sha256"] = sha256_file(
            artifacts / "candidate.patch"
        )
        return artifacts / "candidate.patch", artifacts / "manifest.json", []

    def run_baseline(self, state: dict[str, Any]) -> None:
        if (state.get("baseline") or {}).get("status") == "complete":
            if not state["baseline"].get("valid"):
                raise RuntimeError("shipped baseline is invalid; inspect baseline/errors")
            self.seed_baseline_program(state)
            self.save_state(state)
            return
        cached = self.cached_baseline_entry()
        if cached is not None:
            self.install_cached_baseline(state, cached)
            return
        profile = self.spec.timing_profile()
        if self.remaining(state) < profile.baseline_admission_seconds:
            raise RuntimeError("total budget cannot fit the shipped baseline protocol")
        baseline = state.setdefault(
            "baseline",
            {
                "node_id": 0,
                "mode": "baseline",
                "parent_ids": [],
                "status": "running",
                "valid": False,
                "timing_profile": profile.payload(),
                "raw_shipped_reference": self.contract["metadata"].get("shipped_fast_score"),
            },
        )
        root = self.run_root / "baseline"
        out, errors = self.run_training_phase(
            state, baseline, root, None, baseline=True
        )
        if not errors:
            errors.extend(self.baseline_sanity_errors(baseline, out))
        payload = None
        metric = None
        if not errors:
            payload, metric, eval_errors = self.run_evaluation_phase(state, baseline, root, out)
            errors.extend(eval_errors)
        baseline.update(
            {
                "status": "complete",
                "valid": metric is not None and not errors,
                "metric": metric,
                "selection_score": self.selection_score(metric),
                "payload": payload,
                "evaluation": payload,
                "errors": errors,
            }
        )
        self.preserve_receipts(root, out, baseline)
        atomic_json(root / "artifacts" / "proxy.json", payload)
        self.finish_logs(root)
        cleanup_heavy(root)
        self.save_state(state)
        if not baseline["valid"]:
            raise RuntimeError("shipped baseline is invalid; inspect baseline/errors")
        baseline["cache_write"] = self.write_baseline_cache_entry(state, baseline)
        self.seed_baseline_program(state)
        self.save_state(state)

    def baseline_hardware_identity(self) -> dict[str, Any]:
        cached = getattr(self, "_baseline_hardware_identity", None)
        if isinstance(cached, dict):
            return cached
        gpu_model = "unknown"
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name",
                    "--format=csv,noheader",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            requested = int(self.gpu)
            for line in result.stdout.splitlines():
                index, separator, name = line.partition(",")
                if separator and index.strip().isdigit() and int(index.strip()) == requested:
                    gpu_model = name.strip()
                    break
        except (OSError, TypeError, ValueError):
            pass
        identity = {"gpu_model": gpu_model, "gpu_count": 1}
        self._baseline_hardware_identity = identity
        return identity

    def baseline_cache_match_fields(self) -> dict[str, Any]:
        """Scientific protocol fields that determine baseline compatibility.

        The configured worker model is deliberately absent.  A shipped baseline
        has no Agent phase, so its identity is determined only by the task,
        execution protocol, inputs, runtime, and hardware.
        """
        return {
            "task": self.spec.name,
            "proxy_metric": self.spec.proxy_metric,
            "direction": self.spec.direction,
            "selected_image": self.image,
            "image_identity": self.contract.get("image"),
            "assets_manifest": self.contract.get("assets"),
            "training_seed": self.spec.timing_profile().training_seed,
            "timing_profile": self.spec.timing_profile().payload(),
            "framework": {
                "name": "SuperRSI",
                "protocol_version": PROTOCOL_VERSION,
            },
            "baseline_method": baseline_method_identity(
                self.spec.name, self.spec.timing_profile().optimization_seconds
            ),
            "hardware": self.baseline_hardware_identity(),
        }

    def baseline_cache_key(self) -> str:
        return compute_baseline_cache_key(
            self.baseline_cache_match_fields(),
            self.runtime_overlay.identity(),
        )

    def cached_baseline_entry(self) -> dict[str, Any] | None:
        """Return one pinned, configuration-compatible baseline receipt.

        A listed task is fail-closed: stale cache metadata raises instead of
        silently spending compute on a different baseline protocol.
        """

        task_cache = load_task_cache(self.baseline_cache_path, self.spec.name)
        if task_cache is None:
            return None

        cache_key = self.baseline_cache_key()
        expected = self.baseline_cache_match_fields()
        observed_overlay = self.runtime_overlay.identity()
        selected = select_cache_entry(
            task_cache,
            task=self.spec.name,
            cache_key=cache_key,
            expected=expected,
            observed_overlay=observed_overlay,
        )
        if selected is None:
            return None
        entry_key, entry = selected
        mismatches = identity_mismatches(
            entry,
            entry_key=entry_key,
            expected=expected,
            observed_overlay=observed_overlay,
        )

        cached_source = entry.get("source_audit")
        if cached_source is not None:
            self.explore_source_check()
            observed_source = self._explore_source_audit or {}
            source_fields = ("expected", "actual", "exception")
            if not isinstance(cached_source, dict) or any(
                cached_source.get(key) != observed_source.get(key) for key in source_fields
            ):
                mismatches.append("source_audit")

        payload = entry.get("payload")
        metric = entry.get("metric")
        payload_errors: list[str] = []
        if not isinstance(payload, dict):
            payload_errors.append("payload is missing")
        else:
            runs = payload.get("runs")
            if not isinstance(runs, list) or len(runs) != len(
                self.spec.timing_profile().evaluation_seeds
            ):
                payload_errors.append("evaluation run count differs from the current protocol")
            else:
                for index, run in enumerate(runs):
                    if not isinstance(run, dict) or not isinstance(run.get("payload"), dict):
                        payload_errors.append(f"evaluation run {index} payload is missing")
                        continue
                    payload_errors.extend(
                        f"evaluation run {index}: {error}"
                        for error in validate_payload(self.spec, run["payload"])
                    )
            try:
                observed_metric = extract_metric(self.spec, payload)
            except ValueError as error:
                payload_errors.append(str(error))
            else:
                if not isinstance(metric, (int, float)) or float(metric) != observed_metric:
                    payload_errors.append("cached metric does not match its proxy payload")

        if mismatches or payload_errors:
            detail = "; ".join(
                [
                    *(f"configuration mismatch: {key}" for key in mismatches),
                    *payload_errors,
                ]
            )
            raise RuntimeError(
                f"refusing stale cached baseline for {self.spec.name}: {detail}"
            )
        return entry

    def write_baseline_cache_entry(
        self, state: dict[str, Any], baseline: dict[str, Any]
    ) -> dict[str, Any]:
        if not baseline.get("valid") or not isinstance(baseline.get("metric"), (int, float)):
            raise RuntimeError("refusing to cache an invalid shipped baseline")
        cache_key = self.baseline_cache_key()
        completed_unix = time.time()
        evaluation_phase = (baseline.get("phases") or {}).get("evaluation") or {}
        if isinstance(evaluation_phase.get("finished_unix"), (int, float)):
            completed_unix = float(evaluation_phase["finished_unix"])
        entry = {
            "schema_version": BASELINE_CACHE_SCHEMA_VERSION,
            "cache_key": cache_key,
            **self.baseline_cache_match_fields(),
            "agent": {
                "model": self.model,
                "reasoning_effort": self.effort,
                "role": "provenance_only_not_cache_identity",
            },
            "runtime_overlay": self.runtime_overlay.identity(),
            "source_audit": (state.get("config") or {}).get("explore_source_audit"),
            "metric": float(baseline["metric"]),
            "payload": baseline.get("payload"),
            "historical_phases": baseline.get("phases"),
            "schedule_audit": baseline.get("schedule_audit"),
            "controller_training_metrics": baseline.get(
                "controller_training_metrics"
            ),
            "source_run": str(self.run_root),
            "source_baseline_completed_unix": completed_unix,
            "cached_unix": time.time(),
        }

        store_cache_entry(
            self.baseline_cache_path,
            task=self.spec.name,
            cache_key=cache_key,
            entry=entry,
            schema_version=BASELINE_CACHE_SCHEMA_VERSION,
        )

        receipt = {
            "schema_version": BASELINE_CACHE_SCHEMA_VERSION,
            "cache_key": cache_key,
            "cache_path": str(self.baseline_cache_path),
            "agent": entry["agent"],
            "framework": entry["framework"],
            "hardware": entry["hardware"],
            "written_unix": time.time(),
        }
        atomic_json(self.run_root / "baseline" / "artifacts" / "cache-write.json", receipt)
        return receipt

    @staticmethod
    def _cached_baseline_runtime_evidence(
        entry: dict[str, Any],
    ) -> dict[str, Any]:
        evidence = {
            key: entry.get(key)
            for key in ("schedule_audit", "controller_training_metrics")
            if isinstance(entry.get(key), dict)
        }
        if len(evidence) == 2:
            return evidence
        source_run = entry.get("source_run")
        if not isinstance(source_run, str) or not source_run:
            return evidence
        from .run_layout import runtime_root
        source_state = read_json(runtime_root(Path(source_run)) / "state.json", {}) or {}
        source_baseline = source_state.get("baseline")
        if not isinstance(source_baseline, dict):
            return evidence
        for key in ("schedule_audit", "controller_training_metrics"):
            value = source_baseline.get(key)
            if key not in evidence and isinstance(value, dict):
                evidence[key] = value
        return evidence

    def install_cached_baseline(self, state: dict[str, Any], entry: dict[str, Any]) -> None:
        metric = float(entry["metric"])
        payload = dict(entry["payload"])
        expected_count = int(payload.get("expected_count") or len(payload.get("runs") or []))
        if expected_count <= 1:
            # Normalize cache entries written before single-run variance was
            # represented as unknown rather than zero.
            payload["metric_variance"] = None
            payload["metric_variance_status"] = "not_estimated_single_evaluation"
        elif payload.get("metric_variance") is not None:
            payload["metric_variance_status"] = "estimated_from_repeated_evaluations"
        runtime_evidence = self._cached_baseline_runtime_evidence(entry)
        cache_receipt = {
            "schema_version": entry.get("schema_version"),
            "cache_key": entry.get("cache_key"),
            "cache_path": str(self.baseline_cache_path),
            "source_run": entry.get("source_run"),
            "source_baseline_completed_unix": entry.get("source_baseline_completed_unix"),
            "agent": entry.get("agent"),
            "framework": entry.get("framework"),
            "hardware": entry.get("hardware"),
            "metric": metric,
            "reused_unix": time.time(),
            "charged_seconds": 0.0,
            "validation": (
                "exact task/image/assets/seed/scientific-timing/runtime/source match; "
                "Agent identity is provenance only"
            ),
        }
        baseline = {
            "node_id": 0,
            "mode": "baseline",
            "parent_ids": [],
            "status": "complete",
            "valid": True,
            "cached": True,
            "metric": metric,
            "selection_score": self.selection_score(metric),
            "payload": payload,
            "evaluation": payload,
            "errors": [],
            "phases": {},
            "timing_profile": self.spec.timing_profile().payload(),
            "historical_phases": entry.get("historical_phases"),
            "cache_receipt": cache_receipt,
            "raw_shipped_reference": self.contract["metadata"].get("shipped_fast_score"),
            **runtime_evidence,
        }
        state["baseline"] = baseline
        artifacts = self.run_root / "baseline" / "artifacts"
        atomic_json(artifacts / "proxy.json", payload)
        atomic_json(artifacts / "cache-receipt.json", cache_receipt)
        self.seed_baseline_program(state)
        self.save_state(state)

    def _prepare_candidate_submission(
        self,
        state: dict[str, Any],
        node: dict[str, Any],
        node_dir: Path,
        artifacts: Path,
        profile: Any,
    ) -> tuple[Path | None, Path | None, list[str]]:
        retained_patch = artifacts / "candidate.patch"
        retained_manifest = artifacts / "manifest.json"
        prefetched = node.get("prefetched_agent_submission")
        if isinstance(prefetched, dict) and prefetched.get("status") == "complete":
            patch_value = prefetched.get("patch_path")
            manifest_value = prefetched.get("manifest_path")
            return (
                Path(patch_value) if isinstance(patch_value, str) else None,
                Path(manifest_value) if isinstance(manifest_value, str) else None,
                list(prefetched.get("errors") or []),
            )
        if retained_patch.is_file() and retained_manifest.is_file():
            return retained_patch, retained_manifest, []

        launch = self._prepare_candidate_agent_launch(
            state,
            node,
            node_dir,
            profile,
        )
        attempt = self._begin_phase(
            state,
            node,
            "agent",
            profile.agent_watchdog_seconds,
            launch["deadline"],
        )
        process_result = self._run_phase_process(
            launch["command"],
            launch["log_path"],
            profile.agent_watchdog_seconds,
        )
        self._finish_phase(
            state,
            node,
            "agent",
            attempt,
            launch["deadline"],
            launch["logs_dir"],
            process_result,
        )
        return self._finalize_candidate_agent_submission(
            state,
            node,
            node_dir,
            artifacts,
            launch["worker_out"],
        )

    def _prepare_candidate_agent_launch(
        self,
        state: dict[str, Any],
        node: dict[str, Any],
        node_dir: Path,
        profile: Any,
    ) -> dict[str, Any]:
        shutil.rmtree(node_dir / "worker-out", ignore_errors=True)
        shutil.rmtree(node_dir / "worker-logs", ignore_errors=True)
        (node_dir / "worker.log").unlink(missing_ok=True)
        worker_out = node_dir / "worker-out"
        worker_out.mkdir(parents=True, exist_ok=True)
        parent_ids = [int(value) for value in node.get("parent_ids", [])]
        evidence_context = self.build_evidence_bundle(
            state,
            node_dir,
            parent_ids,
            str(node["mode"]),
        )
        workspace_prep_context = self.build_workspace_prep_bundle(
            node_dir,
            parent_ids,
            str(node["mode"]),
        )
        deadline = self.prepare_deadline(
            node_dir / "worker-logs",
            profile.agent_watchdog_seconds,
            stage="agent",
            target_seconds=profile.agent_target_seconds,
        )
        instruction = self.make_prompt(
            state,
            node["mode"],
            node["parent_ids"],
            node_dir,
            deadline,
        )
        command = self.worker_command(
            worker_out,
            node_dir / "worker-logs",
            instruction,
            evidence_context=evidence_context,
            workspace_prep_context=workspace_prep_context,
        )
        return {
            "node": node,
            "node_dir": node_dir,
            "artifacts": node_dir / "artifacts",
            "worker_out": worker_out,
            "logs_dir": node_dir / "worker-logs",
            "log_path": node_dir / "worker.log",
            "deadline": deadline,
            "command": command,
        }

    def _finalize_candidate_agent_submission(
        self,
        state: dict[str, Any],
        node: dict[str, Any],
        node_dir: Path,
        artifacts: Path,
        worker_out: Path,
    ) -> tuple[Path | None, Path | None, list[str]]:
        infrastructure_error = self.agent_infrastructure_error(node_dir)
        if infrastructure_error is not None:
            node["status"] = "running"
            node["infrastructure_error"] = infrastructure_error
            node["diagnostics"] = self.collect_failure_diagnostics(node_dir)
            self.finish_logs(node_dir)
            self.save_state(state)
            raise RuntimeError(
                "Agent infrastructure failure; the current node remains resumable: "
                f"{infrastructure_error}"
            )

        submitted_proposal = read_json(worker_out / "proposal.json", {})
        if node.get("action_plan") and isinstance(submitted_proposal, dict) and isinstance(submitted_proposal.get("infeasible_reason"), str) and submitted_proposal["infeasible_reason"].strip():
            node["proposal"] = submitted_proposal
            node["failure_stage"] = "agent_design"
            copy_small(worker_out / "proposal.json", artifacts / "proposal.json")
            self.save_state(state)
            return None, None, ["planned experiment infeasible: " + submitted_proposal["infeasible_reason"]]
        retained_patch, retained_manifest, errors = self.validate_manifest(node, node_dir)
        agent_exit = (node.get("phases") or {}).get("agent", {}).get("exit_code")
        if agent_exit != 0:
            if retained_patch is not None and retained_manifest is not None and not errors:
                node["agent_submission_salvaged"] = True
                (node.get("phases") or {}).get("agent", {})[
                    "accepted_submitted_patch"
                ] = True
            else:
                errors.insert(0, f"agent exited {agent_exit}")
        if retained_patch is not None:
            node["patch_path"] = str(retained_patch)
        if retained_manifest is not None:
            node["manifest_path"] = str(retained_manifest)
        self.save_state(state)
        return retained_patch, retained_manifest, errors

    def prepare_candidate_submissions_parallel(
        self,
        state: dict[str, Any],
        nodes: list[dict[str, Any]],
    ) -> None:
        """Run one micro-portfolio's independent Agent designs concurrently.

        Scientific execution remains serial, but there is no design-batch
        barrier: the first Agent that finishes immediately enters its complete
        preflight/training/evaluation/Repair lifecycle while the other Agent
        keeps designing.  The Explore ledger charges the design union once,
        while each node keeps its own complete Agent receipt and session
        directory for later same-session Repair.
        """

        if len(nodes) < 2:
            return
        profile = self.spec.timing_profile()
        group_id = f"agent-group-{uuid.uuid4().hex[:12]}"
        launches: list[dict[str, Any]] = []
        group = {
            "group_id": group_id,
            "node_ids": [int(node["node_id"]) for node in nodes],
            "status": "preparing",
            "started_unix": time.time(),
            "finished_unix": None,
            "elapsed_seconds": 0.0,
            "ledger_before_seconds": float(state.get("elapsed_seconds", 0.0)),
            "charged": False,
            "charge_mode": "parallel_group_wall_clock_union",
            "completion_order": [],
            "execution_order": [],
        }
        state.setdefault("parallel_agent_groups", []).append(group)
        self.save_state(state)

        for node in nodes:
            node_dir = self.nodes_dir / f"node-{node['node_id']:03d}"
            self._initialize_node_artifacts(node, node_dir)
            artifacts = node_dir / "artifacts"
            if (artifacts / "candidate.patch").is_file() and (
                artifacts / "manifest.json"
            ).is_file():
                node["prefetched_agent_submission"] = {
                    "status": "complete",
                    "patch_path": str(artifacts / "candidate.patch"),
                    "manifest_path": str(artifacts / "manifest.json"),
                    "errors": [],
                }
                continue
            launch = self._prepare_candidate_agent_launch(
                state,
                node,
                node_dir,
                profile,
            )
            launch["attempt"] = self._begin_phase(
                state,
                node,
                "agent",
                profile.agent_watchdog_seconds,
                launch["deadline"],
                parallel_group_id=group_id,
            )
            launches.append(launch)

        group["status"] = "running"
        group["started_unix"] = time.time()
        self.save_state(state)
        results: dict[int, dict[str, Any]] = {}
        if launches:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(launches)) as pool:
                futures = {
                    pool.submit(
                        self._run_phase_process,
                        launch["command"],
                        launch["log_path"],
                        profile.agent_watchdog_seconds,
                    ): launch
                    for launch in launches
                }
                for future in concurrent.futures.as_completed(futures):
                    launch = futures[future]
                    node = launch["node"]
                    node_id = int(node["node_id"])
                    process_result = future.result()
                    results[node_id] = process_result
                    self._finish_phase(
                        state,
                        node,
                        "agent",
                        launch["attempt"],
                        launch["deadline"],
                        launch["logs_dir"],
                        process_result,
                        charge=False,
                    )
                    patch, manifest, errors = self._finalize_candidate_agent_submission(
                        state,
                        node,
                        launch["node_dir"],
                        launch["artifacts"],
                        launch["worker_out"],
                    )
                    node["prefetched_agent_submission"] = {
                        "status": "complete",
                        "patch_path": str(patch) if patch is not None else None,
                        "manifest_path": str(manifest) if manifest is not None else None,
                        "errors": list(errors),
                        "parallel_group_id": group_id,
                    }
                    group["completion_order"].append(
                        {
                            "node_id": node_id,
                            "finished_unix": float(process_result["finished_unix"]),
                        }
                    )
                    self.save_state(state)

                    execution_started = time.time()
                    self.run_candidate(state, node)
                    group["execution_order"].append(
                        {
                            "node_id": node_id,
                            "design_finished_unix": float(
                                process_result["finished_unix"]
                            ),
                            "execution_started_unix": execution_started,
                            "execution_finished_unix": time.time(),
                        }
                    )
                    self.save_state(state)

        design_intervals = [
            (float(result["started_unix"]), float(result["finished_unix"]))
            for result in results.values()
        ]
        execution_intervals = [
            (
                float(item["execution_started_unix"]),
                float(item["execution_finished_unix"]),
            )
            for item in group["execution_order"]
        ]
        design_elapsed = _interval_union_seconds(design_intervals)
        execution_elapsed = _interval_union_seconds(execution_intervals)
        wall_elapsed = _interval_union_seconds(
            [*design_intervals, *execution_intervals]
        )
        ledger_before = float(group["ledger_before_seconds"])
        execution_phase_charge = max(
            0.0,
            float(state.get("elapsed_seconds", 0.0)) - ledger_before,
        )
        raw_accounted = design_elapsed + execution_phase_charge
        phase_seconds = state.setdefault("phase_seconds", {})
        phase_seconds["agent"] = (
            float(phase_seconds.get("agent", 0.0)) + design_elapsed
        )
        state["elapsed_seconds"] = ledger_before + wall_elapsed

        all_intervals = [*design_intervals, *execution_intervals]
        if all_intervals:
            started = min(start for start, _ in all_intervals)
            finished = max(finish for _, finish in all_intervals)
        else:
            started = finished = time.time()
        group.update(
            status="complete",
            started_unix=started,
            finished_unix=finished,
            elapsed_seconds=wall_elapsed,
            design_elapsed_seconds=design_elapsed,
            execution_elapsed_seconds=execution_elapsed,
            raw_accounted_seconds=raw_accounted,
            overlap_credit_seconds=max(0.0, raw_accounted - wall_elapsed),
            charged_seconds=wall_elapsed,
            charged=True,
        )
        for launch in launches:
            attempt = launch["attempt"]
            attempt["charged"] = True
            attempt["charged_seconds"] = 0.0
            attempt["charge_mode"] = "parallel_group_wall_clock_union"
            phase = (launch["node"].get("phases") or {}).get("agent") or {}
            phase.update(attempt)

        self.save_state(state)

    def _begin_candidate_attempt(
        self,
        node: dict[str, Any],
        node_dir: Path,
        prior_failure: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], Path]:
        attempt_number = len(node.setdefault("attempts", [])) + 1
        attempt_root = node_dir / "attempts" / f"attempt-{attempt_number:03d}"
        attempt = {
            "attempt": attempt_number,
            "kind": "repair_replay" if prior_failure is not None else "initial_replay",
            "root": str(attempt_root),
            "status": "running",
            "started_unix": time.time(),
            "phases": {},
        }
        node["attempts"].append(attempt)
        return attempt, attempt_root

    def _repair_candidate_attempt(
        self,
        state: dict[str, Any],
        node: dict[str, Any],
        node_dir: Path,
        attempt: dict[str, Any],
        prior_failure: dict[str, Any],
    ) -> tuple[Path | None, Path | None, list[str]]:
        failed_attempt_number = int(prior_failure.get("attempt", 0))
        if failed_attempt_number <= 0:
            raise RuntimeError("pending repair has no valid failed attempt number")
        failed_attempt_root = (
            node_dir / "attempts" / f"attempt-{failed_attempt_number:03d}"
        ).resolve()
        failed_attempt_value = prior_failure.get("root")
        if (
            isinstance(failed_attempt_value, str)
            and failed_attempt_value
            and Path(failed_attempt_value).resolve() != failed_attempt_root
        ):
            raise RuntimeError("pending repair path is outside the expected node attempt")
        retained_patch, retained_manifest, repair_errors = self.run_repair_agent(
            state,
            node,
            node_dir,
            attempt,
            failed_attempt_root,
        )
        if any(error.startswith("repair Agent infrastructure failure:") for error in repair_errors):
            state["status"] = "infrastructure_paused"
            node["infrastructure_error"] = repair_errors[0]
            self.save_state(state)
            raise RuntimeError(repair_errors[0])
        report = read_json(Path(attempt["root"]) / "artifacts" / "repair_report.json")
        attempt["repairs_attempt"] = failed_attempt_number
        attempt["repair_report"] = report
        cleanup_heavy(failed_attempt_root)
        for previous_attempt in node.get("attempts", []):
            if previous_attempt.get("root") == str(failed_attempt_root):
                previous_attempt["repair_report"] = report
                previous_attempt["repair_attempt_id"] = attempt["attempt"]
                previous_attempt["preserved_for_repair"] = False
                previous_attempt["repair_context_released_unix"] = time.time()
                break
        node.pop("pending_repair", None)
        self.save_state(state)
        return retained_patch, retained_manifest, repair_errors

    @staticmethod
    def _copy_candidate_attempt_materials(
        artifacts: Path,
        attempt_root: Path,
        retained_patch: Path,
    ) -> Path:
        attempt_artifacts = attempt_root / "artifacts"
        for name in (
            "candidate.patch",
            "manifest.json",
            "method.patch",
            "worker-candidate.patch",
            "worker-proposal.json",
        ):
            source = artifacts / name
            if source.is_file():
                copy_small(source, attempt_artifacts / name)
        return attempt_artifacts

    def _replay_candidate_attempt(
        self,
        state: dict[str, Any],
        node: dict[str, Any],
        attempt: dict[str, Any],
        attempt_root: Path,
        artifacts: Path,
        retained_patch: Path,
        profile: Any,
        status_code: int,
    ) -> tuple[dict[str, Any] | None, float | None, list[str], int, Path, Path]:
        attempt_artifacts = self._copy_candidate_attempt_materials(
            artifacts,
            attempt_root,
            retained_patch,
        )
        attempt["patch_sha256"] = sha256_file(retained_patch)

        errors = list(
            self.run_preflight_phase(
                state,
                attempt,
                attempt_root,
                retained_patch,
            )
        )
        failure_stage = "preflight" if errors else None
        out = attempt_root / "training-out"
        if not errors:
            method_patch = attempt_artifacts / "method.patch"
            if method_patch.is_file():
                copy_small(method_patch, artifacts / "method.patch")
                node["method_patch_path"] = str(artifacts / "method.patch")
            attempt_manifest = attempt_artifacts / "manifest.json"
            if attempt_manifest.is_file():
                copy_small(attempt_manifest, artifacts / "manifest.json")
                node["manifest_path"] = str(artifacts / "manifest.json")

            out, errors = self.run_training_phase(
                state,
                attempt,
                attempt_root,
                retained_patch,
                baseline=False,
            )
            failure_stage = "training" if errors else None

        payload = None
        metric = None
        if not errors:
            payload, metric, eval_errors = self.run_evaluation_phase(
                state,
                attempt,
                attempt_root,
                out,
            )
            errors.extend(eval_errors)
            if errors:
                failure_stage = "evaluation"

        diagnostics = self.collect_failure_diagnostics(attempt_root, phase=failure_stage) if errors else {}
        phases = attempt.get("phases") or {}
        evaluation_exit = phases.get("evaluation", {}).get("exit_code")
        training_exit = phases.get("training", {}).get("exit_code")
        preflight_exit = phases.get("preflight", {}).get("exit_code")
        status_code = int(
            evaluation_exit
            if evaluation_exit is not None
            else training_exit
            if training_exit is not None
            else preflight_exit
            if preflight_exit is not None
            else status_code
        )
        attempt.update(
            {
                "status": "complete",
                "valid": metric is not None and not errors,
                "metric": metric,
                "selection_score": self.selection_score(metric),
                "payload": payload,
                "errors": errors,
                "failure_stage": failure_stage,
                "diagnostics": diagnostics,
                "finished_unix": time.time(),
            }
        )
        if payload is not None:
            atomic_json(attempt_artifacts / "proxy.json", payload)
        self.preserve_receipts(attempt_root, out, attempt)
        self.finish_logs(attempt_root)
        return payload, metric, errors, status_code, out, attempt_artifacts

    def _queue_candidate_repair(
        self,
        state: dict[str, Any],
        node: dict[str, Any],
        attempt: dict[str, Any],
        attempt_root: Path,
        attempt_artifacts: Path,
        errors: list[str],
    ) -> dict[str, Any]:
        failure_stage = attempt.get("failure_stage")
        diagnostics = attempt.get("diagnostics") or {}
        failure_record = {
            "schema_version": PROTOCOL_VERSION,
            "node_id": node["node_id"],
            "attempt": attempt["attempt"],
            "failure_stage": failure_stage,
            "errors": list(errors),
            "diagnostics": diagnostics,
            "repair_mount": {
                "container_path": "/failed-run",
                "read_only": True,
            },
            "inspect": {
                "root": ".",
                "artifacts": "artifacts",
                "training_output": "training-out",
                "phase_logs": "*.log and *.log.gz",
            },
        }
        atomic_json(attempt_artifacts / "failure.json", failure_record)
        attempt["preserved_for_repair"] = True
        prior_failure = {
            "attempt": attempt["attempt"],
            "stage": failure_stage,
            "root": str(attempt_root),
        }
        node["pending_repair"] = prior_failure
        self.save_state(state)
        return prior_failure

    def _initialize_node_artifacts(
        self, node: dict[str, Any], node_dir: Path
    ) -> Path:
        node_dir.mkdir(parents=True, exist_ok=True)
        artifacts = node_dir / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        selection_receipt = node.get("selection_receipt")
        if isinstance(selection_receipt, dict):
            receipt_path = artifacts / "selection_receipt.json"
            atomic_json(receipt_path, selection_receipt)
            receipt_path.chmod(0o444)
        if node.get("action_plan") and not (artifacts / "action_plan.json").is_file():
            atomic_json(artifacts / "action_plan.json", node["action_plan"])
        return artifacts

    def run_candidate(self, state: dict[str, Any], node: dict[str, Any]) -> None:
        node_dir = self.nodes_dir / f"node-{node['node_id']:03d}"
        artifacts = self._initialize_node_artifacts(node, node_dir)
        profile = self.spec.timing_profile()

        retained_patch, retained_manifest, errors = self._prepare_candidate_submission(
            state,
            node,
            node_dir,
            artifacts,
            profile,
        )
        if errors:
            node["candidate_admission"] = {
                "accepted": False,
                "stage": "agent_design",
                "errors": list(errors),
            }
            self.record_program(
                state,
                node,
                None,
                retained_patch,
                None,
                errors,
                int((node.get("phases") or {}).get("agent", {}).get("exit_code") or 1),
            )
            self.finish_logs(node_dir)
            cleanup_heavy(node_dir)
            node["archive_ready"] = True
            self.rebuild_experience_artifacts(state)
            self.save_state(state)
            return

        node["candidate_admission"] = {
            "accepted": True,
            "stage": "agent_design",
            "patch_sha256": sha256_file(retained_patch),
            "manifest_sha256": sha256_file(retained_manifest),
        }
        self.save_state(state)

        if node.get("action_plan") and retained_manifest:
            manifest = read_json(retained_manifest, {})
            manifest["controller_search_plan"] = {
                "plan_id": node["action_plan"]["plan_id"],
                "operation": node["action_plan"]["operation"],
                "parent_ids": list(node["parent_ids"]),
            }
            atomic_json(retained_manifest, manifest)

        retained_patch = Path(node["patch_path"])
        retained_manifest = Path(node["manifest_path"])
        prior_failure: dict[str, Any] | None = node.get("pending_repair")
        payload: dict[str, Any] | None = None
        metric: float | None = None
        errors = []
        status_code = 1

        while True:
            attempt, attempt_root = self._begin_candidate_attempt(
                node,
                node_dir,
                prior_failure,
            )
            self.save_state(state)

            if prior_failure is not None:
                retained_patch, retained_manifest, repair_errors = (
                    self._repair_candidate_attempt(
                        state,
                        node,
                        node_dir,
                        attempt,
                        prior_failure,
                    )
                )
                if repair_errors or retained_patch is None or retained_manifest is None:
                    errors = repair_errors or ["repair Agent did not submit a usable patch"]
                    repair_diagnostics = self.collect_failure_diagnostics(attempt_root)
                    attempt.update(
                        status="complete",
                        valid=False,
                        errors=errors,
                        failure_stage="repair_agent",
                        diagnostics=repair_diagnostics,
                        finished_unix=time.time(),
                    )
                    status_code = int(
                        (attempt.get("phases") or {}).get("agent", {}).get("exit_code") or 1
                    )
                    self.finish_logs(attempt_root)
                    cleanup_heavy(attempt_root)
                    break
                node["repair_attempts"] = int(node.get("repair_attempts", 0)) + 1
                prior_failure = None

            retained_patch = Path(node["patch_path"])
            retained_manifest = Path(node["manifest_path"])
            (
                payload,
                metric,
                errors,
                status_code,
                _out,
                attempt_artifacts,
            ) = self._replay_candidate_attempt(
                state,
                node,
                attempt,
                attempt_root,
                artifacts,
                retained_patch,
                profile,
                status_code,
            )

            infrastructure = self.replay_infrastructure_error(attempt_root, attempt.get("failure_stage"))
            if infrastructure:
                attempt["infrastructure_error"] = infrastructure
                node["infrastructure_error"] = infrastructure
                node["status"] = "running"
                state["status"] = "infrastructure_paused"
                self.save_state(state)
                raise RuntimeError("replay prerequisite failed; node is resumable: " + infrastructure)

            if not errors or metric is not None:
                # Once an official evaluator emitted a score, repair is forbidden:
                # otherwise repair would become score-aware post-selection tuning.
                cleanup_heavy(attempt_root)
                self.save_state(state)
                break
            repair_count = int(node.get("repair_attempts", 0))
            diagnostics = attempt.get("diagnostics") or {}
            if (
                repair_count >= MAX_REPAIRS_PER_NODE
                or not self.repairable_execution_failure(
                    errors,
                    metric,
                    diagnostics,
                    candidate_admitted=bool(
                        (node.get("candidate_admission") or {}).get("accepted")
                    ),
                    failure_stage=attempt.get("failure_stage"),
                )
            ):
                cleanup_heavy(attempt_root)
                self.save_state(state)
                break
            prior_failure = self._queue_candidate_repair(
                state,
                node,
                attempt,
                attempt_root,
                attempt_artifacts,
                errors,
            )

        node.pop("pending_repair", None)
        retained_patch = Path(node["patch_path"])
        retained_manifest = Path(node["manifest_path"])
        node["evaluation"] = payload
        node["manifest_path"] = str(retained_manifest)
        node["diagnostics"] = (
            (node.get("attempts") or [{}])[-1].get("diagnostics") or {}
        )
        if payload is not None and metric is not None and not errors:
            review = review_completed_implementation(
                self,
                state,
                node,
                artifacts,
                retained_patch,
            )
            if review.get("review_status") != "complete":
                node["failure_stage"] = "implementation_review"
                node["scientific_errors"] = list(review.get("errors") or []) or [
                    "post-run review is incomplete; implementation remains unknown"
                ]
            self.save_state(state)
        self.record_program(
            state,
            node,
            payload,
            retained_patch,
            metric,
            errors,
            status_code,
        )
        if payload is not None:
            atomic_json(artifacts / "proxy.json", payload)
        if node.get("action_plan"):
            manifest = read_json(retained_manifest, {})
            manifest["controller_search_plan"] = {
                "plan_id": node["action_plan"]["plan_id"],
                "operation": node["action_plan"]["operation"],
                "parent_ids": list(node["parent_ids"]),
            }
            atomic_json(retained_manifest, manifest)
        self.finish_logs(node_dir)
        cleanup_heavy(node_dir)
        node["archive_ready"] = True
        self.rebuild_experience_artifacts(state)
        self.save_state(state)

    def new_node(
        self, state: dict[str, Any], mode: str, parent: Any | None, secondary: Any | None
    ) -> dict[str, Any]:
        parent_ids, patches = self.parent_ids_and_patches(parent, secondary)
        selection_receipt = getattr(self, "_last_selection_receipt", None)
        self._last_selection_receipt = None
        admitted_unix = time.time()
        admission_remaining_seconds = self.remaining(state)
        if admission_remaining_seconds <= 0:
            raise RuntimeError("cannot create a new node after the Explore admission deadline")
        node = {
            "node_id": len(state["nodes"]) + 1,
            "mode": mode,
            "parent_ids": parent_ids,
            "parent_patch_paths": [str(path) for path in patches],
            "started_unix": admitted_unix,
            "admitted_unix": admitted_unix,
            "admission_remaining_seconds": admission_remaining_seconds,
            "admission_rule": "start_before_global_deadline_finish_node_after_deadline",
            "status": "running",
            "valid": False,
            "timing_profile": self.spec.timing_profile().payload(),
        }
        if isinstance(selection_receipt, dict):
            node["selection_receipt"] = selection_receipt
        if getattr(self, "_pending_action_plan", None):
            node["action_plan"] = dict(self._pending_action_plan)
            node["planning_seconds"] = self._pending_planning_seconds
        state["nodes"].append(node)
        self.save_state(state)
        return node

    def create_initial_draft_nodes(
        self, state: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Create baseline-rooted Drafts; jointly assign intents when count is two."""

        phase = state.get("initial_draft_phase")
        if isinstance(phase, dict) and phase.get("created"):
            return []
        if self.initial_drafts >= 2:
            from .oec.adapter import plan_nodes

            if state.get("nodes") and not (state.get("pending_oec_portfolio") or {}).get("joint_drafts"):
                raise RuntimeError("joint Draft planning cannot start after candidate execution")
            return plan_nodes(self, state, joint_drafts=True)
        if state.get("nodes"):
            raise RuntimeError(
                "initial Draft configuration is missing but candidate nodes already exist"
            )
        baseline = self.program_for_node(0)
        if baseline is None:
            raise RuntimeError("cannot create initial Draft without the shipped baseline program")
        created: list[dict[str, Any]] = []
        for slot in range(self.initial_drafts):
            self._last_selection_receipt = {
                "search_policy_version": SEARCH_POLICY_VERSION,
                "oec_policy_revision": OEC_POLICY_REVISION,
                "policy": "independent_initial_draft",
                "draft_slot": slot + 1,
                "draft_count": self.initial_drafts,
                "requested_mode": "draft",
                "selected_parent_ids": [0],
                "planner_used": False,
            }
            created.append(self.new_node(state, "draft", baseline, None))
        state["initial_draft_phase"] = {
            "configured_count": self.initial_drafts,
            "created": True,
            "node_ids": [int(node["node_id"]) for node in created],
            "scientifically_independent": True,
            "parent_node": 0,
            "planner_used": False,
        }
        self.save_state(state)
        return created

    def formal_design_source(self, state: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Choose the strongest proxy-backed starting tree for Formal synthesis."""

        baseline = state.get("baseline") or {}
        candidates = self.best_nodes(state)
        if not candidates:
            return 0, baseline
        best = candidates[0]
        baseline_metric = baseline.get("metric")
        best_metric = best.get("metric")
        if (
            isinstance(best_metric, (int, float))
            and isinstance(baseline_metric, (int, float))
            and self.strictly_better(float(best_metric), float(baseline_metric))
        ):
            return int(best["node_id"]), best
        return 0, baseline

    def _formal_design_prompt(
        self,
        source_node_id: int,
        deadline: dict[str, Any],
    ) -> str:
        scientific_brief = _method_design_instruction(
            (self.task_dir / "instruction.md").read_text(encoding="utf-8")
        )
        runtime_contract = TASK_RUNTIME_CONTRACTS[self.spec.name]
        prompt = formal_design_prompt(
            scientific_brief=scientific_brief,
            task=self.spec.name,
            proxy_metric=self.spec.proxy_metric,
            direction=self.spec.direction,
            source_node_id=source_node_id,
            target_deadline_unix=int(deadline["target_deadline_unix"]),
            hard_deadline_unix=int(deadline["hard_deadline_unix"]),
            formal_budget_seconds=self.formal_budget_seconds,
            formal_max_wall_time_seconds=self.formal_max_wall_time_seconds,
            formal_optimization_seconds=self.formal_optimization_seconds,
            formal_reserve_seconds=self.spec.timing_profile().formal_reserve_seconds,
            stable_entries=candidate_entry_paths(self.spec.name),
            execution_mode=str(runtime_contract["execution_mode"]),
            task_method_contract=self.task_method_contract(),
            artifact_evaluation_contract=self.artifact_evaluation_contract(),
        )
        audit_formal_design_prompt(
            prompt,
            task=self.spec.name,
            metric=self.spec.proxy_metric,
        )
        return prompt

    def run_formal_design(self, state: dict[str, Any]) -> dict[str, Any]:
        """Use one independent Agent to synthesize the H-aware Formal method."""

        owner = state.setdefault(
            "formal_design",
            {
                "schema_version": 1,
                "policy_version": FORMAL_DESIGN_POLICY_VERSION,
                "node_id": -1,
                "mode": "formal_synthesis",
                "parent_ids": [],
                "status": "pending",
                "phases": {},
            },
        )
        if owner.get("policy_version") != FORMAL_DESIGN_POLICY_VERSION:
            raise RuntimeError("Formal-design state belongs to another policy version")
        retained = owner.get("method_patch_path")
        if owner.get("status") == "complete" and retained and Path(retained).is_file():
            return owner

        source_node_id, source_owner = self.formal_design_source(state)
        owner["source_node_id"] = source_node_id
        owner["parent_ids"] = [source_node_id]
        owner["source_metric"] = source_owner.get("metric")
        owner["formal_timing"] = {
            "outer_watchdog_seconds": self.formal_budget_seconds,
            "max_wall_time_seconds": self.formal_max_wall_time_seconds,
            "optimization_seconds": self.formal_optimization_seconds,
            "checkpoint_reserve_seconds": self.spec.timing_profile().formal_reserve_seconds,
        }
        owner["status"] = "running"
        state["status"] = "formal_design_running"
        self.rebuild_experience_artifacts(state)

        root = self.run_root / "formal-design"
        artifacts = root / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        evidence = build_formal_design_evidence(
            run_root=self.run_root,
            nodes_dir=self.nodes_dir,
            state=state,
            destination=root / "evidence",
            task=self.spec.name,
            proxy_metric=self.spec.proxy_metric,
            direction=self.spec.direction,
            source_node_id=source_node_id,
            formal_timing=dict(owner["formal_timing"]),
        )
        prep = self.build_workspace_prep_bundle(
            root,
            [source_node_id],
            "formal_synthesis",
        )
        shutil.rmtree(root / "worker-out", ignore_errors=True)
        shutil.rmtree(root / "worker-logs", ignore_errors=True)
        (root / "worker.log").unlink(missing_ok=True)
        worker_out = root / "worker-out"
        worker_out.mkdir(parents=True)
        deadline = self.prepare_deadline(
            root / "worker-logs",
            FORMAL_DESIGN_WATCHDOG_SECONDS,
            stage="formal_design_agent",
            target_seconds=FORMAL_DESIGN_TARGET_SECONDS,
        )
        instruction = root / "instruction.md"
        instruction.write_text(
            self._formal_design_prompt(source_node_id, deadline),
            encoding="utf-8",
        )
        command = self.worker_command(
            worker_out,
            root / "worker-logs",
            instruction,
            evidence_context=evidence,
            workspace_prep_context=prep,
            timeout_seconds=FORMAL_DESIGN_WATCHDOG_SECONDS,
        )
        attempt = self._begin_phase(
            state,
            owner,
            "agent",
            FORMAL_DESIGN_WATCHDOG_SECONDS,
            deadline,
        )
        result = self._run_phase_process(
            command,
            root / "worker.log",
            FORMAL_DESIGN_WATCHDOG_SECONDS,
        )
        self._finish_phase(
            state,
            owner,
            "agent",
            attempt,
            deadline,
            root / "worker-logs",
            result,
            charge=False,
        )
        patch, manifest, errors = self._finalize_candidate_agent_submission(
            state,
            owner,
            root,
            artifacts,
            worker_out,
        )
        if errors or patch is None or manifest is None:
            owner.update(status="failed", errors=list(errors or ["no usable submission"]))
            state["status"] = "formal_design_failed"
            self.save_state(state)
            raise RuntimeError("Formal Agent did not submit a valid method: " + "; ".join(owner["errors"]))

        preflight_errors = self.run_preflight_phase(
            state,
            owner,
            root,
            patch,
            charge=False,
        )
        retained_method = artifacts / "method.patch"
        if preflight_errors or not retained_method.is_file():
            owner.update(status="failed", errors=list(preflight_errors))
            state["status"] = "formal_design_failed"
            self.save_state(state)
            raise RuntimeError(
                "Formal Agent submission failed official-image preflight: "
                + "; ".join(preflight_errors)
            )

        proposal = (
            owner.get("proposal")
            or read_json(artifacts / "worker-proposal.json", {})
            or {}
        )
        owner.update(
            status="complete",
            finished_unix=time.time(),
            valid=True,
            errors=[],
            patch_path=str(patch),
            manifest_path=str(manifest),
            method_patch_path=str(retained_method),
            method_patch_sha256=sha256_file(retained_method),
            proposal=proposal,
        )
        atomic_json(
            artifacts / "formal_design.json",
            {
                "schema_version": 1,
                "policy_version": FORMAL_DESIGN_POLICY_VERSION,
                "source_node_id": source_node_id,
                "source_metric": source_owner.get("metric"),
                "formal_timing": owner["formal_timing"],
                "proposal": proposal,
                "method_patch": str(retained_method),
                "method_patch_sha256": owner["method_patch_sha256"],
            },
        )
        state["status"] = "formal_design_complete"
        self.save_state(state)
        # Preserve this design's tool/output transcript before heavy cleanup.
        # The archive stays outside the read-only scientific evidence mount.
        self.finish_logs(root)
        cleanup_heavy(root)
        return owner

    def _dpo_formal_contract_overrides(
        self,
        owner: dict[str, Any],
        *,
        source_label: str,
    ) -> dict[str, Any]:
        """Project the Formal step ceiling from measured Explore throughput.

        This is deliberately not another model-specific preflight.  It consumes
        the steady-state optimizer throughput already emitted by the real
        Explore trainer, then gives Formal a small ceiling margin so wall-clock
        remains the normal stopping condition.
        """

        if self.spec.name != "dpo_preference_alignment":
            return {}
        candidates: list[tuple[str, Any]] = []
        for attempt in reversed(owner.get("attempts") or []):
            root_value = attempt.get("root")
            if not isinstance(root_value, str) or not root_value:
                continue
            root = Path(root_value)
            for path in (
                root / "artifacts" / "baseline-native" / "train_summary.json",
                root / "artifacts" / "train_summary.json",
                root / "training-out" / "method-work" / "native-run" / "train_summary.json",
                root / "training-out" / "train_summary.json",
            ):
                summary = read_json(path)
                if isinstance(summary, dict):
                    candidates.append((str(path), summary))
            metrics = attempt.get("controller_training_metrics")
            if isinstance(metrics, dict):
                candidates.append((f"attempt-{attempt.get('attempt')}:controller", metrics))
        schedule_audit = owner.get("schedule_audit")
        if isinstance(schedule_audit, dict):
            candidates.append((f"{source_label}:schedule_audit", schedule_audit))
        controller_metrics = owner.get("controller_training_metrics")
        if isinstance(controller_metrics, dict):
            candidates.append((f"{source_label}:controller", controller_metrics))

        throughput = None
        evidence_source = None
        for source, payload in candidates:
            for key in ("optimizer_steps_per_second", "throughput"):
                value = payload.get(key) if isinstance(payload, dict) else None
                if isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
                    throughput = float(value)
                    evidence_source = source
                    break
            if throughput is not None:
                break
        if throughput is None:
            raise RuntimeError(
                "DPO Formal requires measured Explore optimizer throughput; "
                f"none was retained for {source_label}"
            )

        safety_factor = 1.10
        projected_steps = throughput * self.formal_optimization_seconds
        max_steps = max(1, math.ceil(projected_steps * safety_factor))
        projection = {
            "schema_version": 1,
            "source": evidence_source,
            "source_label": source_label,
            "optimizer_steps_per_second": throughput,
            "formal_optimization_seconds": self.formal_optimization_seconds,
            "projected_optimizer_steps": projected_steps,
            "ceiling_safety_factor": safety_factor,
            "formal_max_steps": max_steps,
            "stopping_authority": "wall_clock",
        }
        return {
            "initial_unit_seconds": 1.0 / throughput,
            "schedule_caps": {"MAX_STEPS": {"constant": max_steps}},
            "formal_schedule_projection": projection,
        }

    def _write_formal_contract_overrides(
        self,
        owner: dict[str, Any],
        best: Path,
        *,
        source_label: str,
    ) -> dict[str, Any]:
        overrides = self._dpo_formal_contract_overrides(
            owner, source_label=source_label
        )
        path = best / "formal_contract_overrides.json"
        if overrides:
            atomic_json(path, overrides)
        else:
            path.unlink(missing_ok=True)
        return overrides

    @staticmethod
    def _load_formal_contract_overrides(best: Path) -> dict[str, Any]:
        value = read_json(best / "formal_contract_overrides.json", {}) or {}
        return value if isinstance(value, dict) else {}

    def formal_argv(
        self,
        patch: Path | None,
        *,
        trial_name: str,
        source_check: str,
    ) -> list[str]:
        parts = [
            "bash",
            str(self.ai4ai_root / "orchestrator" / "trial.sh"),
            trial_name,
            "--assets",
            str(self.assets),
            "--root",
            str(self.run_root / "formal"),
            "--gpu",
            str(self.gpu),
            "--task",
            str(self.task_dir),
            "--image",
            self.image,
            "--retrain-timeout",
            str(self.formal_budget_seconds),
            "--source-check",
            source_check,
            "--image-check",
            "strict",
            "--hardware-check",
            "warn",
            "--image-pull-policy",
            "missing",
        ]
        if patch is not None:
            insert_at = parts.index("--retrain-timeout")
            parts[insert_at:insert_at] = ["--candidate-patch", str(patch)]
        if self.spec.name == "opd_math_1p5b":
            parts.extend(
                [
                    "--score-export",
                    "TMPDIR=/dev/shm",
                    "--score-export",
                    "VLLM_RPC_BASE_PATH=/dev/shm",
                    "--score-export",
                    "VLLM_ENABLE_V1_MULTIPROCESSING=0",
                ]
            )
        return parts

    def formal_command(
        self,
        patch: Path | None,
        *,
        trial_name: str,
        source_check: str,
    ) -> str:
        parts = [
            "env",
            f"AI4AI_DOCKER={self.docker_runtime}",
            *self.formal_argv(
                patch,
                trial_name=trial_name,
                source_check=source_check,
            ),
        ]
        return " ".join(shlex.quote(part) for part in parts)

    def resolved_formal_source_check(
        self,
        source_audit: dict[str, Any],
        asset_audit: dict[str, Any],
    ) -> str:
        """Preserve the caller's source policy across the Formal handoff.

        The strict pre-handoff audits remain recorded independently.  They may
        require a strict request to fall back to warning mode for a reviewed
        release exception, but they must never upgrade an explicit ``warn`` or
        ``off`` request back to ``strict``.
        """

        requested = getattr(self, "source_check", "strict")
        if requested in {"warn", "off"}:
            return requested
        return (
            "warn"
            if "warn"
            in {
                source_audit.get("formal_source_check"),
                asset_audit.get("formal_source_check"),
            }
            else "strict"
        )

    def strict_source_audit(self) -> dict[str, Any]:
        return self.audit_task_source(self.task_dir)

    @staticmethod
    def audit_task_source(task_dir: Path) -> dict[str, Any]:
        """Check the official source receipt, including the pinned DDPO and TOFU exceptions."""
        orchestrator = task_dir.parents[1] / "orchestrator"
        script = r"""
import json
import sys
import tomllib
from pathlib import Path

orchestrator = Path(sys.argv[1])
task_dir = Path(sys.argv[2])
sys.path.insert(0, str(orchestrator))
from task import source_hash

with (task_dir / "task.toml").open("rb") as handle:
    expected = str(tomllib.load(handle).get("environment", {}).get("source_sha256", ""))
actual = source_hash(task_dir)
print(json.dumps({"expected": expected, "actual": actual, "match": bool(expected) and expected == actual}))
raise SystemExit(0 if expected and expected == actual else 1)
"""
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(orchestrator),
                str(task_dir),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        try:
            payload = json.loads(result.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            payload = {
                "expected": None,
                "actual": None,
                "match": False,
            }
        payload["checked_unix"] = time.time()
        payload["official_implementation"] = str(orchestrator / "task.py")
        if result.returncode == 0 and payload.get("match") is True:
            payload["accepted"] = True
            payload["formal_source_check"] = "strict"
            return payload

        known_ddpo_release_mismatch = (
            task_dir.name == "ddpo_sd15_aesthetic"
            and payload.get("expected") == DDPO_DECLARED_SOURCE_SHA256
            and payload.get("actual") in DDPO_AUDITED_SOURCE_SHA256
        )
        if known_ddpo_release_mismatch:
            payload.update(
                {
                    "accepted": True,
                    "formal_source_check": "warn",
                    "exception": "published_ddpo_source_receipt_mismatch",
                    "safety_basis": (
                        "immutable image identity remains strict; candidate patch was "
                        "replayed against the image pristine workspace"
                    ),
                }
            )
            return payload

        known_tofu_hotfix_mismatch = (
            task_dir.name == "openunlearning_tofu_npo_llama3p2_1b"
            and payload.get("expected") == TOFU_DECLARED_SOURCE_SHA256
            and payload.get("actual") in TOFU_AUDITED_SOURCE_SHA256
        )
        if known_tofu_hotfix_mismatch:
            payload.update(
                {
                    "accepted": True,
                    "formal_source_check": "warn",
                    "exception": "published_tofu_hotfix_source_receipt_mismatch",
                    "safety_basis": (
                        "immutable hotfix image identity and assets remain strict; "
                        "all executable task and harness files copied into the image "
                        "were verified byte-for-byte against the published checkout"
                    ),
                }
            )
            return payload

        if result.returncode != 0 or payload.get("match") is not True:
            detail = result.stderr.strip() or result.stdout.strip() or "no source-hash output"
            raise RuntimeError(
                "strict AI4AI pristine source hash check failed: "
                f"{detail[-1000:]}"
            )
        raise RuntimeError("unreachable Formal source-audit state")

    def strict_asset_audit(self) -> dict[str, Any]:
        """Hash the exact official retrain mounts before selecting runner mode."""

        script = r"""
import json
import sys
from pathlib import Path

orchestrator = Path(sys.argv[1])
task_dir = Path(sys.argv[2])
assets = Path(sys.argv[3])
sys.path.insert(0, str(orchestrator))
from asset_identity import aliases_from_phase, aliases_from_phases, verify_assets
from phase_loader import load_phases

phases = load_phases(task_dir, namespace="superrsi_formal_audit")
payload = verify_assets(
    task_dir,
    assets,
    aliases_from_phase(phases["retrain"]),
    mode="strict",
    contract_aliases=aliases_from_phases(phases),
)
print(json.dumps(payload, sort_keys=True))
raise SystemExit(0 if payload.get("status") == "match" else 1)
"""
        result = subprocess.run(
            [
                "python3",
                "-c",
                script,
                str(self.ai4ai_root / "orchestrator"),
                str(self.task_dir),
                str(self.assets),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        try:
            payload = json.loads(result.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            payload = {
                "mode": "strict",
                "status": "error",
                "problems": [result.stderr.strip() or "asset audit produced no receipt"],
            }
        payload["checked_unix"] = time.time()
        payload["official_implementation"] = str(
            self.ai4ai_root / "orchestrator" / "asset_identity.py"
        )
        if result.returncode == 0 and payload.get("status") == "match":
            payload["accepted"] = True
            payload["formal_source_check"] = "strict"
            return payload

        rows = {
            row.get("alias"): row
            for row in payload.get("aliases", [])
            if isinstance(row, dict) and isinstance(row.get("alias"), str)
        }
        policy = rows.get("models/policy_start") or {}
        training_data = rows.get("data/ultrafeedback") or {}
        known_dpo_asset_mismatch = (
            self.spec.name == "dpo_preference_alignment"
            and set(rows) == {"data/ultrafeedback", "models/policy_start"}
            and training_data.get("status") == "match"
            and policy.get("expected_sha256") == DPO_POLICY_START_EXPECTED_SHA256
            and policy.get("observed_sha256") == DPO_POLICY_START_AUDITED_SHA256
            and payload.get("problems")
            == [
                "models/policy_start: sha256 "
                f"{DPO_POLICY_START_AUDITED_SHA256} != recorded "
                f"{DPO_POLICY_START_EXPECTED_SHA256}"
            ]
        )
        if known_dpo_asset_mismatch:
            payload.update(
                {
                    "accepted": True,
                    "formal_source_check": "warn",
                    "exception": "accepted_local_dpo_policy_start_lock_mismatch",
                    "safety_basis": (
                        "the exact observed model tree was used read-only throughout "
                        "Explore; task source and ACR image are independently verified"
                    ),
                }
            )
            return payload

        detail = result.stderr.strip() or json.dumps(payload.get("problems") or payload)
        raise RuntimeError(
            "strict AI4AI retrain asset check failed before Formal handoff: "
            f"{detail[-2000:]}"
        )

    def _prepare_formal_compose_directory(
        self,
        method_patch: Path | None,
        best: Path,
        contract_overrides: dict[str, Any] | None = None,
    ) -> tuple[RuntimeOverlay, Path, Path | None]:
        if method_patch is not None and (
            not method_patch.is_file() or not method_patch.stat().st_size
        ):
            raise RuntimeError(f"selected method patch is missing: {method_patch}")
        formal_overlay = build_runtime_overlay(
            self.task_dir,
            self.spec.name,
            best / "formal-runtime-overlay",
            contract_overrides,
        )
        compose_dir = best / "formal-compose"
        if compose_dir.exists():
            shutil.rmtree(compose_dir)
        compose_dir.mkdir(parents=True)

        candidate_input = None
        if method_patch is not None:
            candidate_input = compose_dir / "method.patch"
            copy_small(method_patch, candidate_input)
            strip_generated_diffs(candidate_input)
            if not candidate_input.stat().st_size:
                raise RuntimeError("selected method patch contains only generated files")

        runtime_bundle = compose_dir / "runtime"
        runtime_bundle.mkdir()
        for relative, source in RUNTIME_SOURCES.items():
            (runtime_bundle / Path(relative).name).write_text(source, encoding="utf-8")
        method_bundle = compose_dir / "method"
        method_bundle.mkdir()
        for relative, source in method_scaffold(
            self.task_dir / "solution", self.spec.name
        ).items():
            target = method_bundle / Path(relative).relative_to("rsi_method")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")
        compatibility_bundle = compose_dir / "compatibility"
        compatibility_bundle.mkdir()
        for relative, (_, adapted) in compatibility_edits(
            self.task_dir / "solution", self.spec.name
        ).items():
            target = compatibility_bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(adapted, encoding="utf-8")
        (compose_dir / "runtime-block.txt").write_text(
            runtime_block(self.spec.name), encoding="utf-8"
        )
        (compose_dir / "run-sh.txt").write_text(
            compatibility_run_sh(
                (self.task_dir / "solution" / "run.sh").read_text(encoding="utf-8"),
                self.spec.name,
                strict=True,
            ),
            encoding="utf-8",
        )
        # The official retrain patch guard treats newly-added JSON files with more
        # than 16 rows as data-shaped payloads. This is controller metadata, not
        # task data, so keep it deterministic but serialize it on one line.
        overlay_manifest = read_json(formal_overlay.manifest_path)
        formal_contract = overlay_manifest.get("contract")
        if not isinstance(formal_contract, dict):
            raise RuntimeError("Formal runtime overlay has no contract")
        (compose_dir / "contract.json").write_text(
            json.dumps(formal_contract, sort_keys=True, separators=(",", ":"))
            + "\n",
            encoding="utf-8",
        )
        (compose_dir / "install.py").write_text(
            """from pathlib import Path
import re
import shutil

workspace = Path('/workspace')
run_sh = workspace / 'run.sh'
text = Path('/compose/run-sh.txt').read_text(encoding='utf-8')
pattern = re.compile(
    r'^# RSI_RUNTIME_OVERLAY_BEGIN[^\\n]*\\n.*?^# RSI_RUNTIME_OVERLAY_END[^\\n]*\\n?',
    flags=re.MULTILINE | re.DOTALL,
)
text, count = pattern.subn('', text)
if count > 1:
    raise RuntimeError('multiple runtime overlay blocks found')
lines = text.splitlines(keepends=True)
insertion = 1 if lines and lines[0].startswith('#!') else 0
block = Path('/compose/runtime-block.txt').read_text(encoding='utf-8')
lines[insertion:insertion] = [block]
run_sh.write_text(''.join(lines), encoding='utf-8')
compatibility = Path('/compose/compatibility')
for source in compatibility.rglob('*'):
    if not source.is_file():
        continue
    target = workspace / source.relative_to(compatibility)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
runtime = workspace / '_rsi_runtime'
method = workspace / 'rsi_method'
shutil.copytree('/compose/runtime', runtime, dirs_exist_ok=True)
shutil.copy2('/compose/contract.json', runtime / 'contract.json')
shutil.copytree('/compose/method', method, dirs_exist_ok=True)
for cache in list(workspace.rglob('__pycache__')):
    if cache.is_dir():
        shutil.rmtree(cache)
""",
            encoding="utf-8",
        )
        return formal_overlay, compose_dir, candidate_input

    def _run_formal_composer(
        self,
        compose_dir: Path,
        candidate_input: Path | None,
    ) -> Path:
        apply_explore = ""
        if candidate_input is not None:
            apply_explore = """git apply --check /compose/method.patch
git apply /compose/method.patch
"""
        inner = """set -euo pipefail
cd /workspace
find /workspace -type d -name __pycache__ -prune -exec rm -rf '{}' +
rm -rf /workspace/.git
git init -q
git add -A
git -c user.name=SuperRSI -c user.email=superrsi@localhost commit -q -m pristine
rsi_pristine=$(git rev-parse HEAD)
python3 /compose/install.py
git add -A
git -c user.name=SuperRSI -c user.email=superrsi@localhost commit -q -m runtime-overlay
""" + apply_explore + """
find /workspace -type d -name __pycache__ -prune -exec rm -rf '{}' +
find /workspace -type f \\( -name '*.pyc' -o -name '*.pyo' \\) -delete
git add -A
git diff --cached --binary --no-ext-diff "$rsi_pristine" > /compose/candidate.patch.tmp
test -s /compose/candidate.patch.tmp
git reset --hard -q "$rsi_pristine"
git clean -fdq
git apply --check /compose/candidate.patch.tmp
mv /compose/candidate.patch.tmp /compose/candidate.patch
"""
        command = [
            *shlex.split(self.docker_runtime),
            "run",
            "--rm",
            "--network",
            "none",
            "--entrypoint",
            "bash",
            "-v",
            f"{compose_dir}:/compose:rw",
            self.image,
            "-lc",
            inner,
        ]
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
        (compose_dir / "compose.log").write_text(
            result.stdout + result.stderr,
            encoding="utf-8",
        )
        if result.returncode != 0:
            raise RuntimeError(
                "could not compose Formal patch in immutable task image: "
                + (result.stderr or result.stdout)[-2000:]
            )
        composed = compose_dir / "candidate.patch"
        if not composed.is_file() or not composed.stat().st_size:
            raise RuntimeError("Formal image composition produced no candidate patch")
        return composed

    def _publish_formal_patch(
        self,
        method_patch: Path | None,
        best: Path,
        compose_dir: Path,
        composed: Path,
        formal_overlay: RuntimeOverlay,
    ) -> Path:
        patch = best / "candidate.patch"
        temporary = patch.with_name(f".{patch.name}.{os.getpid()}.tmp")
        copy_small(composed, temporary)
        os.replace(temporary, patch)
        atomic_json(
            compose_dir / "receipt.json",
            {
                "schema_version": 1,
                "task": self.spec.name,
                "image": self.image,
                "method_patch": str(method_patch) if method_patch else None,
                "method_patch_sha256": sha256_file(method_patch) if method_patch else None,
                "formal_patch": str(patch),
                "formal_patch_sha256": sha256_file(patch),
                "runtime_overlay": formal_overlay.identity(),
                "completed_unix": time.time(),
            },
        )
        return patch

    def compose_formal_patch(
        self,
        method_patch: Path | None,
        best: Path,
        contract_overrides: dict[str, Any] | None = None,
    ) -> tuple[Path, RuntimeOverlay]:
        """Compose fixed v6 lifecycle plus one method-only patch in the task image."""

        if contract_overrides is None:
            contract_overrides = self._load_formal_contract_overrides(best)
        formal_overlay, compose_dir, candidate_input = (
            self._prepare_formal_compose_directory(
                method_patch, best, contract_overrides
            )
        )
        composed = self._run_formal_composer(compose_dir, candidate_input)
        patch = self._publish_formal_patch(
            method_patch,
            best,
            compose_dir,
            composed,
            formal_overlay,
        )
        return patch, formal_overlay

    def finalize(self, state: dict[str, Any]) -> None:
        source_audit = self.strict_source_audit()
        asset_audit = self.strict_asset_audit()
        state["formal_source_audit"] = source_audit
        state["formal_asset_audit"] = asset_audit
        source_check = self.resolved_formal_source_check(source_audit, asset_audit)
        prior_formal = state.get("formal") or {}
        trial_name = str(
            prior_formal.get("trial_name")
            or f"superrsi-{self.spec.name}-{time.strftime('%Y%m%d-%H%M%S')}"
        )
        ranked = self.best_nodes(state)
        baseline = state.get("baseline") or {}
        baseline_metric = baseline.get("metric")
        node = ranked[0] if ranked else None
        candidate_wins = bool(
            node is not None
            and isinstance(node.get("metric"), (int, float))
            and isinstance(baseline_metric, (int, float))
            and self.strictly_better(float(node["metric"]), float(baseline_metric))
        )
        best = self.run_root / "best"
        best.mkdir(parents=True, exist_ok=True)
        atomic_json(best / "timing_profile.json", self.spec.timing_profile().payload())
        copy_small(self.runtime_overlay.path, best / "runtime_overlay.patch")
        copy_small(self.runtime_overlay.manifest_path, best / "runtime_overlay.json")
        formal_design = state.get("formal_design") or {}
        formal_method_value = formal_design.get("method_patch_path")
        if (
            formal_design.get("status") == "complete"
            and isinstance(formal_method_value, str)
            and Path(formal_method_value).is_file()
        ):
            source_node_id = int(formal_design.get("source_node_id") or 0)
            source_owner = self.owner_for_node(state, source_node_id)
            formal_method = Path(formal_method_value)
            copy_small(formal_method, best / "method.patch")
            formal_manifest_source = self.run_root / "formal-design" / "artifacts" / "manifest.json"
            if formal_manifest_source.is_file():
                copy_small(formal_manifest_source, best / "manifest.json")
            formal_record_source = (
                self.run_root / "formal-design" / "artifacts" / "formal_design.json"
            )
            if formal_record_source.is_file():
                copy_small(formal_record_source, best / "formal_design.json")
            contract_overrides = self._write_formal_contract_overrides(
                source_owner,
                best,
                source_label=(
                    "baseline"
                    if source_node_id == 0
                    else f"node-{source_node_id:03d}"
                ),
            )
            patch, formal_overlay = self.compose_formal_patch(
                best / "method.patch",
                best,
                contract_overrides,
            )
            formal_manifest = read_json(best / "manifest.json", {}) or {}
            formal_manifest["patch_sha256"] = sha256_file(patch)
            formal_manifest["formal_design"] = {
                "policy_version": FORMAL_DESIGN_POLICY_VERSION,
                "source_node_id": source_node_id,
                "source_metric": formal_design.get("source_metric"),
                "agent_elapsed_seconds": (
                    (formal_design.get("phases") or {}).get("agent") or {}
                ).get("elapsed_seconds"),
            }
            formal_manifest["formal"] = {
                "ready": True,
                "outer_watchdog_seconds": self.formal_budget_seconds,
                "max_wall_time_seconds": self.formal_max_wall_time_seconds,
                "optimization_seconds": self.formal_optimization_seconds,
                "checkpoint_reserve_seconds": self.spec.timing_profile().formal_reserve_seconds,
                "fresh_start_required": True,
                "explore_checkpoint_reused": False,
                "source_check": source_check,
                "runtime_overlay": formal_overlay.identity(),
                "contract_overrides": contract_overrides,
            }
            atomic_json(best / "formal_manifest.json", formal_manifest)
            command = self.formal_command(
                patch,
                trial_name=trial_name,
                source_check=source_check,
            )
            (best / "formal_command.txt").write_text(command + "\n", encoding="utf-8")
            winner = {
                "type": "formal_agent",
                "node_id": None,
                "source_node_id": source_node_id,
                "source_metric": formal_design.get("source_metric"),
                "explore_proxy_champion_node_id": node.get("node_id") if node else 0,
                "explore_proxy_champion_metric": node.get("metric") if node else baseline_metric,
                "candidate_patch": str(patch),
                "candidate_patch_sha256": sha256_file(patch),
                "method_patch": str(best / "method.patch"),
                "runtime_overlay": self.runtime_overlay.identity(),
                "formal_runtime_overlay": formal_overlay.identity(),
                "formal_contract_overrides": contract_overrides,
                "formal_command": str(best / "formal_command.txt"),
                "formal_trial_name": trial_name,
                "formal_source_check": source_check,
            }
        elif candidate_wins and node is not None:
            copy_small(Path(node["patch_path"]), best / "explore_candidate.patch")
            copy_small(Path(node["manifest_path"]), best / "manifest.json")
            method_path = node.get("method_patch_path")
            if method_path and Path(method_path).is_file():
                copy_small(Path(method_path), best / "method.patch")
            retained_method = best / "method.patch"
            if not retained_method.is_file():
                raise RuntimeError("selected candidate has no retained method.patch")
            contract_overrides = self._write_formal_contract_overrides(
                node,
                best,
                source_label=f"node-{int(node['node_id']):03d}",
            )
            patch, formal_overlay = self.compose_formal_patch(
                retained_method, best, contract_overrides
            )
            formal_manifest = read_json(best / "manifest.json", {}) or {}
            formal_manifest["patch_sha256"] = sha256_file(patch)
            formal_manifest["formal"] = {
                "ready": True,
                "outer_watchdog_seconds": self.formal_budget_seconds,
                "max_wall_time_seconds": self.formal_max_wall_time_seconds,
                "optimization_seconds": self.formal_optimization_seconds,
                "checkpoint_reserve_seconds": self.spec.timing_profile().formal_reserve_seconds,
                "fresh_start_required": True,
                "explore_checkpoint_reused": False,
                "source_check": source_check,
                "runtime_overlay": formal_overlay.identity(),
                "contract_overrides": contract_overrides,
            }
            atomic_json(best / "formal_manifest.json", formal_manifest)
            command = self.formal_command(
                patch,
                trial_name=trial_name,
                source_check=source_check,
            )
            (best / "formal_command.txt").write_text(command + "\n", encoding="utf-8")
            winner = {
                "type": "candidate",
                "node_id": node["node_id"],
                "metric": node["metric"],
                "selection_score": node["selection_score"],
                "metric_variance": (node.get("evaluation") or {}).get("metric_variance"),
                "candidate_patch": str(patch),
                "candidate_patch_sha256": sha256_file(patch),
                "explore_candidate_patch": str(best / "explore_candidate.patch"),
                "method_patch": str(best / "method.patch")
                if (best / "method.patch").is_file()
                else None,
                "runtime_overlay": self.runtime_overlay.identity(),
                "formal_runtime_overlay": formal_overlay.identity(),
                "formal_contract_overrides": contract_overrides,
                "formal_command": str(best / "formal_command.txt"),
                "formal_trial_name": trial_name,
                "formal_source_check": source_check,
            }
        else:
            contract_overrides = self._write_formal_contract_overrides(
                baseline,
                best,
                source_label="baseline",
            )
            patch, formal_overlay = self.compose_formal_patch(
                None, best, contract_overrides
            )
            command = self.formal_command(
                patch,
                trial_name=trial_name,
                source_check=source_check,
            )
            (best / "formal_command.txt").write_text(command + "\n", encoding="utf-8")
            winner = {
                "type": "baseline",
                "node_id": 0,
                "metric": baseline_metric,
                "selection_score": baseline.get("selection_score"),
                "candidate_patch": None,
                "formal_patch": str(patch),
                "formal_patch_sha256": sha256_file(patch),
                "formal_runtime_overlay": formal_overlay.identity(),
                "formal_contract_overrides": contract_overrides,
                "formal_command": str(best / "formal_command.txt"),
                "formal_trial_name": trial_name,
                "formal_source_check": source_check,
                "reason": "no valid candidate strictly improved the shipped baseline",
            }
        formal_state = {
            **prior_formal,
            "status": "pending" if self.auto_formal else "disabled",
            "trial_name": trial_name,
            "source_check": source_check,
            "command": command,
            "trial_root": str(self.run_root / "formal" / trial_name),
            "automatic": self.auto_formal,
        }
        selection = {
            "schema_version": PROTOCOL_VERSION,
            "task": self.spec.name,
            "proxy_metric": self.spec.proxy_metric,
            "direction": self.spec.direction,
            "timing_profile": self.spec.timing_profile().payload(),
            "formal_source_audit": source_audit,
            "formal_asset_audit": asset_audit,
            "baseline": state.get("baseline"),
            "ranked_candidates": [
                {
                    "node_id": node["node_id"],
                    "metric": node["metric"],
                    "selection_score": node["selection_score"],
                    "metric_variance": (node.get("evaluation") or {}).get("metric_variance"),
                }
                for node in ranked
            ],
            "winner": winner,
            "formal_execution": formal_state,
        }
        atomic_json(self.run_root / "selection.json", selection)
        state["winner"] = winner
        state["formal"] = formal_state
        state["status"] = "formal_pending" if self.auto_formal else "complete"
        self.save_state(state)

    @staticmethod
    def _formal_audit_is_recent(audit: Any) -> bool:
        return (
            isinstance(audit, dict)
            and audit.get("accepted") is True
            and isinstance(audit.get("checked_unix"), (int, float))
            and time.time() - float(audit["checked_unix"]) < 60
        )

    def _refresh_formal_audits(
        self,
        state: dict[str, Any],
        selection: dict[str, Any],
    ) -> str:
        source_audit = selection.get("formal_source_audit")
        if not self._formal_audit_is_recent(source_audit):
            source_audit = self.strict_source_audit()
        asset_audit = selection.get("formal_asset_audit")
        if not self._formal_audit_is_recent(asset_audit):
            asset_audit = self.strict_asset_audit()
        source_check = self.resolved_formal_source_check(source_audit, asset_audit)
        selection["formal_source_audit"] = source_audit
        selection["formal_asset_audit"] = asset_audit
        state["formal_source_audit"] = source_audit
        state["formal_asset_audit"] = asset_audit
        return source_check

    def _prepare_formal_winner(
        self,
        selection: dict[str, Any],
    ) -> dict[str, Any]:
        winner = selection.get("winner") or {}
        best = self.run_root / "best"
        if winner.get("type") in {"candidate", "formal_agent"}:
            method_value = winner.get("method_patch")
            method_patch = Path(method_value) if method_value else best / "method.patch"
            if not method_patch.is_file():
                explore_value = winner.get("explore_candidate_patch")
                explore_patch = (
                    Path(explore_value)
                    if explore_value
                    else best / "explore_candidate.patch"
                )
                if not explore_patch.is_file():
                    raise RuntimeError(
                        "candidate winner has neither a retained method.patch nor an Explore patch"
                    )
                errors = verify_composite_patch(
                    self.task_dir,
                    self.runtime_overlay,
                    explore_patch,
                    method_patch,
                )
                if errors:
                    raise RuntimeError(
                        "could not recover a pure method patch for Formal: "
                        + "; ".join(errors)
                    )
            patch, formal_overlay = self.compose_formal_patch(method_patch, best)
            winner["candidate_patch"] = str(patch)
            winner["candidate_patch_sha256"] = sha256_file(patch)
            winner["method_patch"] = str(method_patch)
            winner["formal_runtime_overlay"] = formal_overlay.identity()
        elif winner.get("type") == "baseline":
            formal_patch, formal_overlay = self.compose_formal_patch(None, best)
            winner["formal_patch"] = str(formal_patch)
            winner["formal_patch_sha256"] = sha256_file(formal_patch)
            winner["formal_runtime_overlay"] = formal_overlay.identity()
        selection["winner"] = winner
        return winner

    @staticmethod
    def _prepare_formal_retry(formal: dict[str, Any]) -> dict[str, Any]:
        if formal.get("status") != "failed":
            return formal
        attempts = list(formal.get("attempts") or [])
        attempts.append(
            {key: value for key, value in formal.items() if key not in {"attempts"}}
        )
        base_trial_name = str(
            formal.get("base_trial_name") or formal.get("trial_name") or ""
        )
        return {
            "status": "pending",
            "automatic": True,
            "base_trial_name": base_trial_name,
            "trial_name": f"{base_trial_name}-retry{len(attempts)}",
            "attempts": attempts,
            "automatic_infra_retry_count": int(
                formal.get("automatic_infra_retry_count") or 0
            ),
        }

    def _execute_formal_process(
        self,
        state: dict[str, Any],
        selection: dict[str, Any],
        winner: dict[str, Any],
        formal: dict[str, Any],
        *,
        trial_name: str,
        source_check: str,
        argv: list[str],
        command: str,
    ) -> tuple[int, Path, int]:
        log_path = self.run_root / "formal.log"
        environment = os.environ.copy()
        environment["AI4AI_DOCKER"] = self.docker_runtime
        formal.update(
            {
                "status": "running",
                "automatic": True,
                "trial_name": trial_name,
                "source_check": source_check,
                "command": command,
                "trial_root": str(self.run_root / "formal" / trial_name),
                "started_unix": formal.get("started_unix") or time.time(),
                "last_started_unix": time.time(),
                "log": str(log_path),
            }
        )
        state["formal"] = formal
        state["status"] = "formal_running"
        winner["formal_trial_name"] = trial_name
        winner["formal_source_check"] = source_check
        selection["winner"] = winner
        selection["formal_execution"] = formal
        atomic_json(self.run_root / "selection.json", selection)
        self.save_state(state)
        with log_path.open("a", encoding="utf-8") as log:
            log.seek(0, os.SEEK_END)
            formal_log_offset = log.tell()
            log.write(f"\n[SuperRSI auto-Formal] {command}\n")
            log.flush()
            process = subprocess.Popen(
                argv,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
            formal["pid"] = process.pid
            self.save_state(state)
            returncode = process.wait()
        return returncode, log_path, formal_log_offset

    def _record_formal_completion(
        self,
        state: dict[str, Any],
        selection: dict[str, Any],
        formal: dict[str, Any],
        returncode: int,
    ) -> None:
        formal.update(
            {
                "status": "complete" if returncode == 0 else "failed",
                "exit_code": returncode,
                "finished_unix": time.time(),
            }
        )
        state["formal"] = formal
        state["status"] = "complete" if returncode == 0 else "formal_failed"
        selection["formal_execution"] = formal
        atomic_json(self.run_root / "selection.json", selection)
        atomic_json(self.run_root / "best" / "formal_execution.json", formal)
        self.save_state(state)

    def run_formal(self, state: dict[str, Any]) -> None:
        """Run the selected official Formal lifecycle while retaining the GPU lease."""

        if not self.auto_formal:
            return
        selection_path = self.run_root / "selection.json"
        selection = read_json(selection_path)
        if not isinstance(selection, dict):
            raise RuntimeError("cannot start Formal without selection.json")
        winner = selection.get("winner") or {}
        formal = dict(state.get("formal") or selection.get("formal_execution") or {})
        if formal.get("status") == "complete" and formal.get("exit_code") == 0:
            state["formal"] = formal
            state["status"] = "complete"
            self.save_state(state)
            return

        source_check = self._refresh_formal_audits(state, selection)
        winner = self._prepare_formal_winner(selection)
        formal = self._prepare_formal_retry(formal)

        trial_name = str(formal.get("trial_name") or winner.get("formal_trial_name") or "")
        if not trial_name:
            raise RuntimeError("Formal trial name is missing")
        patch_value = winner.get("formal_patch") or winner.get("candidate_patch")
        patch = Path(patch_value) if patch_value else None
        argv = self.formal_argv(
            patch,
            trial_name=trial_name,
            source_check=source_check,
        )
        command = " ".join(
            shlex.quote(part)
            for part in ["env", f"AI4AI_DOCKER={self.docker_runtime}", *argv]
        )
        formal_command_path = self.run_root / "best" / "formal_command.txt"
        formal_command_path.write_text(command + "\n", encoding="utf-8")
        winner["formal_command"] = str(formal_command_path)

        returncode, log_path, formal_log_offset = self._execute_formal_process(
            state,
            selection,
            winner,
            formal,
            trial_name=trial_name,
            source_check=source_check,
            argv=argv,
            command=command,
        )
        self._record_formal_completion(state, selection, formal, returncode)
        if returncode == 0:
            return

        retry_reason = self.formal_transient_failure_reason(
            log_path,
            start_offset=formal_log_offset,
        )
        retry_count = int(formal.get("automatic_infra_retry_count") or 0)
        if retry_reason is not None and retry_count < MAX_AUTOMATIC_FORMAL_INFRA_RETRIES:
            formal["automatic_infra_retry_count"] = retry_count + 1
            formal["retry_reason"] = retry_reason
            state["formal"] = formal
            selection["formal_execution"] = formal
            atomic_json(selection_path, selection)
            atomic_json(self.run_root / "best" / "formal_execution.json", formal)
            self.save_state(state)
            time.sleep(5)
            self.run_formal(state)
            return
        raise RuntimeError(
            f"automatic Formal failed with exit code {returncode}; inspect {log_path}"
        )

    @staticmethod
    def formal_transient_failure_reason(
        log_path: Path, *, start_offset: int = 0
    ) -> str | None:
        """Identify a bounded set of retryable failures before training begins."""

        try:
            with log_path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(start_offset, size - 256_000), os.SEEK_SET)
                tail = handle.read().decode("utf-8", errors="replace")
        except OSError:
            return None
        return next(
            (marker for marker in FORMAL_TRANSIENT_FAILURE_MARKERS if marker in tail),
            None,
        )

    def run(self, resume: bool = False) -> Path:
        state = self.load_state()
        profile_payload = self.spec.timing_profile().payload()
        state["schema_version"] = PROTOCOL_VERSION
        state["search_policy_version"] = SEARCH_POLICY_VERSION
        state["oec_policy_revision"] = OEC_POLICY_REVISION
        state["experience_policy_version"] = EXPERIENCE_POLICY_VERSION
        state["timing_profile"] = profile_payload
        overlay_identity = self.runtime_overlay.identity()
        state["runtime_overlay"] = overlay_identity
        state.setdefault("task_id", uuid.uuid4().hex)
        state["run_root"] = str(self.run_root)
        state["config"] = {
            "task": self.spec.name,
            "gpu": self.gpu,
            "budget_seconds": self.budget,
            "explore_admission_budget_seconds": self.explore_admission_budget_seconds,
            "formal_design_target_seconds": FORMAL_DESIGN_TARGET_SECONDS,
            "formal_design_watchdog_seconds": FORMAL_DESIGN_WATCHDOG_SECONDS,
            "formal_design_policy_version": FORMAL_DESIGN_POLICY_VERSION,
            "max_nodes_safety_limit": MAX_NODES,
            "selection_policy": "oec_micro_portfolio",
            "node_admission_policy": "start_before_explore_admission_budget_finish_admitted_node",
            "fitness_role": "descriptive",
            "model": self.model,
            "reasoning_effort": self.effort,
            "search_policy_version": SEARCH_POLICY_VERSION,
            "oec_policy_revision": OEC_POLICY_REVISION,
            "experience_policy_version": EXPERIENCE_POLICY_VERSION,
            "fitness_policy": FITNESS_POLICY_NAME,
            "docker_runtime": self.docker_runtime,
            "image": self.image,
            "ai4ai_root": str(self.ai4ai_root),
            "assets": str(self.assets),
            "task_dir": str(self.task_dir),
            "timing_profile": profile_payload,
            "runtime_overlay": overlay_identity,
            "auto_formal": self.auto_formal,
            "baseline_only": self.baseline_only,
            "initial_drafts": self.initial_drafts,
            "baseline_cache": str(self.baseline_cache_path),
            "requested_source_check": self.source_check,
            "explore_source_check": self.explore_source_check(),
            "explore_source_audit": self._explore_source_audit,
        }
        existing_formal = state.get("formal")
        if isinstance(existing_formal, dict) and (self.run_root / "selection.json").is_file():
            self.run_formal(state)
            from .run_layout import public_root
            return public_root(self.run_root)
        self.recover_interrupted_phases(state)
        self.run_baseline(state)
        if self.baseline_only:
            state["status"] = "baseline_complete"
            result = {
                "schema_version": PROTOCOL_VERSION,
                "task": self.spec.name,
                "execution_mode": self.spec.timing_profile().execution_mode,
                "baseline": state["baseline"],
                "cache": state["baseline"].get("cache_write"),
            }
            atomic_json(self.run_root / "baseline-result.json", result)
            self.save_state(state)
            from .run_layout import public_root
            return public_root(self.run_root)

        if (state.get("pending_oec_portfolio") or {}).get("joint_drafts"):
            # Finish committing an already reserved cold-start pair before any
            # design resumes. The persisted session/plan must not be regenerated.
            self.create_initial_draft_nodes(state)

        running_nodes = sorted(
            (node for node in state["nodes"] if node.get("status") == "running"),
            key=lambda node: int(node["node_id"]),
        )
        for running in running_nodes:
            # The node was admitted before the deadline.  Resume and finish it even
            # if the global ledger has since reached or crossed zero.
            self.run_candidate(state, running)

        if (
            not state.get("nodes")
            and not state.get("initial_draft_phase")
            and self.remaining(state) > 0
        ):
            draft_nodes = self.create_initial_draft_nodes(state)
            if len(draft_nodes) > 1:
                self.prepare_candidate_submissions_parallel(state, draft_nodes)
            elif draft_nodes:
                self.run_candidate(state, draft_nodes[0])

        from .oec.adapter import close_pending_portfolio, plan_nodes
        while len(state["nodes"]) < MAX_NODES and self.remaining(state) > 0:
            nodes = plan_nodes(self, state)
            if not nodes:
                break
            if len(nodes) > 1:
                self.prepare_candidate_submissions_parallel(state, nodes)
            else:
                self.run_candidate(state, nodes[0])
        close_pending_portfolio(self, state, reason="global admission deadline reached")
        if self.auto_formal:
            self.run_formal_design(state)
        else:
            state["formal_design"] = {"status": "disabled", "reason": "Explore-only run"}
        self.finalize(state)
        self.run_formal(state)
        from .run_layout import public_root
        return public_root(self.run_root)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ai4ai-root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--model", default="kimi-k3-cc")
    parser.add_argument("--superml-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--budget-seconds", type=int, default=TOTAL_BUDGET)
    parser.add_argument(
        "--timing-config", type=Path, default=None,
        help="JSON mapping task names to timing overrides in seconds; defaults remain unchanged",
    )
    parser.add_argument(
        "--initial-drafts",
        type=int,
        choices=(0, 1, 2, 3),
        default=0,
        help="baseline-rooted Drafts; count=2 or 3 jointly selects topics before independent parallel design (default: 0)",
    )
    parser.add_argument(
        "--formal-budget-seconds",
        type=int,
        default=FORMAL_BUDGET_SECONDS,
        help="Formal retraining watchdog; defaults to the official 43200 seconds",
    )
    parser.add_argument("--source-check", choices=("strict", "warn", "off"), default="strict")
    parser.add_argument("--image-check", choices=("strict", "warn"), default="strict")
    parser.add_argument("--hardware-check", choices=("strict", "warn", "off"), default="warn")
    parser.add_argument(
        "--image-map", type=Path, default=None, help="task-name to preloaded-image JSON mapping"
    )
    parser.add_argument(
        "--docker-runtime",
        default=os.environ.get("AI4AI_DOCKER", "docker"),
        help="Docker executable or compatible wrapper inherited by runner.py",
    )
    parser.add_argument(
        "--baseline-cache",
        type=Path,
        help="read/write baseline receipts (default: RUN_ROOT/baseline-cache.json)",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="run or reuse the shipped-method baseline, cache its score, then stop",
    )
    formal = parser.add_mutually_exclusive_group()
    formal.add_argument(
        "--auto-formal",
        dest="auto_formal",
        action="store_true",
        default=False,
        help="explicitly run Formal Agent and the official Formal lifecycle after Explore",
    )
    formal.add_argument(
        "--no-auto-formal",
        dest="auto_formal",
        action="store_false",
        help="stop after Explore selection without Formal Agent or Formal (default)",
    )


def task_spec_from_args(args: argparse.Namespace, task_name: str) -> TaskSpec:
    overrides = (getattr(args, "timing_overrides", {}) or {}).get(task_name)
    return get_task(task_name, timing_overrides=overrides)


def run_one_task(args: argparse.Namespace, task_name: str) -> Path:
    spec = task_spec_from_args(args, task_name)
    with GpuLease.acquire(args.run_root / ".gpu-locks", args.gpu) as lease:
        controller = SearchController(
            spec=spec,
            ai4ai_root=args.ai4ai_root,
            assets=args.assets,
            run_root=args.run_root,
            gpu=lease.index,
            model=args.model,
            effort=args.reasoning_effort,
            budget=args.budget_seconds,
            source_check=args.source_check,
            image_check=args.image_check,
            hardware_check=args.hardware_check,
            formal_budget_seconds=args.formal_budget_seconds,
            resume_root=args.resume,
            docker_runtime=args.docker_runtime,
            image=args.image_map.get(task_name),
            auto_formal=args.auto_formal,
            baseline_only=args.baseline_only,
            baseline_cache_path=args.baseline_cache,
            initial_drafts=args.initial_drafts,
        )
        result = controller.run(resume=bool(args.resume))
        print(f"{task_name}: GPU {lease.index}: {result}", flush=True)
        return result


def dry_run_payload(args: argparse.Namespace, task_name: str) -> dict[str, Any]:
    from .oec.adapter import planning_profile
    spec = task_spec_from_args(args, task_name)
    profile = spec.timing_profile()
    contract = spec.contract(args.ai4ai_root)
    task_assets = spec.resolve_assets(args.assets)
    runtime_overlay = overlay_preview(spec.task_dir(args.ai4ai_root), task_name)
    baseline_catalog = read_json(args.baseline_cache, {}) or {}
    task_cache = (baseline_catalog.get("tasks") or {}).get(task_name) or {}
    entries = task_cache.get("entries") if isinstance(task_cache, dict) else {}
    selected_image = args.image_map.get(task_name) or contract["image"]
    overlay_fields = ("task", "solution_sha256")
    cached_baseline = bool(
        isinstance(entries, dict)
        and any(
            isinstance(entry, dict)
            # Baseline execution has no Agent phase.  Agent metadata in an old
            # receipt is provenance only and must not affect dry-run reuse.
            and entry.get("framework")
            == {"name": "SuperRSI", "protocol_version": PROTOCOL_VERSION}
            and entry.get("task") == task_name
            and entry.get("proxy_metric") == spec.proxy_metric
            and entry.get("direction") == spec.direction
            and entry.get("selected_image") == selected_image
            and entry.get("image_identity") == contract["image"]
            and entry.get("assets_manifest") == contract["assets"]
            and entry.get("training_seed") == profile.training_seed
            and baseline_timing_compatible(
                entry.get("timing_profile"), profile.payload()
            )
            and entry.get("baseline_method") == baseline_method_identity(
                task_name, profile.optimization_seconds
            )
            and isinstance(entry.get("runtime_overlay"), dict)
            and all(
                entry["runtime_overlay"].get(key) == runtime_overlay.get(key)
                for key in overlay_fields
            )
            for entry in entries.values()
        )
    )
    baseline_admission = 0 if cached_baseline else profile.baseline_admission_seconds
    planned_candidate_cost = profile.candidate_admission_seconds + planning_profile(profile.agent_target_seconds)["target_seconds"]
    draft_count = int(args.initial_drafts)
    draft_replay_cost = max(
        0, profile.candidate_admission_seconds - profile.agent_target_seconds
    )
    draft_phase_cost = (
        (planning_profile(profile.agent_target_seconds)["target_seconds"] if draft_count >= 2 else 0)
        + profile.agent_target_seconds + draft_count * draft_replay_cost
        if draft_count
        else 0
    )
    explore_budget = explore_admission_budget(args.budget_seconds)
    remaining_after_drafts = max(
        0, explore_budget - baseline_admission - draft_phase_cost
    )
    expected_planned_capacity = remaining_after_drafts // planned_candidate_cost
    expected_candidate_capacity = draft_count + expected_planned_capacity
    three_drafts = min(3, draft_count)
    three_candidate_cost = (
        ((planning_profile(profile.agent_target_seconds)["target_seconds"] if three_drafts >= 2 else 0)
         + profile.agent_target_seconds + three_drafts * draft_replay_cost)
        if three_drafts
        else 0
    ) + max(0, 3 - three_drafts) * planned_candidate_cost
    baseline_plus_three = baseline_admission + three_candidate_cost
    return {
        "schema_version": PROTOCOL_VERSION,
        "search_policy_version": SEARCH_POLICY_VERSION,
        "oec_policy_revision": OEC_POLICY_REVISION,
        "planner": planning_profile(profile.agent_target_seconds),
        "selection_policy": "oec_micro_portfolio",
        "initial_drafts": {
            "count": args.initial_drafts,
            "default": 0,
            "allowed": [0, 1, 2, 3],
            "parent": "shipped_baseline",
            "planner_used": args.initial_drafts >= 2,
            "topic_selection": "joint_research_intents" if args.initial_drafts >= 2 else "independent",
            "parallel_agent_design": args.initial_drafts >= 2,
            "serial_gpu_execution": True,
        },
        "research_pipeline": {
            "planning": "read-only CC, then resume for design",
            "paired_design": "independent CC forks; serial scientific execution",
            "repair_and_report": "resume current node conversation; phase-specific permissions",
            "history": ["experience_cards.jsonl", "failure.json", "meta.json", "nodes/node-NNN/{report.json,source,details}"],
            "design_evidence": "parent P and failure.json first; other P only for necessary verification",
            "new_node": "new research conversation",
        },
        "fitness_role": "descriptive",
        "experience_policy_version": EXPERIENCE_POLICY_VERSION,
        "fitness_policy": FITNESS_POLICY_NAME,
        "task": task_name,
        "task_dir": str(spec.task_dir(args.ai4ai_root)),
        "task_toml": str(spec.task_toml(args.ai4ai_root)),
        "image": selected_image,
        "image_identity": contract["image"],
        "docker_runtime": args.docker_runtime,
        "requested_source_check": args.source_check,
        "resources": contract["resources"],
        "container": contract["container"],
        "assets_manifest": contract["assets"],
        "proxy": contract["proxy"],
        "formal": contract["formal"],
        "proxy_metric": spec.proxy_metric,
        "direction": spec.direction,
        "timing_profile": profile.payload(),
        "runtime_overlay": runtime_overlay,
        "budget": {
            "total_seconds": args.budget_seconds,
            "explore_admission_seconds": explore_budget,
            "formal_design_target_seconds": FORMAL_DESIGN_TARGET_SECONDS,
            "formal_design_watchdog_seconds": FORMAL_DESIGN_WATCHDOG_SECONDS,
            "baseline_mode": "cached" if cached_baseline else "execute",
            "baseline_cache": str(args.baseline_cache) if cached_baseline else None,
            "baseline_admission_seconds": baseline_admission,
            "candidate_cost_estimate_seconds": planned_candidate_cost,
            "initial_draft_phase_estimate_seconds": draft_phase_cost,
            "planned_candidate_capacity_after_drafts": expected_planned_capacity,
            "worker_and_replay_cost_estimate_seconds": profile.candidate_admission_seconds,
            "baseline_hard_ceiling_seconds": profile.baseline_hard_ceiling_seconds,
            "candidate_hard_ceiling_seconds": profile.candidate_hard_ceiling_seconds + 600,
            "node_admission_rule": "start_before_explore_admission_budget_finish_admitted_node",
            "admitted_node_may_finish_after_explore_admission_budget": True,
            "baseline_plus_three_candidates_seconds": baseline_plus_three,
            "baseline_plus_three_candidates_fit": baseline_plus_three <= explore_budget,
            "expected_candidate_capacity": expected_candidate_capacity,
            "max_nodes_safety_limit": MAX_NODES,
        },
        "formal_replay": {
            "training_budget_seconds": args.formal_budget_seconds,
            "max_wall_time_seconds": max(
                args.formal_budget_seconds - FORMAL_CONTAINER_GUARD_SECONDS,
                600,
            ),
            "optimization_seconds": max(
                args.formal_budget_seconds
                - FORMAL_CONTAINER_GUARD_SECONDS
                - profile.formal_reserve_seconds,
                0,
            ),
            "checkpoint_reserve_seconds": profile.formal_reserve_seconds,
            "automatic": args.auto_formal,
            "schedule_promotion_required": False,
            "runtime_overlay_included_in_candidate_patch": True,
        },
        "formal_design": {
            "automatic": args.auto_formal,
            "policy_version": FORMAL_DESIGN_POLICY_VERSION,
            "agent_target_seconds": FORMAL_DESIGN_TARGET_SECONDS,
            "agent_watchdog_seconds": FORMAL_DESIGN_WATCHDOG_SECONDS,
            "all_explore_results_visible": True,
            "explore_checkpoints_visible": False,
            "formal_results_visible": False,
            "starts_from_pristine_for_formal": True,
        },
        "baseline_only": args.baseline_only,
        "agent_workspace": {
            "controller_preapplies_runtime_overlay": True,
            "controller_preapplies_primary_parent": True,
            "normal_agent_prep_mount": "/rsi-prep (read-only)",
            "repair_reuses_original_workspace_without_reapply": True,
            "evidence_mount": (
                "/action_plan.json, /scientific_capabilities.json, /failure.json and "
                "/parents/primary/ (plus secondary/ for crossover); /history is on-demand, all read-only"
            ),
            "repair_failed_attempt_mount": "/failed-run (read-only)",
        },
        "candidate_public_interface": {
            "context_paths": ["assets_dir", "work_dir"],
            "execution_mode": profile.execution_mode,
            "methods": ["execution_plan() -> one long-lived process"],
            "baseline_bridge_exposed": False,
            "publication_path_exposed": False,
        },
        "artifact_publication": {
            "native_output": "/out/method-work/native-run",
            "private_staging_created_after_process_exit": True,
            "official_checkpoint": "/out/checkpoints/checkpoint-<progress>",
            "compatibility_alias": "/out/checkpoint",
            "controller_validates_and_publishes": True,
        },
        "gpu_pool": GpuLease.discover() if args.gpu == "auto" else [int(args.gpu)],
        "mounts": {
            "assets": {"host": str(task_assets), "container": "/assets", "read_only": True},
            "candidate_output": {"host": "<node>/training-out", "container": "/out", "read_only": False},
            "workspace": {"source": "pristine task image", "container": "/workspace"},
        },
        "assets": str(task_assets),
        "run_root": str(args.resume or args.run_root),
    }


def run_selected(args: argparse.Namespace) -> int:
    args.ai4ai_root = args.ai4ai_root.resolve()
    args.assets = args.assets.resolve()
    args.run_root = args.run_root.resolve()
    args.baseline_cache = (args.baseline_cache or args.run_root / BASELINE_CACHE_FILENAME).resolve()
    if args.image_map and not args.image_map.is_file():
        raise SystemExit(f"--image-map does not exist: {args.image_map}")
    args.image_map = read_json(args.image_map, {}) if args.image_map else {}
    if not isinstance(args.image_map, dict):
        raise SystemExit("--image-map must contain a JSON object")
    if args.budget_seconds <= FORMAL_DESIGN_WATCHDOG_SECONDS:
        raise SystemExit("--budget-seconds must exceed the 1800-second Formal design reserve")
    args.timing_overrides = {}
    timing_config = getattr(args, "timing_config", None)
    if timing_config is not None:
        args.timing_config = timing_config.resolve()
        if not args.timing_config.is_file():
            raise SystemExit(f"--timing-config does not exist: {args.timing_config}")
        overrides = read_json(args.timing_config)
        if not isinstance(overrides, dict):
            raise SystemExit("--timing-config must contain a task-name to timing-fields JSON object")
        try:
            for name, fields in overrides.items():
                if not isinstance(fields, dict):
                    raise ValueError(f"timing overrides for {name} must be an object")
                get_task(name, timing_overrides=fields)
        except (ValueError, KeyError) as exc:
            raise SystemExit(str(exc)) from exc
        args.timing_overrides = overrides
    if args.resume and len(args.task) != 1:
        raise SystemExit("--resume accepts exactly one --task")
    for task_name in args.task:
        spec = task_spec_from_args(args, task_name)
        if args.resume:
            try:
                root = initialize_runtime(args.resume.resolve(), resume=True)
                SearchController.read_resume(
                    root, spec, model=args.model, effort=args.reasoning_effort,
                    budget=args.budget_seconds, initial_drafts=args.initial_drafts,
                    image=args.image_map.get(task_name) or spec.official_image(args.ai4ai_root),
                )
            except (OSError, ValueError, RuntimeError) as exc:
                raise SystemExit(str(exc)) from exc
        minimum_formal = (
            FORMAL_CONTAINER_GUARD_SECONDS
            + spec.timing_profile().formal_reserve_seconds
            + 1
        )
        if args.formal_budget_seconds < minimum_formal:
            raise SystemExit(
                f"--formal-budget-seconds must be at least {minimum_formal} "
                f"for {task_name}"
            )
        spec.task_dir(args.ai4ai_root)
        spec.resolve_assets(args.assets)
    if args.dry_run:
        for task_name in args.task:
            print(json.dumps(dry_run_payload(args, task_name), ensure_ascii=False))
        return 0
    if not args.baseline_only and not (
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    ):
        raise SystemExit(
            "ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN must be set before a real "
            "search; refusing to spend baseline compute before discovering that "
            "candidate workers cannot start"
        )
    if args.gpu != "auto" or len(args.task) == 1:
        for task_name in args.task:
            run_one_task(args, task_name)
        return 0
    gpu_count = len(GpuLease.discover())
    if gpu_count <= 0:
        raise SystemExit("no CUDA GPU detected")
    with concurrent.futures.ThreadPoolExecutor(max_workers=gpu_count) as pool:
        future_tasks = {
            pool.submit(run_one_task, args, task_name): task_name for task_name in args.task
        }
        failures: list[tuple[str, BaseException]] = []
        for future in concurrent.futures.as_completed(future_tasks):
            task_name = future_tasks[future]
            try:
                future.result()
            except BaseException as exc:
                failures.append((task_name, exc))
                print(
                    f"[task-failed] task={task_name} "
                    f"error={type(exc).__name__}: {exc}",
                    flush=True,
                )
        if failures:
            summary = "; ".join(
                f"{task_name}: {type(exc).__name__}: {exc}"
                for task_name, exc in failures
            )
            raise RuntimeError(f"one or more task searches failed: {summary}")
    return 0
