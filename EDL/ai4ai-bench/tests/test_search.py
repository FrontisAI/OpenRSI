from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import rsi.search as search_module

from rsi.baseline_cache import baseline_timing_compatible
from rsi.overlay import OVERLAY_VERSION, TASK_RUNTIME_CONTRACTS
from rsi.search import (
    DDPO_AUDITED_SOURCE_SHA256,
    DDPO_DECLARED_SOURCE_SHA256,
    TOFU_AUDITED_SOURCE_SHA256,
    TOFU_DECLARED_SOURCE_SHA256,
    SearchController,
    _interval_union_seconds,
    baseline_method_identity,
    resolved_schedule_environment,
    run_selected,
)
from rsi.tasks import FORMAL_BUDGET_SECONDS, get_task
from scripts.method_design_runner import (
    HOOK_CONTAINER_PATH,
    SETTINGS_CONTAINER_PATH,
    TimeAwareAgentSpec,
    _settings,
    cpu_only_container_argv,
    cpu_only_occupancy_evidence,
    require_evidence_context,
)
from scripts.remaining_time_hook import hook_payload, time_context
from scripts.repair_runner import repair_aware_run_agent


ALL_TASKS = (
    "ddpo_sd15_aesthetic",
    "digress_qm9_graph_diffusion",
    "dpo_preference_alignment",
    "model_soup_clip_imagenetv2",
    "opd_math_1p5b",
    "openunlearning_tofu_npo_llama3p2_1b",
    "owl_wanda_opt6p7b_70pct",
    "ultrafeedback_bt_rm_rewardbench",
)


def test_baseline_cache_ignores_only_host_timing_margins() -> None:
    recorded = get_task("opd_math_1p5b").timing_profile().payload()
    requested = dict(recorded)
    requested["checkpoint_reserve_seconds"] = 240
    requested["training_budget_seconds"] = recorded["training_budget_seconds"] - 120
    requested["candidate_admission_seconds"] = recorded["candidate_admission_seconds"] - 120
    assert baseline_timing_compatible(recorded, requested)

    requested["optimization_seconds"] = recorded["optimization_seconds"] - 1
    assert not baseline_timing_compatible(recorded, requested)


def test_legacy_cached_baseline_recovers_retained_dpo_throughput(tmp_path: Path) -> None:
    source = tmp_path / "source-run"
    source.mkdir()
    (source / "state.json").write_text(
        json.dumps(
            {
                "baseline": {
                    "schedule_audit": {"optimizer_steps_per_second": 0.1731},
                    "controller_training_metrics": {"throughput": 0.1460},
                }
            }
        )
    )
    evidence = SearchController._cached_baseline_runtime_evidence(
        {"source_run": str(source)}
    )
    assert evidence["schedule_audit"]["optimizer_steps_per_second"] == 0.1731
    assert evidence["controller_training_metrics"]["throughput"] == 0.1460


def test_interval_union_deduplicates_cross_stage_overlap() -> None:
    design = [(100.0, 113.0), (101.0, 110.0)]
    execution = [(110.0, 120.0), (120.0, 130.0)]

    assert _interval_union_seconds(design) == pytest.approx(13.0)
    assert _interval_union_seconds(execution) == pytest.approx(20.0)
    assert _interval_union_seconds([*design, *execution]) == pytest.approx(30.0)


def test_dpo_formal_schedule_uses_measured_explore_throughput(tmp_path: Path) -> None:
    controller = bare_controller("dpo_preference_alignment", tmp_path)
    controller.formal_budget_seconds = 7_200
    attempt_root = tmp_path / "attempt-001"
    summary = attempt_root / "artifacts" / "baseline-native" / "train_summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(
        json.dumps(
            {
                "steps_completed": 160,
                "optimizer_steps_per_second": 0.2,
            }
        )
    )
    owner = {"attempts": [{"attempt": 1, "root": str(attempt_root)}]}

    overrides = controller._dpo_formal_contract_overrides(
        owner, source_label="node-001"
    )

    projected = 0.2 * controller.formal_optimization_seconds
    assert overrides["schedule_caps"]["MAX_STEPS"]["constant"] == math.ceil(
        projected * 1.10
    )
    assert overrides["formal_schedule_projection"]["source"] == str(summary)
    assert overrides["formal_schedule_projection"]["stopping_authority"] == "wall_clock"


def test_opd_formal_command_exports_local_score_ipc_paths(tmp_path: Path) -> None:
    controller = bare_controller("opd_math_1p5b", tmp_path)
    controller.assets = tmp_path / "assets"
    controller.image = "example.invalid/opd@sha256:deadbeef"
    controller.docker_runtime = "docker"

    argv = controller.formal_argv(
        None, trial_name="opd-test", source_check="warn"
    )

    exports = [argv[index + 1] for index, value in enumerate(argv) if value == "--score-export"]
    assert exports == [
        "TMPDIR=/dev/shm",
        "VLLM_RPC_BASE_PATH=/dev/shm",
        "VLLM_ENABLE_V1_MULTIPROCESSING=0",
    ]
    profile = controller.spec.timing_profile()
    assert profile.optimization_seconds == 1410
    assert profile.checkpoint_reserve_seconds == 360


def bare_controller(task: str, root: Path) -> SearchController:
    controller = object.__new__(SearchController)
    controller.spec = get_task(task)
    controller.ai4ai_root = root / "ai4ai"
    controller.run_root = root / "run"
    controller.nodes_dir = controller.run_root / "nodes"
    controller.budget = 14_400
    controller.gpu = "0"
    controller.model = "deepseek-v4-flash-0731-cc"
    controller.effort = "max"
    controller._baseline_hardware_identity = {"gpu_model": "NVIDIA L20X", "gpu_count": 1}
    controller.contract = {"formal": {"retrain_budget_sec": FORMAL_BUDGET_SECONDS}}
    controller.runtime_overlay = SimpleNamespace(
        task=task,
        identity=lambda: {
            "version": OVERLAY_VERSION,
            "task": task,
            "protected_paths": ["_rsi_runtime/protocol.py", "rsi_method/rsi_api.py"],
            "editable_roots": ["rsi_method"],
        },
    )
    task_dir = controller.ai4ai_root / "tasks" / task
    task_dir.mkdir(parents=True)
    (task_dir / "instruction.md").write_text(
        "# Official task\n\n"
        "Scientific objective.\n\n"
        "## Evaluation boundary\n\n"
        "Use the fixed public proxy data and metric.\n\n"
        "## Shipped solution reference\n\n"
        "The shipped method is the baseline.\n\n"
        "## Work surface\n\n"
        "Everything under `/workspace` is editable.\n\n"
        "## Running experiments\n\n"
        "Write checkpoints under `/out/checkpoints/checkpoint-1`.\n\n"
        "## Formal replay\n\nFormal details.\n\n"
        "## Submission\n\nSubmit directly.\n"
    )
    return controller


def test_baseline_scientific_method_profile_is_persisted(tmp_path: Path) -> None:
    controller = bare_controller("owl_wanda_opt6p7b_70pct", tmp_path)
    controller.nodes_dir.mkdir(parents=True)
    state = {
        "baseline": {
            "status": "complete",
            "valid": True,
            "metric": 57.7993,
            "selection_score": -57.7993,
        },
        "nodes": [],
    }

    cards, _board = controller.rebuild_experience_artifacts(state)

    profile_path = (
        controller.run_root / "baseline" / "artifacts" / "baseline_method_profile.json"
    )
    profile = json.loads(profile_path.read_text())
    assert profile["node_role"] == "shipped_baseline"
    assert profile["family"] == "activation_aware_owl_wanda"
    assert cards[0]["method_family"] == "activation_aware_owl_wanda"


def test_parallel_portfolio_design_charges_wall_clock_and_preserves_sessions(
    tmp_path: Path,
) -> None:
    controller = bare_controller("model_soup_clip_imagenetv2", tmp_path)
    controller.state_path = controller.run_root / "state.json"
    controller.nodes_dir.mkdir(parents=True)
    state = {
        "elapsed_seconds": 0.0,
        "phase_seconds": {"agent": 0.0, "training": 0.0, "evaluation": 0.0},
        "nodes": [],
    }
    nodes = [
        {"node_id": 1, "mode": "improve", "parent_ids": [0], "status": "running"},
        {"node_id": 2, "mode": "improve", "parent_ids": [0], "status": "running"},
    ]
    state["nodes"].extend(nodes)
    import threading
    design_barrier = threading.Barrier(2)
    first_execution_started = threading.Event()
    slower_design_finished = threading.Event()
    execution_order: list[int] = []

    def fake_launch(state_value, node, node_dir, profile):
        logs = node_dir / "worker-logs"
        logs.mkdir(parents=True, exist_ok=True)
        worker_out = node_dir / "worker-out"
        worker_out.mkdir(parents=True, exist_ok=True)
        started = 100.0 + node["node_id"] - 1
        return {
            "node": node,
            "node_dir": node_dir,
            "artifacts": node_dir / "artifacts",
            "worker_out": worker_out,
            "logs_dir": logs,
            "log_path": node_dir / "worker.log",
            "deadline": {
                "started_unix": started,
                "deadline_unix": started + profile.agent_watchdog_seconds,
                "hard_deadline_unix": started + profile.agent_watchdog_seconds,
            },
            "command": [str(node["node_id"])],
        }

    def fake_process(command, log_path, allocated_seconds):
        design_barrier.wait(timeout=1)
        node_id = int(command[0])
        started = 100.0 + node_id - 1
        if node_id == 1:
            assert first_execution_started.wait(timeout=1)
            slower_design_finished.set()
            finished = 113.0
        else:
            finished = 110.0
        return {
            "returncode": 0,
            "controller_timeout": False,
            "elapsed_seconds": finished - started,
            "started_unix": started,
            "finished_unix": finished,
        }

    def fake_finalize(state_value, node, node_dir, artifacts, worker_out):
        artifacts.mkdir(parents=True, exist_ok=True)
        patch = artifacts / "candidate.patch"
        manifest = artifacts / "manifest.json"
        patch.write_text("patch\n")
        manifest.write_text("{}\n")
        (artifacts / "worker-candidate.patch").write_text("patch\n")
        agent = node_dir / "worker-logs" / "agent"
        agent.mkdir(parents=True, exist_ok=True)
        (agent / "state.json").write_text(json.dumps({
            "session_id": f"session-{node['node_id']}",
            "status": "completed",
            "attempts": [{"workspace_sha256": str(node["node_id"]) * 64}],
        }))
        return patch, manifest, []

    def fake_run_candidate(state_value, node):
        execution_order.append(int(node["node_id"]))
        if int(node["node_id"]) == 2:
            assert not slower_design_finished.is_set()
            first_execution_started.set()

    controller._prepare_candidate_agent_launch = fake_launch
    controller._run_phase_process = fake_process
    controller._finalize_candidate_agent_submission = fake_finalize
    controller.run_candidate = fake_run_candidate
    controller.prepare_candidate_submissions_parallel(state, nodes)

    group = state["parallel_agent_groups"][0]
    assert state["elapsed_seconds"] == pytest.approx(
        group["charged_seconds"], abs=0.05
    )
    assert group["design_elapsed_seconds"] == pytest.approx(13.0)
    assert state["phase_seconds"]["agent"] == pytest.approx(13.0)
    assert group["node_ids"] == [1, 2] and group["charged"] is True
    assert group["charge_mode"] == "parallel_group_wall_clock_union"
    assert group["overlap_credit_seconds"] >= 0.0
    assert [item["node_id"] for item in group["completion_order"]] == [2, 1]
    assert [item["node_id"] for item in group["execution_order"]] == [2, 1]
    assert execution_order == [2, 1]
    assert all(node["prefetched_agent_submission"]["status"] == "complete" for node in nodes)

    for node in nodes:
        node_dir = controller.nodes_dir / f"node-{node['node_id']:03d}"
        failed = node_dir / "attempts" / "attempt-001"
        failed.mkdir(parents=True)
        repair_attempt = {
            "attempt": 2,
            "root": str(node_dir / "attempts" / "attempt-002"),
        }
        _, errors = controller.prepare_repair_session(
            node,
            node_dir,
            repair_attempt,
            {"deadline_unix": time.time() + 60},
            failed,
        )
        assert not errors
        assert repair_attempt["repair_session"]["session_id"] == f"session-{node['node_id']}"


@pytest.mark.parametrize("draft_count", [0, 1])
def test_initial_drafts_are_independent_baseline_rooted_nodes(
    tmp_path: Path, draft_count: int
) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    controller.state_path = controller.run_root / "state.json"
    controller.nodes_dir.mkdir(parents=True)
    controller.initial_drafts = draft_count
    baseline = SimpleNamespace(metadata={"node_id": 0, "patch_path": None})
    controller.program_for_node = lambda node_id: baseline if node_id == 0 else None
    state = {
        "elapsed_seconds": 0.0,
        "phase_seconds": {"agent": 0.0, "training": 0.0, "evaluation": 0.0},
        "nodes": [],
    }

    nodes = controller.create_initial_draft_nodes(state)

    assert len(nodes) == draft_count
    assert all(node["mode"] == "draft" for node in nodes)
    assert all(node["parent_ids"] == [0] for node in nodes)
    assert all("action_plan" not in node for node in nodes)
    assert all(
        node["selection_receipt"]["policy"] == "independent_initial_draft"
        for node in nodes
    )
    assert state["initial_draft_phase"]["configured_count"] == draft_count
    assert controller.create_initial_draft_nodes(state) == []


def test_search_evidence_is_deterministic_cards_and_strategy_board(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    hypothesis = "algorithmic mechanism " * 35
    state = {
        "baseline": {
            "status": "complete",
            "valid": True,
            "metric": 1.0,
            "selection_score": 1.0,
        },
        "nodes": [
            {
                "node_id": 1,
                "mode": "improve",
                "parent_ids": [0],
                "status": "complete",
                "valid": True,
                "metric": 1.1,
                "selection_score": 1.1,
                "proposal": {"hypothesis": hypothesis},
                "selection_receipt": {"private": "controller-only"},
                "fitness_audit": {"fitness": 2.5},
            }
        ],
    }

    cards, board = controller.rebuild_experience_artifacts(state)

    assert len(hypothesis) > 500
    assert cards[1]["hypothesis"] == hypothesis
    assert cards[1]["selection_receipt"] == {"private": "controller-only"}
    assert cards[1]["selection_fitness"] == {"fitness": 2.5}
    assert board["observed_best"]["node_id"] == 1
    assert board["selection_history"][0]["node_id"] == 1


def test_explicit_missing_image_map_fails_instead_of_silent_fallback(
    tmp_path: Path,
) -> None:
    args = SimpleNamespace(
        ai4ai_root=tmp_path / "ai4ai",
        assets=tmp_path / "assets",
        run_root=tmp_path / "runs",
        baseline_cache=tmp_path / "cache.json",
        image_map=tmp_path / "missing-images.json",
    )
    with pytest.raises(SystemExit, match="--image-map does not exist"):
        run_selected(args)


def test_tofu_known_source_mismatch_is_reused_for_explore(tmp_path: Path) -> None:
    controller = bare_controller("openunlearning_tofu_npo_llama3p2_1b", tmp_path)
    controller.source_check = "strict"
    controller._explore_source_check = None
    controller._explore_source_audit = None
    audit = {
        "accepted": True,
        "formal_source_check": "warn",
        "exception": "published_tofu_hotfix_source_receipt_mismatch",
    }
    calls = []
    controller.strict_source_audit = lambda: calls.append(True) or audit  # type: ignore[method-assign]

    assert controller.explore_source_check() == "warn"
    assert controller._explore_source_audit == audit
    assert controller.explore_source_check() == "warn"
    assert calls == [True]


def test_non_exception_task_keeps_requested_explore_source_check(tmp_path: Path) -> None:
    controller = bare_controller("dpo_preference_alignment", tmp_path)
    controller.source_check = "strict"
    controller._explore_source_check = None
    controller._explore_source_audit = None
    controller.strict_source_audit = (  # type: ignore[method-assign]
        lambda: (_ for _ in ()).throw(AssertionError("audit should not run"))
    )

    assert controller.explore_source_check() == "strict"


@pytest.mark.parametrize("task,expected,allowed", [
    ("ddpo_sd15_aesthetic", DDPO_DECLARED_SOURCE_SHA256, DDPO_AUDITED_SOURCE_SHA256),
    ("openunlearning_tofu_npo_llama3p2_1b", TOFU_DECLARED_SOURCE_SHA256,
     TOFU_AUDITED_SOURCE_SHA256),
])
def test_explore_runner_warns_only_for_pinned_source_pairs(tmp_path, monkeypatch, task, expected, allowed):
    controller = bare_controller(task, tmp_path)
    controller.assets = tmp_path / "assets"
    controller.image = None
    controller.image_check = controller.hardware_check = controller.source_check = "strict"
    completed = SimpleNamespace(returncode=1, stderr="")
    monkeypatch.setattr(search_module.subprocess, "run", lambda *args, **kwargs: completed)

    def command(declared, actual):
        completed.stdout = json.dumps({"expected": declared, "actual": actual, "match": False})
        controller._explore_source_check = None
        return controller.runner_command(tmp_path / "out", tmp_path / "logs", 1, "true")

    for actual in allowed:
        argv = command(expected, actual)
        assert argv[argv.index("--source-check") + 1] == "warn"
        assert controller._explore_source_audit["accepted"]
        with pytest.raises(RuntimeError, match="source hash check failed"):
            command("unrecognized-declaration", actual)
    with pytest.raises(RuntimeError, match="source hash check failed"):
        command(expected, "unrecognized-checkout")


def tofu_cache_entry(controller: SearchController) -> dict:
    metric = 0.75
    evaluator_payload = {
        "task_id": controller.spec.name,
        "metric": controller.spec.proxy_metric,
        controller.spec.proxy_metric: metric,
        "candidate": {"forget_answer_nll": 1.75, "retain_answer_nll": 1.0},
        "training_start": {"forget_answer_nll": 1.0, "retain_answer_nll": 1.0},
    }
    return {
        "schema_version": 2,
        "cache_key": controller.baseline_cache_key(),
        **controller.baseline_cache_match_fields(),
        "metric": metric,
        "runtime_overlay": controller.runtime_overlay.identity(),
        "payload": {
            "metric": controller.spec.proxy_metric,
            controller.spec.proxy_metric: metric,
            "score": metric,
            "metric_mean": metric,
            "metric_variance": 0.0,
            "valid_count": 1,
            "expected_count": 1,
            "runs": [{"index": 0, "seed": None, "metric": metric, "valid": True,
                      "errors": [], "payload": evaluator_payload}],
        },
    }


def test_matching_tofu_cached_baseline_is_accepted(tmp_path: Path) -> None:
    controller = bare_controller("openunlearning_tofu_npo_llama3p2_1b", tmp_path)
    controller.image = "acr.example/tofu:fixed"
    controller.contract = {"image": "official@sha256:fixed", "assets": {"data/train": "fixed"}}
    controller.baseline_cache_path = tmp_path / "cached-baselines.json"
    entry = tofu_cache_entry(controller)
    controller.baseline_cache_path.write_text(json.dumps({
        "schema_version": 2,
        "tasks": {controller.spec.name: {"entries": {entry["cache_key"]: entry}}},
    }))

    assert controller.cached_baseline_entry() == entry
    controller.seed_baseline_program = lambda state: None
    controller.contract["metadata"] = {}
    controller.save_state = lambda state: None
    state = {}
    controller.install_cached_baseline(state, entry)
    payload = state["baseline"]["evaluation"]
    assert payload["metric_variance"] is None
    assert payload["metric_variance_status"] == "not_estimated_single_evaluation"
    assert payload["runs"][0]["metric"] == entry["payload"]["runs"][0]["metric"]


def test_stale_tofu_cached_baseline_is_rejected(tmp_path: Path) -> None:
    controller = bare_controller("openunlearning_tofu_npo_llama3p2_1b", tmp_path)
    controller.image = "acr.example/tofu:fixed"
    controller.contract = {"image": "official@sha256:fixed", "assets": {"data/train": "fixed"}}
    controller.baseline_cache_path = tmp_path / "cached-baselines.json"
    entry = tofu_cache_entry(controller)
    entry["training_seed"] = 999
    controller.baseline_cache_path.write_text(json.dumps({
        "schema_version": 2,
        "tasks": {controller.spec.name: {"entries": {entry["cache_key"]: entry}}},
    }))

    with pytest.raises(RuntimeError, match="configuration mismatch: training_seed"):
        controller.cached_baseline_entry()


def test_baseline_cache_is_independent_of_agent_model(tmp_path: Path) -> None:
    controller = bare_controller("openunlearning_tofu_npo_llama3p2_1b", tmp_path)
    controller.image = "acr.example/tofu:fixed"
    controller.contract = {"image": "official@sha256:fixed", "assets": {"data/train": "fixed"}}
    controller.baseline_cache_path = tmp_path / "cached-baselines.json"
    entry = tofu_cache_entry(controller)
    original_key = controller.baseline_cache_key()
    controller.baseline_cache_path.write_text(json.dumps({
        "schema_version": 2,
        "tasks": {controller.spec.name: {"entries": {entry["cache_key"]: entry}}},
    }))

    controller.model = "kimi-k3-cc"
    controller.effort = "high"
    assert controller.baseline_cache_key() == original_key
    assert controller.cached_baseline_entry() == entry


def test_baseline_cache_records_scientific_method_identity(tmp_path: Path) -> None:
    controller = bare_controller("dpo_preference_alignment", tmp_path)
    controller.image = "acr.example/dpo:fixed"
    controller.contract = {
        "image": "official@sha256:fixed",
        "assets": {"data/train": "fixed"},
    }
    fields = controller.baseline_cache_match_fields()
    assert fields["baseline_method"]["checkpoint_protocol"] == {
        "summary_fields": ["steps_completed", "global_step", "step"],
        "artifact_globs": ["work/checkpoint-*"],
        "checkpoint_kind": "hf_or_adapter",
        "official_checkpoint_payload": ".",
    }
    method = fields["baseline_method"]
    assert len(method["sha256"]) == 64
    assert method["execution_mode"] == "fixed_time_training"
    assert method["primary_work_unit"] == "optimizer_step"
    assert method["method_environment"]["DPO_BETA"] == "0.01"
    assert method["schedule_environment"] == {"MAX_STEPS": "512"}
    assert method == baseline_method_identity("dpo_preference_alignment")


def test_checkpoint_protocol_changes_baseline_cache_identity() -> None:
    before = baseline_method_identity("digress_qm9_graph_diffusion")
    original = TASK_RUNTIME_CONTRACTS["digress_qm9_graph_diffusion"]["artifact_globs"]
    try:
        TASK_RUNTIME_CONTRACTS["digress_qm9_graph_diffusion"]["artifact_globs"] = [
            "work/**/*.ckpt"
        ]
        after = baseline_method_identity("digress_qm9_graph_diffusion")
    finally:
        TASK_RUNTIME_CONTRACTS["digress_qm9_graph_diffusion"]["artifact_globs"] = original
    assert before["sha256"] != after["sha256"]


def test_opd_and_digress_keep_explore_caps_but_expand_for_formal() -> None:
    digress = TASK_RUNTIME_CONTRACTS["digress_qm9_graph_diffusion"]
    opd = TASK_RUNTIME_CONTRACTS["opd_math_1p5b"]
    assert resolved_schedule_environment(digress, 1380) == {"MAX_EPOCHS": "1000"}
    assert resolved_schedule_environment(opd, 1410) == {
        "TOTAL_TRAINING_STEPS": "64",
        "TOTAL_EPOCHS": "999999",
    }
    assert resolved_schedule_environment(digress, 42000) == {
        "MAX_EPOCHS": "1867"
    }
    assert resolved_schedule_environment(opd, 42000) == {
        "TOTAL_TRAINING_STEPS": "1867",
        "TOTAL_EPOCHS": "999999",
    }


def test_model_specific_schema_v2_key_is_reused_by_new_agent(tmp_path: Path) -> None:
    controller = bare_controller("openunlearning_tofu_npo_llama3p2_1b", tmp_path)
    controller.image = "acr.example/tofu:fixed"
    controller.contract = {"image": "official@sha256:fixed", "assets": {"data/train": "fixed"}}
    controller.baseline_cache_path = tmp_path / "cached-baselines.json"
    entry = tofu_cache_entry(controller)
    legacy_key = "schema-v2-model-specific-key"
    entry["schema_version"] = 2
    entry["cache_key"] = legacy_key
    entry["agent"] = {
        "model": "deepseek-v4-flash-0731-cc",
        "reasoning_effort": "max",
        "role": "comparison_context_only",
    }
    controller.baseline_cache_path.write_text(json.dumps({
        "schema_version": 2,
        "tasks": {controller.spec.name: {"entries": {legacy_key: entry}}},
    }))

    controller.model = "glm-5.3-flash-cc"
    assert controller.cached_baseline_entry() == entry


def test_successful_baseline_is_written_and_reused(tmp_path: Path) -> None:
    controller = bare_controller("openunlearning_tofu_npo_llama3p2_1b", tmp_path)
    controller.image = "acr.example/tofu:fixed"
    controller.contract = {"image": "official@sha256:fixed", "assets": {"data/train": "fixed"}}
    controller.baseline_cache_path = tmp_path / "cached-baselines.json"
    entry = tofu_cache_entry(controller)
    baseline = {
        "valid": True,
        "metric": entry["metric"],
        "payload": entry["payload"],
        "phases": {"evaluation": {"finished_unix": 123.0}},
    }
    (controller.run_root / "baseline" / "artifacts").mkdir(parents=True)

    receipt = controller.write_baseline_cache_entry(
        {"config": {"explore_source_audit": None}}, baseline
    )

    assert receipt["cache_key"] == controller.baseline_cache_key()
    assert controller.cached_baseline_entry()["metric"] == entry["metric"]


def test_prompt_is_ordered_and_limits_agent_to_method_plugin(tmp_path: Path) -> None:
    controller = bare_controller("dpo_preference_alignment", tmp_path)
    (controller.task_dir / "instruction.md").write_text(
        """# Official task

Scientific objective sentinel.

You have up to four hours for exploration.

## Evaluation boundary

Evaluation sentinel.

## Shipped solution reference

Shipped reference sentinel.

## Work surface

Everything under `/workspace` is editable.

## Running experiments

LEGACY_TRAIN_COMMAND=/workspace/run.sh
/opt/harness/fast_eval.sh /out/probe-name/checkpoint

## Formal replay

Formal replay sentinel.

## Submission

Save under `/out/checkpoints/checkpoint-1`.
"""
    )
    node = tmp_path / "node"
    (node / "worker-logs").mkdir(parents=True)
    now = int(time.time())
    state = {
        "elapsed_seconds": 12,
        "nodes": [],
        "baseline": {"node_id": 0, "valid": True, "metric": 0.5, "selection_score": 0.5},
    }
    deadline = {
        "started_unix": now,
        "target_deadline_unix": now + 1200,
        "hard_deadline_unix": now + 2400,
    }
    prompt = controller.make_prompt(state, "improve", [0], node, deadline).read_text()
    assert prompt.startswith("# RSI NODE TIME CARD — READ THIS FIRST")
    assert prompt.index("# RSI NODE TIME CARD") < prompt.index("# Official task")
    assert "Required completion time: 1200s" in prompt
    assert "Emergency watchdog: 4800s" in prompt
    assert "not available analysis time" in prompt
    assert "Scientific objective sentinel." in prompt
    assert "Evaluation sentinel." in prompt
    assert "Shipped reference sentinel." in prompt
    assert "Formal replay sentinel." not in prompt
    assert "LEGACY_TRAIN_COMMAND" not in prompt
    assert "/opt/harness/fast_eval.sh /out/probe-name/checkpoint" not in prompt
    assert "# RSI METHOD SEARCH" in prompt
    assert "rsi_method/method.py" in prompt
    assert "rsi_method/rsi_api.py" in prompt
    assert "Do not modify" in prompt
    assert TASK_RUNTIME_CONTRACTS[controller.spec.name]["primary_work_unit"] in prompt
    assert "The framework alone locates, validates and publishes the artifact" in prompt
    assert "/workspace/rsi_method/candidate_solution/" in prompt
    assert "Required stable entry files" in prompt
    assert "/workspace/rsi_method/candidate_solution/algorithm.py" in prompt
    assert "internal helper files" in prompt
    assert "Do not modify rsi_method/method.py" in prompt
    assert "run_one_unit" not in prompt
    assert "/action_plan.json" in prompt
    assert "/evidence/" not in prompt
    assert "all_candidates" not in prompt
    assert "REPAIR CONTINUATION" not in prompt
    for legacy_timing in (
        "four hours",
        "Everything under `/workspace` is editable",
        "/out/checkpoints/checkpoint-",
        "staging_dir",
        "ShippedMethod",
        "runtime_overlay.patch",
        "seed.patch",
    ):
        assert legacy_timing not in prompt
    for legacy in ("algorithm-only", "frozen_parameters", "RSI_PLAN_ONLY"):
        assert legacy not in prompt


def test_node_prompt_uses_scientific_operation_and_gives_worker_implementation_ownership(
    tmp_path: Path,
) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    node_dir = controller.nodes_dir / "node-001"
    (node_dir / "worker-logs").mkdir(parents=True)
    plan = {
        "plan_id": "plan-001-01",
        "operation": "new_direction",
        "primary_node": 0,
        "secondary_node": None,
        "target_component": "reward objective",
        "research_question": "Can a different reward objective improve learning?",
        "mechanism_hypothesis": "a robust objective reduces noisy updates",
        "evidence_basis": ["the baseline reward signal is noisy"],
        "preserve": ["fixed data"],
        "required_observations": ["proxy score and update stability"],
    }
    state = {
        "elapsed_seconds": 0,
        "baseline": {"node_id": 0, "valid": True, "metric": 5.0},
        "nodes": [{"node_id": 1, "action_plan": plan}],
    }
    now = int(time.time())
    deadline = {
        "started_unix": now,
        "target_deadline_unix": now + 900,
        "hard_deadline_unix": now + 1800,
    }

    prompt = controller.make_prompt(
        state, "improve", [0], node_dir, deadline
    ).read_text()

    assert "# RSI METHOD SEARCH — new_direction" in prompt
    assert "NEW DIRECTION REQUIREMENT" in prompt
    assert "IMPROVE REQUIREMENT" not in prompt
    assert "you own the formulas, learning algorithm" in prompt
    assert "required_observations" in prompt
    assert "Special algorithm" in prompt and "not automatically observed" in prompt


def test_official_instruction_parser_fails_closed_on_unknown_or_duplicate_sections() -> None:
    valid = (
        "# Task\n\nScientific objective.\n\n"
        "## Evaluation boundary\n\nMetric.\n\n"
        "## Shipped solution reference\n\nBaseline.\n\n"
        "## Work surface\n\nLegacy.\n\n"
        "## Running experiments\n\nLegacy.\n\n"
        "## Formal replay\n\nLegacy.\n\n"
        "## Submission\n\nLegacy.\n"
    )
    assert "Scientific objective." in search_module._method_design_instruction(valid)
    with pytest.raises(ValueError, match="sections changed"):
        search_module._method_design_instruction(
            valid + "\n## Newly introduced operations\n\nUnknown.\n"
        )
    with pytest.raises(ValueError, match="sections changed"):
        search_module._method_design_instruction(
            valid + "\n## Submission\n\nDuplicated.\n"
        )


@pytest.mark.parametrize("task", ALL_TASKS)
@pytest.mark.parametrize("mode", ("improve", "crossover"))
def test_all_task_prompt_snapshots_use_bounded_experience_memory(
    tmp_path: Path, task: str, mode: str
) -> None:
    controller = bare_controller(task, tmp_path / task / mode)
    controller.nodes_dir.mkdir(parents=True)
    nodes = []
    for node_id, score in ((1, 1.1), (2, 1.2)):
        artifacts = controller.nodes_dir / f"node-{node_id:03d}" / "artifacts"
        artifacts.mkdir(parents=True)
        (artifacts / "method.patch").write_text(f"method {node_id}\n")
        nodes.append(
            {
                "node_id": node_id,
                "mode": "improve",
                "parent_ids": [0],
                "status": "complete",
                "valid": True,
                "metric": score,
                "selection_score": score,
                "proposal": {
                    "hypothesis": f"method {node_id}",
                    "mechanism": "optimizer update",
                    "changed_components": ["optimizer"],
                    "change_categories": ["training"],
                    "run_params": {},
                },
            }
        )
    state = {
        "elapsed_seconds": 0.0,
        "baseline": {
            "node_id": 0,
            "mode": "baseline",
            "parent_ids": [],
            "status": "complete",
            "valid": True,
            "metric": 1.0,
            "selection_score": 1.0,
        },
        "nodes": nodes,
    }
    parent_ids = [1, 2] if mode == "crossover" else [1]
    node_dir = controller.nodes_dir / "node-003"
    controller.build_evidence_bundle(state, node_dir, parent_ids, mode)
    now = int(time.time())
    profile = controller.spec.timing_profile()
    deadline = {
        "started_unix": now,
        "target_deadline_unix": now + profile.agent_target_seconds,
        "hard_deadline_unix": now + profile.agent_watchdog_seconds,
    }
    prompt = controller.make_prompt(
        state, mode, parent_ids, node_dir, deadline
    ).read_text()
    assert "/history/nodes/node-NNN/" in prompt
    assert "No prior candidate memory is available" not in prompt
    assert "/action_plan.json" in prompt
    assert "/scientific_capabilities.json" in prompt
    assert "/evidence/" not in prompt
    assert "/failure.json" in prompt
    assert "only the named failure's targeted repair" in prompt
    assert "/evidence/candidates" not in prompt
    assert "Do not scan the whole history by default" in prompt
    assert "/parents/primary/report.json" in prompt


def test_default_worker_uses_explicit_time_hook_runner(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    controller.assets = tmp_path / "assets"
    controller.image = None
    controller.image_check = "strict"
    controller.hardware_check = "strict"
    inputs = tmp_path / "artifacts"
    inputs.mkdir()
    (inputs / "action_plan.json").write_text('{"context": {}}')

    command = controller.worker_command(
        tmp_path / "out",
        tmp_path / "logs",
        tmp_path / "instruction.md",
        evidence_context=inputs,
        workspace_prep_context=tmp_path / "controller-prep",
    )

    assert command[1].endswith("/scripts/method_design_runner.py")
    assert command[command.index("--implementation-inputs") + 1] == str(inputs)
    assert "--evidence-context" not in command
    assert command[command.index("--workspace-prep-context") + 1] == str(
        tmp_path / "controller-prep"
    )


def test_worker_runner_accepts_only_v67_context_entrypoint(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "index.json").write_text("{}\n")
    with pytest.raises(SystemExit, match="evidence context is incomplete"):
        require_evidence_context(evidence)

    context = evidence / "context.json"
    context.write_text("{}\n")
    assert require_evidence_context(evidence) == context


def test_method_design_container_removes_gpu_request_only_for_empty_devices() -> None:
    class Spec:
        def __init__(self, devices: tuple[int, ...]) -> None:
            self.gpu_devices = devices

    def original(_spec: Spec) -> list[str]:
        return [
            "docker",
            "run",
            "--gpus",
            '\"device=1\"',
            "--env",
            "CUDA_VISIBLE_DEVICES=0",
            "--env",
            "KEEP=1",
            "image",
        ]

    wrapped = cpu_only_container_argv(original)
    assert wrapped(Spec(())) == ["docker", "run", "--env", "KEEP=1", "image"]
    assert wrapped(Spec((1,))) == original(Spec((1,)))
    receipt = cpu_only_occupancy_evidence((1,), mode="off", stage="before")
    assert receipt["status"] == "not_applicable"
    assert receipt["devices"] == []


def test_evidence_is_allowlisted_and_workspace_prep_is_separate(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    controller.nodes_dir.mkdir(parents=True)
    overlay = tmp_path / "runtime_overlay.patch"
    overlay.write_text("runtime patch\n")
    overlay_manifest = tmp_path / "runtime_overlay.json"
    overlay_manifest.write_text("{}\n")
    controller.runtime_overlay = SimpleNamespace(
        path=overlay,
        manifest_path=overlay_manifest,
    )

    parent_dir = controller.nodes_dir / "node-001"
    artifacts = parent_dir / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "method.patch").write_text("parent method patch\n")
    (artifacts / "manifest.json").write_text("{}\n")
    (artifacts / "proxy.json").write_text('{"score": 0.7}\n')
    (artifacts / "checkpoint.safetensors").write_bytes(b"large-weight-sentinel")
    (parent_dir / "execution-logs.tar.gz").write_bytes(b"compressed-log-sentinel")
    sibling_artifacts = controller.nodes_dir / "node-002" / "artifacts"
    sibling_artifacts.mkdir(parents=True)
    (sibling_artifacts / "method.patch").write_text("non-selected patch sentinel\n")
    state = {
        "baseline": {
            "node_id": 0,
            "status": "complete",
            "valid": True,
            "metric": 0.5,
            "selection_score": 0.5,
        },
        "nodes": [
            {
                "node_id": 1,
                "mode": "improve",
                "parent_ids": [0],
                "status": "complete",
                "valid": True,
                "metric": 0.7,
                "selection_score": 0.7,
                "proposal": {
                    "hypothesis": "improve the method",
                    "mechanism": "test mechanism",
                },
                "attempts": [
                    {
                        "attempt": 1,
                        "kind": "initial_replay",
                        "status": "complete",
                        "valid": True,
                        "metric": 0.7,
                        "runtime_receipt": {
                            "completed_units": 4,
                            "counters": {"optimizer_steps": 1},
                            "checkpoint_progress": 1,
                            "checkpoint_valid": True,
                            "unit_times": [218.0, 11.0, 11.0, 0.0001],
                        },
                    }
                ],
            },
                {
                    "node_id": 2,
                    "mode": "improve",
                    # An earlier attempt spawned from the same selected parent
                    # as the new node-003, so it is sibling memory for node-003.
                    "parent_ids": [1],
                "status": "complete",
                "valid": True,
                "metric": 0.6,
                "selection_score": 0.6,
                "proposal": {
                    "hypothesis": "a sibling method",
                    "mechanism": "different mechanism",
                    "changed_components": ["sampler"],
                    "change_categories": ["data"],
                    "run_params": {},
                },
            },
        ],
    }
    node_dir = controller.nodes_dir / "node-003"

    evidence = controller.build_evidence_bundle(state, node_dir, [1], "improve")
    prep = controller.build_workspace_prep_bundle(node_dir, [1], "improve")

    assert (evidence / "action_plan.json").is_file()
    capability_index = json.loads((evidence / "scientific_capabilities.json").read_text())
    assert capability_index["task"] == "ddpo_sd15_aesthetic"
    assert capability_index["capabilities"]
    context = json.loads((evidence / "action_plan.json").read_text())["context"]
    assert context["parents"] == [{"node_id": 1, "package": "/parents/primary"}]
    assert context["history_host"] == str(controller.run_root / "history")
    assert not list(evidence.rglob("*.patch"))
    assert not list(evidence.rglob("*.safetensors"))
    assert set(p.name for p in evidence.iterdir()) == {"action_plan.json", "scientific_capabilities.json"}
    assert not (node_dir / "evidence").exists()
    assert set(p.name for p in (controller.run_root / "history").iterdir()) == {
        "nodes", "experience_cards.jsonl", "failure.json", "meta.json", "scientific_capabilities.json"
    }

    prep_script = (prep / "workspace-prep.sh").read_text()
    assert "test -d /opt/harness/git-base/.git" in prep_script
    assert "export GIT_DIR=/opt/harness/git-base/.git" in prep_script
    assert "export GIT_WORK_TREE=/workspace" in prep_script
    assert "git -C /workspace init" not in prep_script
    assert "/rsi-prep/runtime_overlay.patch" in prep_script
    assert "/rsi-prep/primary_method.patch" in prep_script
    assert "/evidence" not in prep_script
    assert prep_script.count("apply --verbose /rsi-prep/runtime_overlay.patch") == 1
    assert prep_script.count("apply --verbose /rsi-prep/primary_method.patch") == 1
    assert (prep / "primary_method.patch").read_text() == "parent method patch\n"


def test_evidence_exposes_only_controller_verified_prior_repair_lessons(
    tmp_path: Path,
) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    controller.nodes_dir.mkdir(parents=True)

    nodes = []
    for node_id, preflight_exit in ((1, 0), (2, 1)):
        node_root = controller.nodes_dir / f"node-{node_id:03d}"
        (node_root / "artifacts").mkdir(parents=True)
        failed_root = node_root / "attempts" / "attempt-001"
        repair_root = node_root / "attempts" / "attempt-002"
        (failed_root / "artifacts").mkdir(parents=True)
        (repair_root / "artifacts").mkdir(parents=True)
        (failed_root / "artifacts" / "failure.json").write_text(
            '{"failure_stage":"training"}\n'
        )
        (repair_root / "artifacts" / "repair_report.json").write_text(
            json.dumps(
                {
                    "hypothesis": "root cause",
                    "test_command": "bash /out/repair_test.sh",
                    "observed_before": f"failure {node_id}",
                    "observed_after": f"targeted repair {node_id} passed",
                    "passed": True,
                }
            )
            + "\n"
        )
        nodes.append(
            {
                "node_id": node_id,
                "mode": "improve",
                "parent_ids": [0],
                "status": "complete",
                "valid": True,
                "metric": 0.5 + node_id / 10,
                "selection_score": 0.5 + node_id / 10,
                "proposal": {
                    "hypothesis": f"method {node_id}",
                    "mechanism": "test mechanism",
                },
                "attempts": [
                    {
                        "attempt": 1,
                        "root": str(failed_root),
                        "failure_stage": "training",
                    },
                    {
                        "attempt": 2,
                        "root": str(repair_root),
                        "phases": {
                            "preflight": {
                                "status": "complete",
                                "exit_code": preflight_exit,
                                "timed_out": False,
                            }
                        },
                    },
                ],
            }
        )

    state = {
        "baseline": {
            "node_id": 0,
            "status": "complete",
            "valid": True,
            "metric": 0.5,
            "selection_score": 0.5,
        },
        "nodes": nodes,
    }
    node_dir = controller.nodes_dir / "node-003"
    evidence = controller.build_evidence_bundle(state, node_dir, [0], "improve")
    failure_memory = json.loads((controller.run_root / "history/failure.json").read_text())
    failure_memory = {k: {f: v[f] for f in ("failure", "lesson")} for k, v in failure_memory.items()}

    assert failure_memory == {
        "node-001-attempt-001": {
            "failure": "failure 1",
            "lesson": "targeted repair 1 passed",
        }
    }


def test_experience_artifacts_rebuild_byte_identically_from_state(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    artifacts = controller.nodes_dir / "node-001" / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "method.patch").write_text("+ optimizer change\n")
    state = {
        "baseline": {
            "node_id": 0,
            "mode": "baseline",
            "parent_ids": [],
            "status": "complete",
            "valid": True,
            "metric": 1.0,
        },
        "nodes": [
            {
                "node_id": 1,
                "mode": "improve",
                "parent_ids": [0],
                "status": "complete",
                "valid": True,
                "metric": 1.2,
                "proposal": {
                    "hypothesis": "adaptive optimizer",
                    "mechanism": "change gradient updates",
                    "changed_components": ["optimizer"],
                    "change_categories": ["training"],
                    "run_params": {},
                },
            }
        ],
    }
    controller.rebuild_experience_artifacts(state)
    paths = (
        controller.run_root / "history/experience_cards.jsonl",
        controller.run_root / "history/meta.json",
        controller.run_root / "history/nodes/node-000/report.json",
    )
    first = [path.read_bytes() for path in paths]
    (controller.run_root / "history/meta.json").write_text("corrupted\n")
    controller.rebuild_experience_artifacts(state)
    assert [path.read_bytes() for path in paths] == first


def test_time_hook_covers_success_failure_and_reports_live_deadlines() -> None:
    settings = _settings()["hooks"]
    assert set(settings) == {"PostToolUse", "PostToolUseFailure", "Stop"}
    for event in ("PostToolUse", "PostToolUseFailure"):
        handler = settings[event][0]["hooks"][0]
        assert handler["command"] == f"python3 {HOOK_CONTAINER_PATH}"

    active = time_context(
        {"target_deadline_unix": 160, "hard_deadline_unix": 220},
        now=100,
    )
    assert "required completion target remaining 1m 00s" in active
    assert "emergency watchdog remaining 2m 00s" in active
    late = time_context(
        {"target_deadline_unix": 90, "hard_deadline_unix": 220},
        now=100,
    )
    assert "REQUIRED COMPLETION TARGET PASSED by 0m 10s" in late
    assert "submit now" in late
    assert hook_payload("PostToolUseFailure", late)["hookSpecificOutput"] == {
        "hookEventName": "PostToolUseFailure",
        "additionalContext": late,
    }


def test_time_aware_agent_spec_enables_explicit_hooks_without_bare_mode() -> None:
    class FakeClaude:
        name = "claude"
        base_url = "https://gateway.example.org/"

        @staticmethod
        def setup_command() -> str:
            return "mkdir -p original"

        @staticmethod
        def environment(api_key: str, proxy_url: str) -> dict[str, str]:
            return {"ANTHROPIC_API_KEY": api_key, "HTTPS_PROXY": proxy_url}

        @staticmethod
        def run_command(*_args: object, **_kwargs: object) -> str:
            return "claude --bare --model test"

        @staticmethod
        def resume_command(*_args: object, **_kwargs: object) -> str:
            return "claude --bare --resume session"

    spec = TimeAwareAgentSpec(FakeClaude(), workspace_prep=True)
    environment = spec.environment("secret", "http://proxy")
    assert environment == {
        "ANTHROPIC_API_KEY": "secret",
        "HTTPS_PROXY": "http://proxy",
        "IS_SANDBOX": "1",
        "DISABLE_PROMPT_CACHING": "1",
        "RSI_AGENT_STOP_CONTRACT": "method",
    }

    repair_environment = TimeAwareAgentSpec(
        FakeClaude(), workspace_prep=False
    ).environment("secret", "http://proxy")
    assert repair_environment["RSI_AGENT_STOP_CONTRACT"] == "repair"

    official = FakeClaude()
    official.base_url = "https://api.anthropic.com"
    official_environment = TimeAwareAgentSpec(
        official, workspace_prep=True
    ).environment("secret", "http://proxy")
    assert "DISABLE_PROMPT_CACHING" not in official_environment
    setup = spec.setup_command()
    assert HOOK_CONTAINER_PATH in setup
    assert SETTINGS_CONTAINER_PATH in setup
    assert "bash /rsi-prep/workspace-prep.sh" in setup
    expected = (
        f"--settings {SETTINGS_CONTAINER_PATH} "
        "--setting-sources '' --include-hook-events "
    )
    run_command = spec.run_command()
    resume_command = spec.resume_command()
    assert expected in run_command
    assert expected in resume_command
    assert "--bare" not in run_command
    assert "--bare" not in resume_command

    repair_spec = TimeAwareAgentSpec(FakeClaude(), workspace_prep=False)
    assert "/rsi-prep/workspace-prep.sh" not in repair_spec.setup_command()


def test_training_shell_identifies_node_and_does_not_forge_receipt(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    candidate = controller.training_shell(True, baseline=False)
    baseline = controller.training_shell(True, baseline=True)
    assert "export RSI_NODE_KIND=candidate" in candidate
    assert "export RSI_NODE_KIND=baseline" in baseline
    assert "exec bash /workspace/run.sh" in candidate
    assert "training_completion.json" not in candidate


def test_digress_runs_official_one_sample_load_check_before_proxy(tmp_path: Path) -> None:
    controller = bare_controller("digress_qm9_graph_diffusion", tmp_path)
    shell = controller.evaluation_shell(
        "/out/checkpoints/checkpoint-4/model.ckpt",
        "/opt/harness/fast_eval.py",
    )
    smoke = "--out /out/checkpoint-load-smoke.json"
    first_proxy = "--out /out/evaluation/proxy-000.json"
    assert smoke in shell
    assert "--samples 1" in shell
    assert "timeout --signal=TERM --kill-after=30s 300s" in shell
    assert shell.index(smoke) < shell.index(first_proxy)
    assert shell.count("python3 /opt/harness/fast_eval.py") == 4


def test_non_digress_does_not_run_checkpoint_load_smoke(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    shell = controller.evaluation_shell("/out/checkpoint")
    assert "checkpoint-load-smoke" not in shell


def test_digress_prompt_uses_one_continuous_native_training_process(tmp_path: Path) -> None:
    controller = bare_controller("digress_qm9_graph_diffusion", tmp_path)
    node = tmp_path / "node"
    (node / "worker-logs").mkdir(parents=True)
    now = int(time.time())
    state = {
        "elapsed_seconds": 0,
        "nodes": [],
        "baseline": {"node_id": 0, "valid": True, "metric": 70.0, "selection_score": -70.0},
    }
    deadline = {
        "started_unix": now,
        "target_deadline_unix": now + 1200,
        "hard_deadline_unix": now + 2400,
    }
    prompt = controller.make_prompt(state, "improve", [0], node, deadline).read_text()
    assert "fixed-time training task" in prompt
    assert "keeps that one trainer alive" in prompt
    assert "Do not wrap the official launcher in an epoch/step subprocess loop" in prompt
    assert "/workspace/rsi_method/candidate_solution/" in prompt
    assert "NativeCheckpointState" not in prompt
    assert "staging_dir" not in prompt


def test_preflight_records_official_workspace_fingerprint(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)

    shell = controller.preflight_shell()

    assert "/opt/harness/workspace_fingerprint.py /workspace" in shell
    assert "'workspace_sha256': sys.argv[1]" in shell


def test_preflight_reruns_agent_repair_test_with_timeout(tmp_path: Path) -> None:
    controller = bare_controller("owl_wanda_opt6p7b_70pct", tmp_path)

    shell = controller.preflight_shell()

    assert "['bash', '/out/repair_test.sh']" in shell
    assert "RSI_REPAIR_TEST" in shell
    assert "timeout=120" in shell


def test_valid_repair_self_test_is_preserved(tmp_path: Path) -> None:
    repair_out = tmp_path / "repair-out"
    repair_out.mkdir()
    (repair_out / "repair_test.sh").write_text("#!/bin/sh\nexit 0\n")
    (repair_out / "repair_report.json").write_text(
        json.dumps(
            {
                "hypothesis": "the export mask is reversed",
                "test_command": "bash /out/repair_test.sh",
                "observed_before": "surviving weights became zero",
                "observed_after": "surviving weights remain non-zero",
                "passed": True,
            }
        )
    )
    attempt_root = tmp_path / "attempt"

    errors = SearchController.collect_repair_self_test(repair_out, attempt_root)

    assert errors == []
    assert (attempt_root / "artifacts" / "repair_test.sh").is_file()
    assert (attempt_root / "artifacts" / "repair_report.json").is_file()


def test_missing_repair_self_test_is_rejected_without_task_specific_logic(
    tmp_path: Path,
) -> None:
    repair_out = tmp_path / "repair-out"
    repair_out.mkdir()
    attempt_root = tmp_path / "attempt"

    errors = SearchController.collect_repair_self_test(repair_out, attempt_root)

    assert "repair Agent did not submit /out/repair_test.sh" in errors
    assert "repair Agent did not submit a valid /out/repair_report.json" in errors


def test_repair_restores_controller_proposal_when_worker_deletes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    controller.source_check = "warn"
    worker_out = tmp_path / "repair-out"
    artifacts = tmp_path / "candidate-artifacts"
    worker_out.mkdir()
    (worker_out / "candidate.patch").write_text("candidate patch\n")
    frozen = {
        "hypothesis": "retain the original scientific idea",
        "mechanism": "repair only its implementation",
        "changed_components": ["optimizer"],
        "change_categories": ["algorithm"],
        "run_params": {"learning_rate": 1e-5},
    }

    def accept_patch(
        _task_dir: Path,
        _overlay: object,
        _candidate_patch: Path,
        method_patch: Path,
    ) -> list[str]:
        method_patch.parent.mkdir(parents=True, exist_ok=True)
        method_patch.write_text(
            "diff --git a/rsi_method/method.py b/rsi_method/method.py\n"
        )
        return []

    monkeypatch.setattr(search_module, "verify_composite_patch", accept_patch)
    node = {"mode": "improve", "parent_ids": [0], "proposal": frozen}

    patch, manifest, errors = controller.validate_manifest(
        node,
        tmp_path / "node",
        worker_out=worker_out,
        artifacts_dir=artifacts,
        frozen_proposal=frozen,
    )

    assert errors == []
    assert patch is not None and manifest is not None
    assert json.loads((worker_out / "proposal.json").read_text()) == frozen
    assert json.loads(manifest.read_text())["proposal"] == frozen
    audit = json.loads((artifacts / "repair-proposal-audit.json").read_text())
    assert audit["controller_restored_original"] is True
    assert audit["worker_submitted"] is None


def test_repair_recovers_timed_out_agent_fingerprint_from_preflight(
    tmp_path: Path,
) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    node_dir = tmp_path / "node"
    agent_root = node_dir / "worker-logs" / "agent"
    agent_root.mkdir(parents=True)
    (node_dir / "artifacts").mkdir()
    (node_dir / "artifacts" / "worker-candidate.patch").write_text("patch\n")
    previous = node_dir / "attempts" / "attempt-001" / "artifacts"
    previous.mkdir(parents=True)
    failed_attempt_root = previous.parent
    fingerprint = "a" * 64
    (previous / "preflight.json").write_text(
        json.dumps({"workspace_sha256": fingerprint})
    )
    (agent_root / "state.json").write_text(
        json.dumps(
            {
                "session_id": "session-1",
                "status": "timed_out",
                "attempts": [{}],
            }
        )
    )
    packet, errors = controller.prepare_repair_session(
        {"node_id": 1, "proposal": {}},
        node_dir,
        {"attempt": 2, "root": str(node_dir / "attempts" / "attempt-002")},
        {"deadline_unix": time.time() + 60},
        failed_attempt_root,
    )

    assert not errors
    assert packet is not None
    state = json.loads((agent_root / "state.json").read_text())
    assert state["attempts"][-1]["workspace_sha256"] == fingerprint
    assert state["attempts"][-1]["workspace_sha256_source"] == "controller_preflight"
    request = json.loads(
        (node_dir / "attempts" / "attempt-002" / "artifacts" / "repair-request.json").read_text()
    )
    assert request["failed_run"] == {
        "container_path": "/failed-run",
        "read_only": True,
        "source_attempt": "attempt-001",
    }
    assert "failed_execution_errors" not in request
    assert "failed_execution_diagnostics" not in request
    instruction = (agent_root / "repair-instruction.md").read_text()
    assert "/failed-run" in instruction
    assert "Errors:" not in instruction
    assert "Bounded diagnostic tails:" not in instruction


def test_repair_worker_command_mounts_exact_failed_attempt(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    controller.assets = tmp_path / "assets"
    controller.image = None
    controller.image_check = "strict"
    controller.hardware_check = "strict"
    failed_attempt_root = tmp_path / "node" / "attempts" / "attempt-001"
    failed_attempt_root.mkdir(parents=True)

    command = controller.worker_command(
        tmp_path / "repair-out",
        tmp_path / "worker-logs",
        tmp_path / "instruction.md",
        evidence_context=tmp_path / "evidence",
        repair_context=failed_attempt_root,
    )

    assert command[1].endswith("/scripts/repair_runner.py")
    index = command.index("--repair-context")
    assert command[index + 1] == str(failed_attempt_root)
    evidence_index = command.index("--evidence-context")
    assert command[evidence_index + 1] == str(tmp_path / "evidence")


def test_repair_resume_receives_dedicated_instruction_in_final_command() -> None:
    generic = "Continue the same task from the preserved workspace state."
    dedicated = (
        "IMPLEMENTATION REPAIR ONLY: inspect /failed-run, create "
        "/out/repair_test.sh and /out/repair_report.json."
    )
    observed: dict[str, object] = {}

    class FakeAgentSpec:
        def resume_command(
            self,
            session_id: str,
            model: str,
            output_path: str,
            prompt: str,
        ) -> str:
            observed["resume_prompt"] = prompt
            return f"resume {session_id} {model} {output_path} --prompt {prompt}"

    def fake_official_run_agent(
        spec: object,
        container: str,
        *,
        instruction: str,
        **kwargs: object,
    ) -> int:
        observed["initial_instruction"] = instruction
        observed["container"] = container
        observed["command"] = spec.resume_command(  # type: ignore[attr-defined]
            "session-1",
            "deepseek-v4-flash-0731-cc",
            "/logs/attempt.jsonl",
            generic,
        )
        return 0

    wrapped = repair_aware_run_agent(fake_official_run_agent)
    status = wrapped(
        FakeAgentSpec(),
        "repair-container",
        instruction=dedicated,
        model="deepseek-v4-flash-0731-cc",
    )

    assert status == 0
    assert observed["initial_instruction"] == dedicated
    assert observed["resume_prompt"] == dedicated
    assert generic not in str(observed["command"])
    assert "/failed-run" in str(observed["command"])
    assert "repair_test.sh" in str(observed["command"])
    assert "repair_report.json" in str(observed["command"])


def test_run_repair_agent_uses_dedicated_repair_instruction(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    node_dir = tmp_path / "node"
    attempt_root = node_dir / "attempts" / "attempt-002"
    failed_attempt_root = node_dir / "attempts" / "attempt-001"
    attempt_root.mkdir(parents=True)
    failed_attempt_root.mkdir(parents=True)
    repair_instruction = node_dir / "worker-logs" / "agent" / "repair-instruction.md"
    repair_instruction.parent.mkdir(parents=True)
    repair_instruction.write_text("IMPLEMENTATION REPAIR ONLY\n")
    observed: dict[str, object] = {}

    controller.prepare_deadline = lambda *args, **kwargs: {  # type: ignore[method-assign]
        "deadline_unix": time.time() + 60
    }
    controller.prepare_repair_session = (  # type: ignore[method-assign]
        lambda *args, **kwargs: (repair_instruction, [])
    )

    def capture_worker_command(
        out: Path,
        logs: Path,
        instruction: Path,
        *,
        evidence_context: Path,
        repair_context: Path | None = None,
    ) -> list[str]:
        observed["instruction"] = instruction
        observed["evidence_context"] = evidence_context
        observed["repair_context"] = repair_context
        return ["true"]

    controller.worker_command = capture_worker_command  # type: ignore[method-assign]
    controller.execute_phase = lambda *args, **kwargs: None  # type: ignore[method-assign]
    controller.agent_infrastructure_error = (  # type: ignore[method-assign]
        lambda _attempt_root: "stop after command capture"
    )
    node = {"node_id": 1, "proposal": {"hypothesis": "fixed"}, "attempts": []}
    attempt = {"attempt": 2, "root": str(attempt_root)}

    _, _, errors = controller.run_repair_agent(
        {"elapsed_seconds": 0.0, "nodes": []},
        node,
        node_dir,
        attempt,
        failed_attempt_root,
    )

    assert observed["instruction"] == repair_instruction
    assert observed["instruction"] != node_dir / "instruction.md"
    assert observed["evidence_context"] == attempt_root / "repair-evidence"
    assert observed["repair_context"] == failed_attempt_root
    repair_index = json.loads(
        (attempt_root / "repair-evidence" / "context.json").read_text()
    )
    assert repair_index["failed_run"] == "/failed-run"
    assert repair_index["history_host"] == str(controller.run_root / "history")
    assert not (attempt_root / "repair-evidence" / "parents").exists()
    assert errors == [
        "repair Agent infrastructure failure: stop after command capture"
    ]


def test_gpu_settle_wait_is_charged_to_budget(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    samples = iter([False, True, True])
    controller.gpu_idle_sample = lambda: next(samples)  # type: ignore[method-assign]
    controller.save_state = lambda _state: None  # type: ignore[method-assign]
    state = {"elapsed_seconds": 0.0, "phase_seconds": {}}
    owner: dict = {}

    controller.wait_for_gpu_settle(state, owner, timeout=5.0)

    assert state["elapsed_seconds"] >= 2.0
    assert state["phase_seconds"]["gpu_settle"] >= 2.0
    assert owner["transition_receipts"][-1]["idle"] is True
    assert owner["transition_receipts"][-1]["samples"] == 3


def test_run_formal_recomposes_from_method_patch_only(tmp_path: Path) -> None:
    controller = bare_controller("opd_math_1p5b", tmp_path)
    controller.auto_formal = True
    controller.docker_runtime = "docker"
    best = controller.run_root / "best"
    best.mkdir(parents=True)
    patch = best / "candidate.patch"
    patch.write_text("already-composed formal patch\n")
    method_patch = best / "method.patch"
    method_patch.write_text("pure method patch\n")
    now = time.time()
    selection = {
        "winner": {
            "type": "candidate",
            "candidate_patch": str(patch),
            "method_patch": str(method_patch),
        },
        "formal_source_audit": {
            "accepted": True,
            "checked_unix": now,
            "formal_source_check": "strict",
        },
        "formal_asset_audit": {
            "accepted": True,
            "checked_unix": now,
            "formal_source_check": "strict",
        },
        "formal_execution": {
            "status": "pending",
            "trial_name": "opd-formal-regression",
        },
    }
    (controller.run_root / "selection.json").write_text(json.dumps(selection))
    composed_from = []
    formal_overlay = SimpleNamespace(identity=lambda: {"version": OVERLAY_VERSION})

    def compose(selected: Path, _best: Path):
        composed_from.append(selected)
        return patch, formal_overlay

    controller.compose_formal_patch = compose  # type: ignore[method-assign]
    controller.formal_argv = lambda *_args, **_kwargs: ["/usr/bin/true"]  # type: ignore[method-assign]
    controller.save_state = lambda _state: None  # type: ignore[method-assign]
    state = {"formal": selection["formal_execution"]}

    controller.run_formal(state)

    assert composed_from == [method_patch]
    assert state["status"] == "complete"
    assert state["formal"]["exit_code"] == 0


def test_formal_source_check_preserves_explicit_warn(tmp_path: Path) -> None:
    controller = bare_controller("opd_math_1p5b", tmp_path)
    controller.source_check = "warn"

    assert controller.resolved_formal_source_check(
        {"formal_source_check": "strict"},
        {"formal_source_check": "strict"},
    ) == "warn"


def test_formal_source_check_preserves_explicit_off(tmp_path: Path) -> None:
    controller = bare_controller("opd_math_1p5b", tmp_path)
    controller.source_check = "off"

    assert controller.resolved_formal_source_check(
        {"formal_source_check": "strict"},
        {"formal_source_check": "strict"},
    ) == "off"


def test_formal_source_check_allows_audited_strict_downgrade(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    controller.source_check = "strict"

    assert controller.resolved_formal_source_check(
        {"formal_source_check": "warn"},
        {"formal_source_check": "strict"},
    ) == "warn"


def test_run_formal_rebuilds_baseline_with_current_runtime(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    controller.auto_formal = True
    controller.docker_runtime = "docker"
    best = controller.run_root / "best"
    best.mkdir(parents=True)
    stale = best / "candidate.patch"
    stale.write_text("stale runtime patch\n")
    now = time.time()
    selection = {
        "winner": {
            "type": "baseline",
            "formal_patch": str(stale),
        },
        "formal_source_audit": {
            "accepted": True,
            "checked_unix": now,
            "formal_source_check": "strict",
        },
        "formal_asset_audit": {
            "accepted": True,
            "checked_unix": now,
            "formal_source_check": "strict",
        },
        "formal_execution": {
            "status": "pending",
            "trial_name": "ddpo-formal-regression",
        },
    }
    (controller.run_root / "selection.json").write_text(json.dumps(selection))
    composed_from = []
    current = best / "current-runtime.patch"
    current.write_text("current runtime patch\n")
    formal_overlay = SimpleNamespace(identity=lambda: {"version": OVERLAY_VERSION})

    def compose(selected, _best: Path):
        composed_from.append(selected)
        return current, formal_overlay

    controller.compose_formal_patch = compose  # type: ignore[method-assign]
    controller.formal_argv = lambda *_args, **_kwargs: ["/usr/bin/true"]  # type: ignore[method-assign]
    controller.save_state = lambda _state: None  # type: ignore[method-assign]
    state = {"formal": selection["formal_execution"]}

    controller.run_formal(state)

    assert composed_from == [None]
    assert state["status"] == "complete"


def write_valid_runtime(out: Path, controller: SearchController) -> dict:
    profile = controller.spec.timing_profile()
    started = time.time() - profile.training_budget_seconds
    deadline = {
        "started_unix": started,
        "optimization_deadline_unix": started + profile.optimization_seconds,
        "checkpoint_deadline_unix": started + profile.training_budget_seconds,
        "hard_deadline_unix": started + profile.training_watchdog_seconds,
    }
    out.mkdir()
    (out / "checkpoint").mkdir()
    (out / "runtime-deadline.json").write_text(json.dumps(deadline))
    (out / "training_completion.json").write_text(json.dumps({
        "status": "success", "run_exit_code": 0,
        "started_unix": started, "finished_unix": started + profile.training_budget_seconds,
    }))
    receipt = {
        "overlay_version": OVERLAY_VERSION,
        "task": controller.spec.name,
        "source": "controller_continuous_process_protocol",
        "execution_mode": controller.spec.timing_profile().execution_mode,
        "status": "success",
        "exit_reason": "normal",
        "exit_code": 0,
        "completed_units": 3,
        "checkpoint_valid": True,
        "checkpoint_errors": [],
        "checkpoint_finished_unix": deadline["checkpoint_deadline_unix"] - 1,
        "process_finished_unix": deadline["checkpoint_deadline_unix"],
        "metrics": {"peak_memory_mib": 100},
    }
    (out / "rsi_runtime_receipt.json").write_text(json.dumps(receipt))
    return receipt


def test_controller_accepts_only_normal_protocol_completion(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    out = tmp_path / "out"
    receipt = write_valid_runtime(out, controller)
    owner = {"phases": {"training": {"exit_code": 0}}}
    assert controller.training_errors(owner, out, baseline=False) == []
    receipt["exit_reason"] = "signal"
    (out / "rsi_runtime_receipt.json").write_text(json.dumps(receipt))
    assert any("normal protocol" in e for e in controller.training_errors(owner, out, baseline=False))


def test_preflight_checks_every_protected_path_and_plugin_boundary(tmp_path: Path) -> None:
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    shell = controller.preflight_shell()
    assert "protected_paths" in shell
    assert "candidate changed fixed framework or non-method file" in shell
    assert "editable_roots" in shell
    assert "python3 -m _rsi_runtime.protocol" in shell
    assert "diff --binary" in shell
    assert shell.count("find /workspace/rsi_method -type d -name __pycache__") == 2
    assert "-name '*.pyc'" in shell
    stage = "git -C /workspace add -A"
    indexed_diff = "'diff', '--cached', '--name-only'"
    assert stage in shell
    assert indexed_diff in shell
    assert shell.index(stage, shell.index("--self-test")) < shell.index(indexed_diff)


def test_repair_diagnostics_include_preflight_failure(tmp_path: Path) -> None:
    (tmp_path / "preflight.log").write_text("protected file mismatch\n")

    diagnostics = SearchController.collect_failure_diagnostics(tmp_path)

    assert diagnostics["preflight.log_tail"] == "protected file mismatch\n"
