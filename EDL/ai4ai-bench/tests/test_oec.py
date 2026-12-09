from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from rsi.oec.session import Toolbox
from rsi.oec.history import build_history, build_search_evidence, delta
from rsi.oec.adapter import planning_profile
from rsi.experience import attempt_failures, build_experience_card
from rsi.runtime_src.executor import _controlled_pythonpath
from rsi.oec.capabilities import (
    compact_capability_index,
    load_capability_index,
    validate_capability_sources,
)


def state(direction="max"):
    return {"baseline": {"valid": True, "metric": 5, "status": "complete"}, "nodes": [
        {"node_id": 1, "valid": True, "status": "complete", "metric": 6,
         "parent_ids": [0], "mode": "improve", "proposal": {"hypothesis": "objective change"}},
        {"node_id": 2, "valid": False, "status": "complete", "metric": None,
         "parent_ids": [1], "mode": "improve", "failure_stage": "training", "errors": ["failed"]},
    ]}


def plan(**changes):
    return dict(operation="improve_direction", primary_direction="shipped_baseline", primary_node=0,
        secondary_direction=None, secondary_node=None, target_component="objective",
        research_question="Can reward stabilization improve policy learning?",
        mechanism_hypothesis="reduce unstable reward gradients",
        evidence_basis=["the source branch has noisy reward updates"],
        preserve=["fixed data"], required_observations=["proxy score and gradient stability"],
        repeat_count=1, **changes)


def source(node, path=None):
    return {"code": "x" * (25000 if node == 0 else 20), "files": [{"path": "train.py", "sha256": "abc"}]}


def toolbox(memory=None):
    history = build_history(state(), "ddpo_sd15_aesthetic", "max")
    return Toolbox(history, {} if memory is None else memory, source, lambda node: {node, 0})


def test_repeated_reservation_locks_intent():
    box = toolbox()
    assert box.reserve([plan()])["accepted"]
    assert box.reserve([plan()])["accepted"]
    changed = plan(); changed["mechanism_hypothesis"] = "different research"
    with pytest.raises(ValueError, match="locks"):
        box.reserve([changed])


def test_reviewed_scientific_capability_indexes_cover_all_tasks():
    tasks = {
        "ddpo_sd15_aesthetic",
        "digress_qm9_graph_diffusion",
        "dpo_preference_alignment",
        "model_soup_clip_imagenetv2",
        "opd_math_1p5b",
        "openunlearning_tofu_npo_llama3p2_1b",
        "owl_wanda_opt6p7b_70pct",
        "ultrafeedback_bt_rm_rewardbench",
    }
    for task in tasks:
        index = load_capability_index(task)
        assert index["task"] == task and index["capabilities"]
        assert len(index["index_digest"]) == 64
        compact = compact_capability_index(index)
        assert all("core_sources" not in row for row in compact["capabilities"])


def test_capability_index_rejects_evaluator_paths(tmp_path):
    root = tmp_path / "catalog"
    root.mkdir()
    (root / "bad.json").write_text(json.dumps({
        "schema_version": 1,
        "task": "bad",
        "capabilities": [{
            "id": "bad_eval",
            "title": "bad",
            "summary": "bad",
            "scientific_role": "bad",
            "core_sources": [{"path": "harness/fast_eval.py", "symbols": []}],
            "supporting_sources": [],
            "inspect_when": [],
        }],
    }))
    with pytest.raises(ValueError, match="learning-code boundary|evaluator"):
        load_capability_index("bad", root)


def test_capability_source_validation_checks_symbols_and_records_hashes():
    index = {
        "schema_version": 1,
        "task": "example",
        "index_digest": "a" * 64,
        "capabilities": [{
            "id": "algorithm",
            "title": "Algorithm",
            "summary": "A learning algorithm.",
            "scientific_role": "Learning",
            "core_sources": [{"path": "algo.py", "symbols": ["Method", "Method.update"]}],
            "supporting_sources": [],
            "inspect_when": [],
        }],
    }
    code = "class Method:\n    def update(self):\n        return 1\n"
    source = lambda node, path: {"code": f"# FILE {path}\n{code}", "files": []}
    resolved = validate_capability_sources(index, source)
    item = resolved["capabilities"][0]["core_sources"][0]
    assert item["characters"] == len(code) and len(item["sha256"]) == 64
    assert len(resolved["source_digest"]) == 64


def test_planner_rejects_implementation_mechanics():
    box = toolbox()
    direct = plan()
    direct["required_observations"] = ["Modify train.py with a monkey-patch"]
    with pytest.raises(ValueError, match="research-intent boundary"):
        box.validate([direct])

    legal = plan()
    assert box.validate([legal]) == [legal]


def test_direction_history_no_failure_zero_and_gain_orientation():
    h = build_history(state(), "ddpo_sd15_aesthetic", "max")
    assert h["records"][1]["delta_vs_parent"] == 1
    assert h["records"][2]["score"] is None
    assert h["records"][2]["delta_vs_parent"] is None
    assert delta(4, 5, "min") == 1
    assert h["operations"]["improve"]["success_rate"] == .5
    s = state(); s["nodes"][0]["action_plan"] = {"operation": "new_direction", "primary_node": 0}
    history = build_history(s, "ddpo_sd15_aesthetic", "max")
    record = history["records"][1]
    assert record["delta_vs_parent"] is None and record["delta_vs_baseline"] == 1
    assert record["score_delta"] is None and record["beats_baseline"]
    evidence = build_search_evidence(history)
    assert evidence["by_operation"]["new_direction"]["improve_rate"] == 0
    assert evidence["by_operation"]["new_direction"]["baseline_win_rate"] == 1
    assert evidence["by_operation"]["new_direction"]["median_score_delta"] is None


def test_ai4ai_search_evidence_tracks_frontier_validity_repair_and_budget():
    value = state()
    value["nodes"][0].update(
        elapsed_seconds=100,
        implementation_executed=True,
        scientific_valid=True,
        implementation_review={
            "review_status": "complete",
            "implementation_executed": True,
            "plan_alignment": "matched",
            "implementation": {"summary": "Verified adaptive objective."},
            "family": {"name": "objective", "baseline_equivalent": False},
        },
    )
    value["nodes"][1].update(elapsed_seconds=300, repair_attempts=1)
    history = build_history(value, "ddpo_sd15_aesthetic", "max")
    evidence = build_search_evidence(
        history, remaining_seconds=1000, fallback_node_seconds=200
    )
    assert evidence["evidence_stage"] == "cold_start"
    assert evidence["attempt_count"] == 2
    assert evidence["valid_rate"] == pytest.approx(0.5)
    assert evidence["improve_rate"] == pytest.approx(0.5)
    assert evidence["frontier_hit_rate"] == pytest.approx(0.5)
    assert evidence["consecutive_non_frontier_attempts"] == 1
    assert evidence["program_failure_rate"] == pytest.approx(0.5)
    assert evidence["repair_attempt_rate"] == pytest.approx(0.5)
    assert evidence["repair_success_rate"] == pytest.approx(0.0)
    assert evidence["median_node_seconds"] == pytest.approx(200)
    assert evidence["estimated_remaining_nodes"] == 5
    assert evidence["by_operation"]["improve"]["attempts"] == 2
    assert evidence["by_operation"]["improve"]["improve_rate"] == pytest.approx(0.5)
    assert evidence["by_operation"]["improve"]["median_score_delta"] == pytest.approx(1.0)

    quality = evidence["implementation_quality"]
    assert quality["reviewed_count"] == 1
    assert quality["implementation_execution_rate"] == 1.0
    assert quality["plan_alignment_counts"] == {"matched": 1}
    assert evidence["by_operation"]["improve"]["implementation_quality"] == quality
    assert evidence["recent_actual_implementations"][0]["summary"] == "Verified adaptive objective."

def test_crossover_routes_and_new_direction():
    box = toolbox()
    box.history["directions"] += [
        {"direction_key": "one", "representative_node": 3},
        {"direction_key": "two", "representative_node": 4}]
    p = plan(); p.update(operation="crossover", primary_direction="one", primary_node=3,
        secondary_direction="two", secondary_node=4, crossover_mode="component_transfer", compatibility="shared artifact")
    assert box.validate([p]) == [p]
    box.ancestor = lambda node: {0, 3, node}
    with pytest.raises(ValueError, match="unrelated"):
        box.validate([p])
    p = plan(); p["operation"] = "new_direction"
    p["novelty_axis"] = "new reward family"
    # Different hypotheses can share a component or macro algorithm. An exact


def test_portfolio_size_and_two_new_directions():
    history = build_history(state(), "ddpo_sd15_aesthetic", "max")
    box = Toolbox(history, {}, source, lambda node: {node, 0}, max_plan_count=2)
    first = plan()
    second = plan()
    second.update(
        target_component="sampling_policy",
        mechanism_hypothesis="improve trajectory diversity",
    )
    assert box.validate([first]) == [first]
    assert box.validate([first, second]) == [first, second]

    new_one = dict(first, operation="new_direction", novelty_axis="new objective family")
    new_two = dict(second, operation="new_direction", novelty_axis="new sampling family")
    assert len(box.validate([new_one, new_two])) == 2


def test_recovered_owl_errors_are_phase_local():
    owner = {"node_id": 1, "status": "complete", "valid": True, "metric": 18, "attempts": [
        {"attempt": 1, "failure_stage": "preflight", "errors": ["candidate changed non-plugin or protected file: owl/lib/prune_all.py"]},
        {"attempt": 2, "failure_stage": "training", "errors": ["training failed",
            "training produced no /out/checkpoint", "runtime checkpoint validation failed: ProtocolError: task process exited with code 1"],
         "diagnostics": {"preflight.log_tail": "old protected file error", "training.log_tail": "ConnectionError: Offline mode is enabled",
                         "repair_report": "old preflight failure"}},
        {"attempt": 3, "valid": True}]}
    failures = attempt_failures(owner)
    assert [f["error_type"] for f in failures] == ["preflight_failed", "training_failed"]
    assert all(f["recovered"] for f in failures)
    card = build_experience_card(owner=owner, task="owl_wanda_opt6p7b_70pct", direction="min", previous_cards=[])
    assert card["error_type"] is None and len(card["attempt_failures"]) == 2


def test_pythonpath_all_tasks_and_times_unchanged():
    from rsi.overlay import TASK_RUNTIME_CONTRACTS
    from rsi.tasks import get_task
    for task, contract in TASK_RUNTIME_CONTRACTS.items():
        path = _controlled_pythonpath(SimpleNamespace(contract=contract), {"PYTHONPATH": "/original"})
        assert path.split(":")[0] == "/workspace/rsi_method"
        assert "/original" in path
        profile = get_task(task).timing_profile()
        assert "planner" not in profile.payload()
        assert planning_profile(profile.agent_target_seconds)["watchdog_seconds"] == 1200
    from rsi.oec.prompt import WORKER_HANDOFF
    assert "scientific_capabilities" not in WORKER_HANDOFF


def test_adapter_reserved_plan_recovery_does_not_repeat_llm(tmp_path, monkeypatch):
    from test_search import bare_controller
    from rsi.oec import adapter
    c = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    c.run_root.mkdir(parents=True)
    c.state_path = c.run_root / "state.json"
    c._experience_patch_text = lambda _: ""
    c.program_for_node = lambda n: SimpleNamespace(metadata={"node_id": n, "patch_path": None})
    state_value = {"baseline": {"valid": True, "metric": 5, "status": "complete"}, "nodes": []}
    first = plan()
    first.update(operation="new_direction", target_component="reward_objective",
                 novelty_axis="new reward family")
    second = plan()
    second.update(target_component="sampling_policy",
                  mechanism_hypothesis="improve trajectory diversity")
    proposals = [first, second]
    calls = []
    def cc_plan(**kwargs):
        calls.append(1)
        box = Toolbox(kwargs["history"], kwargs["session"].setdefault("tools", {}),
                      kwargs["source"], kwargs["ancestor"], max_plan_count=2)
        box.reserve(proposals)
        kwargs["session"]["plans"] = kwargs["session"]["tools"]["reservation"]
        return kwargs["session"]["plans"]
    monkeypatch.setattr(adapter, "run_cc_planning", cc_plan)
    monkeypatch.setattr(adapter, "ImageSources", lambda *args: source)
    monkeypatch.setattr(adapter, "load_capability_index", lambda task: {
        "schema_version": 1,
        "task": task,
        "index_digest": "c" * 64,
        "source_digest": "d" * 64,
        "capabilities": [],
    })
    monkeypatch.setattr(
        adapter, "validate_capability_sources", lambda index, source: index
    )
    real_new = c.new_node
    def interrupted(*args):
        raise RuntimeError("simulated process interruption before node commit")
    c.new_node = interrupted
    with pytest.raises(RuntimeError, match="interruption"):
        adapter.plan_node(c, state_value)
    assert not state_value["nodes"] and len(calls) == 1
    spent = state_value["elapsed_seconds"]
    c.new_node = real_new
    node = adapter.plan_node(c, state_value)
    assert len(calls) == 1 and len(state_value["nodes"]) == 1
    assert node["action_plan"]["plan_id"] == "plan-001-01" and node["parent_ids"] == [0]
    assert state_value["pending_oec_portfolio"]["next_index"] == 1
    assert state_value["elapsed_seconds"] >= spent
    assert node["selection_receipt"]["policy"] == "oec_micro_portfolio"
    node["status"] = "complete"
    second_node = adapter.plan_node(c, state_value)
    assert len(calls) == 1 and len(state_value["nodes"]) == 2
    assert second_node["action_plan"]["plan_id"] == "plan-001-02"
    assert "pending_oec_portfolio" not in state_value
    context = json.loads((c.run_root / "planning/plan-001/context.json").read_text())
    assert "search_evidence" in context
    assert context["portfolio_request"]["max_plan_count"] == 2
    from rsi.search import SEARCH_POLICY_VERSION
    assert context["search_policy_version"] == SEARCH_POLICY_VERSION
    assert context["scientific_capabilities"]["index_digest"] == "c" * 64
    assert (c.run_root / "planning/plan-001/audit/history-index.json").is_file()
    assert not (c.run_root / "planning/plan-001/audit/history.json").exists()


def test_plan_nodes_consumes_one_dynamic_two_plan_portfolio(tmp_path, monkeypatch):
    from test_search import bare_controller
    from rsi.oec import adapter
    c = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    c.run_root.mkdir(parents=True)
    c.state_path = c.run_root / "state.json"
    c.program_for_node = lambda n: SimpleNamespace(metadata={"node_id": n, "patch_path": None})
    first, second = plan(), plan()
    first["plan_id"] = "plan-002-01"
    second.update(
        plan_id="plan-002-02",
        target_component="sampling_policy",
        mechanism_hypothesis="improve sampling diversity",
    )
    plans = [first, second]
    state_value = {
        "elapsed_seconds": 100.0,
        "baseline": {"valid": True, "metric": 5, "status": "complete"},
        "nodes": [],
        "planning": {"2": {"status": "planned", "elapsed_seconds": 10.0}},
        "pending_oec_portfolio": {
            "portfolio_id": "plan-002",
            "owner_key": "2",
            "root": str(c.run_root / "planning" / "plan-002"),
            "plans": plans,
            "next_index": 0,
            "consumed_node_ids": [],
            "planning_seconds_per_plan": 5.0,
        },
    }
    monkeypatch.setattr(adapter, "plan_node", lambda controller, state: adapter._consume_pending(controller, state))
    nodes = adapter.plan_nodes(c, state_value)
    assert [node["node_id"] for node in nodes] == [1, 2]
    assert [node["action_plan"]["plan_id"] for node in nodes] == ["plan-002-01", "plan-002-02"]
    assert "pending_oec_portfolio" not in state_value


def test_pending_portfolio_is_not_admitted_after_global_deadline(tmp_path):
    from test_search import bare_controller
    from rsi.oec import adapter
    c = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    c.run_root.mkdir(parents=True)
    c.state_path = c.run_root / "state.json"
    planning_root = c.run_root / "planning" / "plan-001"
    planning_root.mkdir(parents=True)
    pending_plan = plan()
    pending_plan["plan_id"] = "plan-001-02"
    state_value = {
        "baseline": {"valid": True, "metric": 5, "status": "complete"},
        "nodes": [],
        "elapsed_seconds": c.budget,
        "planning": {"1": {"elapsed_seconds": 10}},
        "pending_oec_portfolio": {
            "portfolio_id": "plan-001",
            "owner_key": "1",
            "root": str(planning_root),
            "plans": [pending_plan],
            "next_index": 0,
            "consumed_node_ids": [],
            "planning_seconds_per_plan": 10,
            "steps": 1,
            "inspected_source_hashes": {},
        },
    }
    assert adapter.plan_node(c, state_value) is None
    assert state_value["nodes"] == []
    assert "pending_oec_portfolio" not in state_value
    assert state_value["unconsumed_oec_portfolios"][0]["unconsumed_reason"] == "global admission deadline reached"


def test_environment_errors_do_not_capture_candidate_offline_failure(tmp_path):
    from rsi.search import SearchController
    log = tmp_path / "training.log"
    log.write_text("ConnectionError: Couldn't reach Hugging Face: Offline mode is enabled")
    assert SearchController.replay_infrastructure_error(tmp_path, "training") is None
    log.write_text("docker: Error response from daemon: pull access denied")
    assert SearchController.replay_infrastructure_error(tmp_path, "training") is not None


def test_repair_requires_an_admitted_candidate_and_replay_failure():
    from rsi.search import SearchController

    errors = ["candidate preflight exited 1"]
    assert not SearchController.repairable_execution_failure(
        errors,
        None,
        {},
        candidate_admitted=False,
        failure_stage="preflight",
    )
    assert not SearchController.repairable_execution_failure(
        ["worker did not submit proposal.json"],
        None,
        {},
        candidate_admitted=False,
        failure_stage="agent_design",
    )
    assert SearchController.repairable_execution_failure(
        errors,
        None,
        {},
        candidate_admitted=True,
        failure_stage="preflight",
    )


def test_planning_submission_and_clean_cpu_replay(tmp_path):
    """Synthetic worker/evaluator; real patch validation and one-process runtime."""
    import hashlib
    import shutil
    import subprocess
    from test_overlay import (make_task, apply, git, runtime_env,
                              write_deadline, module_command, TASK)
    from rsi.overlay import (
        METHOD_CANDIDATE_DIRECTORY,
        build_runtime_overlay,
        verify_composite_patch,
    )
    from scripts.submission_stop_hook import submission_error, proposal_error
    task = make_task(tmp_path)
    overlay = build_runtime_overlay(task, TASK, tmp_path / "overlay")
    work, replay = tmp_path/"design", tmp_path/"replay"
    shutil.copytree(task/"solution", work)
    apply(work, overlay.path)
    plan_path = Path(METHOD_CANDIDATE_DIRECTORY)/"recipe.py"
    candidate_plan = work/plan_path
    candidate_plan.write_text(
        candidate_plan.read_text() + "\nSCIENTIFIC_TEST_MARKER = True\n"
    )
    box = toolbox()
    box.source = lambda *_: {"code": (task/"solution/run.sh").read_text(), "files": []}
    box.reserve([plan()])
    git(work, "add", "-A")
    submitted = tmp_path/"submission"
    submitted.mkdir()
    patch = submitted/"candidate.patch"
    patch.write_text(git(work, "diff", "--cached", "--binary", "HEAD").stdout)
    (submitted/"submit.json").write_text(json.dumps({"schema_version": 1, "receipt_type": "submission",
        "origin": "agent_explicit", "patch_bytes": patch.stat().st_size,
        "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest()}))
    (submitted/"proposal.json").write_text(json.dumps({"hypothesis": "synthetic handoff",
        "mechanism": "exercise clean replay", "changed_components": ["method"],
        "change_categories": ["objective"], "run_params": {}}))
    assert submission_error(submitted) is None and proposal_error(submitted) is None
    assert verify_composite_patch(task, overlay, patch, tmp_path/"method.patch") == []
    shutil.copytree(task/"solution", replay)
    apply(replay, patch)
    assert (replay/plan_path).read_bytes() == candidate_plan.read_bytes()
    replay_run = replay/"rsi_method/_adapter/run.sh"
    replay_run.write_text(
        replay_run.read_text().replace(
            "/workspace/rsi_method/candidate_solution",
            str(replay/"rsi_method/candidate_solution"),
        ).replace(
            "/workspace/rsi_method/_adapter/runtime_guard.py",
            str(replay/"rsi_method/_adapter/runtime_guard.py"),
        )
    )
    replay_method = replay/"rsi_method/method.py"
    replay_method.write_text(
        replay_method.read_text().replace(
            "/workspace/rsi_method/_adapter/run.sh", str(replay_run)
        )
    )
    out, deadline = tmp_path/"out", tmp_path/"deadline.json"
    write_deadline(deadline)
    result = subprocess.run(module_command(TASK), cwd=replay,
        env=runtime_env(replay, out, deadline), capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert (out/"method-work/native-run/process-start-count.txt").read_text() == "1"
    assert (out/"checkpoints/checkpoint-7/adapter_model.safetensors").is_file()
