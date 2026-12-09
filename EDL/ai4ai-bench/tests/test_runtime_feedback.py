from __future__ import annotations

from pathlib import Path
import json

import pytest

from rsi.implementation_review import (
    controller_execution_facts, _existing_family_profiles,
)
from rsi.oec.history import build_history, build_search_evidence
from rsi.runtime_observations import reported_runtime_observations


def test_review_uses_executed_environment_without_scores_or_credentials(tmp_path: Path):
    patch = tmp_path / "method.patch"
    patch.write_text("+scientific change\n")
    node = {
        "metric": 98765.4321,
        "candidate_admission": {"accepted": True},
        "runtime_receipt": {
            "status": "success", "baseline": False,
            "source": "controller_continuous_process_protocol",
            "completed_units": 72, "checkpoint_valid": True,
            "metrics": {"implementation_path": "/workspace/rsi_method/method.py"},
            "process": {
                "controller_environment": {
                    "MAX_WALL_TIME_SECONDS": "570", "DEADLINE_RESERVE_SECONDS": "30",
                    "API_KEY": "credential-one", "HF_TOKEN": "credential-two",
                    "AUTH_TOKEN": "credential-three", "MAX_NEW_TOKENS": "12288",
                },
                "method_environment": {"SEARCH_IMAGES": "700", "ADMISSION_MIN_IMPROVEMENT": "0.0005"},
                "log_tail": "final score 98765.4321",
            },
        },
    }
    facts = controller_execution_facts(node, patch)
    assert facts["controller_execution_proven"] is True
    assert facts["runtime_controller_environment"] == {
        "MAX_WALL_TIME_SECONDS": "570", "DEADLINE_RESERVE_SECONDS": "30",
        "MAX_NEW_TOKENS": "12288",
    }
    assert facts["runtime_method_environment"]["SEARCH_IMAGES"] == "700"
    assert "credential-" not in json.dumps(facts)


def test_review_environment_comes_from_last_attempt_and_handles_legacy_receipt(tmp_path: Path):
    patch = tmp_path / "method.patch"
    patch.write_text("+change\n")
    node = {"attempts": [
        {"runtime_receipt": {"process": {"method_environment": {"MODE": "old"}}}},
        {"runtime_receipt": {"process": {"method_environment": {"MODE": "repaired"}}}},
    ]}
    assert controller_execution_facts(node, patch)["runtime_method_environment"] == {"MODE": "repaired"}
    assert controller_execution_facts({}, patch)["runtime_controller_environment"] == {}


def _node(node_id, score, finished, *, running=False):
    return {
        "node_id": node_id, "status": "running" if running else "complete",
        "valid": True, "metric": score, "mode": "improve", "parent_ids": [0],
        "phases": {"implementation_review": {"finished_unix": finished}},
        "attempts": [{"phases": {"evaluation": {"finished_unix": finished - 10}}}],
    }


@pytest.mark.parametrize("direction,scores", [
    ("max", [68.428022, 69.234233, 67.455161]),
    ("min", [69.4, 68.1, 70.5]),
])
def test_history_matches_real_parallel_completion_order(direction, scores):
    state = {
        "baseline": {"status": "complete", "valid": True, "metric": 68.867},
        "nodes": [_node(1, scores[0], 100), _node(2, scores[1], 300), _node(3, scores[2], 200)],
    }
    history = build_history(state, "ultrafeedback_bt_rm_rewardbench", direction)
    rows = [row for row in history["records"] if row["node_id"]]
    assert [row["node_id"] for row in rows] == [1, 3, 2]
    assert rows[-1]["frontier_hit"] is True
    sign = 1 if direction == "max" else -1
    assert rows[1]["delta_vs_global_best"] == pytest.approx((scores[2] - 68.867) * sign)
    assert build_search_evidence(history)["consecutive_non_frontier_attempts"] == 0


def test_history_includes_repair_completion_and_excludes_running_node():
    early = _node(1, 6.0, 100)
    early["attempts"].append({"phases": {"agent": {"finished_unix": 250}}})
    state = {
        "baseline": {"status": "complete", "valid": True, "metric": 5.0},
        "nodes": [early, _node(2, 7.0, 200), _node(3, 8.0, 400, running=True)],
    }
    history = build_history(state, "ddpo_sd15_aesthetic", "max")
    assert [row["node_id"] for row in history["records"]] == [0, 2, 1]


def test_history_retains_legacy_order_without_complete_timing_evidence():
    legacy = _node(1, 6.0, 100)
    legacy.pop("phases")
    legacy.pop("attempts")
    state = {
        "baseline": {"status": "complete", "valid": True, "metric": 5.0},
        "nodes": [legacy, _node(2, 7.0, 50)],
    }
    assert [row["node_id"] for row in build_history(state, "ddpo_sd15_aesthetic", "max")["records"]] == [0, 1, 2]


def test_program_failure_rate_includes_repaired_execution_errors():
    repaired = _node(1, 0.696, 100)
    repaired["repair_attempts"] = 1
    repaired["attempts"].insert(0, {
        "failure_stage": "training", "errors": ["NameError: missing helper"],
    })
    state = {
        "baseline": {"status": "complete", "valid": True, "metric": 0.688},
        "nodes": [repaired, _node(2, 0.688, 200)],
    }
    evidence = build_search_evidence(build_history(state, "model_soup_clip_imagenetv2", "max"))
    assert evidence["valid_rate"] == 1.0
    assert evidence["program_failure_rate"] == 0.5
    assert evidence["repair_attempt_rate"] == 0.5


@pytest.mark.parametrize("failure", [
    {"failure_stage": "implementation_review", "error_type": "implementation_not_executed"},
    {"failure_stage": "training", "error_type": "training_failed", "infrastructure_error": "image authentication"},
    {"failure_stage": "training", "error_type": "framework_log_collection_race"},
    {"failure_stage": "agent_design", "error_type": "submission_missing"},
])
def test_program_failure_rate_does_not_invent_candidate_execution_errors(failure):
    history = {"records": [
        {"node_id": 1, "valid": False, "operation": "improve", "failures": [failure]},
    ]}
    evidence = build_search_evidence(history)
    assert evidence["valid_rate"] == 0.0
    assert evidence["program_failure_rate"] == 0.0


def test_family_profiles_preserve_anchor_and_actual_parent_without_unbounded_variants():
    def reviewed(node_id, summary):
        return {"node_id": node_id, "implementation_review": {
            "review_status": "complete", "implementation_executed": True,
            "family": {"name": "reweighted_bradley_terry_pairwise_reward_model"},
            "implementation": {"summary": summary},
        }}
    state = {"nodes": [
        reviewed(1, "Absolute-confidence focal weighting."),
        reviewed(2, "The same focal weight with an EMA mean normalizer."),
        reviewed(3, "Relative stream difficulty transformed through tanh."),
    ]}
    profiles = _existing_family_profiles(state, "ultrafeedback_bt_rm_rewardbench", [2])
    examples = [p for p in profiles if p["name"] == "reweighted_bradley_terry_pairwise_reward_model"]
    assert [(p["node_id"], p["profile_role"]) for p in examples] == [
        (1, "family_anchor"), (2, "selected_parent"),
    ]
    assert examples[0]["summary"] == "Absolute-confidence focal weighting."
    assert len(_existing_family_profiles(state, "ultrafeedback_bt_rm_rewardbench")) == 2
    same = _existing_family_profiles(state, "ultrafeedback_bt_rm_rewardbench", [1])
    assert [p for p in same if p["node_id"] == 1][0]["profile_role"] == "family_anchor_and_parent"


def test_repair_prompt_explains_clean_replay_file_transfer(tmp_path):
    import time
    from types import SimpleNamespace
    from rsi.search import SearchController
    controller = object.__new__(SearchController)
    controller.spec = SimpleNamespace(name="digress_qm9_graph_diffusion")
    node_dir = tmp_path / "node"
    agent_root = node_dir / "worker-logs" / "agent"
    agent_root.mkdir(parents=True)
    (node_dir / "artifacts").mkdir()
    (node_dir / "artifacts" / "worker-candidate.patch").write_text("patch\n")
    (agent_root / "state.json").write_text(json.dumps({
        "session_id": "original", "status": "completed",
        "attempts": [{"workspace_sha256": "a" * 64}],
    }))
    failed = node_dir / "attempts" / "attempt-001"
    failed.mkdir(parents=True)
    path, errors = controller.prepare_repair_session(
        {"node_id": 1, "proposal": {}}, node_dir,
        {"attempt": 2, "root": str(node_dir / "attempts" / "attempt-002")},
        {"deadline_unix": time.time() + 60}, failed,
    )
    assert not errors
    text = path.read_text()
    assert "Only this script is copied from /out into clean replay" in text
    assert "embed helper code in it or include helpers in your submitted editable files" in text
    assert "Other ad hoc /out files will not exist there" in text


@pytest.mark.parametrize("summary,expected", [
    (
        {"accepted": False, "fit_ok": True, "accept_ok": False,
         "n_members": 2, "coefficient_weights": {"model_60": 0.5, "model_69": 0.5},
         "selected_proxy": 0.696, "API_KEY": "do-not-forward"},
        {"accepted": False, "fit_ok": True, "accept_ok": False, "n_members": 2,
         "reported_coefficient_count": 2, "reported_equal_coefficients": True},
    ),
    (
        {"validated": False, "fit_rounds": 11, "accept_rounds": 8,
         "max_departure_from_uniform": 0.0, "selected": ["private-member-name"] * 72,
         "coefficients": {str(i): 1 / 72 for i in range(72)}, "uniform_proxy": 0.688},
        {"validated": False, "fit_rounds": 11, "accept_rounds": 8,
         "max_departure_from_uniform": 0.0, "reported_selected_member_count": 72,
         "reported_coefficient_count": 72, "reported_equal_coefficients": True},
    ),
    (
        {"adapter_sha256": "a" * 64, "wall_clock_stop": True,
         "checkpoint": "/private/path", "score": 12345.6789},
        {"reported_adapter_sha256": "a" * 64, "wall_clock_stop": True},
    ),
])
@pytest.mark.parametrize("pretty", [False, True])
def test_native_observations_are_bounded_and_score_blind(summary, expected, pretty):
    log = "unstructured score 99999.9999 and secret-value\n" + json.dumps(
        summary, indent=2 if pretty else None
    ) + "\n/out/checkpoints/checkpoint-72\n"
    observations = reported_runtime_observations({"process": {"log_tail": log}})
    assert observations == expected
    rendered = json.dumps(observations)
    for private in ("do-not-forward", "private-member-name", "/private/path", "99999.9999", "12345.6789"):
        assert private not in rendered


def test_native_observations_use_last_complete_root_not_nested_or_truncated_data():
    log = json.dumps({"accepted": True}) + "\n" + json.dumps({
        "accepted": False, "metrics": {"accepted": True, "score": 54321.12345},
    }, indent=2) + '\n{"accepted": true, "unfinished":'
    assert reported_runtime_observations({"process": {"log_tail": log}}) == {"accepted": False}


@pytest.mark.parametrize("receipt", [{}, {"process": []}, {"process": {"log_tail": "opaque"}}])
def test_missing_native_observations_are_not_invented(receipt):
    assert reported_runtime_observations(receipt) == {}


def test_native_observations_omit_wrong_types_and_nonfinite_values():
    summary = {"accepted": "false", "admitted": True, "fit_rounds": float("nan"),
               "accept_rounds": float("inf"), "ingredients": 10 ** 1000,
               "adapter_sha256": "not-a-hash", "coefficients": {"a": "secret"}}
    assert reported_runtime_observations({"process": {"log_tail": json.dumps(summary)}}) == {}


@pytest.mark.parametrize("key", ["coefficient_weights", "exported_weights", "coefficients"])
@pytest.mark.parametrize("representation", ["vector", "mapping", "named_pairs", "indexed_pairs"])
@pytest.mark.parametrize("values,equal", [([0.5, 0.5], True), ([0.1, 0.9], False)])
def test_coefficient_observations_are_representation_independent(key, representation, values, equal):
    weights = {
        "vector": values,
        "mapping": {str(i): value for i, value in enumerate(values)},
        "named_pairs": [[str(i), value] for i, value in enumerate(values)],
        "indexed_pairs": [[i, value] for i, value in enumerate(values)],
    }[representation]
    summary = {key: weights, "score": 98765.4321, "checkpoint": "/private/model.pt"}
    result = reported_runtime_observations({"process": {"log_tail": json.dumps(summary)}})
    assert result == {
        "reported_coefficient_count": 2, "reported_equal_coefficients": equal,
    }
    assert "98765.4321" not in json.dumps(result) and "/private" not in json.dumps(result)


@pytest.mark.parametrize("values", [[], [True, False], [0.5, None], [[0.5]],
                                    [float("nan"), 1], [float("inf"), 1]])
def test_coefficient_vectors_reject_non_numeric_or_non_finite_entries(values):
    summary = {"coefficients": values}
    assert reported_runtime_observations({"process": {"log_tail": json.dumps(summary)}}) == {}


@pytest.mark.parametrize("weights", [
    [["a", 0.5], ["a", 0.5]], [[True, 0.5]],
    [["a", "0.5"]], [["a", None]], [["a", float("nan")]],
    [["a", float("inf")]], [["a", 0.5, 0.5]], [["a", 0.5], 0.5],
])
def test_coefficient_pairs_reject_ambiguous_or_invalid_data(weights):
    receipt = {"process": {"log_tail": json.dumps({"coefficients": weights})}}
    assert reported_runtime_observations(receipt) == {}


def test_native_decisions_preserve_realized_rejections_without_scores_or_free_text():
    summary = {
        "coefficients": {"decision": "reject", "signed": False, "best_accept": 0.7015},
        "group_coefficients": {"decision": "reject", "reason": "private free text"},
        "sampler": {"validated": True},
        "secret": {"decision": "accept"},
        "unsafe/path": {"decision": "accept"},
        "other": {"decision": "arbitrary text"},
    }
    facts = reported_runtime_observations({"process": {"log_tail": json.dumps(summary)}})
    assert facts == {"reported_branch_decisions": {
        "coefficients.decision": "reject",
        "group_coefficients.decision": "reject",
        "sampler.validated": True,
    }}
    rendered = json.dumps(facts)
    assert "0.7015" not in rendered and "private free text" not in rendered


def test_native_decisions_have_explicit_size_limit_and_no_nested_array_scan():
    summary = {f"branch_{i:02d}": {"decision": "accept"} for i in range(20)}
    summary["events"] = [{"decision": "reject"}]
    summary["deep"] = {"a": {"b": {"c": {"decision": "reject"}}}}
    facts = reported_runtime_observations({"process": {"log_tail": json.dumps(summary)}})
    assert len(facts["reported_branch_decisions"]) == 16
    assert facts["reported_branch_decisions_omitted"] == 4
    assert "events" not in json.dumps(facts) and "deep" not in json.dumps(facts)


@pytest.mark.parametrize("task,direction", [
    ("ddpo_sd15_aesthetic", "max"), ("digress_qm9_graph_diffusion", "min"),
    ("dpo_preference_alignment", "max"), ("model_soup_clip_imagenetv2", "max"),
    ("opd_math_1p5b", "max"), ("openunlearning_tofu_npo_llama3p2_1b", "max"),
    ("owl_wanda_opt6p7b_70pct", "min"), ("ultrafeedback_bt_rm_rewardbench", "max"),
])
def test_native_decisions_reach_planner_and_parent_evidence_without_a_new_gate(task, direction):
    from rsi.evidence import evidence_record
    node = _node(1, 0.7, 100)
    node["attempts"] = [
        {"runtime_receipt": {"process": {"log_tail": '{"accepted": true}'}}},
        {"runtime_receipt": {"process": {"log_tail": json.dumps({
            "coefficients": {"decision": "reject", "score": 999999.123},
            "credential": "private", "global_step": 12,
        })}}},
    ]
    state = {"baseline": {"valid": True, "metric": 0.6, "status": "complete"}, "nodes": [node]}
    expected = {"global_step": 12, "reported_branch_decisions": {"coefficients.decision": "reject"}}
    history = build_history(state, task, direction)
    record = next(row for row in history["records"] if row["node_id"] == 1)
    representative = next(row for row in history["directions"] if row["representative_node"] == 1)
    assert record["runtime_reported_observations"] == expected
    assert representative["representative_implementation"]["runtime_reported_observations"] == expected
    assert build_search_evidence(history)["recent_actual_implementations"][0]["runtime_reported_observations"] == expected
    assert evidence_record(node)["runtime_reported_observations"] == expected
    assert record["valid"] is True and record["score"] == 0.7
    assert "999999.123" not in json.dumps(history) and "private" not in json.dumps(history)


def test_unreported_runtime_decisions_do_not_create_placeholder_fields():
    from rsi.evidence import evidence_record
    node = _node(1, 0.7, 100)
    history = build_history({"baseline": {}, "nodes": [node]}, "ddpo_sd15_aesthetic", "max")
    assert all("runtime_reported_observations" not in row for row in history["records"])
    assert "runtime_reported_observations" not in evidence_record(node)


def test_review_and_parent_profiles_receive_observations_without_ranking_or_gates(tmp_path):
    patch = tmp_path / "method.patch"
    patch.write_text("+real implementation\n")
    parent = {
        "node_id": 1,
        "runtime_receipt": {"process": {"log_tail": json.dumps({"adapter_sha256": "a" * 64})}},
        "implementation_review": {
            "review_status": "complete", "implementation_executed": True,
            "family": {"name": "prompt_mixture_ddpo"},
            "implementation": {"summary": "A fixed prompt mixture."},
        },
    }
    node = {"runtime_receipt": {"process": {"log_tail": json.dumps({
        "accepted": False, "score": 99999.9999,
    })}}}
    facts = controller_execution_facts(node, patch)
    assert facts["runtime_reported_observations"] == {"accepted": False}
    assert facts["controller_execution_proven"] is False
    profiles = _existing_family_profiles({"nodes": [parent]}, "ddpo_sd15_aesthetic")
    profile = next(p for p in profiles if p["name"] == "prompt_mixture_ddpo")
    assert profile["runtime_reported_observations"] == {"reported_adapter_sha256": "a" * 64}


@pytest.mark.parametrize("task", [
    "ddpo_sd15_aesthetic", "digress_qm9_graph_diffusion", "dpo_preference_alignment",
    "model_soup_clip_imagenetv2", "opd_math_1p5b",
    "openunlearning_tofu_npo_llama3p2_1b", "owl_wanda_opt6p7b_70pct",
    "ultrafeedback_bt_rm_rewardbench",
])
def test_artifact_handoff_is_explained_before_candidate_design(tmp_path, task):
    import time
    from test_search import bare_controller
    controller = bare_controller(task, tmp_path)
    contract = controller.artifact_evaluation_contract()
    assert "does not inherit the training workspace or candidate code" in contract
    assert "training-only mechanism must be described as training-only" in contract
    if task == "digress_qm9_graph_diffusion":
        assert "pristine DiscreteDenoisingDiffusion" in contract
        assert "strictly checks checkpoint state_dict keys and shapes" in contract
        assert "Omitting newly learned state" in contract
        assert "only betas is a registered buffer" in contract
        assert "not recomputed when state_dict is loaded" in contract
        assert "Helpers remain in the plugin" in controller.task_method_contract()
        assert "rsi_method.candidate_solution" in controller.task_method_contract()
    node_dir = controller.nodes_dir / "node-001"
    (node_dir / "worker-logs").mkdir(parents=True)
    now = int(time.time())
    prompt = controller.make_prompt(
        {"elapsed_seconds": 0, "nodes": [], "baseline": {"node_id": 0, "valid": True}},
        "improve", [0], node_dir,
        {"started_unix": now, "target_deadline_unix": now + 900,
         "hard_deadline_unix": now + 1800},
    ).read_text()
    assert contract in prompt
    assert "Inside the copied solution you may change initialization" in prompt


@pytest.mark.parametrize("task", [
    "ddpo_sd15_aesthetic", "digress_qm9_graph_diffusion", "dpo_preference_alignment",
    "model_soup_clip_imagenetv2", "opd_math_1p5b",
    "openunlearning_tofu_npo_llama3p2_1b", "owl_wanda_opt6p7b_70pct",
    "ultrafeedback_bt_rm_rewardbench",
])
def test_auxiliary_diagnostic_defect_is_not_a_blanket_untested_hypothesis(task):
    summary = "The causal intervention ran; the auxiliary diagnostic used the wrong aggregation."
    node = _node(1, 0.6, 100)
    node["implementation_executed"] = True
    node["implementation_review"] = {
        "review_status": "complete", "implementation_executed": True,
        "plan_alignment": "partial",
        "family": {"name": "tested_learning_mechanism", "baseline_equivalent": False},
        "implementation": {"summary": summary, "changed_components": ["learning intervention"]},
    }
    state = {"baseline": {"valid": True, "metric": 0.7}, "nodes": [node]}
    history = build_history(state, task, "max")
    row = next(r for r in history["records"] if r["node_id"] == 1)
    assert row["plan_alignment"] == "partial" and row["actual_summary"] == summary
    assert row["score"] == 0.6 and row["valid"] is True


@pytest.mark.parametrize("task,direction", [
    ("ddpo_sd15_aesthetic", "max"), ("digress_qm9_graph_diffusion", "min"),
    ("dpo_preference_alignment", "max"), ("model_soup_clip_imagenetv2", "max"),
    ("opd_math_1p5b", "max"), ("openunlearning_tofu_npo_llama3p2_1b", "max"),
    ("owl_wanda_opt6p7b_70pct", "min"), ("ultrafeedback_bt_rm_rewardbench", "max"),
])
def test_unrealized_intent_does_not_erase_an_actual_learning_change(task, direction):
    from rsi.implementation_review import validate_review_payload
    summary = "The intended reweighting was inactive, but the replacement changed normalization."
    payload = {
        "implementation_executed": True,
        "plan_alignment": "diverged",
        "implementation": {
            "summary": summary, "changed_components": ["loss normalization"],
            "method_tags": ["unintended_normalization_change"],
        },
        "family": {
            "name": "padding_normalized_objective", "closest": [],
            "rationale": "The effective objective changed rather than realizing the proposal.",
            "baseline_equivalent": False,
        },
        "evidence": ["replacement loss divides by total rows, not valid rows"],
    }
    review = validate_review_payload(payload, [])
    node = _node(1, 0.6, 100)
    node["implementation_executed"] = True
    node["implementation_review"] = {"review_status": "complete", **review}
    state = {"baseline": {"valid": True, "metric": 0.7}, "nodes": [node]}
    history = build_history(state, task, direction)
    row = next(r for r in history["records"] if r["node_id"] == 1)
    assert row["implementation_executed"] is True
    assert row["baseline_equivalent"] is False and row["plan_alignment"] == "diverged"
    assert row["actual_summary"] == summary and row["score"] == 0.6
    assert row["valid"] is True


@pytest.mark.parametrize("task", [
    "ddpo_sd15_aesthetic", "digress_qm9_graph_diffusion", "dpo_preference_alignment",
    "model_soup_clip_imagenetv2", "opd_math_1p5b",
    "openunlearning_tofu_npo_llama3p2_1b", "owl_wanda_opt6p7b_70pct",
    "ultrafeedback_bt_rm_rewardbench",
])
def test_global_cutoff_during_planning_closes_admissions_without_losing_search(
    tmp_path, monkeypatch, task,
):
    from test_search import bare_controller
    from rsi.oec import adapter
    from rsi.oec.session import PlannerPaused
    controller = bare_controller(task, tmp_path)
    controller.run_root.mkdir(parents=True)
    controller.state_path = controller.run_root / "state.json"
    controller._experience_patch_text = lambda _: ""
    state = {
        "elapsed_seconds": controller.explore_admission_budget_seconds - 10,
        "baseline": {"valid": True, "metric": 1, "status": "complete"},
        "nodes": [],
    }
    now = [1000.0]
    monkeypatch.setattr(adapter.time, "time", lambda: now[0])
    monkeypatch.setattr(adapter, "ImageSources", lambda *args: lambda *args: {})
    monkeypatch.setattr(adapter, "load_capability_index", lambda task: {
        "schema_version": 1, "task": task, "capabilities": [],
        "index_digest": "c" * 64, "source_digest": "d" * 64,
    })
    monkeypatch.setattr(adapter, "validate_capability_sources", lambda index, source: index)

    def failed_session(**kwargs):
        now[0] += 11
        raise PlannerPaused("planner API request exceeded deadline")

    monkeypatch.setattr(adapter, "run_cc_planning", failed_session)
    assert adapter.plan_node(controller, state) is None
    assert state["status"] == "explore_complete"
    assert state["planning"]["1"]["status"] == "admission_closed"
    assert state["phase_seconds"]["planning"] == 11
    assert controller.remaining(state) == 0
    assert state["nodes"] == [] and "pending_oec_portfolio" not in state
    receipt = json.loads((controller.run_root / "planning/plan-001/termination.json").read_text())
    assert receipt["reason"] == "global_admission_deadline_reached"
    assert receipt["node_created"] is False
    assert state["baseline"]["metric"] == 1

    # A planner failure while the global ledger is still open remains a failure.
    state = {
        "elapsed_seconds": 0,
        "baseline": {"valid": True, "metric": 1, "status": "complete"},
        "nodes": [],
    }
    with pytest.raises(PlannerPaused, match="API request"):
        adapter.plan_node(controller, state)
    assert state["status"] == "planner_failed"
    assert controller.remaining(state) > 0
