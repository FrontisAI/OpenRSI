from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from rsi.experience import (
    BASELINE_METHOD_PROFILES,
    baseline_method_profile,
    build_experience_card,
)
from rsi.implementation_review import (
    controller_execution_facts,
    review_completed_implementation,
    validate_review_payload,
)


EXPECTED_BASELINES = {
    "ddpo_sd15_aesthetic": "on_policy_ddpo",
    "digress_qm9_graph_diffusion": "discrete_graph_diffusion",
    "dpo_preference_alignment": "reference_based_pairwise_dpo",
    "model_soup_clip_imagenetv2": "uniform_weight_average_soup",
    "opd_math_1p5b": "sampled_token_on_policy_distillation",
    "openunlearning_tofu_npo_llama3p2_1b": "npo_with_retain_nll",
    "owl_wanda_opt6p7b_70pct": "activation_aware_owl_wanda",
    "ultrafeedback_bt_rm_rewardbench": "bradley_terry_pairwise_reward_model",
}


def test_all_baseline_scientific_families_are_explicit() -> None:
    assert set(BASELINE_METHOD_PROFILES) == set(EXPECTED_BASELINES)
    for task, family in EXPECTED_BASELINES.items():
        profile = baseline_method_profile(task)
        assert profile["node_role"] == "shipped_baseline"
        assert profile["family"] == family
        assert profile["tags"] and profile["summary"] and profile["evidence"]


def test_baseline_card_keeps_root_role_and_scientific_family() -> None:
    card = build_experience_card(
        owner={"status": "complete", "valid": True, "metric": 5.0},
        direction="max",
        previous_cards=[],
        task="ddpo_sd15_aesthetic",
        baseline=True,
    )
    assert card["node_role"] == "shipped_baseline"
    assert card["method_family"] == "on_policy_ddpo"
    assert card["planned_method_family"] == "on_policy_ddpo"
    assert card["implementation_executed"] is True


def test_controller_execution_facts_require_real_candidate_runtime(tmp_path: Path) -> None:
    patch = tmp_path / "method.patch"
    patch.write_text("+candidate behavior\n")
    node = {
        "candidate_admission": {"accepted": True},
        "runtime_receipt": {
            "status": "success",
            "baseline": False,
            "source": "controller_continuous_process_protocol",
            "completed_units": 3,
            "checkpoint_valid": True,
            "metrics": {"implementation_path": "/workspace/rsi_method/method.py"},
        },
    }
    facts = controller_execution_facts(node, patch)
    assert facts["controller_execution_proven"] is True
    node["runtime_receipt"]["baseline"] = True
    assert controller_execution_facts(node, patch)["controller_execution_proven"] is False


def test_review_validation_allows_existing_or_genuinely_new_family() -> None:
    payload = {
        "implementation_executed": True,
        "plan_alignment": "partial",
        "implementation": {
            "summary": "Uses a robust advantage estimator on the active update path.",
            "changed_components": ["advantage estimator"],
            "method_tags": ["robust_statistics"],
        },
        "family": {
            "name": "reward_advantage_estimation",
            "closest": ["reward_advantage_estimation"],
            "rationale": "Same scientific mechanism with a different estimator implementation.",
            "baseline_equivalent": False,
        },
        "evidence": ["rsi_method/ddpo.py:compute_advantages"],
    }
    checked = validate_review_payload(payload, ["reward_advantage_estimation"])
    assert checked["implementation_executed"] is True
    payload["family"]["name"] = "novel_control_variate"
    assert validate_review_payload(payload, ["reward_advantage_estimation"])["family"][
        "name"
    ] == "novel_control_variate"


def test_unexecuted_review_does_not_imply_baseline_equivalence() -> None:
    payload = {
        "implementation_executed": False,
        "plan_alignment": "diverged",
        "implementation": {
            "summary": "The new branch is unreachable.",
            "changed_components": [],
            "method_tags": [],
        },
        "family": {
            "name": "on_policy_ddpo",
            "closest": ["on_policy_ddpo"],
            "rationale": "Runtime remained baseline-equivalent.",
            "baseline_equivalent": False,
        },
        "evidence": ["rsi_method/method.py:run"],
    }
    checked = validate_review_payload(payload, ["on_policy_ddpo"])
    assert checked["implementation_executed"] is False
    assert checked["family"]["baseline_equivalent"] is False


def test_experience_card_uses_post_run_actual_family() -> None:
    owner = {
        "node_id": 1,
        "mode": "improve",
        "parent_ids": [0],
        "status": "complete",
        "valid": True,
        "technical_valid": True,
        "scientific_valid": True,
        "implementation_executed": True,
        "metric": 5.6,
        "proposal": {
            "mechanism": "change the DDIM sampling steps",
            "changed_components": ["sampler"],
        },
        "implementation_review": {
            "review_status": "complete",
            "implementation_executed": True,
            "plan_alignment": "diverged",
            "actual_method_family": "ppo_update_rule",
            "actual_method_tags": ["objective"],
            "actual_summary": "Actually changes the clipped update rule.",
            "actual_changed_components": ["PPO update"],
            "family_action": "reuse_existing",
            "closest_existing_families": ["ppo_update_rule"],
            "distinction": "The sampler was unchanged.",
            "evidence": ["rsi_method/ddpo.py:update"],
        },
    }
    card = build_experience_card(
        owner=owner,
        direction="max",
        previous_cards=[],
        task="ddpo_sd15_aesthetic",
    )
    assert card["planned_method_family"] == "sampler_trajectory"
    assert card["method_family"] == "ppo_update_rule"
    assert card["plan_alignment"] == "diverged"
    assert card["family_novelty"] == "new"


def test_post_run_review_is_score_blind_and_persists_actual_method(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rsi.implementation_review as review_module

    patch = tmp_path / "method.patch"
    patch.write_text("+reachable candidate behavior\n")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    node = {
        "node_id": 1,
        "metric": 12345.6789,
        "proposal": {"hypothesis": "robust advantages"},
        "action_plan": {"target_component": "advantage estimator"},
        "candidate_admission": {"accepted": True},
        "runtime_receipt": {
            "status": "success",
            "baseline": False,
            "source": "controller_continuous_process_protocol",
            "completed_units": 2,
            "checkpoint_valid": True,
            "metrics": {"implementation_path": "/workspace/rsi_method/method.py"},
        },
    }
    state = {"nodes": [node], "elapsed_seconds": 0.0, "phase_seconds": {}}
    captured = {}

    response = {
        "implementation_executed": True,
        "plan_alignment": "matched",
        "implementation": {
            "summary": "Uses robust per-prompt advantage normalization.",
            "changed_components": ["advantage estimator"],
            "method_tags": ["robust_statistics"],
        },
        "family": {
            "name": "reward_advantage_estimation",
            "closest": [],
            "rationale": "Introduces a robust advantage family not observed previously.",
            "baseline_equivalent": False,
        },
        "evidence": ["rsi_method/candidate_solution/train.py:robust_advantages"],
    }

    def fake_evidence(current, _state, _node, output, facts, _deadline, _profiles, **options):
        assert options["include_proxy"] is True
        captured["facts"] = facts
        captured["contract"] = current.artifact_evaluation_contract()
        root = output / "review-evidence"
        root.mkdir()
        (root / "evaluation-binding.json").write_text(json.dumps({"evaluation_id": "eval-fixture"}))
        return root

    def fake_cc(_controller, evidence, _artifacts, task, node_id, deadline):
        from rsi.history_library import scientific_review_prompt
        captured["prompt"] = scientific_review_prompt(task, node_id, deadline)
        captured["evidence"] = evidence
        return {"evaluation_id": "eval-fixture", "method": {
            "family": response["family"]["name"],
            "summary": response["implementation"]["summary"]}}

    controller = SimpleNamespace(
        spec=SimpleNamespace(name="ddpo_sd15_aesthetic"),
        artifact_evaluation_contract=lambda: "Fixture official artifact handoff.",
        charge=lambda current, phase, seconds: (
            current.__setitem__("elapsed_seconds", current["elapsed_seconds"] + seconds),
            current["phase_seconds"].__setitem__(phase, seconds),
        ),
    )
    monkeypatch.setattr(review_module, "build_review_evidence", fake_evidence)
    monkeypatch.setattr(review_module, "run_cc_review", fake_cc)

    result = review_completed_implementation(
        controller, state, node, artifacts, patch
    )

    assert result["review_status"] == "complete"
    assert "implementation_executed" not in result
    assert captured["contract"] == "Fixture official artifact handoff."
    assert captured["evidence"].name == "review-evidence"
    assert "/submission/report.json" in captured["prompt"]
    assert result["family"]["name"] == "reward_advantage_estimation"
    assert result["family"]["novelty"] == "new"
    assert "controller_execution_facts" not in result
    assert "source_manifest" not in result
    assert "12345.6789" not in captured["prompt"]
    assert result["backend"] == "claude_code_read_only"
    assert result["timing"]["agent_seconds"] >= 0
    assert json.loads((artifacts / "implementation_review.json").read_text())["evaluation_id"] == "eval-fixture"
    assert state["phase_seconds"]["implementation_review"] >= 0
