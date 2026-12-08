from __future__ import annotations

import math

import pytest

from rsi.experience import (
    EXPERIENCE_POLICY_VERSION,
    build_experience_card,
    evaluation_facts,
    build_strategy_board,
    detect_method_profile,
    normalize_error_type,
    scientific_operation,
)


def owner(
    node_id: int,
    score: float | None,
    parents: list[int],
    *,
    mode: str = "improve",
    valid: bool = True,
) -> dict:
    return {
        "node_id": node_id,
        "mode": mode,
        "parent_ids": parents,
        "status": "complete",
        "valid": valid,
        "metric": score,
        "proposal": {
            "hypothesis": "change the optimizer",
            "mechanism": "adaptive gradients",
            "changed_components": ["optimizer"],
            "change_categories": ["training"],
            "run_params": {"beta": 0.9},
        },
        "phases": {
            "agent": {"elapsed_seconds": 10},
            "training": {"elapsed_seconds": 20},
            "evaluation": {"elapsed_seconds": 5},
        },
    }


def baseline(score: float) -> dict:
    return {
        "node_id": 0,
        "mode": "baseline",
        "parent_ids": [],
        "status": "complete",
        "valid": True,
        "metric": score,
    }


@pytest.mark.parametrize(
    ("proposal", "patch", "expected"),
    [
        (
            {"change_categories": ["reward objective"], "changed_components": ["loss"]},
            "",
            "objective",
        ),
        (
            {"change_categories": ["training"], "changed_components": ["dataloader"]},
            "+ curriculum sampler",
            "sampling_data",
        ),
        (
            {"change_categories": ["model soup"], "changed_components": ["affine coefficients"]},
            "",
            "ensemble_search",
        ),
        (
            {"change_categories": ["unlearning"], "changed_components": ["retain loss"]},
            "",
            "objective+unlearning_retention",
        ),
    ],
)
def test_ai4ai_method_family_examples(proposal: dict, patch: str, expected: str) -> None:
    assert detect_method_profile(proposal, patch)["family"] == expected


@pytest.mark.parametrize(
    ("task", "proposal", "expected"),
    [
        (
            "ddpo_sd15_aesthetic",
            {"mechanism": "Set SAMPLE_STEPS from 50 to 20 for matched DDIM trajectories."},
            "sampler_trajectory",
        ),
        (
            "model_soup_clip_imagenetv2",
            {"mechanism": "Run coordinate ascent on the affine coefficient vector."},
            "coefficient_optimization",
        ),
        (
            "openunlearning_tofu_npo_llama3p2_1b",
            {"mechanism": "Replace retain NLL with a full-sequence retain KL anchor."},
            "retention_anchor",
        ),
        (
            "owl_wanda_opt6p7b_70pct",
            {"mechanism": "Use SparseGPT Hessian error compensation with Cholesky solves."},
            "second_order_pruning",
        ),
    ],
)
def test_task_local_method_family_examples(
    task: str, proposal: dict, expected: str
) -> None:
    profile = detect_method_profile(proposal, "", task=task)
    assert profile["family"] == expected
    assert profile["matched_phrases"]


def test_scientific_operation_preserves_new_direction_intent() -> None:
    node = owner(1, 1.2, [0])
    node["action_plan"] = {"operation": "new_direction"}
    node["selection_receipt"] = {"requested_mode": "new_direction"}
    assert scientific_operation(node) == "new_direction"
    card = build_experience_card(
        owner=node, direction="max", previous_cards=[]
    )
    assert card["operation"] == "new_direction"


def test_experience_delta_is_direction_aligned_and_crossover_uses_better_parent() -> None:
    cards = [
        build_experience_card(
            owner=baseline(10.0), direction="min", previous_cards=[], baseline=True
        )
    ]
    first = build_experience_card(
        owner=owner(1, 8.0, [0]), direction="min", previous_cards=cards
    )
    cards.append(first)
    second = build_experience_card(
        owner=owner(2, 9.0, [0]), direction="min", previous_cards=cards
    )
    cards.append(second)
    crossed = build_experience_card(
        owner=owner(3, 7.5, [1, 2], mode="crossover"),
        direction="min",
        previous_cards=cards,
    )
    assert first["delta_vs_parent"] == 2.0
    assert crossed["delta_vs_parent"] == 0.5
    assert crossed["generation"] == 2


def test_failure_type_and_related_repair_memory() -> None:
    failed = owner(1, None, [0], valid=False)
    failed["attempts"] = [
        {
            "failure_stage": "training",
            "errors": ["checkpoint missing after trainer exit"],
            "phases": {"training": {"timed_out": False}},
        }
    ]
    assert normalize_error_type(failed) == "checkpoint_invalid"
    card = build_experience_card(
        owner=failed,
        direction="max",
        previous_cards=[],
    )
    assert card["error_type"] == "checkpoint_invalid"


def test_single_evaluation_variance_is_unknown_and_repeats_are_preserved() -> None:
    single = owner(1, 0.5, [0])
    single["evaluation"] = {
        "metric_variance": 0.0,
        "runs": [{"metric": 0.5, "valid": True}],
    }
    facts = evaluation_facts(single)
    assert facts == {
        "evaluation_run_count": 1,
        "evaluation_metrics": [0.5],
        "metric_variance": None,
        "metric_variance_status": "not_estimated_single_evaluation",
    }

    repeated = owner(2, 2.0, [0])
    repeated["evaluation"] = {
        "metric_variance": 1.0,
        "runs": [
            {"metric": 1.0, "valid": True},
            {"metric": 3.0, "valid": True},
        ],
    }
    facts = evaluation_facts(repeated)
    assert facts["evaluation_metrics"] == [1.0, 3.0]
    assert facts["metric_variance"] == 1.0
    assert facts["metric_variance_status"] == "estimated_from_repeated_evaluations"


def test_framework_log_collection_race_is_not_checkpoint_invalid() -> None:
    failed = owner(1, None, [0], valid=False)
    failed["attempts"] = [{
        "failure_stage": "training",
        "errors": ["training produced no /out/checkpoint"],
        "diagnostics": {
            "training.log_tail": (
                "Traceback in /workspace/_rsi_runtime/executor.py "
                "while calling rglob; FileNotFoundError: wandb-media"
            )
        },
    }]
    assert normalize_error_type(failed) == "framework_log_collection_race"


def test_strategy_board_tracks_families_errors_trends_and_selection() -> None:
    cards = [
        build_experience_card(
            owner=baseline(1.0), direction="max", previous_cards=[], baseline=True
        )
    ]
    node = owner(1, 1.2, [0])
    node["selection_receipt"] = {"selected_parent_ids": [0]}
    node["fitness_audit"] = {"fitness": 2.0}
    cards.append(
        build_experience_card(
            owner=node,
            direction="max",
            previous_cards=cards,
            patch_text="+ Adam optimizer learning rate",
        )
    )
    board = build_strategy_board(
        cards,
        "max",
        search_snapshot={"search_wall_clock_seconds": 35, "in_progress_nodes": [2]},
    )
    assert board["schema_version"] == 2
    assert board["experience_policy_version"] == EXPERIENCE_POLICY_VERSION
    assert board["observed_best"]["node_id"] == 1
    assert board["operation_summary"]["improve"]["attempt_count"] == 1
    assert board["snapshot"]["in_progress_nodes"] == [2]
    assert board["runtime"]["search_wall_clock_seconds"] == 35
    assert board["runtime"]["phases"]["repair"]["execution_count"] == 0
    assert "rankings" not in board and "score_history" not in board
    assert "parent_selection_history" not in board
    assert board["parent_graph"] == {"0": [], "1": [0]}
    assert board["selection_history"][0] == {
        "node_id": 1,
        "plan_id": None,
        "operation": "improve",
        "selected_parent_ids": [0],
        "inspected_capabilities": [],
    }


def test_novelty_is_deterministic_for_repeated_family() -> None:
    cards = []
    first = build_experience_card(
        owner=owner(1, 1.0, []),
        direction="max",
        previous_cards=cards,
        patch_text="Adam optimizer",
    )
    cards.append(first)
    second = build_experience_card(
        owner=owner(2, 1.1, []),
        direction="max",
        previous_cards=cards,
        patch_text="Adam optimizer",
    )
    assert first["novelty"] == 1.0
    assert second["novelty"] == pytest.approx(1 / math.sqrt(2))
