from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import rsi.search as search_module
from rsi.experience import EXPERIENCE_POLICY_VERSION
from rsi.search import (
    FITNESS_POLICY_NAME,
    SEARCH_POLICY_VERSION,
    OEC_POLICY_REVISION,
    SearchController,
)
from rsi.programs import Program, ProgramStore
from rsi.tasks import get_task


def program(program_type, *, task: str, reward: float, parent_id=None, metadata=None):
    return program_type(
        task_id="fitness-test",
        task_name=task,
        status_code=0,
        payload={},
        code="patch",
        score=reward,
        reward=1.0,
        fitness=0.0,
        base_reward=reward,
        parent_id=parent_id,
        metadata=metadata or {},
    )


def by_id(database, task: str) -> dict[int, object]:
    return {int(item.id): item for item in database.get_all(task)}


def verified_review() -> dict[str, object]:
    return {"review_status": "complete", "implementation_executed": True}


def test_superml_three_factor_fitness_no_single_and_multiple_children(
    tmp_path: Path
) -> None:
    database = ProgramStore(tmp_path / "fitness.sqlite")
    task = "fitness-components"

    root_id = database.add(program(Program, task=task, reward=10.0))
    root = by_id(database, task)[root_id]
    assert root.child_base_reward_variance is None
    assert root.exploit_coefficient == pytest.approx(0.5)
    assert root.explore_coefficient == pytest.approx(0.5)
    assert root.fitness == pytest.approx(1.5)

    first_id = database.add(
        program(Program, task=task, reward=12.0, parent_id=root_id)
    )
    nodes = by_id(database, task)
    assert nodes[root_id].child_base_reward_variance == pytest.approx(0.0)
    assert nodes[root_id].visit_count == 1
    assert nodes[root_id].explore_coefficient == pytest.approx(0.5)

    second_id = database.add(
        program(Program, task=task, reward=8.0, parent_id=root_id)
    )
    nodes = by_id(database, task)
    assert nodes[root_id].child_base_reward_variance == pytest.approx(4.0)
    assert nodes[root_id].visit_count == 2
    assert nodes[root_id].exploit_coefficient == pytest.approx(0.5)
    assert nodes[root_id].explore_coefficient == pytest.approx(0.5)
    assert nodes[root_id].fitness == pytest.approx(1.0)
    assert nodes[first_id].fitness == pytest.approx(2.5)
    assert nodes[second_id].fitness == pytest.approx(1.5)


def test_crossover_child_counts_for_both_parents(
    tmp_path: Path
) -> None:
    database = ProgramStore(tmp_path / "crossover.sqlite")
    task = "crossover-links"

    first_id = database.add(program(Program, task=task, reward=1.0))
    second_id = database.add(program(Program, task=task, reward=2.0))
    child_id = database.add(
        program(
            Program,
            task=task,
            reward=3.0,
            parent_id=first_id,
            metadata={"crossover_parent_ids": [second_id]},
        )
    )

    nodes = by_id(database, task)
    assert nodes[first_id].visit_count == 1
    assert nodes[second_id].visit_count == 1
    assert nodes[first_id].child_base_reward_variance == pytest.approx(0.0)
    assert nodes[second_id].child_base_reward_variance == pytest.approx(0.0)
    assert nodes[child_id].visit_count == 0


def controller_with_database(
    tmp_path: Path, task: str
) -> SearchController:
    controller = object.__new__(SearchController)
    controller.spec = get_task(task)
    controller.db = ProgramStore(tmp_path / f"{task}.sqlite")
    controller.budget = 14_400
    controller.run_root = tmp_path / "run"
    controller.run_root.mkdir()
    controller.state_path = controller.run_root / "state.json"
    controller.nodes_dir = tmp_path / "nodes"
    controller.nodes_dir.mkdir()
    controller.runtime_overlay = SimpleNamespace(identity=lambda: {"version": "6.0.1"})
    return controller


def test_controller_writes_direction_aligned_reward_and_database_lineage(
    tmp_path: Path
) -> None:
    controller = controller_with_database(
        tmp_path, "owl_wanda_opt6p7b_70pct"
    )
    state = {
        "task_id": "owl-test",
        "baseline": {"valid": True, "metric": 70.0, "payload": {}},
        "nodes": [],
    }
    controller.seed_baseline_program(state)
    baseline = controller.program_for_node(0)
    assert baseline.base_reward == pytest.approx(-70.0)

    patch = tmp_path / "method.patch"
    patch.write_text("candidate method\n", encoding="utf-8")
    node = {
        "node_id": 1,
        "mode": "improve",
        "parent_ids": [0],
        "implementation_review": verified_review(),
    }
    state["nodes"].append(node)
    controller.record_program(state, node, {"score": 68.0}, patch, 68.0, [], 0)

    candidate = controller.program_for_node(1)
    assert candidate.base_reward == pytest.approx(-68.0)
    assert candidate.reward == pytest.approx(1.0)
    assert candidate.parent_id == baseline.id
    assert node["fitness_audit"]["direction_aligned_score"] == pytest.approx(
        -68.0
    )
    assert state["fitness_policy"]["name"] == FITNESS_POLICY_NAME


def test_failed_child_is_linked_but_excluded_from_learning_variance(
    tmp_path: Path
) -> None:
    controller = controller_with_database(
        tmp_path, "ddpo_sd15_aesthetic"
    )
    state = {
        "task_id": "ddpo-test",
        "baseline": {"valid": True, "metric": 5.5, "payload": {}},
        "nodes": [],
    }
    controller.seed_baseline_program(state)
    baseline = controller.program_for_node(0)
    patch = tmp_path / "failed.patch"
    patch.write_text("failed candidate\n", encoding="utf-8")
    node = {"node_id": 1, "mode": "improve", "parent_ids": [0]}
    state["nodes"].append(node)
    controller.record_program(
        state, node, None, patch, None, ["training failed"], 1
    )

    failed = controller.program_for_node(1)
    assert failed.reward == pytest.approx(0.0)
    assert failed.base_reward == pytest.approx(0.0)
    assert failed.parent_id == baseline.id
    assert state["baseline"]["fitness_audit"]["visit_count"] == 1
    assert state["baseline"]["fitness_audit"]["child_score_variance"] is None


def test_failed_child_does_not_change_valid_child_variance(
    tmp_path: Path
) -> None:
    controller = controller_with_database(
        tmp_path, "ddpo_sd15_aesthetic"
    )
    state = {
        "task_id": "ddpo-valid-and-failed",
        "baseline": {"valid": True, "metric": 5.5, "payload": {}},
        "nodes": [],
    }
    controller.seed_baseline_program(state)

    valid_patch = tmp_path / "valid.patch"
    valid_patch.write_text("valid candidate\n", encoding="utf-8")
    valid_node = {
        "node_id": 1,
        "mode": "improve",
        "parent_ids": [0],
        "implementation_review": verified_review(),
    }
    state["nodes"].append(valid_node)
    controller.record_program(
        state, valid_node, {"score": 6.0}, valid_patch, 6.0, [], 0
    )

    failed_patch = tmp_path / "failed.patch"
    failed_patch.write_text("failed candidate\n", encoding="utf-8")
    failed_node = {"node_id": 2, "mode": "improve", "parent_ids": [0]}
    state["nodes"].append(failed_node)
    controller.record_program(
        state, failed_node, None, failed_patch, None, ["training failed"], 1
    )

    audit = state["baseline"]["fitness_audit"]
    assert audit["visit_count"] == 2
    assert audit["child_score_variance"] == pytest.approx(0.0)


def test_search_policy_resume_guard() -> None:
    with pytest.raises(RuntimeError, match="another search policy"):
        SearchController.validate_search_policy_identity(
            {"baseline": {"valid": True}, "nodes": []}
        )
    assert (
        SearchController.validate_search_policy_identity(
            {
                "search_policy_version": SEARCH_POLICY_VERSION,
                "oec_policy_revision": OEC_POLICY_REVISION,
                "experience_policy_version": EXPERIENCE_POLICY_VERSION,
                "baseline": {"valid": True},
                "nodes": [],
            }
        )
        is True
    )
    assert SearchController.validate_search_policy_identity(
        {
            "search_policy_version": SEARCH_POLICY_VERSION,
            "experience_policy_version": EXPERIENCE_POLICY_VERSION,
            "status": "formal_running",
            "formal": {"status": "running"},
            "baseline": {"valid": True},
            "nodes": [],
        }
    ) is True
    with pytest.raises(RuntimeError, match="earlier v6.8 OEC policy revision"):
        SearchController.validate_search_policy_identity(
            {
                "search_policy_version": SEARCH_POLICY_VERSION,
                "experience_policy_version": EXPERIENCE_POLICY_VERSION,
                "baseline": {"valid": True},
                "nodes": [],
            }
        )
    with pytest.raises(RuntimeError, match="another experience policy"):
        SearchController.validate_search_policy_identity(
            {
                "search_policy_version": SEARCH_POLICY_VERSION,
                "oec_policy_revision": OEC_POLICY_REVISION,
                "experience_policy_version": "older-policy",
                "baseline": {"valid": True},
                "nodes": [],
            }
        )
    assert SearchController.validate_search_policy_identity({}) is False
