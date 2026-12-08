"""Regression coverage for prompt-only contract clarification and deduplication."""

from copy import deepcopy
import json
import time

import pytest

from rsi.cc_planning import planning_prompt
from rsi.implementation_inputs import write_implementation_plan
from rsi.prompting import node_time_card, search_proxy_note
from test_oec import plan, toolbox
from test_search import ALL_TASKS, bare_controller


def planning_input(controller):
    return {
        "task": controller.spec.name,
        "metric": controller.spec.proxy_metric,
        "direction": "lower is better" if controller.spec.direction == "min" else "higher is better",
        "target_deadline_unix": 900,
        "hard_deadline_unix": 1800,
        "total_remaining_seconds": 12600,
        "gpu": "0",
        "timing": {"formal_budget_seconds": 21600},
        "portfolio_request": {"min_plan_count": 1, "max_plan_count": 2},
        "task_description": "Scientific objective.",
        "artifact_evaluation_contract": controller.artifact_evaluation_contract(),
    }


def test_planning_discloses_unchanged_array_and_slot_contract(tmp_path):
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    text = planning_prompt(planning_input(controller), joint_drafts=False)
    assert "evidence_basis, preserve and required_observations must each be arrays of strings" in text
    assert "preserve may be empty" in text
    assert "At most one new_direction per portfolio" not in text
    assert "Extra training controls or another budget point require a separate experiment" in text
    first = dict(plan(), preserve=[], operation="new_direction")
    assert toolbox().validate([first])
    with pytest.raises(ValueError, match="preserve must be a list of text"):
        toolbox().validate([dict(plan(), preserve="fixed data")])
    second = dict(plan(), operation="new_direction", research_question="A distinct causal question",
                  mechanism_hypothesis="different sample allocation mechanism")
    box = toolbox()
    box.max_plan_count = 2
    assert len(box.validate([first, second])) == 2


def test_joint_draft_prompt_has_no_optional_second_slot_conflict(tmp_path):
    initial = planning_input(bare_controller("ddpo_sd15_aesthetic", tmp_path))
    initial["portfolio_request"] = {"min_plan_count": 2, "max_plan_count": 2}
    text = planning_prompt(initial, joint_drafts=True)
    assert "exactly two complementary Draft questions" in text
    assert "Both complementary Draft slots are required" in text
    assert "Do not fill a second slot" not in text
    assert "At most one new_direction" not in text


@pytest.mark.parametrize("task", ALL_TASKS)
def test_existing_artifact_contract_reaches_all_design_stages(tmp_path, task):
    controller = bare_controller(task, tmp_path / task)
    controller.contract = {"formal": {"retrain_budget_sec": 21600}}
    controller.formal_budget_seconds = 21600
    contract = controller.artifact_evaluation_contract()
    planning = planning_prompt(planning_input(controller), joint_drafts=False)
    now = int(time.time())
    deadline = {"started_unix": now, "target_deadline_unix": now + 900,
                "hard_deadline_unix": now + 1800}
    directory = controller.nodes_dir / "node-001"
    (directory / "worker-logs").mkdir(parents=True)
    design = controller.make_prompt({"nodes": []}, "improve", [0], directory, deadline).read_text()
    formal = controller._formal_design_prompt(0, deadline)
    for text in (planning, design, formal):
        assert text.count(contract) == 1
        note = search_proxy_note(task)
        if note:
            assert note in text
    assert "official workspace, /history and /evidence" in formal
    assert "outside the official workspace and /evidence" not in formal
    assert "21600s" in formal


@pytest.mark.parametrize("task", ALL_TASKS)
def test_admitted_node_keeps_task_deadlines_when_admission_window_is_short(tmp_path, task):
    profile = bare_controller(task, tmp_path / task).spec.timing_profile()
    text = node_time_card(target_seconds=profile.agent_target_seconds,
                          watchdog_seconds=profile.agent_watchdog_seconds,
                          target_deadline_unix=900, hard_deadline_unix=1800,
                          remaining_total_seconds=74.8)
    assert f"Required completion time: {profile.agent_target_seconds}s" in text
    assert "Time remaining to admit new nodes" in text and "74.8s" in text
    assert "does not shorten this node's allowance" in text
    assert "Whole-search budget remaining" not in text


@pytest.mark.parametrize("mode", ["improve", "draft", "crossover"])
def test_short_handoff_preserves_complete_readonly_plan(tmp_path, mode):
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    intent = dict(plan(), target_component="learning signal", research_question="A focused question?",
                  mechanism_hypothesis="A causal hypothesis.")
    intent["evidence_basis"] = ["FULL_PLAN_ONLY_EVIDENCE " * 200]
    intent["preserve"] = ["The existing scientific capability"]
    intent["required_observations"] = ["Candidate mechanism diagnostics"]
    companion = {"research_question": "A complementary question?",
                 "mechanism_hypothesis": "COMPANION_FULL_DETAILS " * 200}
    node = {"node_id": 1, "action_plan": intent, "companion_intent": companion}
    state = {"nodes": [node]}
    original = deepcopy(state)
    directory = controller.nodes_dir / "node-001"
    (directory / "worker-logs").mkdir(parents=True)
    text = controller.make_prompt(state, mode, [0], directory, {
        "started_unix": 0, "target_deadline_unix": 900, "hard_deadline_unix": 1800,
    }).read_text()
    assert intent["research_question"] in text and intent["mechanism_hypothesis"] in text
    assert "FULL_PLAN_ONLY_EVIDENCE" not in text
    assert "COMPANION_FULL_DETAILS" not in text
    assert "Read /action_plan.json" in text
    if mode == "draft":
        assert companion["research_question"] in text
    path = write_implementation_plan(directory / "artifacts/action_plan.json", intent,
                                     {"parents": [{"node_id": 0, "package": "/parents/primary"}]})
    saved = json.loads(path.read_text())
    assert {key: saved[key] for key in intent} == intent
    assert state == original
