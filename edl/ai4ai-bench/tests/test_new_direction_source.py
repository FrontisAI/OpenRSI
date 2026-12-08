"""Research novelty does not reset code ancestry or inherit trained weights."""
import json
import time
from types import SimpleNamespace

import pytest

from rsi.cc_planning import planning_prompt
from rsi.history_library import build_report
from rsi.oec.adapter import _consume_pending
from rsi.oec.history import build_history
from rsi.oec.session import Toolbox
from rsi.tasks import get_task
from test_oec import plan, source, state
from test_search import ALL_TASKS, bare_controller


@pytest.mark.parametrize("task", ALL_TASKS)
def test_new_direction_accepts_baseline_or_valid_representative(task):
    history = build_history(state(), task, get_task(task).direction)
    box = Toolbox(history, {}, source, lambda node: {node, 0})
    for parent in (0, 1):
        intent = dict(plan(), operation="new_direction", primary_node=parent)
        accepted = box.validate([intent])[0]
        assert accepted["operation"] == "new_direction"
        assert accepted["primary_node"] == parent
        assert accepted["secondary_node"] is None
        assert accepted["primary_direction"] == next(
            d["direction_key"] for d in history["directions"]
            if d["representative_node"] == parent
        )


@pytest.mark.parametrize("parent", [2, 999, False, "1", None])
def test_new_direction_does_not_expand_source_eligibility(parent):
    box = Toolbox(build_history(state(), ALL_TASKS[0], "max"), {}, source, lambda _: {0})
    with pytest.raises(ValueError, match="valid direction representative"):
        box.validate([dict(plan(), operation="new_direction", primary_node=parent)])


def test_new_direction_keeps_one_source_without_a_per_operation_slot_limit():
    box = Toolbox(build_history(state(), ALL_TASKS[0], "max"), {}, source,
                  lambda node: {node, 0}, max_plan_count=2)
    first = dict(plan(), operation="new_direction", primary_node=1)
    with pytest.raises(ValueError, match="only crossover may have a donor"):
        box.validate([dict(first, secondary_node=0)])
    second = dict(first, primary_node=0, target_component="sampling policy",
                  mechanism_hypothesis="representative sampling improves coverage")
    assert len(box.validate([first, second])) == 2


@pytest.mark.parametrize("task", ALL_TASKS)
def test_existing_source_routes_and_seeds_the_same_workspace_contract(task, tmp_path):
    controller = bare_controller(task, tmp_path)
    controller.save_state = lambda _: None
    parent_dir = controller.nodes_dir / "node-001" / "artifacts"
    parent_dir.mkdir(parents=True)
    patch = parent_dir / "method.patch"
    patch.write_text("parent scientific implementation patch\n")
    parent = SimpleNamespace(metadata={"node_id": 1, "patch_path": str(patch)})
    controller.program_for_node = lambda node: parent if node == 1 else None
    overlay = tmp_path / "overlay.patch"
    overlay.write_text("immutable runtime patch\n")
    manifest = tmp_path / "overlay.json"
    manifest.write_text("{}\n")
    controller.runtime_overlay.path = overlay
    controller.runtime_overlay.manifest_path = manifest
    intent = dict(plan(), operation="new_direction", primary_node=1, plan_id="plan-001-01")
    tree = {
        "elapsed_seconds": 0,
        "baseline": {"valid": True, "metric": 5},
        "nodes": [{"node_id": 1, "status": "complete", "valid": True, "metric": 6}],
        "planning": {"1": {"elapsed_seconds": 1}},
        "pending_oec_portfolio": {
            "plans": [intent], "next_index": 0, "portfolio_id": "plan-001",
            "owner_key": "1", "root": str(tmp_path / "planning"),
        },
    }
    node = _consume_pending(controller, tree)
    assert node["mode"] == "improve"  # Existing execution route, not research intent.
    assert node["action_plan"]["operation"] == "new_direction"
    assert node["parent_ids"] == [1]
    assert node["parent_patch_paths"] == [str(patch)]
    assert node["selection_receipt"]["requested_mode"] == "new_direction"
    assert node["selection_receipt"]["selected_parent_ids"] == [1]
    assert "pending_oec_portfolio" not in tree

    node_dir = controller.nodes_dir / "node-002"
    prep = controller.build_workspace_prep_bundle(node_dir, [1], node["mode"])
    assert (prep / "primary_method.patch").read_bytes() == patch.read_bytes()
    script = (prep / "workspace-prep.sh").read_text()
    assert script.count("apply --verbose /rsi-prep/primary_method.patch") == 1
    assert script.count("apply --verbose /rsi-prep/runtime_overlay.patch") == 1
    assert set(p.name for p in prep.iterdir()) == {
        "primary_method.patch", "runtime_overlay.patch", "runtime_overlay.json", "workspace-prep.sh",
    }  # Code only: no inherited checkpoints or training state.

    (node_dir / "worker-logs").mkdir(parents=True)
    now = int(time.time())
    prompt = controller.make_prompt(tree, node["mode"], [1], node_dir, {
        "started_unix": now, "target_deadline_unix": now + 900,
        "hard_deadline_unix": now + 3600,
    }).read_text()
    assert "# RSI METHOD SEARCH — new_direction" in prompt
    assert "selected primary source already applied" in prompt
    assert "NEW DIRECTION REQUIREMENT" in prompt and "IMPROVE REQUIREMENT" not in prompt
    assert "not the parent's checkpoint" in prompt
    assert "defined by the intent contract from the shipped baseline" not in prompt
    contract = json.loads((node_dir / "worker-logs/search_contract.json").read_text())
    assert contract["evidence"]["parents"] == [1]


def test_planning_prompts_separate_operation_from_code_start():
    prompt = planning_prompt({
        "task": ALL_TASKS[0], "target_deadline_unix": 10, "hard_deadline_unix": 20,
        "total_remaining_seconds": 100, "metric": "score", "direction": "higher is better",
        "gpu": 0, "timing": {}, "portfolio_request": {"min_plan_count": 1, "max_plan_count": 2},
    }, joint_drafts=False)
    assert "already-tested core mechanism" in prompt
    assert "already-executed mechanisms" in prompt
    assert "baseline or one eligible valid representative" in prompt
    assert "original model" in prompt
    assert "new_direction: an independent test of another mechanism from baseline" not in prompt
    assert "Use primary_node=0 for New Direction" not in prompt
    assert "New Direction still starts from baseline" not in prompt


@pytest.mark.parametrize("direction,score", [("max", 7), ("min", 3)])
def test_report_keeps_actual_code_parent_and_baseline_comparisons(direction, score):
    baseline = {"node_id": 0, "valid": True, "metric": 5}
    parent = {"node_id": 1, "valid": True, "metric": 6 if direction == "max" else 4}
    node = {"node_id": 2, "parent_ids": [1], "mode": "improve", "valid": True,
            "metric": score, "action_plan": {"operation": "new_direction", "primary_node": 1}}
    report = build_report(node, task=ALL_TASKS[0], metric="score", direction=direction,
                          baseline=baseline, parents={0: baseline, 1: parent})
    assert report["operation"] == "new_direction" and report["parent_ids"] == [1]
    assert report["result"]["delta_vs_parents"] == {"1": 1}
    assert report["result"]["delta_vs_baseline"] == 2
