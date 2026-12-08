"""Joint topic selection changes intent ownership, not candidate execution."""
import ast
import json
import time
from types import SimpleNamespace

import pytest

from rsi.oec import adapter
from rsi.oec.history import build_history
from rsi.oec.session import Toolbox
from rsi.overlay import adapt_owl_candidate_source
from rsi.search import SEARCH_POLICY_VERSION
from test_oec import plan, source
from test_search import ALL_TASKS, bare_controller


def draft_intents():
    first, second = plan(), plan()
    first.update(operation="draft", target_component="learning signal",
                 research_question="Can a more informative learning signal improve generalization?",
                 mechanism_hypothesis="informative supervision improves useful updates")
    second.update(operation="draft", target_component="sample allocation",
                  research_question="Can a complementary sample-allocation mechanism improve learning?",
                  mechanism_hypothesis="representative sample allocation improves coverage")
    return [first, second]


def draft_box():
    history = build_history({"baseline": {"valid": True, "metric": 5}, "nodes": []},
                            "ddpo_sd15_aesthetic", "max")
    return Toolbox(history, {}, source, lambda _: {0}, min_plan_count=2,
                   max_plan_count=2, joint_drafts=True)


def setup_joint(tmp_path, monkeypatch, task="ddpo_sd15_aesthetic"):
    c = bare_controller(task, tmp_path)
    c.run_root.mkdir(parents=True, exist_ok=True)
    c.state_path = c.run_root / "state.json"
    c.initial_drafts = 2
    c._experience_patch_text = lambda _: ""
    c.program_for_node = lambda n: SimpleNamespace(metadata={"node_id": n, "patch_path": None})
    state = {"elapsed_seconds": 0.0, "baseline": {"valid": True, "metric": 5,
             "status": "complete"}, "nodes": []}
    intents = draft_intents()
    calls = []
    def cc_session(**kwargs):
        from rsi.cc_planning import planning_prompt
        box = Toolbox(kwargs["history"], kwargs["session"].setdefault("tools", {}),
                      kwargs["source"], kwargs["ancestor"], min_plan_count=2,
                      max_plan_count=2, joint_drafts=True)
        calls.append([{"content": planning_prompt(kwargs["initial"], joint_drafts=True)},
                      {"content": json.dumps(kwargs["initial"])}])
        box.reserve(intents)
        result = kwargs["session"]["tools"]["reservation"]
        kwargs["session"].update(plans=result, steps=1)
        return result
    monkeypatch.setattr(adapter, "run_cc_planning", cc_session)
    monkeypatch.setattr(adapter, "ImageSources", lambda *args: source)
    index = {"schema_version": 1, "task": task, "index_digest": "c" * 64,
             "source_digest": "d" * 64, "capabilities": []}
    monkeypatch.setattr(adapter, "load_capability_index", lambda _: index)
    monkeypatch.setattr(adapter, "validate_capability_sources", lambda index, _: index)
    return c, state, calls


def test_joint_drafts_validate_intents_not_method_family_labels():
    intents = draft_intents()
    accepted = draft_box().validate(intents)
    assert len(accepted) == 2 and all(p["primary_node"] == 0 for p in accepted)
    assert all("method_family" not in p for p in accepted)
    with pytest.raises(ValueError, match="2..2"):
        draft_box().validate(intents[:1])
    with pytest.raises(ValueError, match="distinct"):
        draft_box().validate([intents[0], intents[0]])
    intents[1]["operation"] = "improve_direction"
    with pytest.raises(ValueError, match="unsupported operation"):
        draft_box().validate(intents)


def test_draft_operation_is_not_available_in_normal_tree_planning():
    box = draft_box()
    ordinary = Toolbox(box.history, {}, source, lambda _: {0}, max_plan_count=2)
    with pytest.raises(ValueError, match="unsupported operation"):
        ordinary.validate(draft_intents())


@pytest.mark.parametrize("task", ALL_TASKS)
def test_joint_creation_handoff_and_intent_records(tmp_path, monkeypatch, task):
    c, state, calls = setup_joint(tmp_path / task, monkeypatch, task)
    nodes = c.create_initial_draft_nodes(state)
    assert len(calls) == 1 and len(nodes) == 2
    assert "exactly two complementary Draft questions" in calls[0][0]["content"]
    assert all(n["mode"] == "draft" and n["parent_ids"] == [0] for n in nodes)
    assert all(n["selection_receipt"]["policy"] == "joint_initial_draft" for n in nodes)
    assert state["initial_draft_phase"]["created"]
    assert state["initial_draft_phase"]["planner_used"]
    assert state["phase_seconds"]["planning"] == pytest.approx(state["planning"]["drafts"]["elapsed_seconds"])
    assert c.create_initial_draft_nodes(state) == [] and len(calls) == 1
    root = c.run_root / "planning" / "draft-001"
    context = json.loads((root / "context.json").read_text())
    assert context["search_policy_version"] == SEARCH_POLICY_VERSION
    assert context["portfolio_request"]["min_plan_count"] == 2
    assert context["portfolio_request"]["max_plan_count"] == 2
    assert context["portfolio_request"]["planning_mode"] == "joint_initial_drafts"
    assert [p["plan_id"] for p in json.loads((root / "action_plans.json").read_text())] == ["draft-001-01", "draft-001-02"]
    now = int(time.time())
    for n in nodes:
        directory = c.nodes_dir / f"node-{n['node_id']:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        artifacts = c._initialize_node_artifacts(n, directory)
        assert json.loads((artifacts / "action_plan.json").read_text()) == n["action_plan"]
        assert not (artifacts / "research_intent.json").exists()
        assert n["action_plan"]["operation"] == "draft"
        prompt = c.make_prompt(state, "draft", [0], directory, {
            "started_unix": now, "target_deadline_unix": now + 600, "hard_deadline_unix": now + 1200,
        }).read_text()
        assert "JOINTLY ASSIGNED DRAFT" in prompt
        assert "without a search-brain plan" not in prompt
        assert n["action_plan"]["research_question"] in prompt
        assert n["companion_intent"]["research_question"] in prompt
        assert "complete candidate learning or construction" in prompt
        assert "related mechanisms may be combined" in prompt
        assert "same plugin must start from pristine inputs" in prompt


@pytest.mark.parametrize("after_commit", [False, True])
def test_joint_reserved_resume_does_not_replan_or_duplicate(tmp_path, monkeypatch, after_commit):
    c, state, calls = setup_joint(tmp_path, monkeypatch)
    real_new = c.new_node
    def interrupted(*args):
        if after_commit:
            real_new(*args)
        raise RuntimeError("interrupted during node commit")
    c.new_node = interrupted
    with pytest.raises(RuntimeError, match="interrupted"):
        c.create_initial_draft_nodes(state)
    assert len(calls) == 1 and state["pending_oec_portfolio"]["joint_drafts"]
    spent = state["elapsed_seconds"]
    c.new_node = real_new
    nodes = c.create_initial_draft_nodes(state)
    assert len(nodes) == 2 and len(state["nodes"]) == 2 and len(calls) == 1
    assert state["elapsed_seconds"] >= spent
    assert [n["action_plan"]["plan_id"] for n in state["nodes"]] == ["draft-001-01", "draft-001-02"]
    assert "pending_oec_portfolio" not in state


@pytest.mark.parametrize("task", ALL_TASKS)
def test_task_contracts_do_not_confuse_baseline_names_with_method_restrictions(tmp_path, task):
    c = bare_controller(task, tmp_path)
    text = c.task_method_contract()
    if task.startswith("owl_"):
        assert "complete candidate method" in text and "routing identifiers" in text
        assert "scientific pruning change" not in text
    if task.startswith("openunlearning_"):
        assert "complete candidate unlearning method" in text
        assert "compatibility interfaces" in text and "install_npo()" in text


def test_owl_documentation_removes_protected_edit_permission_without_changing_baseline_body():
    original = '''"""This file is yours to change. So is /workspace/owl."""
def _prune_wanda_opt(args, model, tokenizer, device, prune_n=0, prune_m=0):
    return None

def main() -> None:
    upstream_main.prune_wanda = _prune_wanda_opt
'''
    result = adapt_owl_candidate_source(original)
    assert "So is /workspace/owl" not in result and "read-only reference" in result
    assert "complete candidate method" in result and "routing identifiers" in result
    tree = ast.parse(result)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_candidate_prune_wanda_outlier")
    assert isinstance(fn.body[-1], ast.Return)
    assert fn.body[-1].value.func.id == "shipped_prune_wanda_outlier"
    assert "upstream_main.prune_wanda_outlier = _candidate_prune_wanda_outlier" in result
