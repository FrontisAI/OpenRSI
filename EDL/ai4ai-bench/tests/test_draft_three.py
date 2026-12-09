"""Three cold-start intents do not enlarge normal tree portfolios."""
import json
from types import SimpleNamespace

import pytest

from rsi.cc_planning import planning_prompt
from rsi.oec.adapter import _consume_pending
from rsi.oec.history import build_history
from rsi.oec.session import Toolbox
from scripts.research_stage_hook import read_submission
from test_oec import plan, source
from test_search import bare_controller


def intents():
    return [dict(plan(), operation="draft", target_component=f"component {i}",
                 research_question=f"Can mechanism {i} improve learning?",
                 mechanism_hypothesis=f"mechanism {i} changes the learning signal")
            for i in range(3)]


def test_joint_three_validates_and_normal_portfolio_stays_at_two(tmp_path):
    history = build_history({"baseline": {"valid": True, "metric": 5}, "nodes": []},
                            "ddpo_sd15_aesthetic", "max")
    box = Toolbox(history, {}, source, lambda _: {0}, min_plan_count=3,
                  max_plan_count=3, joint_drafts=True)
    assert len(box.validate(intents())) == 3
    with pytest.raises(ValueError, match="3..3"):
        box.validate(intents()[:2])
    with pytest.raises(ValueError, match="max <= 2"):
        Toolbox(history, {}, source, lambda _: {0}, max_plan_count=3)
    p = tmp_path / "action_plans.json"
    p.write_text(json.dumps({"proposals": intents()}))
    assert len(read_submission(p, "planning")["proposals"]) == 3


def test_three_slots_route_once_and_each_sees_other_two_questions(tmp_path):
    c = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    c.save_state = lambda _: None
    c.program_for_node = lambda _: SimpleNamespace(metadata={"node_id": 0, "patch_path": None})
    plans = [dict(p, plan_id=f"draft-001-{i+1:02d}") for i,p in enumerate(intents())]
    tree = {"elapsed_seconds": 0, "nodes": [], "planning": {"drafts": {}},
            "pending_oec_portfolio": {"plans": plans, "next_index": 0,
                "portfolio_id": "draft-001", "owner_key": "drafts", "joint_drafts": True,
                "root": str(tmp_path / "planning"), "cc_session_id": "joint-session",
                "cc_home": str(tmp_path / "home")}}
    nodes = [_consume_pending(c, tree) for _ in range(3)]
    assert _consume_pending(c, tree) is None
    assert tree["initial_draft_phase"]["configured_count"] == 3
    assert tree["initial_draft_phase"]["created"]
    for i,n in enumerate(nodes):
        assert n["mode"] == "draft" and n["parent_ids"] == [0]
        assert n["research_session"]["fork"]
        assert n["research_session"]["session_id"] == "joint-session"
        text = n["companion_intent"]["research_question"]
        assert plans[i]["research_question"] not in text
        assert all(p["research_question"] in text for j,p in enumerate(plans) if j != i)


def test_three_prompt_requires_three_independent_questions():
    initial = {"task": "ddpo_sd15_aesthetic", "target_deadline_unix": 10,
               "hard_deadline_unix": 20, "total_remaining_seconds": 100,
               "metric": "score", "direction": "higher is better", "gpu": 0,
               "timing": {}, "portfolio_request": {"min_plan_count": 3, "max_plan_count": 3}}
    text = planning_prompt(initial, joint_drafts=True)
    assert "exactly three complementary Draft questions" in text
    assert "Allowed slots: 3 to 3" in text
    assert "primary_node=0 for every Draft" in text
    assert "independent" in text or "none is a continuation" in text
    assert "two complementary" not in text
