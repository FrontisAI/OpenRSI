"""Planner-facing wording does not alter the internal metric direction."""
import json

import pytest

from rsi.oec import adapter
from test_oec import plan
from test_joint_drafts import setup_joint
from test_search import ALL_TASKS


@pytest.mark.parametrize("task", ALL_TASKS)
@pytest.mark.parametrize("joint_drafts", [False, True])
def test_planner_receives_explicit_metric_direction(tmp_path, monkeypatch, task, joint_drafts):
    controller, state, calls = setup_joint(tmp_path, monkeypatch, task)
    internal_direction = controller.spec.direction
    if not joint_drafts:
        def cc_session(**kwargs):
            from rsi.oec.session import Toolbox
            calls.append([{"content": "planning"}, {"content": json.dumps(kwargs["initial"])}])
            box = Toolbox(kwargs["history"], kwargs["session"].setdefault("tools", {}),
                          kwargs["source"], kwargs["ancestor"])
            box.reserve([plan()])
            kwargs["session"]["plans"] = kwargs["session"]["tools"]["reservation"]
            return kwargs["session"]["plans"]
        monkeypatch.setattr(adapter, "run_cc_planning", cc_session)

    adapter.plan_node(controller, state, joint_drafts=joint_drafts)

    assert len(calls) == 1
    expected = {"min": "lower is better", "max": "higher is better"}[internal_direction]
    initial = json.loads(calls[0][1]["content"])
    portfolio = "draft-001" if joint_drafts else "plan-001"
    context = json.loads((controller.run_root / "planning" / portfolio / "context.json").read_text())
    assert initial["direction"] == context["direction"] == expected
    assert initial["metric"] == controller.spec.proxy_metric
    assert controller.spec.direction == internal_direction
