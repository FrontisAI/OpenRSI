import os
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("LOGGING_DIR", "/tmp")

from dojo.core.interpreters.base import ExecutionResult
from dojo.core.solvers.operators.crossover import crossover_op
from dojo.core.solvers.utils.journal import Journal, Node
from dojo.core.solvers.utils.metric import MetricValue
from dojo.solvers.evo.direction_registry import build_direction_registry
from dojo.solvers.evo.evo import Evolutionary, SolutionsDatabase
from dojo.solvers.evo.search_brain_router import route_search_brain_decision


LIGHTGBM_CODE = """
import os
import pandas as pd
from lightgbm import LGBMClassifier
data_dir = os.environ["DATA_DIR"]
model = LGBMClassifier()
pd.DataFrame({"prediction": [0.5]}).to_csv("submission.csv", index=False)
"""

CATBOOST_CODE = """
import os
import pandas as pd
from catboost import CatBoostClassifier
data_dir = os.environ["DATA_DIR"]
model = CatBoostClassifier()
pd.DataFrame({"prediction": [0.5]}).to_csv("submission.csv", index=False)
"""

XGBOOST_CODE = """
import os
import pandas as pd
from xgboost import XGBClassifier
data_dir = os.environ["DATA_DIR"]
model = XGBClassifier()
pd.DataFrame({"prediction": [0.5]}).to_csv("submission.csv", index=False)
"""

HYBRID_CODE = LIGHTGBM_CODE + "\nfrom catboost import CatBoostClassifier\ndonor = CatBoostClassifier()\n"


def make_node(node_id: str, code: str, score: float) -> Node:
    node = Node(
        id=node_id,
        code=code,
        plan=f"plan-{node_id}",
        metric=MetricValue(score, maximize=True),
        is_buggy=False,
        exec_time=10,
    )
    node.absorb_exec_result(
        ExecutionResult(term_out=[f"score={score}"], exec_time=10, exit_code=0)
    )
    return node


def brain_decision(operation: str, **overrides):
    decision = {
        "operation": operation,
        "mode": None,
        "parent_key": None,
        "donor_keys": [],
        "source_keys": [],
        "model_families": ["lightgbm"],
        "primary_mechanism": "Apply the selected bounded mechanism.",
        "optimization_plan": "Implement the Search Brain plan and preserve the supplied evaluation contract.",
        "preserve": ["validation split"],
        "required_checks": ["submission.csv exists"],
    }
    decision.update(overrides)
    return {"type": "final_decision", "decision": decision}


@pytest.fixture
def direction_context():
    nodes = [
        make_node("lgb", LIGHTGBM_CODE, 0.90),
        make_node("cat", CATBOOST_CODE, 0.80),
        make_node("xgb", XGBOOST_CODE, 0.70),
    ]
    journal = Journal(nodes)
    registry = build_direction_registry(nodes, lower_is_better=False)
    return journal, registry, nodes


def test_routes_improve_new_direction_and_stop(direction_context):
    journal, registry, nodes = direction_context

    improve = route_search_brain_decision(
        brain_decision("improve_direction", parent_key="D01"),
        registry=registry,
        journal=journal,
    )
    draft = route_search_brain_decision(
        brain_decision("new_direction", model_families=["random-forest"]),
        registry=registry,
        journal=journal,
    )
    stop = route_search_brain_decision(
        brain_decision("stop_or_defer", model_families=[]),
        registry=registry,
        journal=journal,
    )

    assert improve.operator == "improve"
    assert improve.nodes == (nodes[0],)
    assert draft.operator == "draft"
    assert draft.nodes == ()
    assert stop.operator == "skip"
    assert stop.skip_generation is True
    assert "optimization_plan" in improve.planner_guidance


def test_canonical_direction_id_survives_rank_changes_within_generation(direction_context):
    journal, registry, nodes = direction_context
    frozen_direction_id = registry["directions"][0]["direction_id"]
    journal.append(make_node("cat-better", CATBOOST_CODE, 0.95))
    reranked = build_direction_registry(journal.nodes, lower_is_better=False)

    assert reranked["directions"][0]["direction_id"] != frozen_direction_id
    routed = route_search_brain_decision(
        brain_decision("improve_direction", parent_key=frozen_direction_id),
        registry=reranked,
        journal=journal,
    )

    assert routed.nodes == (nodes[0],)


def test_routes_component_transfer_parent_before_donor(direction_context):
    journal, registry, nodes = direction_context
    routed = route_search_brain_decision(
        brain_decision(
            "crossover",
            mode="component_transfer",
            parent_key="D01",
            donor_keys=["D02"],
            model_families=["catboost", "lightgbm"],
        ),
        registry=registry,
        journal=journal,
    )

    assert routed.operator == "crossover"
    assert routed.mode == "component_transfer"
    assert routed.nodes == (nodes[0], nodes[1])


@pytest.mark.parametrize("source_keys", [["D01", "D02"], ["D01", "D02", "D03"]])
def test_routes_two_or_three_pipeline_sources(direction_context, source_keys):
    journal, registry, nodes = direction_context
    routed = route_search_brain_decision(
        brain_decision(
            "crossover",
            mode="pipeline_fusion",
            source_keys=source_keys,
            model_families=["catboost", "lightgbm", "xgboost"],
        ),
        registry=registry,
        journal=journal,
    )

    assert routed.operator == "crossover"
    assert routed.mode == "pipeline_fusion"
    assert routed.nodes == tuple(nodes[: len(source_keys)])


def test_router_rejects_unknown_or_invalid_direction_shapes(direction_context):
    journal, registry, _ = direction_context

    with pytest.raises(ValueError, match="unknown direction key"):
        route_search_brain_decision(
            brain_decision("improve_direction", parent_key="D09"),
            registry=registry,
            journal=journal,
        )
    with pytest.raises(ValueError, match="exactly one donor"):
        route_search_brain_decision(
            brain_decision(
                "crossover",
                mode="component_transfer",
                parent_key="D01",
                donor_keys=[],
            ),
            registry=registry,
            journal=journal,
        )
    with pytest.raises(ValueError, match="two or three sources"):
        route_search_brain_decision(
            brain_decision(
                "crossover",
                mode="pipeline_fusion",
                source_keys=["D01"],
            ),
            registry=registry,
            journal=journal,
        )


def test_crossover_operator_exposes_mode_plan_and_optional_third_source(direction_context):
    journal, _, nodes = direction_context
    captured = {}

    def llm(*, query_data):
        captured.update(query_data)
        return "ok"

    cfg = SimpleNamespace(
        available_packages=[],
        execution_timeout=30,
        step_limit=10,
        data_preview=False,
        experience={"enabled": False},
    )
    result = crossover_op(
        llm,
        cfg,
        None,
        {},
        "task",
        journal,
        nodes[0],
        nodes[1],
        1,
        60,
        input_node3=nodes[2],
        crossover_mode="pipeline_fusion",
        planner_guidance='{"optimization_plan":"fuse aligned OOF branches"}',
    )

    assert result == "ok"
    assert captured["crossover_mode"] == "pipeline_fusion"
    assert "fuse aligned OOF" in captured["planner_guidance"]
    assert "XGBClassifier" in captured["prev_code3"]
    assert "score=0.7" in captured["prev_terminal_output3"]


def test_v7_component_transfer_creation_calls_crossover_and_stop_calls_no_generator(
    direction_context,
):
    journal, _, nodes = direction_context
    solver = Evolutionary.__new__(Evolutionary)
    solver.journal = journal
    solver.lower_is_better = False
    solver.logger = SimpleNamespace(warning=lambda *args, **kwargs: None)
    solver.cfg = SimpleNamespace(
        cross_improve={"max_generation_retries": 0, "max_static_compute_units": 100},
    )
    calls = []

    def fake_crossover(
        node1,
        node2,
        *,
        input_node3=None,
        crossover_mode=None,
        planner_guidance=None,
        direction_proposal=None,
    ):
        calls.append((node1, node2, input_node3, crossover_mode, planner_guidance))
        return Node(
            code=HYBRID_CODE,
            plan="child",
            parents=[node1, node2],
            metric=MetricValue(0.91, maximize=True),
            is_buggy=False,
            direction_proposal=direction_proposal,
        )

    solver._crossover = fake_crossover
    solver._improve = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("improve must not be called")
    )
    solver._draft = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("draft must not be called")
    )
    database = SolutionsDatabase(1, 10, False, SimpleNamespace())

    component = brain_decision(
        "crossover",
        mode="component_transfer",
        parent_key="D01",
        donor_keys=["D02"],
        model_families=["catboost", "lightgbm"],
    )
    child, _ = solver._create_cross_improve_node(component, database)

    assert child is not None
    assert calls[0][:4] == (nodes[0], nodes[1], None, "component_transfer")

    calls.clear()
    skipped, _ = solver._create_cross_improve_node(
        brain_decision("stop_or_defer", model_families=[]),
        database,
    )
    assert skipped is None
    assert calls == []


def test_operation_templates_expose_search_brain_decision_contract():
    config_dir = (
        Path(__file__).parents[1]
        / "src/dojo/configs/solver/operators/mlebench/aira_operators"
    )
    draft = (config_dir / "draft.yaml").read_text()
    improve = (config_dir / "improve.yaml").read_text()
    crossover = (config_dir / "crossover.yaml").read_text()

    assert "Search Brain New-Direction Decision" in draft
    assert "Search Brain Improve Decision" in improve
    assert "Search Brain Crossover Decision" in crossover
    assert "component_transfer" in crossover
    assert "pipeline_fusion" in crossover
    assert "prev_code3" in crossover


def test_experience_operation_templates_preserve_agentic_route_context():
    config_dir = (
        Path(__file__).parents[1]
        / "src/dojo/configs/solver/operators/mlebench/aira_operators"
    )
    improve = (config_dir / "improve_experience.yaml").read_text()
    crossover = (config_dir / "crossover_experience.yaml").read_text()

    assert "Search Brain Improve Decision" in improve
    assert "Treat specific numeric hyperparameters" in improve
    assert "Search Brain Crossover Decision" in crossover
    assert "component_transfer" in crossover
    assert "pipeline_fusion" in crossover
    assert "prev_code3" in crossover
    assert "has_third_source" in crossover
    assert "crossover_mode" in crossover
    assert "planner_guidance" in crossover


def test_search_brain_and_operation_prompts_define_plan_granularity_policy():
    config_dir = (
        Path(__file__).parents[1]
        / "src/dojo/configs/solver/operators/mlebench/aira_operators"
    )
    planner = (config_dir / "cross_improve_planner.yaml").read_text()
    agentic_brain = (config_dir / "search_brain.yaml").read_text()
    operation_prompts = [
        (config_dir / name).read_text()
        for name in (
            "draft.yaml",
            "improve.yaml",
            "crossover.yaml",
            "improve_experience.yaml",
            "crossover_experience.yaml",
        )
    ]

    assert "Plan Granularity Policy" in planner
    assert "Do not invent or hard-code exact hyperparameter values" in planner
    assert "observed value" in planner
    assert "suggested range" in planner
    assert "starting point" in planner
    assert "PLAN GRANULARITY POLICY" in agentic_brain
    assert "Do not invent or hard-code final numeric hyperparameters" in agentic_brain
    assert "exactly as representative" in agentic_brain
    assert "non-binding" in agentic_brain
    for prompt in operation_prompts:
        assert "Treat specific numeric hyperparameters" in prompt
        assert "suggestions unless" in prompt
        assert "remaining runtime" in prompt
