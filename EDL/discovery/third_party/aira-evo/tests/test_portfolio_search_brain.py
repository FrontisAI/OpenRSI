import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("LOGGING_DIR", "/tmp")

from dojo.core.interpreters.base import ExecutionResult
from dojo.core.solvers.operators.portfolio_search_brain import (
    PortfolioSearchBrainToolbox,
    expand_flexible_portfolio,
    flexible_portfolio_search_brain_op,
    portfolio_search_brain_op,
    validate_flexible_portfolio,
    validate_portfolio,
)
from dojo.core.solvers.utils.journal import Journal, Node
from dojo.core.solvers.utils.metric import MetricValue
from dojo.solvers.evo.direction_registry import (
    build_direction_registry,
    validate_generated_code,
)
import dojo.solvers.evo.evo as evo_module
import dojo.core.solvers.operators.portfolio_search_brain as portfolio_module
from dojo.solvers.evo.evo import Evolutionary
from dojo.solvers.evo.search_brain_router import route_search_brain_decision
from dojo.utils.state import EvolutionaryState


MODEL_CODES = {
    "lightgbm": """
import os
import pandas as pd
from lightgbm import LGBMClassifier
model = LGBMClassifier()
pd.DataFrame({"prediction": [0.5]}).to_csv("submission.csv", index=False)
""",
    "catboost": """
import os
import pandas as pd
from catboost import CatBoostClassifier
model = CatBoostClassifier()
pd.DataFrame({"prediction": [0.5]}).to_csv("submission.csv", index=False)
""",
    "xgboost": """
import os
import pandas as pd
from xgboost import XGBClassifier
model = XGBClassifier()
pd.DataFrame({"prediction": [0.5]}).to_csv("submission.csv", index=False)
""",
    "random_forest": """
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
pd.DataFrame({"prediction": [0.5]}).to_csv("submission.csv", index=False)
""",
    "logistic_regression": """
import os
import pandas as pd
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
pd.DataFrame({"prediction": [0.5]}).to_csv("submission.csv", index=False)
""",
}


def make_node(node_id: str, family: str, score: float) -> Node:
    node = Node(
        id=node_id,
        code=MODEL_CODES[family],
        plan=f"baseline-{family}",
        metric=MetricValue(score, maximize=True),
        is_buggy=False,
        exec_time=10,
    )
    node.absorb_exec_result(ExecutionResult(term_out=[f"score={score}"], exec_time=10, exit_code=0))
    return node


@pytest.fixture
def portfolio_context():
    nodes = [
        make_node("lgb", "lightgbm", 0.90),
        make_node("cat", "catboost", 0.85),
        make_node("xgb", "xgboost", 0.80),
        make_node("rf", "random_forest", 0.75),
        make_node("lr", "logistic_regression", 0.70),
    ]
    journal = Journal(nodes)
    registry = build_direction_registry(nodes, lower_is_better=False)
    return journal, registry


def proposal(
    proposal_id: str,
    rank: int,
    operation: str,
    *,
    mode=None,
    parent_key=None,
    donor_keys=None,
    source_keys=None,
    families=None,
    mechanism=None,
    changed_components=None,
    novelty_axes=None,
    reservation_id=None,
):
    mechanism = mechanism or f"Apply distinct bounded mechanism {proposal_id}."
    if changed_components is None:
        if operation == "stop_or_defer":
            changed_components = []
        elif operation == "crossover" and mode == "pipeline_fusion":
            changed_components = ["ensemble"]
        else:
            changed_components = ["model"]
    if novelty_axes is None:
        novelty_axes = ["model_family", "representation"] if operation == "new_direction" else []
    return {
        "proposal_id": proposal_id,
        "rank": rank,
        "operation": operation,
        "mode": mode,
        "parent_key": parent_key,
        "donor_keys": donor_keys or [],
        "source_keys": source_keys or [],
        "model_families": families or [],
        "changed_components": changed_components,
        "novelty_axes": novelty_axes,
        "primary_mechanism": mechanism,
        "optimization_plan": (
            f"Implement {mechanism} at one explicit component boundary. Preserve the current validation "
            "and submission contract, fit learned transforms inside each fold, compare the same-contract "
            "validation score, and fall back when runtime, shape, or finite-prediction checks fail."
        ),
        "preserve": ["validation contract", "submission schema"],
        "required_checks": ["same-contract validation", "finite aligned submission"],
        "reservation_id": reservation_id,
    }


def valid_proposals(with_reservations: bool = False):
    def reservation(index):
        return f"R{index:02d}" if with_reservations else None

    return [
        proposal(
            "P1",
            1,
            "improve_direction",
            parent_key="D01",
            families=["lightgbm"],
            mechanism="Add fold-local monotonic feature interactions.",
            reservation_id=reservation(1),
        ),
        proposal(
            "P2",
            2,
            "improve_direction",
            parent_key="D02",
            families=["catboost"],
            mechanism="Add leakage-safe ordered categorical aggregates.",
            reservation_id=reservation(2),
        ),
        proposal(
            "P3",
            3,
            "crossover",
            mode="component_transfer",
            parent_key="D01",
            donor_keys=["D03"],
            families=["lightgbm", "xgboost"],
            mechanism="Transfer D03 calibrated residual features into D01.",
            reservation_id=reservation(3),
        ),
        proposal(
            "P4",
            4,
            "crossover",
            mode="pipeline_fusion",
            source_keys=["D04", "D05"],
            families=["random_forest", "logistic_regression"],
            mechanism="Fuse D04 and D05 through aligned out-of-fold probabilities.",
            reservation_id=reservation(4),
        ),
        proposal(
            "P5",
            5,
            "improve_direction",
            parent_key="D03",
            families=["xgboost"],
            mechanism="Add fold-stable probability calibration to D03.",
            reservation_id=reservation(5),
        ),
    ]


def v10_proposal(*args, repeat_count: int, **kwargs):
    value = proposal(*args, **kwargs)
    value["repeat_count"] = repeat_count
    return value


def config(**overrides):
    values = {
        "enabled": True,
        "planner_mode": "v8_portfolio",
        "max_brain_steps": 14,
        "max_code_inspections": 6,
        "max_code_chars_per_direction": 24_000,
        "max_total_code_chars": 100_000,
        "max_registry_chars": 60_000,
        "max_same_parent": 2,
        "metric_lower_bound": 0.0,
        "metric_upper_bound": 1.0,
        "metric_ceiling_epsilon": 1e-12,
        "allow_stop_at_global_ceiling": True,
    }
    values.update(overrides)
    return {"cross_improve": values}


def inspect_required_code(toolbox):
    for key in ("D01", "D02", "D03", "D04", "D05"):
        toolbox.execute("get_exemplar_code", {"direction_key": key})
    toolbox.execute(
        "estimate_execution_cost",
        {
            "operation": "pipeline_fusion",
            "direction_keys": ["D04", "D05"],
            "plan_summary": "aligned OOF probability fusion",
        },
    )


def test_compact_registry_and_history_code_tools_are_separate(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )

    assert "LGBMClassifier" not in toolbox.compact_registry
    history = toolbox.execute(
        "inspect_direction_history",
        {"direction_key": "D01", "limit": 5},
    )
    exemplar = toolbox.execute("get_exemplar_code", {"direction_key": "D01"})

    assert "code" not in history
    assert all("code" not in attempt for attempt in history["attempts"])
    assert "LGBMClassifier" in exemplar["code"]
    assert toolbox.inspected_direction_keys == {"D01"}


def test_exemplar_code_must_be_read_to_completion_before_direction_is_inspected(
    portfolio_context,
):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config(
            max_code_chars_per_direction=40,
            max_total_code_chars=2_000,
        )["cross_improve"],
    )
    chunks = []
    offset = 0

    while True:
        result = toolbox.execute(
            "get_exemplar_code",
            {"direction_key": "D01", "offset": offset},
        )
        chunks.append(result["code"])
        if result["inspection_complete"]:
            break
        assert "D01" not in toolbox.inspected_direction_keys
        offset = result["next_offset"]

    assert "".join(chunks) == MODEL_CODES["lightgbm"]
    assert toolbox.inspected_direction_keys == {"D01"}
    repeated = toolbox.execute(
        "get_exemplar_code",
        {"direction_key": "D01", "offset": len(MODEL_CODES["lightgbm"])},
    )
    assert repeated["already_inspected"] is True
    assert repeated["code"] == ""


def test_portfolio_validation_routes_exactly_five_and_rejects_non_ceiling_stop(
    portfolio_context,
):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    inspect_required_code(toolbox)

    validated = validate_portfolio(
        valid_proposals(),
        toolbox=toolbox,
        expected_count=5,
    )
    routed = [route_search_brain_decision(item, registry=registry, journal=journal) for item in validated]

    assert len(validated) == 5
    assert [item.operator for item in routed] == [
        "improve",
        "improve",
        "crossover",
        "crossover",
        "improve",
    ]

    stopped = valid_proposals()
    stopped[-1] = proposal(
        "P5",
        5,
        "stop_or_defer",
        mechanism="Defer because the global metric ceiling is reached.",
    )
    with pytest.raises(ValueError, match="global metric ceiling"):
        validate_portfolio(stopped, toolbox=toolbox, expected_count=5)


def test_new_direction_requires_supported_absent_family_novelty_check(
    portfolio_context,
):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    inspect_required_code(toolbox)
    drafted = valid_proposals()
    drafted[-1] = proposal(
        "P5",
        5,
        "new_direction",
        families=["svm"],
        mechanism="Draft a leakage-safe support vector margin pipeline.",
    )

    with pytest.raises(ValueError, match="no passing novelty check"):
        validate_portfolio(drafted, toolbox=toolbox, expected_count=5)

    covered = toolbox.execute(
        "check_direction_novelty",
        {"model_families": ["lightgbm"]},
    )
    unsupported = toolbox.execute(
        "check_direction_novelty",
        {"model_families": ["invented_quantum_forest"]},
    )
    novel = toolbox.execute(
        "check_direction_novelty",
        {"model_families": ["svm"]},
    )

    assert covered["is_genuinely_absent"] is False
    assert unsupported["is_genuinely_absent"] is False
    assert unsupported["unsupported_families"] == ["invented_quantum_forest"]
    assert novel["is_genuinely_absent"] is True
    assert len(validate_portfolio(drafted, toolbox=toolbox, expected_count=5)) == 5


def test_v9_rejects_more_than_one_changed_component(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    inspect_required_code(toolbox)
    proposals = valid_proposals()
    proposals[0]["changed_components"] = ["model", "feature_engineering"]

    with pytest.raises(ValueError, match="changed_components must contain exactly one"):
        validate_portfolio(proposals, toolbox=toolbox, expected_count=5)


def test_v9_rejects_undeclared_direction_reference_in_improve(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    inspect_required_code(toolbox)
    proposals = valid_proposals()
    proposals[0]["optimization_plan"] = (
        "Import D03 residual features into D01 while preserving the current validation and submission "
        "contract. Compare the same-contract validation score and fall back when runtime, shape, or "
        "finite-prediction checks fail."
    )

    with pytest.raises(ValueError, match="references undeclared direction keys.*D03"):
        validate_portfolio(proposals, toolbox=toolbox, expected_count=5)


def test_v9_rejects_model_family_only_new_direction(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    inspect_required_code(toolbox)
    toolbox.execute("check_direction_novelty", {"model_families": ["svm"]})
    proposals = valid_proposals()
    proposals[-1] = proposal(
        "P5",
        5,
        "new_direction",
        families=["svm"],
        changed_components=["model"],
        novelty_axes=["model_family"],
        mechanism="Replace the incumbent model family with a support vector machine.",
    )

    with pytest.raises(ValueError, match="at least two novelty_axes"):
        validate_portfolio(proposals, toolbox=toolbox, expected_count=5)


def test_v9_accepts_new_direction_with_non_family_novelty_axis(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    inspect_required_code(toolbox)
    toolbox.execute("check_direction_novelty", {"model_families": ["svm"]})
    proposals = valid_proposals()
    proposals[-1] = proposal(
        "P5",
        5,
        "new_direction",
        families=["svm"],
        changed_components=["model"],
        novelty_axes=["model_family", "representation"],
        mechanism="Draft a margin model over a new task-specific representation.",
    )

    assert len(validate_portfolio(proposals, toolbox=toolbox, expected_count=5)) == 5


def test_v9_rejects_novelty_axes_outside_new_direction(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    inspect_required_code(toolbox)
    proposals = valid_proposals()
    proposals[0]["novelty_axes"] = ["representation"]

    with pytest.raises(ValueError, match="novelty_axes must be empty outside new_direction"):
        validate_portfolio(proposals, toolbox=toolbox, expected_count=5)


def test_v9_pipeline_fusion_can_only_change_ensemble_boundary(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    inspect_required_code(toolbox)
    proposals = valid_proposals()
    proposals[3]["changed_components"] = ["model"]

    with pytest.raises(ValueError, match="pipeline_fusion changed_components"):
        validate_portfolio(proposals, toolbox=toolbox, expected_count=5)


def test_v9_quality_first_accepts_one_operation_form(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    for key in ("D01", "D02", "D03", "D04", "D05"):
        toolbox.execute("get_exemplar_code", {"direction_key": key})
    proposals = [
        proposal(
            f"P{index}",
            index,
            "improve_direction",
            parent_key=f"D{index:02d}",
            mechanism=f"Apply bounded quality-first improvement mechanism {index}.",
        )
        for index in range(1, 6)
    ]

    assert len(validate_portfolio(proposals, toolbox=toolbox, expected_count=5)) == 5


def test_v9_quality_first_accepts_repeated_parent_with_distinct_mechanisms(
    portfolio_context,
):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    toolbox.execute("get_exemplar_code", {"direction_key": "D01"})
    proposals = [
        proposal(
            f"P{index + 1}",
            index + 1,
            "improve_direction",
            parent_key="D01",
            families=["lightgbm"],
            mechanism=mechanism,
        )
        for index, mechanism in enumerate(
            (
                "Add fold-local categorical target encodings to D01.",
                "Calibrate D01 probabilities with held-out fold predictions.",
                "Prune D01 features using cross-fold stability evidence.",
                "Reweight D01 residuals to emphasize consistently hard examples.",
                "Constrain D01 tree splits with observed monotonic relationships.",
            )
        )
    ]

    assert len(validate_portfolio(proposals, toolbox=toolbox, expected_count=5)) == 5


def test_v9_quality_first_rejects_more_than_one_new_direction(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    for key in ("D01", "D02", "D03"):
        toolbox.execute("get_exemplar_code", {"direction_key": key})
    for family in ("svm", "mlp"):
        result = toolbox.execute(
            "check_direction_novelty",
            {"model_families": [family]},
        )
        assert result["is_genuinely_absent"] is True
    proposals = [
        proposal(
            "P1",
            1,
            "improve_direction",
            parent_key="D01",
            mechanism="Improve D01 fold-local feature stability.",
        ),
        proposal(
            "P2",
            2,
            "improve_direction",
            parent_key="D02",
            mechanism="Improve D02 calibrated probability stability.",
        ),
        proposal(
            "P3",
            3,
            "improve_direction",
            parent_key="D03",
            mechanism="Improve D03 leakage-safe residual stability.",
        ),
        proposal(
            "P4",
            4,
            "new_direction",
            families=["svm"],
            mechanism="Draft a leakage-safe support vector margin pipeline.",
        ),
        proposal(
            "P5",
            5,
            "new_direction",
            families=["mlp"],
            mechanism="Draft a regularized multilayer perceptron pipeline.",
        ),
    ]

    with pytest.raises(ValueError, match="at most one new_direction"):
        validate_portfolio(proposals, toolbox=toolbox, expected_count=5)


def test_v10_one_experiment_can_allocate_all_five_execution_slots(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config(planner_mode="v10_flexible_budget")["cross_improve"],
    )
    toolbox.execute("get_exemplar_code", {"direction_key": "D01"})
    experiments = [
        v10_proposal(
            "P1",
            1,
            "improve_direction",
            parent_key="D01",
            families=["lightgbm"],
            mechanism="Calibrate D01 probabilities using fold-held predictions.",
            repeat_count=5,
        )
    ]

    validated = validate_flexible_portfolio(
        experiments,
        toolbox=toolbox,
        max_execution_slots=5,
    )
    attempts = expand_flexible_portfolio(validated, max_execution_slots=5)

    assert [attempt["proposal_id"] for attempt in attempts] == [
        "P1-S1",
        "P1-S2",
        "P1-S3",
        "P1-S4",
        "P1-S5",
    ]
    assert {attempt["experiment_id"] for attempt in attempts} == {"P1"}
    assert [attempt["sample_index"] for attempt in attempts] == [1, 2, 3, 4, 5]
    assert [attempt["execution_slot"] for attempt in attempts] == [1, 2, 3, 4, 5]
    assert {attempt["repeat_count"] for attempt in attempts} == {5}
    assert {attempt["parent_key"] for attempt in attempts} == {"D01"}


def test_v10_mixed_allocation_may_leave_execution_slots_unused(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config(planner_mode="v10_flexible_budget")["cross_improve"],
    )
    for key in ("D01", "D02"):
        toolbox.execute("get_exemplar_code", {"direction_key": key})
    experiments = [
        v10_proposal(
            "P1",
            1,
            "improve_direction",
            parent_key="D01",
            families=["lightgbm"],
            mechanism="Calibrate D01 probabilities using fold-held predictions.",
            repeat_count=2,
        ),
        v10_proposal(
            "P2",
            2,
            "improve_direction",
            parent_key="D02",
            families=["catboost"],
            mechanism="Prune D02 features using cross-fold stability evidence.",
            repeat_count=1,
        ),
    ]

    validated = validate_flexible_portfolio(
        experiments,
        toolbox=toolbox,
        max_execution_slots=5,
    )
    attempts = expand_flexible_portfolio(validated, max_execution_slots=5)

    assert len(validated) == 2
    assert len(attempts) == 3
    assert [attempt["experiment_id"] for attempt in attempts] == ["P1", "P1", "P2"]


@pytest.mark.parametrize("repeat_count", [0, -1, 6, True])
def test_v10_rejects_invalid_executable_repeat_count(portfolio_context, repeat_count):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config(planner_mode="v10_flexible_budget")["cross_improve"],
    )
    toolbox.execute("get_exemplar_code", {"direction_key": "D01"})
    experiments = [
        v10_proposal(
            "P1",
            1,
            "improve_direction",
            parent_key="D01",
            families=["lightgbm"],
            repeat_count=repeat_count,
        )
    ]

    with pytest.raises(ValueError, match="repeat_count"):
        validate_flexible_portfolio(
            experiments,
            toolbox=toolbox,
            max_execution_slots=5,
        )


def test_v10_rejects_total_allocation_above_five(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config(planner_mode="v10_flexible_budget")["cross_improve"],
    )
    for key in ("D01", "D02"):
        toolbox.execute("get_exemplar_code", {"direction_key": key})
    experiments = [
        v10_proposal(
            "P1",
            1,
            "improve_direction",
            parent_key="D01",
            families=["lightgbm"],
            repeat_count=3,
        ),
        v10_proposal(
            "P2",
            2,
            "improve_direction",
            parent_key="D02",
            families=["catboost"],
            repeat_count=3,
        ),
    ]

    with pytest.raises(ValueError, match="execution slot limit"):
        validate_flexible_portfolio(
            experiments,
            toolbox=toolbox,
            max_execution_slots=5,
        )


def test_v10_defer_is_a_single_zero_slot_intent(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config(planner_mode="v10_flexible_budget")["cross_improve"],
    )
    deferred = [
        v10_proposal(
            "P1",
            1,
            "stop_or_defer",
            mechanism="Defer because all evidenced hypotheses have low expected value.",
            repeat_count=0,
        )
    ]

    validated = validate_flexible_portfolio(
        deferred,
        toolbox=toolbox,
        max_execution_slots=5,
    )

    assert expand_flexible_portfolio(validated, max_execution_slots=5) == []

    toolbox.execute("get_exemplar_code", {"direction_key": "D01"})
    mixed = [
        deferred[0],
        v10_proposal(
            "P2",
            2,
            "improve_direction",
            parent_key="D01",
            families=["lightgbm"],
            repeat_count=1,
        ),
    ]
    with pytest.raises(ValueError, match="cannot mix"):
        validate_flexible_portfolio(
            mixed,
            toolbox=toolbox,
            max_execution_slots=5,
        )


def test_v10_reservation_freezes_repeat_allocation(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config(planner_mode="v10_flexible_budget")["cross_improve"],
    )
    toolbox.execute("get_exemplar_code", {"direction_key": "D01"})
    reserved = v10_proposal(
        "P1",
        1,
        "improve_direction",
        parent_key="D01",
        families=["lightgbm"],
        repeat_count=5,
    )
    result = toolbox.execute("reserve_portfolio", {"proposals": [reserved]})
    final = dict(reserved, reservation_id=result["reservations"][0]["reservation_id"])

    assert len(
        validate_flexible_portfolio(
            [final],
            toolbox=toolbox,
            max_execution_slots=5,
            require_reservations=True,
        )
    ) == 1

    final["repeat_count"] = 4
    with pytest.raises(ValueError, match="changed reserved repeat_count"):
        validate_flexible_portfolio(
            [final],
            toolbox=toolbox,
            max_execution_slots=5,
            require_reservations=True,
        )


def test_v10_continuous_session_expands_one_reserved_experiment_five_times(
    portfolio_context,
):
    journal, registry = portfolio_context
    reserved = v10_proposal(
        "P1",
        1,
        "improve_direction",
        parent_key="D01",
        families=["lightgbm"],
        repeat_count=5,
    )
    final = dict(reserved, reservation_id="R01")
    llm = FakeAgenticLLM(
        [
            tool_request("get_exemplar_code", {"direction_key": "D01"}),
            tool_request("reserve_portfolio", {"proposals": [reserved]}),
            {"type": "final_portfolio", "portfolio": {"proposals": [final]}},
        ]
    )

    attempts, metrics = flexible_portfolio_search_brain_op(
        llm,
        config(planner_mode="v10_flexible_budget"),
        task_description="binary classification",
        journal=journal,
        registry=registry,
        expected_count=5,
        remaining_time=43_000,
    )

    assert len(attempts) == 5
    assert {attempt["experiment_id"] for attempt in attempts} == {"P1"}
    assert metrics["experiment_count"] == 1
    assert metrics["allocated_execution_slots"] == 5
    assert metrics["unused_execution_slots"] == 0


def test_v11_rejects_early_one_slot_but_keeps_operation_choice_free(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config(planner_mode="v11_evidence_calibrated")["cross_improve"],
    )
    for key in ("D01", "D02"):
        toolbox.execute("get_exemplar_code", {"direction_key": key})
    early_evidence = {
        "attempt_count": 0,
        "consecutive_non_frontier_attempts": 0,
        "valid_direction_count": 2,
    }
    one_slot = [
        v10_proposal(
            "P1",
            1,
            "improve_direction",
            parent_key="D01",
            families=["lightgbm"],
            repeat_count=1,
        )
    ]

    with pytest.raises(ValueError, match="at least 3 execution slots"):
        portfolio_module.validate_evidence_calibrated_portfolio(
            one_slot,
            toolbox=toolbox,
            max_execution_slots=5,
            search_evidence=early_evidence,
            remaining_time_seconds=43_000,
        )

    three_slots_same_operation = [
        dict(one_slot[0], repeat_count=2),
        v10_proposal(
            "P2",
            2,
            "improve_direction",
            parent_key="D02",
            families=["catboost"],
            mechanism="Add leakage-safe ordered feature smoothing to D02.",
            repeat_count=1,
        ),
    ]
    assert len(
        portfolio_module.validate_evidence_calibrated_portfolio(
            three_slots_same_operation,
            toolbox=toolbox,
            max_execution_slots=5,
            search_evidence=early_evidence,
            remaining_time_seconds=43_000,
        )
    ) == 2


def test_v11_defer_and_repeat_guards_follow_evidence(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config(planner_mode="v11_evidence_calibrated")["cross_improve"],
    )
    toolbox.execute("get_exemplar_code", {"direction_key": "D01"})
    early_evidence = {
        "attempt_count": 0,
        "consecutive_non_frontier_attempts": 0,
        "valid_direction_count": 1,
    }
    mature_stagnation = {
        "attempt_count": 8,
        "consecutive_non_frontier_attempts": 5,
        "valid_direction_count": 1,
    }
    deferred = [
        v10_proposal(
            "P1",
            1,
            "stop_or_defer",
            mechanism="Stop only after enough evaluated attempts show sustained frontier stagnation.",
            repeat_count=0,
        )
    ]

    with pytest.raises(ValueError, match="insufficient evidence for terminal defer"):
        portfolio_module.validate_evidence_calibrated_portfolio(
            deferred,
            toolbox=toolbox,
            max_execution_slots=5,
            search_evidence=early_evidence,
            remaining_time_seconds=43_000,
        )
    assert portfolio_module.validate_evidence_calibrated_portfolio(
        deferred,
        toolbox=toolbox,
        max_execution_slots=5,
        search_evidence=mature_stagnation,
        remaining_time_seconds=43_000,
    ) == deferred

    repeat_three = [
        v10_proposal(
            "P1",
            1,
            "improve_direction",
            parent_key="D01",
            families=["lightgbm"],
            repeat_count=3,
        )
    ]
    with pytest.raises(ValueError, match="repeat_count.*at most 2"):
        portfolio_module.validate_evidence_calibrated_portfolio(
            repeat_three,
            toolbox=toolbox,
            max_execution_slots=5,
            search_evidence=mature_stagnation,
            remaining_time_seconds=8_000,
        )


def test_v11_prompt_exposes_online_evidence_without_operation_quotas():
    root = Path(__file__).resolve().parents[3]
    operator = (
        root
        / "third_party/aira-evo/src/dojo/configs/solver/operators/mlebench/aira_operators/portfolio_search_brain_v11.yaml"
    ).read_text().lower()

    assert "search_evidence" in operator
    assert "frontier_hit_rate" in operator
    assert "three to five" in operator
    assert "no operation quota" in operator
    assert "exactly five" not in operator


def test_metric_ceiling_allows_at_most_one_stop():
    nodes = [
        make_node("lgb", "lightgbm", 1.0),
        make_node("cat", "catboost", 0.85),
        make_node("xgb", "xgboost", 0.80),
        make_node("rf", "random_forest", 0.75),
        make_node("lr", "logistic_regression", 0.70),
    ]
    journal = Journal(nodes)
    registry = build_direction_registry(nodes, lower_is_better=False)
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    for key in ("D01", "D02", "D03", "D04"):
        toolbox.execute("get_exemplar_code", {"direction_key": key})
    stopped = valid_proposals()
    stopped[3] = proposal(
        "P4",
        4,
        "stop_or_defer",
        mechanism="Defer because the configured global metric ceiling is reached.",
    )
    stopped[4] = proposal(
        "P5",
        5,
        "improve_direction",
        parent_key="D04",
        families=["random_forest"],
        mechanism="Add fold-stable probability calibration to D04.",
    )

    assert len(validate_portfolio(stopped, toolbox=toolbox, expected_count=5)) == 5
    stopped[2] = proposal(
        "P3",
        3,
        "stop_or_defer",
        mechanism="Defer another slot at the same global ceiling.",
    )
    with pytest.raises(ValueError, match="at most one stop_or_defer"):
        validate_portfolio(stopped, toolbox=toolbox, expected_count=5)


class FakeAgenticLLM:
    client_content_key = "content"

    def __init__(self, outputs):
        self.outputs = [json.dumps(item) for item in outputs]
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        output = self.outputs.pop(0)
        if kwargs.get("query_data") is not None:
            prompt_messages = [
                {"role": "system", "content": "portfolio system"},
                {"role": "user", "content": kwargs["query_data"]["direction_registry"]},
            ]
        else:
            prompt_messages = kwargs["messages"]
        return output, {
            "usage": {"total_tokens": 10, "cumulative_num_llm_calls": len(self.calls)},
            "prompt_messages": prompt_messages,
            "completion_text": output,
        }


def tool_request(tool, arguments):
    return {"type": "tool_request", "tool": tool, "arguments": arguments}


def test_one_continuous_session_returns_five_plans_without_persisting_code(
    portfolio_context,
):
    journal, registry = portfolio_context
    reserve_payload = valid_proposals()
    final_payload = valid_proposals(with_reservations=True)
    outputs = [
        *[tool_request("get_exemplar_code", {"direction_key": key}) for key in ("D01", "D02", "D03", "D04", "D05")],
        tool_request(
            "estimate_execution_cost",
            {
                "operation": "pipeline_fusion",
                "direction_keys": ["D04", "D05"],
                "plan_summary": "aligned OOF probability fusion",
            },
        ),
        tool_request("reserve_portfolio", {"proposals": reserve_payload}),
        {"type": "final_portfolio", "portfolio": {"proposals": final_payload}},
    ]
    llm = FakeAgenticLLM(outputs)

    plans, metrics = portfolio_search_brain_op(
        llm,
        config(),
        task_description="binary classification",
        journal=journal,
        registry=registry,
        expected_count=5,
        remaining_time=43_000,
    )

    assert len(plans) == 5
    assert len(llm.calls) == 8
    assert llm.calls[0].get("query_data") is not None
    assert all(call.get("messages") is not None for call in llm.calls[1:])
    assert metrics["usage"]["total_tokens"] == 80
    assert metrics["model_call_count"] == 8
    assert metrics["tool_call_count"] == 7
    assert metrics["inspected_direction_keys"] == ["D01", "D02", "D03", "D04", "D05"]
    assert "LGBMClassifier" not in json.dumps(metrics)


def test_v9_prompt_is_quality_first_without_mandatory_diversity():
    root = Path(__file__).resolve().parents[3]
    operator = (
        root
        / "third_party/aira-evo/src/dojo/configs/solver/operators/mlebench/aira_operators/portfolio_search_brain.yaml"
    ).read_text()

    assert "diversity is a secondary preference" in operator.lower()
    assert "at most one new_direction" in operator.lower()
    assert "zero new_direction proposals" in operator.lower()
    assert "at least two executable" not in operator.lower()
    assert "no parent used more than twice" not in operator.lower()
    assert "changed_components" in operator
    assert "exactly one active component" in operator.lower()
    assert "undeclared direction" in operator.lower()
    assert "novelty_axes" in operator
    assert "family replacement alone" in operator.lower()


def test_v10_prompt_treats_five_as_optional_execution_capacity():
    root = Path(__file__).resolve().parents[3]
    operator = (
        root
        / "third_party/aira-evo/src/dojo/configs/solver/operators/mlebench/aira_operators/portfolio_search_brain_v10.yaml"
    ).read_text().lower()

    assert "up to five execution slots" in operator
    assert "repeat_count" in operator
    assert "leave slots unused" in operator
    assert "does not require a theoretical metric ceiling" in operator
    assert "exactly five" not in operator


def test_v9_operation_prompts_enforce_validated_scope():
    root = Path(__file__).resolve().parents[3]
    prompt_root = root / "third_party/aira-evo/src/dojo/configs/solver/operators/mlebench/aira_operators"
    improve = (prompt_root / "improve.yaml").read_text().lower()
    crossover = (prompt_root / "crossover.yaml").read_text().lower()
    draft = (prompt_root / "draft.yaml").read_text().lower()

    assert "changed_components as a hard edit-scope contract" in improve
    assert "do not import ideas or code from an undeclared direction" in improve
    assert "transfer only that single component from the declared donor" in crossover
    assert "active change only at the declared ensemble/fusion interface" in crossover
    assert "changing only model family is invalid" in draft


def test_v8_setup_selects_portfolio_planner_and_rejects_unknown_mode(monkeypatch):
    class FakeGenericLLM:
        def __init__(self, cfg):
            self.cfg = cfg

    monkeypatch.setattr(evo_module, "GenericLLM", FakeGenericLLM)
    monkeypatch.setattr(evo_module, "create_memory_op", lambda cfg: object())

    def make_solver(mode):
        solver = Evolutionary.__new__(Evolutionary)
        solver.cfg = SimpleNamespace(
            operators={
                name: object()
                for name in (
                    "draft",
                    "improve",
                    "debug",
                    "crossover",
                    "analyze",
                    "portfolio_search_brain",
                )
            },
            cross_improve={"enabled": True, "planner_mode": mode},
            experience={
                "enabled": True,
                "prompt_memory": {"enabled": False, "backend": "legacy"},
            },
            memory={},
            debug_memory={},
        )
        solver.task_desc = "task"
        solver.lower_is_better = False
        solver.logger = SimpleNamespace()
        solver.prompt_context = {}
        return solver

    solver = make_solver("v8_portfolio")
    solver.setup_operators()

    assert solver.cross_improve_planner_operator == "portfolio_search_brain"
    assert solver.cross_improve_planner_fn.func is portfolio_search_brain_op

    with pytest.raises(ValueError, match="unsupported cross-improve planner_mode"):
        make_solver("unknown").setup_operators()


def test_v9_setup_selects_quality_first_portfolio_planner(monkeypatch):
    class FakeGenericLLM:
        def __init__(self, cfg):
            self.cfg = cfg

    monkeypatch.setattr(evo_module, "GenericLLM", FakeGenericLLM)
    monkeypatch.setattr(evo_module, "create_memory_op", lambda cfg: object())
    solver = Evolutionary.__new__(Evolutionary)
    solver.cfg = SimpleNamespace(
        operators={
            name: object()
            for name in (
                "draft",
                "improve",
                "debug",
                "crossover",
                "analyze",
                "portfolio_search_brain",
            )
        },
        cross_improve={"enabled": True, "planner_mode": "v9_quality_first"},
        experience={
            "enabled": True,
            "prompt_memory": {"enabled": False, "backend": "legacy"},
        },
        memory={},
        debug_memory={},
    )
    solver.task_desc = "task"
    solver.lower_is_better = False
    solver.logger = SimpleNamespace()
    solver.prompt_context = {}

    solver.setup_operators()

    assert solver.cross_improve_planner_operator == "portfolio_search_brain"
    assert solver.cross_improve_planner_fn.func is portfolio_search_brain_op


def test_v10_setup_selects_flexible_budget_portfolio_planner(monkeypatch):
    class FakeGenericLLM:
        def __init__(self, cfg):
            self.cfg = cfg

    monkeypatch.setattr(evo_module, "GenericLLM", FakeGenericLLM)
    monkeypatch.setattr(evo_module, "create_memory_op", lambda cfg: object())
    solver = Evolutionary.__new__(Evolutionary)
    solver.cfg = SimpleNamespace(
        operators={
            name: object()
            for name in (
                "draft",
                "improve",
                "debug",
                "crossover",
                "analyze",
                "portfolio_search_brain_v10",
            )
        },
        cross_improve={"enabled": True, "planner_mode": "v10_flexible_budget"},
        experience={
            "enabled": True,
            "prompt_memory": {"enabled": False, "backend": "legacy"},
        },
        memory={},
        debug_memory={},
    )
    solver.task_desc = "task"
    solver.lower_is_better = False
    solver.logger = SimpleNamespace()
    solver.prompt_context = {}

    solver.setup_operators()

    assert solver.cross_improve_planner_operator == "portfolio_search_brain_v10"
    assert solver.cross_improve_planner_fn.func is flexible_portfolio_search_brain_op


def test_v10_generation_planner_treats_five_as_a_slot_limit(portfolio_context):
    journal, _ = portfolio_context
    captured = {}
    solver = Evolutionary.__new__(Evolutionary)
    solver.cfg = SimpleNamespace(
        cross_improve={
            "enabled": True,
            "planner_mode": "v10_flexible_budget",
            "max_execution_slots": 5,
        },
        individuals_per_generation=5,
        time_limit_secs=43_200,
    )
    solver.task_desc = "binary classification"
    solver.lower_is_better = False
    solver.journal = journal
    solver.state = SimpleNamespace(running_time=200)
    solver.cross_improve_planner_operator = "portfolio_search_brain_v10"

    def planner(**kwargs):
        captured.update(kwargs)
        return [], {"deferred": True, "usage": {}}

    solver.portfolio_search_brain_fn = planner
    attempts, metrics = solver._plan_cross_improve_generation()

    assert attempts == []
    assert metrics["deferred"] is True
    assert captured["expected_count"] == 5
    assert captured["journal"] is journal


def test_v10_generation_width_distinguishes_defer_from_planner_failure():
    solver = Evolutionary.__new__(Evolutionary)
    solver.cfg = SimpleNamespace(individuals_per_generation=5)

    assert solver._generation_size(0, []) == 5
    assert solver._generation_size(1, None) == 5
    assert solver._generation_size(1, []) == 0
    assert solver._generation_size(1, [{}, {}, {}]) == 3


def test_v10_explicit_defer_stops_search_without_standard_fallback():
    solver = Evolutionary.__new__(Evolutionary)
    root = Node(
        id="root",
        code="",
        plan="",
        analysis="",
        metric=MetricValue(None, maximize=True),
        is_buggy=True,
    )
    parent = make_node("parent", "lightgbm", 0.80)
    solver.root_node = root
    solver.journal = Journal([root, parent])
    solver.lower_is_better = False
    solver.logger = SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
    )
    solver.task_desc = "task"
    solver.state = EvolutionaryState()
    solver.state.current_generation = 1
    solver.state.current_step = 2
    solver.cfg = SimpleNamespace(
        num_islands=1,
        max_island_size=10,
        experience={},
        initial_temp=1.0,
        final_temp=1.0,
        num_generations=4,
        individuals_per_generation=5,
        cross_improve={"enabled": True, "planner_mode": "v10_flexible_budget"},
        time_limit_secs=1000,
        step_limit=100,
        num_generations_till_migration=999,
        migration_prob=0,
    )
    solver.linear_decay = lambda iteration: 1.0
    planner_calls = []
    checkpoints = []

    def defer_generation():
        planner_calls.append(True)
        return [], {"deferred": True, "usage": {"total_tokens": 10}}

    solver._plan_cross_improve_generation = defer_generation
    solver._create_cross_improve_node = lambda *args: pytest.fail(
        "defer must not enter downstream generation"
    )
    solver.save_checkpoint = lambda: checkpoints.append(True)

    class Task:
        def step_task(self, state, code):
            pytest.fail("defer must not enter the sandbox")

    _, best_code = solver.search(Task(), {})

    assert len(planner_calls) == 1
    assert checkpoints == [True]
    assert solver.state.current_generation == 2
    assert best_code == parent.code


def test_v8_generation_planner_receives_checkpoint_restored_journal(
    portfolio_context,
):
    journal, _ = portfolio_context
    captured = {}
    solver = Evolutionary.__new__(Evolutionary)
    solver.cfg = SimpleNamespace(
        cross_improve={
            "enabled": True,
            "planner_mode": "v8_portfolio",
            "proposals_per_generation": 5,
        },
        individuals_per_generation=5,
        time_limit_secs=43_200,
    )
    solver.task_desc = "binary classification"
    solver.lower_is_better = False
    solver.journal = journal
    solver.state = SimpleNamespace(running_time=200)
    solver.cross_improve_planner_operator = "portfolio_search_brain"

    def planner(**kwargs):
        captured.update(kwargs)
        return valid_proposals(), {"usage": {}}

    solver.cross_improve_planner_fn = planner
    plans, _ = solver._plan_cross_improve_generation()

    assert len(plans) == 5
    assert captured["journal"] is journal


def test_v8_generation_planner_failure_falls_back_without_killing_task():
    errors = []
    solver = Evolutionary.__new__(Evolutionary)
    solver.logger = SimpleNamespace(
        error=lambda *args, **kwargs: errors.append((args, kwargs)),
    )

    def fail_planner():
        raise RuntimeError("portfolio exhausted")

    solver._plan_cross_improve_generation = fail_planner

    proposals, metrics = solver._plan_cross_improve_generation_safely()

    assert proposals is None
    assert metrics is None
    assert errors
    assert "portfolio exhausted" in str(errors[0][0][0])


def test_last_attempt_can_accept_only_family_drift_after_other_checks():
    generated_code = MODEL_CODES["lightgbm"] + '\nDATA_DIR = os.getenv("DATA_DIR")\n'
    requested = proposal(
        "P1",
        1,
        "improve_direction",
        parent_key="D01",
        families=["lightgbm", "mlp"],
    )

    with pytest.raises(ValueError, match="generated code family drift"):
        validate_generated_code(generated_code, requested)

    recipe = validate_generated_code(
        generated_code,
        requested,
        allow_family_drift=True,
    )

    assert recipe["preflight_family_drift"] is True
    assert recipe["preflight_expected_model_families"] == ["lightgbm", "mlp"]
    assert recipe["preflight_actual_model_families"] == ["lightgbm"]


def test_reserved_portfolio_cannot_be_replaced_in_same_session(portfolio_context):
    journal, registry = portfolio_context
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )
    inspect_required_code(toolbox)

    toolbox.execute("reserve_portfolio", {"proposals": valid_proposals()})

    with pytest.raises(ValueError, match="already reserved"):
        toolbox.execute("reserve_portfolio", {"proposals": valid_proposals()})


def test_checkpoint_round_trip_preserves_v8_history_for_next_brain_session():
    journal = Journal()
    parent = make_node("parent", "lightgbm", 0.80)
    decision = proposal(
        "P1",
        1,
        "improve_direction",
        parent_key="D01",
        families=["lightgbm"],
        mechanism="Add fold-local monotonic feature interactions.",
    )
    child = make_node("child", "lightgbm", 0.84)
    child.parents = [parent]
    child.direction_proposal = decision
    child.operators_used = ["improve", "portfolio_search_brain"]
    journal.append(parent)
    journal.append(child)

    restored = Journal.from_export_data({"nodes": journal.node_list()})
    registry = build_direction_registry(restored.nodes, lower_is_better=False)
    direction_id = registry["node_index"]["parent"]["direction_id"]
    direction = next(item for item in registry["directions"] if item["direction_id"] == direction_id)
    toolbox = PortfolioSearchBrainToolbox(
        journal=restored,
        registry=registry,
        lower_is_better=False,
        config=config()["cross_improve"],
    )

    history = toolbox.execute(
        "inspect_direction_history",
        {"direction_key": direction["direction_key"], "limit": 5},
    )

    assert history["attempt_count"] == 1
    assert history["attempts"][0]["generated_node_id"] == "child"
    assert history["attempts"][0]["score_delta"] == pytest.approx(0.04)


def test_checkpoint_round_trip_preserves_v10_repeat_metadata():
    journal = Journal()
    parent = make_node("parent", "lightgbm", 0.80)
    decision = v10_proposal(
        "P1-S2",
        2,
        "improve_direction",
        parent_key="D01",
        families=["lightgbm"],
        repeat_count=3,
    )
    decision.update(
        {
            "experiment_id": "P1",
            "experiment_rank": 1,
            "sample_index": 2,
            "execution_slot": 2,
        }
    )
    child = make_node("child", "lightgbm", 0.84)
    child.parents = [parent]
    child.direction_proposal = decision
    child.operators_used = ["improve", "portfolio_search_brain_v10"]
    journal.append(parent)
    journal.append(child)

    restored = Journal.from_export_data({"nodes": journal.node_list()})
    registry = build_direction_registry(restored.nodes, lower_is_better=False)
    direction_id = registry["node_index"]["parent"]["direction_id"]
    direction = next(item for item in registry["directions"] if item["direction_id"] == direction_id)
    toolbox = PortfolioSearchBrainToolbox(
        journal=restored,
        registry=registry,
        lower_is_better=False,
        config=config(planner_mode="v10_flexible_budget")["cross_improve"],
    )

    history = toolbox.execute(
        "inspect_direction_history",
        {"direction_key": direction["direction_key"], "limit": 5},
    )
    attempt = history["attempts"][0]

    assert attempt["experiment_id"] == "P1"
    assert attempt["repeat_count"] == 3
    assert attempt["sample_index"] == 2
    assert attempt["execution_slot"] == 2


def test_v8_generation_smoke_enters_existing_sandbox_and_debug_path(monkeypatch):
    solver = Evolutionary.__new__(Evolutionary)
    root = Node(
        id="root",
        code="",
        plan="",
        analysis="",
        metric=MetricValue(None, maximize=True),
        is_buggy=True,
    )
    parent = make_node("parent", "lightgbm", 0.80)
    solver.root_node = root
    solver.journal = Journal([root, parent])
    solver.lower_is_better = False
    solver.logger = SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
    )
    solver.task_desc = "task"
    solver.state = EvolutionaryState()
    solver.state.current_generation = 1
    solver.state.current_step = 2
    solver.cfg = SimpleNamespace(
        num_islands=1,
        max_island_size=10,
        experience={},
        initial_temp=1.0,
        final_temp=1.0,
        num_generations=2,
        individuals_per_generation=1,
        cross_improve={"enabled": True, "planner_mode": "v8_portfolio"},
        time_limit_secs=1000,
        step_limit=100,
        num_generations_till_migration=999,
        migration_prob=0,
    )
    solver.linear_decay = lambda iteration: 1.0
    decision = proposal(
        "P1",
        1,
        "improve_direction",
        parent_key="D01",
        families=["lightgbm"],
    )
    buggy = Node(
        code=MODEL_CODES["lightgbm"],
        plan="generated child",
        parents=[parent],
        metric=MetricValue(None, maximize=True),
        is_buggy=True,
        direction_proposal=decision,
    )
    fixed = make_node("fixed", "lightgbm", 0.82)
    fixed.parents = [buggy]
    sandbox_calls = []
    debug_calls = []
    appended = []
    solver._plan_cross_improve_generation = lambda: (
        [decision],
        {"usage": {"total_tokens": 10}},
    )
    solver._create_cross_improve_node = lambda proposal, database: (buggy, 0)
    solver.parse_eval_result = lambda node, result: None
    solver.debug_cycle = lambda state, task, node: (
        debug_calls.append(node) or state,
        [fixed],
        fixed.metric,
    )
    solver._append_evaluated_node = lambda node: appended.append(node)
    solver.save_checkpoint = lambda: None

    class Task:
        def step_task(self, state, code):
            sandbox_calls.append(code)
            return state, {"execution_output": "failed"}

    _, best_code = solver.search(Task(), {})

    assert len(sandbox_calls) == 1
    assert debug_calls == [buggy]
    assert appended == [fixed]
    assert buggy.operators_used[-1] == "portfolio_search_brain"
    assert best_code == fixed.code
