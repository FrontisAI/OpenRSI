import copy
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("LOGGING_DIR", "/tmp")

from dojo.config_dataclasses.client.base import ClientConfig
from dojo.core.interpreters.base import ExecutionResult
from dojo.core.solvers.utils.journal import Journal, Node
from dojo.core.solvers.utils.metric import MetricValue
from dojo.solvers.evo.direction_registry import build_direction_registry
from dojo.solvers.evo.search_brain_agent import (
    AgenticSearchBrainError,
    agentic_search_brain_op,
    validate_search_brain_portfolio,
)
from dojo.solvers.evo.search_brain_tools import SearchBrainToolbox
from tts_search.airaevo_search_brain_config import build_search_brain_client_config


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

RANDOM_FOREST_CODE = """
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
data_dir = os.environ["DATA_DIR"]
model = RandomForestClassifier()
pd.DataFrame({"prediction": [0.5]}).to_csv("submission.csv", index=False)
"""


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


@pytest.fixture
def search_state():
    journal = Journal(
        [
            make_node("lgb", LIGHTGBM_CODE, 0.90),
            make_node("cat", CATBOOST_CODE, 0.80),
            make_node("xgb", XGBOOST_CODE, 0.70),
        ]
    )
    registry = build_direction_registry(journal.nodes, lower_is_better=False)
    return journal, registry


def decision(
    proposal_id: str,
    rank: int,
    operation: str,
    *,
    mode=None,
    parent_key=None,
    donor_keys=None,
    source_keys=None,
    model_families=None,
    mechanism=None,
):
    return {
        "proposal_id": proposal_id,
        "rank": rank,
        "operation": operation,
        "mode": mode,
        "parent_key": parent_key,
        "donor_keys": list(donor_keys or []),
        "source_keys": list(source_keys or []),
        "model_families": list(model_families or []),
        "primary_mechanism": mechanism or f"bounded mechanism for {proposal_id}",
        "optimization_plan": (
            "Change the selected component at its existing interface, preserve the evaluation "
            "contract, validate on held-out data, and fall back when runtime or validity regresses."
        ),
        "preserve": ["validation and submission contract"],
        "required_checks": ["finite predictions and exact submission alignment"],
    }


def valid_portfolio():
    return [
        decision(
            "P1",
            1,
            "improve_direction",
            parent_key="D01",
            model_families=["lightgbm"],
            mechanism="improve calibrated aggregate features",
        ),
        decision(
            "P2",
            2,
            "improve_direction",
            parent_key="D02",
            model_families=["catboost"],
            mechanism="improve ordered categorical statistics",
        ),
        decision(
            "P3",
            3,
            "crossover",
            mode="component_transfer",
            parent_key="D01",
            donor_keys=["D02"],
            model_families=["lightgbm"],
            mechanism="transfer D02 calibration into D01 prediction interface",
        ),
        decision(
            "P4",
            4,
            "crossover",
            mode="pipeline_fusion",
            source_keys=["D01", "D02", "D03"],
            model_families=["catboost", "lightgbm", "xgboost"],
            mechanism="OOF-aligned fusion of D01 D02 and D03",
        ),
        decision(
            "P5",
            5,
            "new_direction",
            model_families=["random_forest"],
            mechanism="new random forest direction with leakage-safe tabular features",
        ),
    ]


def assert_portfolio_routes_are_canonical(planned, registry):
    directions = registry["directions"]
    assert planned[0]["parent_key"] == directions[0]["direction_id"]
    assert planned[1]["parent_key"] == directions[1]["direction_id"]
    assert planned[2]["parent_key"] == directions[0]["direction_id"]
    assert planned[2]["donor_keys"] == [directions[1]["direction_id"]]
    assert planned[3]["source_keys"] == [
        direction["direction_id"] for direction in directions[:3]
    ]


class FakeBrainLLM:
    client_content_key = "content"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []
        self.cfg = SimpleNamespace(
            llm=SimpleNamespace(
                client=SimpleNamespace(
                    model_id="kimi-k3",
                    base_url="https://gateway.example.org/v1",
                )
            )
        )

    def __call__(self, *, query_data=None, messages=None, **kwargs):
        self.calls.append(
            {
                "query_data": copy.deepcopy(query_data),
                "messages": copy.deepcopy(messages),
                **kwargs,
            }
        )
        output = self.outputs.pop(0)
        prompt_messages = messages
        if prompt_messages is None:
            prompt_messages = [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "initial"},
            ]
        return output, {
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "prompt_messages": prompt_messages,
            "completion_text": str(output),
        }


def agent_config(**overrides):
    agentic = {
        "max_model_calls": 12,
        "max_tool_calls": 10,
        "max_unique_exemplars": 6,
        "max_exemplar_chars": 100_000,
        "max_total_seconds": 1800,
        "max_registry_chars": 60_000,
        "max_parent_uses": 2,
    }
    agentic.update(overrides)
    return {"cross_improve": {"agentic": agentic, "unavailable_families": ["tabnet"]}}


def test_agentic_brain_uses_tools_reserves_and_returns_five_decisions(search_state):
    journal, registry = search_state
    proposals = valid_portfolio()
    llm = FakeBrainLLM(
        [
            {
                "type": "tool_request",
                "tool": "compare_directions",
                "arguments": {"direction_keys": ["D01", "D02"]},
            },
            {
                "type": "tool_request",
                "tool": "get_exemplar_code",
                "arguments": {"direction_key": "D01"},
            },
            {
                "type": "tool_request",
                "tool": "check_direction_novelty",
                "arguments": {"model_families": ["random_forest"]},
            },
            {
                "type": "tool_request",
                "tool": "reserve_portfolio",
                "arguments": {"proposals": proposals},
            },
            {"type": "final_portfolio", "portfolio": {"proposals": proposals}},
        ]
    )

    planned, metrics = agentic_search_brain_op(
        llm,
        agent_config(),
        task_description="binary classification",
        registry=registry,
        journal=journal,
        lower_is_better=False,
        expected_count=5,
        remaining_time=10_000,
    )

    assert_portfolio_routes_are_canonical(planned, registry)
    assert [proposal["proposal_id"] for proposal in planned] == [
        proposal["proposal_id"] for proposal in proposals
    ]
    assert metrics["planner_mode"] == "agentic"
    assert metrics["model_call_count"] == 5
    assert metrics["tool_call_count"] == 4
    assert metrics["usage"]["total_tokens"] == 75
    assert metrics["inspected_direction_keys"] == ["D01"]
    assert metrics["inspected_code_chars"] == len(LIGHTGBM_CODE)
    assert "prompt_messages" not in metrics
    assert "completion_text" not in metrics
    follow_up_messages = llm.calls[1]["messages"]
    assert any("SEARCH_BRAIN_TOOL_RESULT" in message["content"] for message in follow_up_messages)


def test_final_portfolio_must_match_successful_reservation(search_state):
    journal, registry = search_state
    proposals = valid_portfolio()
    changed = copy.deepcopy(proposals)
    changed[0]["primary_mechanism"] = "replace the accepted mechanism after reservation"
    llm = FakeBrainLLM(
        [
            {
                "type": "tool_request",
                "tool": "reserve_portfolio",
                "arguments": {"proposals": proposals},
            },
            {"type": "final_portfolio", "portfolio": {"proposals": changed}},
            {"type": "final_portfolio", "portfolio": {"proposals": proposals}},
        ]
    )

    planned, metrics = agentic_search_brain_op(
        llm,
        agent_config(),
        task_description="classification",
        registry=registry,
        journal=journal,
        lower_is_better=False,
        expected_count=5,
        remaining_time=10_000,
    )

    assert_portfolio_routes_are_canonical(planned, registry)
    assert metrics["validation_error_count"] == 1
    assert "reservation" in llm.calls[2]["messages"][-1]["content"].lower()


def test_malformed_final_portfolio_is_rejected_without_crashing_session(search_state):
    journal, registry = search_state
    proposals = valid_portfolio()
    malformed = copy.deepcopy(proposals)
    malformed[0]["donor_keys"] = None
    llm = FakeBrainLLM(
        [
            {
                "type": "tool_request",
                "tool": "reserve_portfolio",
                "arguments": {"proposals": proposals},
            },
            {"type": "final_portfolio", "portfolio": {"proposals": malformed}},
            {"type": "final_portfolio", "portfolio": {"proposals": proposals}},
        ]
    )

    planned, metrics = agentic_search_brain_op(
        llm,
        agent_config(),
        task_description="classification",
        registry=registry,
        journal=journal,
        lower_is_better=False,
        expected_count=5,
        remaining_time=10_000,
    )

    assert_portfolio_routes_are_canonical(planned, registry)
    assert metrics["validation_error_count"] == 1
    assert "donor_keys" in llm.calls[2]["messages"][-1]["content"]


def test_repeated_exemplar_request_does_not_duplicate_full_code_in_context(search_state):
    journal, registry = search_state
    proposals = valid_portfolio()
    llm = FakeBrainLLM(
        [
            {
                "type": "tool_request",
                "tool": "get_exemplar_code",
                "arguments": {"direction_key": "D01"},
            },
            {
                "type": "tool_request",
                "tool": "get_exemplar_code",
                "arguments": {"direction_key": "D01"},
            },
            {
                "type": "tool_request",
                "tool": "reserve_portfolio",
                "arguments": {"proposals": proposals},
            },
            {"type": "final_portfolio", "portfolio": {"proposals": proposals}},
        ]
    )

    _, metrics = agentic_search_brain_op(
        llm,
        agent_config(),
        task_description="classification",
        registry=registry,
        journal=journal,
        lower_is_better=False,
        expected_count=5,
        remaining_time=10_000,
    )

    final_messages = llm.calls[-1]["messages"]
    rendered_context = "\n".join(message["content"] for message in final_messages)
    assert rendered_context.count("from lightgbm import LGBMClassifier") == 1
    assert "already_inspected" in rendered_context
    assert metrics["inspected_direction_keys"] == ["D01"]
    assert metrics["inspected_code_chars"] == len(LIGHTGBM_CODE)


def test_portfolio_validator_rejects_covered_new_direction_and_excess_parent_use(search_state):
    _, registry = search_state
    covered = valid_portfolio()
    covered[4]["model_families"] = ["lightgbm"]
    with pytest.raises(ValueError, match="already covered"):
        validate_search_brain_portfolio(covered, registry, expected_count=5)

    saturated = valid_portfolio()
    saturated[1] = decision(
        "P2",
        2,
        "improve_direction",
        parent_key="D01",
        model_families=["lightgbm"],
        mechanism="third distinct D01 mechanism",
    )
    with pytest.raises(ValueError, match="same parent"):
        validate_search_brain_portfolio(
            saturated,
            registry,
            expected_count=5,
            max_parent_uses=2,
        )


def test_portfolio_validator_rejects_crossover_direction_without_valid_exemplar(search_state):
    journal, _ = search_state
    invalid = make_node("invalid-rf", RANDOM_FOREST_CODE, 0.1)
    invalid.is_buggy = True
    journal.append(invalid)
    registry = build_direction_registry(journal.nodes, lower_is_better=False)
    invalid_direction = next(
        direction for direction in registry["directions"] if direction["best_node_id"] is None
    )
    proposals = valid_portfolio()
    proposals[2]["donor_keys"] = [invalid_direction["direction_key"]]
    proposals[4] = decision(
        "P5",
        5,
        "stop_or_defer",
        model_families=[],
        mechanism="defer the fifth execution slot because expected value is low",
    )

    with pytest.raises(ValueError, match="no valid scored exemplar"):
        validate_search_brain_portfolio(proposals, registry, expected_count=5)


def test_agentic_brain_fails_with_metrics_after_bounded_calls(search_state):
    journal, registry = search_state
    llm = FakeBrainLLM(
        [
            {
                "type": "tool_request",
                "tool": "compare_directions",
                "arguments": {"direction_keys": ["D01", "D02"]},
            },
            {
                "type": "tool_request",
                "tool": "compare_directions",
                "arguments": {"direction_keys": ["D02", "D03"]},
            },
        ]
    )

    with pytest.raises(AgenticSearchBrainError, match="model-call budget") as captured:
        agentic_search_brain_op(
            llm,
            agent_config(max_model_calls=2),
            task_description="classification",
            registry=registry,
            journal=journal,
            lower_is_better=False,
            expected_count=5,
            remaining_time=10_000,
        )

    assert captured.value.metrics["model_call_count"] == 2
    assert captured.value.metrics["tool_call_count"] == 2


def test_agentic_brain_wraps_model_transport_failure_for_legacy_fallback(search_state):
    journal, registry = search_state
    llm = FakeBrainLLM([])

    with pytest.raises(AgenticSearchBrainError, match="model call failed") as captured:
        agentic_search_brain_op(
            llm,
            agent_config(),
            task_description="classification",
            registry=registry,
            journal=journal,
            lower_is_better=False,
            expected_count=5,
            remaining_time=10_000,
        )

    assert captured.value.metrics["model_call_count"] == 0
    assert captured.value.metrics["tool_call_count"] == 0


def test_agentic_brain_wraps_registry_budget_failure_for_legacy_fallback(search_state):
    journal, registry = search_state
    llm = FakeBrainLLM([])

    with pytest.raises(AgenticSearchBrainError, match="direction registry failed") as captured:
        agentic_search_brain_op(
            llm,
            agent_config(max_registry_chars=1),
            task_description="classification",
            registry=registry,
            journal=journal,
            lower_is_better=False,
            expected_count=5,
            remaining_time=10_000,
        )

    assert captured.value.metrics["direction_registry_chars"] == 0
    assert captured.value.metrics["model_call_count"] == 0


def test_toolbox_compares_checks_history_novelty_and_cost(search_state):
    journal, registry = search_state
    toolbox = SearchBrainToolbox(
        journal,
        False,
        registry,
        remaining_time_seconds=100,
    )

    comparison = toolbox.compare_directions(["D01", "D02"])
    novelty = toolbox.check_direction_novelty(["lightgbm"])
    mechanism = toolbox.check_mechanism_history("D01", "calibrated aggregates")
    cost = toolbox.estimate_execution_cost(
        "pipeline_fusion",
        ["D01", "D02", "D03"],
    )

    assert [item["direction_key"] for item in comparison["directions"]] == ["D01", "D02"]
    assert novelty["is_genuinely_absent"] is False
    assert novelty["covered_by"][0]["direction_key"] == "D01"
    assert mechanism["matching_attempt_count"] == 0
    assert cost["known_runtime_seconds"] == pytest.approx(30)
    assert cost["runtime_risk"] == "medium"
    assert all("best_code" not in item for item in comparison["directions"])


def test_independent_brain_client_copies_named_secret_without_serializing_it():
    default = ClientConfig(
        api="litellm",
        model_id="operation-model",
        base_url="http://operation/v1",
        use_azure_client=False,
        provider="selfhosted",
    )
    environment = {"ALTERNATE_MODEL_KEY": "secret-value"}
    brain = build_search_brain_client_config(
        default,
        {
            "model_id": "kimi-k3",
            "base_url": "https://gateway.example.org/v1",
            "api_key_env": "ALTERNATE_MODEL_KEY",
            "provider": "selfhosted",
            "use_azure_client": False,
        },
        environ=environment,
    )

    assert brain.model_id == "kimi-k3"
    assert brain.base_url == "https://gateway.example.org/v1"
    assert environment["PRIMARY_KEY_KIMI_K3"] == "secret-value"
    assert "secret-value" not in repr(brain)
