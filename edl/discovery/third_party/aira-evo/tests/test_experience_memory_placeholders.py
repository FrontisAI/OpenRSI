"""Initialization sentinels must not consume targeted-memory candidate slots."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


EXPERIENCE_PATH = Path(__file__).resolve().parents[1] / "src/dojo/solvers/evo/experience.py"
spec = importlib.util.spec_from_file_location("experience_placeholder_test", EXPERIENCE_PATH)
experience = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(experience)


def node(node_id, *, code="", value=None, info=None, operators=(), parents=(), **kwargs):
    return SimpleNamespace(
        id=node_id,
        code=code,
        metric=SimpleNamespace(value=value, info=dict(info or {})),
        operators_used=list(operators),
        parents=list(parents),
        is_buggy=None,
        exec_time=None,
        exit_code=None,
        _term_out=None,
        analysis="",
        **kwargs,
    )


def debug_sections(parent, candidates, *, cap=1):
    return experience.collect_operator_memory_nodes(
        "debug", [parent], journal=SimpleNamespace(nodes=candidates),
        lower_is_better=False, current_node=parent, max_related_cards=cap,
    )


def test_nomad_initial_root_does_not_appear_as_previous_debug_memory():
    root = node("initial-root")
    # create_root_node() calls absorb_exec_result(None), so the sentinel has
    # synthetic zeros/whitespace rather than absent execution fields.
    root.exec_time = 0
    root.exit_code = 0
    root._term_out = [" "]
    root.is_buggy = True
    parent = node(
        "failed-draft", code="import lightgbm", operators=["draft"], parents=[root],
        info={"status": "code_execution_error", "raw_run_log": "KeyError: 'X'"},
    )
    journal = SimpleNamespace(nodes=[root, parent])

    sections = debug_sections(parent, journal.nodes)
    assert sections["primary"] == [parent]
    assert sections["debug_related"] == []
    rendered = experience.build_operator_experience_memory(
        "debug", [parent], journal=journal, lower_is_better=False, current_node=parent,
    )
    assert "current_buggy_node_id: failed-draft" in rendered
    assert "initial-root" not in rendered
    assert "Related previous debug/error memories" not in rendered


def test_placeholder_is_filtered_before_debug_slot_limit_not_just_rendering():
    parent = node("parent", code="print(1)", operators=["debug"])
    previous = node("previous", code="print(0)", operators=["draft"])
    placeholder = node(
        "recent-placeholder", value=float("-inf"), info={"status_code": 200},
        operators=["rich_memory_summary", "analysis"],
    )

    sections = debug_sections(parent, [previous, placeholder, parent], cap=1)

    assert sections["debug_related"] == [previous]


@pytest.mark.parametrize("operator", ["improve", "crossover"])
def test_placeholder_does_not_consume_ancestor_or_ranked_sibling_slots(operator):
    ancestor = node("real-ancestor", code="print(1)", value=0.1)
    bridge = node("empty-bridge", parents=[ancestor])
    parent = node("parent", code="print(2)", parents=[bridge])
    sibling = node("real-sibling", code="print(3)", value=0.2, parents=[bridge])
    empty_sibling = node("empty-sibling", parents=[bridge])
    journal = SimpleNamespace(nodes=[ancestor, bridge, parent, empty_sibling, sibling])

    sections = experience.collect_operator_memory_nodes(
        operator, [parent], journal=journal, lower_is_better=False,
        ancestor_k=1, sibling_k=2,
    )

    assert sections["primary"] == [parent]
    assert sections["vertical"] == [ancestor]
    assert sections["horizontal"] == [sibling]


def test_actual_node_empty_execution_defaults_are_not_historical_execution():
    from dojo.core.solvers.utils.journal import Node
    from dojo.core.solvers.utils.metric import WorstMetricValue

    root = Node(code="", metric=WorstMetricValue(), is_buggy=True)
    root.absorb_exec_result(None)
    parent = node("real-parent", code="print(1)", operators=["draft"], parents=[root])

    assert debug_sections(parent, [root, parent])["debug_related"] == []


def test_placeholder_card_does_not_enter_targeted_strategy_board():
    placeholder = node("empty-root")
    placeholder.experience_card = {"node_id": placeholder.id, "status": "unknown"}
    previous = node("previous", code="print(0)", operators=["draft"])
    previous.experience_card = {"node_id": previous.id, "status": "failed"}

    cards = experience._collect_attached_cards(SimpleNamespace(nodes=[placeholder, previous]))

    assert cards == [previous.experience_card]


@pytest.mark.parametrize(
    "evidence",
    [
        {"code": "print('legacy code')"},
        {"operators_used": ["draft", "rich_memory_summary"]},
        {"metric": SimpleNamespace(value=0.0, info={})},
        {"metric": SimpleNamespace(value=None, info={"status": "code_execution_error"})},
        {"metric": SimpleNamespace(value=None, info={"raw_run_log": "RuntimeError: failed"})},
        {"exec_time": 0.01},
        {"exit_code": 1},
        {
            "exec_time": 0.0, "exit_code": 0,
            "metric": SimpleNamespace(value=None, info={"status": "success"}),
        },
        {"_term_out": ["Traceback: execution failed"]},
        {"experience_card": {"node_id": "previous", "operator": "debug", "status": "failed"}},
        {"experience_card": {"node_id": "previous", "fitness": 0.0}},
    ],
)
def test_real_execution_or_generation_survives_without_code_or_card(evidence):
    parent = node("parent", code="print(1)")
    previous = node("previous")
    previous.__dict__.update(evidence)

    assert debug_sections(parent, [previous, parent])["debug_related"] == [previous]


def test_same_error_history_retains_priority_and_direct_parent_is_not_removed():
    parent = node(
        "parent", info={"status": "failed", "raw_run_log": "KeyError: 'X'"},
    )
    same_error = node("same-error", code="print(0)", operators=["debug"])
    same_error.experience_card = {
        "node_id": same_error.id, "status": "failed", "error_signature": "key_error",
    }
    recent = node("recent-other", code="print(1)")
    placeholder = node("root")

    sections = debug_sections(parent, [same_error, recent, placeholder, parent], cap=1)

    assert sections["primary"] == [parent]
    assert sections["debug_related"] == [same_error]
