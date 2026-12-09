from types import SimpleNamespace

from dojo.solvers.evo.debug_gate import debug_gate_decision, failure_signature
from dojo.solvers.evo.planner_modes import V14_PLANNER_MODE, resolve_cross_improve_planner
import pytest


def node(status, *, parent=None, node_id=None, text="", operator=None):
    metric = SimpleNamespace(info={"status": status, "feedback": text})
    return SimpleNamespace(
        id=node_id or status,
        metric=metric,
        term_out=[],
        is_buggy=True,
        code="unchanged_training_code()",
        operators_used=[operator or ("debug" if parent is not None else "improve")],
        parents=[parent] if parent is not None else [],
    )


def test_timeout_allows_one_resource_repair_then_stops_at_resource_depth_limit():
    failed = node("timeout", node_id="failed")
    first = debug_gate_decision(
        failed,
        cycle_time_seconds=7200,
        remaining_time_seconds=50000,
        config={"enabled": True, "resource_max_attempts": 1},
    )
    assert first["action"] == "resource_repair"
    repaired = node("timeout", parent=failed, node_id="repaired")
    second = debug_gate_decision(
        repaired,
        cycle_time_seconds=9000,
        remaining_time_seconds=50000,
        config={"enabled": True, "resource_max_attempts": 1},
    )
    assert second["action"] == "abandon"
    # A coarse status alone is not proof of repeating the identical failure.
    assert "depth" in second["reason"]


def test_changed_signature_allows_bounded_followup():
    failed = node("timeout", node_id="failed")
    repaired = node("import_error", parent=failed, node_id="repaired")
    decision = debug_gate_decision(
        repaired,
        cycle_time_seconds=9000,
        remaining_time_seconds=50000,
        config={"enabled": True, "max_attempts": 3},
    )
    assert decision["action"] == "debug_once"
    assert failure_signature(repaired) == "import_error"


def test_unknown_failure_does_not_trigger_same_signature_stop():
    failed = node("", node_id="failed")
    repaired = node("", parent=failed, node_id="repaired")
    decision = debug_gate_decision(
        repaired,
        cycle_time_seconds=1,
        remaining_time_seconds=50000,
        config={"enabled": True},
    )
    assert decision["action"] == "debug_once"


def test_dynamic_paths_do_not_hide_a_repeated_import_failure():
    failed = node(
        "import_error",
        node_id="failed",
        text="No module named pandas at /tmp/run123",
    )
    repaired = node(
        "import_error",
        parent=failed,
        node_id="repaired",
        text="No module named pandas at /tmp/run456",
    )
    decision = debug_gate_decision(
        repaired,
        cycle_time_seconds=1,
        remaining_time_seconds=50000,
        config={"enabled": True},
    )
    assert decision["action"] == "abandon"


def test_new_search_child_resets_debug_depth():
    failed = node("import_error", node_id="failed")
    repaired = node("timeout", parent=failed, node_id="repaired")
    new_child = node("import_error", parent=repaired, node_id="new-child", operator="improve")
    decision = debug_gate_decision(
        new_child,
        cycle_time_seconds=1,
        remaining_time_seconds=50000,
        config={"enabled": True, "max_attempts": 1},
    )
    assert decision["depth"] == 0
    assert decision["action"] == "debug_once"


def test_cycle_budget_stops_before_another_llm_call():
    failed = node("import_error")
    decision = debug_gate_decision(
        failed,
        cycle_time_seconds=2000,
        remaining_time_seconds=10000,
        config={"enabled": True, "max_cycle_time_ratio": 0.2},
    )
    assert decision["action"] == "abandon"
    assert "budget" in decision["reason"]


def test_v14_reuses_v11_brain_contract_but_has_distinct_mode():
    spec = resolve_cross_improve_planner({"planner_mode": V14_PLANNER_MODE})
    assert spec.mode == V14_PLANNER_MODE
    assert spec.operator_name == "portfolio_search_brain_v11"


def test_shadow_gate_never_enforces_abandon():
    failed = node("timeout")
    decision = debug_gate_decision(
        failed, cycle_time_seconds=50000, remaining_time_seconds=10,
        config={"enabled": True, "mode": "shadow", "resource_max_attempts": 0},
    )
    assert decision["mode"] == "shadow"
    assert decision["proposed_action"] == "abandon"
    assert decision["action"] == decision["actual_action"] == "debug_once"


def test_network_timeout_does_not_use_resource_retry_limit():
    failed = node("code_execution_error", text="requests.exceptions.ReadTimeout: download timed out")
    repaired = node("code_execution_error", parent=failed, text="NameError: name 'url' is not defined")
    decision = debug_gate_decision(
        repaired, cycle_time_seconds=1, remaining_time_seconds=10000,
        config={"enabled": True, "resource_max_attempts": 0, "max_attempts": 3},
    )
    assert decision["action"] == "debug_once"
    assert decision["signature"] == "name_error"


def test_same_exception_after_code_change_does_not_claim_no_progress():
    failed = node("code_execution_error", text="ValueError: unknown class 4")
    repaired = node("code_execution_error", parent=failed, text="ValueError: unknown class 4")
    failed.code = "old_split()"
    repaired.code = "stratified_split()"
    decision = debug_gate_decision(
        repaired, cycle_time_seconds=1, remaining_time_seconds=10000,
        config={"enabled": True, "max_attempts": 10},
    )
    assert decision["action"] == "debug_once"


def test_gate_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode"):
        debug_gate_decision(node("timeout"), cycle_time_seconds=1, remaining_time_seconds=10, config={"mode": "shdaow"})


def test_disabled_gate_cannot_stop_an_attempt():
    decision = debug_gate_decision(
        node("timeout"), cycle_time_seconds=9000, remaining_time_seconds=1,
        config={"enabled": False, "mode": "enforce", "resource_max_attempts": 0},
    )
    assert decision["proposed_action"] == "abandon"
    assert decision["action"] == decision["actual_action"] == "debug_once"


def test_network_error_itself_does_not_use_resource_limit():
    decision = debug_gate_decision(
        node("code_execution_error", text="requests.exceptions.ReadTimeout: download timed out"),
        cycle_time_seconds=1, remaining_time_seconds=10000,
        config={"enabled": True, "resource_max_attempts": 0, "max_attempts": 3},
    )
    assert decision["signature"] == "network_error"
    assert decision["action"] == "debug_once"


def test_oom_uses_resource_limit():
    decision = debug_gate_decision(
        node("code_execution_error", text="CUDA out of memory"),
        cycle_time_seconds=1, remaining_time_seconds=10000,
        config={"enabled": True, "resource_max_attempts": 0, "max_attempts": 3},
    )
    assert decision["signature"] == "out_of_memory"
    assert decision["action"] == "abandon"


def test_unknown_code_is_not_evidence_of_identical_code():
    failed = node("failed", text="NameError: missing label")
    repaired = node("failed", parent=failed, text="NameError: missing label")
    del failed.code
    del repaired.code
    decision = debug_gate_decision(
        repaired, cycle_time_seconds=1, remaining_time_seconds=10000,
        config={"enabled": True},
    )
    assert decision["action"] == "debug_once"
