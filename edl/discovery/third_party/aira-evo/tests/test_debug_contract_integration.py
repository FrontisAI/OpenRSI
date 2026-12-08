"""Exercise the real Debug entry and bounded repair feedback without a model."""

from datetime import datetime
from types import SimpleNamespace

import pytest

import dojo.solvers.evo.evo as evo
from dojo.config_dataclasses.solver.evo import EvolutionarySolverConfig
from dojo.core.solvers.utils.journal import Journal, Node
from dojo.core.solvers.utils.metric import MetricValue


def make_solver(monkeypatch, codes, *, enabled=True):
    solver = evo.Evolutionary.__new__(evo.Evolutionary)
    solver.cfg = EvolutionarySolverConfig(
        operators={}, available_packages=[], time_limit_secs=10000,
        max_debug_depth=10, max_debug_time=7200,
        repair_prompt={"enabled": True, "contract_check": enabled, "max_generation_retries": 1},
        debug_gate={"enabled": True, "mode": "shadow"},
    )
    solver.state = SimpleNamespace(current_step=2, running_time=100)
    solver.journal = Journal()
    solver.task_desc = "test"
    solver.data_preview = None
    solver.logger = SimpleNamespace(info=lambda *args: None, warning=lambda *args: None)
    solver._prepare_operator_rich_memory = lambda *args, **kwargs: None
    calls = []

    def generate(*args, **kwargs):
        calls.append(kwargs)
        i = len(calls)
        return codes[min(i - 1, len(codes) - 1)], {
            "usage": {"latency": 2.0, "total_tokens": 7, "cumulative_num_llm_calls": i},
            "prompt_messages": [{"role": "user", "content": f"attempt {i}"}],
        }

    def inspect(parent, candidate, signature, error_text=""):
        candidate = candidate.strip()
        invalid = candidate == "markdown"
        drift = candidate == "learning_rate = 0.1"
        return {
            "schema_version": 1,
            "status": "invalid_candidate" if invalid else "needs_revision" if drift else "ok",
            "candidate_valid": not invalid, "parent_comparable": True,
            "issues": [{"category": "parameter_drift", "fields": ["learning_rate"],
                        "guidance": "Preserve the parent's learning_rate."}] if invalid or drift else [],
            "changed_fields": ["learning_rate"] if drift else [],
            "allowed_resource_changes": [],
        }

    solver.debug_fn = generate
    monkeypatch.setattr(evo, "inspect_repair_contract", inspect, raising=False)
    parent = Node(code="learning_rate = 0.05", operators_used=["draft"], is_buggy=True,
                  metric=MetricValue(None, info={"status": "code_execution_error",
                                                "clear_run_log": "NameError: missing lgb"}),
                  exec_time=3.0, _term_out=["NameError: missing lgb"])
    return solver, parent, calls


def test_drift_feedback_reaches_one_regeneration_and_all_usage_is_counted(monkeypatch):
    solver, parent, calls = make_solver(monkeypatch, ["learning_rate = 0.1", "learning_rate = 0.05"])
    result = solver._debug(parent)
    assert len(calls) == 2
    assert "learning_rate" in calls[1]["repair_feedback"]
    metric = result.operators_metrics[0]
    assert metric["usage"]["latency"] == 4.0
    assert metric["usage"]["total_tokens"] == 14
    assert metric["usage"]["cumulative_num_llm_calls"] == 2
    assert metric["prompt_messages"][0]["content"] == "attempt 2"
    assert metric["repair_contract"]["retry_count"] == 1
    assert metric["repair_contract"]["final_status"] == "ok"
    assert result.operators_used == ["debug"]


def test_repeated_semantic_warning_does_not_aggressively_abandon_repair(monkeypatch):
    solver, parent, calls = make_solver(monkeypatch, ["learning_rate = 0.1"])
    result = solver._debug(parent)
    assert len(calls) == 2
    assert result.operators_metrics[0]["repair_contract"]["unresolved_semantic_issues"] is True


def test_invalid_program_is_not_sent_to_sandbox_after_bounded_regeneration(monkeypatch):
    solver, parent, calls = make_solver(monkeypatch, ["markdown"])
    with pytest.raises(ValueError, match="repair.*preflight|preflight.*repair"):
        solver._debug(parent)
    assert len(calls) == 2


def test_disabled_contract_check_preserves_single_generation(monkeypatch):
    solver, parent, calls = make_solver(monkeypatch, ["learning_rate = 0.1"], enabled=False)
    result = solver._debug(parent)
    assert len(calls) == 1
    assert "repair_contract" not in result.operators_metrics[0]


def test_repair_event_has_utc_timestamp_without_changing_event_identity(monkeypatch):
    solver, parent, _ = make_solver(monkeypatch, ["pass"])
    solver._record_debug_event(parent, parent, {"event": "terminal", "outcome": "recovered"})
    event = parent.metric.info["debug_gate_events"][0]
    assert datetime.fromisoformat(event["timestamp_utc"]).utcoffset().total_seconds() == 0
    assert event["event_id"] == f"{parent.id}:{parent.id}:0"


def test_invalid_candidate_cycle_records_cost_and_does_not_execute_or_crash_task(monkeypatch):
    solver, parent, calls = make_solver(monkeypatch, ["markdown"])
    events = []
    solver.repair_event_sink = lambda node, event: events.append(event)
    task = SimpleNamespace(step_task=lambda *args: pytest.fail("invalid candidate reached sandbox"))
    _, path, score = solver.debug_cycle({}, task, parent)
    assert len(calls) == 2
    assert path == [parent]
    assert score is None
    rejected = next(event for event in events if event["event"] == "preflight")
    assert rejected["accepted"] is False
    assert rejected["usage"]["total_tokens"] == 14
    assert events[-1]["outcome"] == "preflight_exhausted"
    assert events[-1]["repair_attempts_started"] == 0
    assert events[-1]["total_exec_time_seconds"] == 3.0


def test_api_exception_is_not_swallowed_as_invalid_code(monkeypatch):
    solver, parent, _ = make_solver(monkeypatch, ["markdown"])
    def failed(*args, **kwargs):
        raise RuntimeError("upstream service failed")
    solver.debug_fn = failed
    with pytest.raises(RuntimeError, match="upstream"):
        solver.debug_cycle({}, SimpleNamespace(), parent)
    assert parent.metric.info["debug_gate_events"][-1]["outcome"] == "generation_interrupted"


def test_guard_never_multiplies_existing_generation_budget(monkeypatch):
    solver, parent, calls = make_solver(monkeypatch, ["markdown"])
    solver.cfg.max_llm_call_retries = 1
    with pytest.raises(evo.RepairPreflightError):
        solver._debug(parent)
    assert len(calls) == 1


def test_disabled_guard_preserves_legacy_remaining_time_even_with_wall_clock(monkeypatch):
    solver, parent, _ = make_solver(monkeypatch, ["learning_rate = 0.1"], enabled=False)
    received = []
    solver._wall_search_started = evo.time.monotonic() - 20000
    def generate(*args, **kwargs):
        received.append(args[4])
        return "print(1)", {}
    solver.debug_fn = generate
    solver._debug(parent)
    assert received == [9900]


def test_invalid_regeneration_falls_back_to_previous_valid_warning_candidate(monkeypatch):
    solver, parent, calls = make_solver(monkeypatch, ["learning_rate = 0.1", "markdown"])

    result = solver._debug(parent)

    assert len(calls) == 2
    assert result.code.strip() == "learning_rate = 0.1"
    metrics = result.operators_metrics[0]
    audit = metrics["repair_contract"]
    assert audit["final_status"] == "needs_revision"
    assert audit["used_previous_valid_candidate"] is True
    assert audit["selected_attempt"] == 0
    assert audit["retry_count"] == 1
    assert audit["model_call_count"] == 2
    assert metrics["prompt_messages"][0]["content"] == "attempt 1"
    assert metrics["usage"]["latency"] == 4.0
    assert metrics["usage"]["total_tokens"] == 14
    assert metrics["usage"]["cumulative_num_llm_calls"] == 2


def test_interrupted_regeneration_records_paid_first_attempt_before_reraising(monkeypatch):
    solver, parent, calls = make_solver(monkeypatch, ["learning_rate = 0.1"])
    original_generate = solver.debug_fn
    invocations = []
    failure = RuntimeError("synthetic second-call outage")

    def interrupted_generate(*args, **kwargs):
        invocations.append(kwargs)
        if len(invocations) == 2:
            raise failure
        return original_generate(*args, **kwargs)

    solver.debug_fn = interrupted_generate
    events = []
    solver.repair_event_sink = lambda node, event: events.append(event)
    task = SimpleNamespace(step_task=lambda *args: pytest.fail("interrupted generation reached sandbox"))

    with pytest.raises(RuntimeError, match="repair generation interrupted") as caught:
        solver.debug_cycle({}, task, parent)

    assert caught.value.__cause__ is failure
    assert len(invocations) == 2
    assert len(calls) == 1
    rejected = next(event for event in events if event["event"] == "preflight")
    assert rejected["accepted"] is False
    assert rejected["usage"]["total_tokens"] == 7
    assert rejected["usage"]["latency"] == 2.0
    assert rejected["repair_contract"]["final_status"] == "generation_interrupted"
    assert rejected["repair_contract"]["usage_partial"] is True
    assert events[-1]["event"] == "terminal"
    assert events[-1]["outcome"] == "generation_interrupted"
