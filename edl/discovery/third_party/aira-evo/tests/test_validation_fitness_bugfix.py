import logging
import json
import os
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy

os.environ.setdefault("LOGGING_DIR", "/tmp")

if "dataclasses_json" not in sys.modules:
    dataclasses_json_stub = types.ModuleType("dataclasses_json")
    dataclasses_json_stub.DataClassJsonMixin = object
    sys.modules["dataclasses_json"] = dataclasses_json_stub

for module_name in ["jsonlines", "wandb"]:
    if module_name not in sys.modules:
        sys.modules[module_name] = types.ModuleType(module_name)

if "colorama" not in sys.modules:
    colorama_stub = types.ModuleType("colorama")
    colorama_stub.Fore = types.SimpleNamespace(
        MAGENTA="",
        GREEN="",
        WHITE="",
        CYAN="",
        YELLOW="",
        RED="",
        BLUE="",
    )
    colorama_stub.Style = types.SimpleNamespace(BRIGHT="", RESET_ALL="")
    sys.modules["colorama"] = colorama_stub

if "igraph" not in sys.modules:
    igraph_stub = types.ModuleType("igraph")
    igraph_stub.Graph = type("Graph", (), {})
    sys.modules["igraph"] = igraph_stub

from dojo.config_dataclasses.client.base import ClientConfig
from dojo.config_dataclasses.llm.generic_llm import GenericLLMConfig
from dojo.config_dataclasses.operators.base import OperatorConfig
from dojo.core.interpreters.base import ExecutionResult
from dojo.core.solvers.utils.journal import Journal
from dojo.core.solvers.utils.journal import Node
from dojo.core.solvers.utils.metric import MetricValue
from dojo.core.solvers.utils.metric import WorstMetricValue
from dojo.core.solvers.operators.crossover import crossover_op
from dojo.core.solvers.operators.analyze import analyze_op
from dojo.core.solvers.operators.debug import debug_op
from dojo.core.solvers.operators.draft import draft_op
from dojo.core.solvers.operators.improve import improve_op
from dojo.core.solvers.operators.node_card_extract_v1 import node_card_extract_v1_op
from dojo.core.tasks.constants import AUX_EVAL_INFO
from dojo.core.tasks.constants import EXECUTION_OUTPUT
from dojo.core.tasks.constants import TEST_FITNESS
from dojo.core.tasks.constants import VALIDATION_FITNESS
from dojo.solvers.evo.evo import Evolutionary
from dojo.solvers.evo.evo import SolutionsDatabase
from dojo.solvers.evo import evo as evo_module
from dojo.solvers.greedy.greedy import Greedy
from dojo.solvers.mcts.mcts import MCTS

EXAMPLES_MLE_BENCH_DIR = Path(__file__).resolve().parents[1] / "examples" / "mle_bench"
if str(EXAMPLES_MLE_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_MLE_BENCH_DIR))

from base_task import SandboxMLEBenchTask


def build_solver(solver_cls):
    solver = solver_cls.__new__(solver_cls)
    solver.logger = logging.getLogger(solver_cls.__name__)
    solver.cfg = SimpleNamespace(use_test_score=False)
    solver.lower_is_better = False
    solver.analyze_calls = 0

    def analyze(node):
        solver.analyze_calls += 1
        return {}

    solver._analyze = analyze
    return solver


@pytest.mark.parametrize("solver_cls", [Evolutionary, Greedy, MCTS])
def test_validation_fitness_marks_node_as_non_buggy(solver_cls):
    solver = build_solver(solver_cls)
    node = Node(code="print('hello')")
    validation_score = 0.9123
    eval_result = {
        EXECUTION_OUTPUT: ExecutionResult(term_out=["ok"], exec_time=1.0, exit_code=0),
        VALIDATION_FITNESS: validation_score,
        AUX_EVAL_INFO: {"score": validation_score, "status": "success"},
    }

    solver.parse_eval_result(node, eval_result)

    assert node.is_buggy is False
    assert node.metric.value == pytest.approx(validation_score)
    assert node.metric.info["score"] == pytest.approx(validation_score)
    if solver_cls is Evolutionary:
        assert solver.analyze_calls == 1


def test_evolutionary_experience_mode_skips_analyze_for_validation_fitness():
    solver = build_solver(Evolutionary)
    solver.cfg.experience = {"enabled": True}
    node = Node(code="print('hello')")
    validation_score = 0.9123
    eval_result = {
        EXECUTION_OUTPUT: ExecutionResult(term_out=["ok"], exec_time=1.0, exit_code=0),
        VALIDATION_FITNESS: validation_score,
        AUX_EVAL_INFO: {"score": validation_score, "status": "success"},
    }

    solver.parse_eval_result(node, eval_result)

    assert node.is_buggy is False
    assert node.metric.value == pytest.approx(validation_score)
    assert solver.analyze_calls == 0


def test_evolutionary_validation_fitness_sanitizes_analysis_summary():
    solver = build_solver(Evolutionary)
    solver.cfg.experience = {
        "enabled": True,
        "prompt_score_sanitization": {"enabled": True},
    }
    node = Node(code="print('hello')")
    validation_score = 0.9123
    eval_result = {
        EXECUTION_OUTPUT: ExecutionResult(term_out=["ok"], exec_time=1.0, exit_code=0),
        VALIDATION_FITNESS: validation_score,
        AUX_EVAL_INFO: {
            "score": 0.4567,
            "status": "success",
            "feedback": (
                "Final Validation Score: 0.9123\n"
                "Final Score: 0.4567\n"
                "prefix ##SCORE##0.4567 suffix\n"
                "submission.csv Grader Feedback: ## Execution Result\n"
                "**Score**: 0.4567\n"
            ),
        },
    }

    solver.parse_eval_result(node, eval_result)

    assert node.is_buggy is False
    assert node.metric.value == pytest.approx(validation_score)
    assert "Final Validation Score: 0.9123" in node.analysis
    assert "Official sandbox score redacted" in node.analysis
    assert "Final Score: 0.4567" not in node.analysis
    assert "##SCORE##0.4567" not in node.analysis
    assert "**Score**: 0.4567" not in node.analysis


def build_sandbox_task(*, use_clear_run_log_score=True):
    return SandboxMLEBenchTask(
        {
            "data_dir": "/tmp/airaevo-valid/task",
            "submit_dir": "submit",
            "higher_is_better": True,
            "task_description": "",
            "data_description": "",
            "sandbox": {
                "resource": "gpu",
                "base_url": "http://sandbox.invalid",
                "job_timeout": 7200,
                "wait_timeout": 7200,
                "poll_interval": 5,
                "use_score2reward": False,
                "use_clear_run_log_score": use_clear_run_log_score,
            },
        }
    )


def test_sandbox_task_parses_validation_score_without_replacing_sandbox_score():
    task = build_sandbox_task(use_clear_run_log_score=True)
    payload = {
        "status_code": 200,
        "score": 0.5,
        "raw_score": 0.5,
        "clear_run_log": "Final Validation Score: 0.12345\n##SCORE##0.5",
    }

    task._annotate_eval_scores(payload, phase="validation")

    assert payload["score"] == pytest.approx(0.5)
    assert payload["raw_score"] == pytest.approx(0.5)
    assert payload["validation_score"] == pytest.approx(0.12345)
    assert payload["selection_score"] == pytest.approx(0.12345)
    assert payload["selection_score_source"] == "model_final_validation_score"


def test_sandbox_step_task_uses_self_validation_for_validation_fitness():
    task = build_sandbox_task(use_clear_run_log_score=True)
    task.evaluate_code = lambda code, *, phase: {
        "status_code": 200,
        "status": "success",
        "score": 0.5,
        "raw_score": 0.5,
        "reward": 0.5,
        "validation_score": 0.12345,
        "validation_reward": 0.12345,
        "selection_score_source": "clear_run_log",
        "feedback": "ok",
    }

    _, eval_result = task.step_task({}, "print('ok')")

    assert eval_result[VALIDATION_FITNESS] == pytest.approx(0.12345)
    assert eval_result[AUX_EVAL_INFO]["score"] == pytest.approx(0.5)
    assert eval_result[AUX_EVAL_INFO]["raw_score"] == pytest.approx(0.5)


def test_sandbox_evaluate_fitness_reports_test_fitness():
    task = build_sandbox_task(use_clear_run_log_score=True)
    task.evaluate_code = lambda code, *, phase: {
        "status_code": 200,
        "status": "success",
        "score": 0.5,
        "raw_score": 0.5,
        "reward": 0.5,
        "feedback": "ok",
    }

    eval_result = task.evaluate_fitness("print('ok')")

    assert eval_result[TEST_FITNESS] == pytest.approx(0.5)
    assert VALIDATION_FITNESS not in eval_result


def test_evo_debug_cycle_logs_each_node_before_next_debug_attempt():
    solver = Evolutionary.__new__(Evolutionary)
    solver.cfg = SimpleNamespace(
        max_debug_depth=2,
        max_debug_time=999,
        experience={"enabled": True},
    )
    solver.logger = SimpleNamespace(
        info=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
        debug=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
    )
    solver.journal = Journal()
    solver.state = SimpleNamespace(current_step=0)
    logged_node_ids = []

    def log_journal():
        node = solver.journal.nodes[-1]
        node.experience_card = {"node_id": node.id}
        logged_node_ids.append(node.id)

    solver.log_journal = log_journal

    buggy_node = Node(code="raise RuntimeError('bug')", operators_used=["draft"])
    buggy_node.absorb_exec_result(
        ExecutionResult(term_out=["bug"], exec_time=1.0, exit_code=1)
    )
    buggy_node.is_buggy = True
    buggy_node.metric = WorstMetricValue(info={"status": "failed"})

    debug_attempts = []

    def debug(parent):
        assert parent in solver.journal.nodes
        assert getattr(parent, "experience_card", None) == {"node_id": parent.id}
        node = Node(
            code=f"print('debug {len(debug_attempts)}')",
            parents=[parent],
            operators_used=["debug"],
        )
        debug_attempts.append(node)
        return node

    def parse_eval_result(node, eval_result):
        node.absorb_exec_result(
            ExecutionResult(term_out=["still buggy"], exec_time=1.0, exit_code=1)
        )
        node.is_buggy = True
        node.metric = WorstMetricValue(info={"status": "failed"})
        node.analysis = "still buggy"

    class Task:
        def step_task(self, state, code):
            return state, {"dummy": True}

    solver._debug = debug
    solver.parse_eval_result = parse_eval_result

    _, debug_path, fixed_metric = solver.debug_cycle({}, Task(), buggy_node)

    assert fixed_metric is None
    assert debug_path == [buggy_node, *debug_attempts]
    assert [node.id for node in solver.journal.nodes] == [
        node.id for node in debug_path
    ]
    assert logged_node_ids == [node.id for node in debug_path]
    assert solver.state.current_step == len(debug_path)


def test_evo_debug_cycle_defers_journal_logging_without_experience_mode():
    solver = Evolutionary.__new__(Evolutionary)
    solver.cfg = SimpleNamespace(
        max_debug_depth=2,
        max_debug_time=999,
        experience={"enabled": False},
    )
    solver.logger = SimpleNamespace(
        info=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
        debug=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
    )
    solver.journal = Journal()
    solver.state = SimpleNamespace(current_step=0)
    logged_node_ids = []

    def log_journal():
        logged_node_ids.append(solver.journal.nodes[-1].id)

    solver.log_journal = log_journal

    buggy_node = Node(code="raise RuntimeError('bug')", operators_used=["draft"])
    buggy_node.absorb_exec_result(
        ExecutionResult(term_out=["bug"], exec_time=1.0, exit_code=1)
    )
    buggy_node.is_buggy = True
    buggy_node.metric = WorstMetricValue(info={"status": "failed"})

    debug_attempts = []

    def debug(parent):
        assert parent not in solver.journal.nodes
        node = Node(
            code=f"print('debug {len(debug_attempts)}')",
            parents=[parent],
            operators_used=["debug"],
        )
        debug_attempts.append(node)
        return node

    def parse_eval_result(node, eval_result):
        node.absorb_exec_result(
            ExecutionResult(term_out=["still buggy"], exec_time=1.0, exit_code=1)
        )
        node.is_buggy = True
        node.metric = WorstMetricValue(info={"status": "failed"})
        node.analysis = "still buggy"

    class Task:
        def step_task(self, state, code):
            return state, {"dummy": True}

    solver._debug = debug
    solver.parse_eval_result = parse_eval_result

    _, debug_path, fixed_metric = solver.debug_cycle({}, Task(), buggy_node)

    assert fixed_metric is None
    assert debug_path == [buggy_node, *debug_attempts]
    assert solver.journal.nodes == []
    assert logged_node_ids == []
    assert solver.state.current_step == 0


def _v15_repair_solver(mode="shadow", *, succeeds=True):
    solver = Evolutionary.__new__(Evolutionary)
    solver.cfg = SimpleNamespace(
        max_debug_depth=2, max_debug_time=999, time_limit_secs=10000,
        experience={"enabled": True},
        debug_gate={"enabled": True, "mode": mode, "max_attempts": 0},
    )
    solver.logger = SimpleNamespace(info=lambda *a, **k: None, error=lambda *a, **k: None)
    solver.journal = Journal()
    solver.state = SimpleNamespace(current_step=0, running_time=0)
    solver.log_journal = lambda: None
    initial = Node(code="bad()", operators_used=["draft"], is_buggy=True)
    initial.metric = WorstMetricValue(info={"status": "code_execution_error", "clear_run_log": "NameError: bad"})
    initial.absorb_exec_result(ExecutionResult(term_out=["NameError: bad"], exec_time=1, exit_code=1))
    calls, events = [], []

    def debug(parent):
        calls.append(parent.id)
        return Node(code="fixed()", parents=[parent], operators_used=["debug"])

    def parse(node, eval_result):
        node.absorb_exec_result(ExecutionResult(term_out=["ok"], exec_time=2, exit_code=0 if succeeds else 1))
        node.is_buggy = not succeeds
        node.metric = MetricValue(0.9, maximize=True, info={"status": "success"}) if succeeds else WorstMetricValue(info={"status": "failed"})

    solver._debug = debug
    solver.parse_eval_result = parse
    solver.repair_event_sink = lambda node, event: events.append(dict(event))
    task = SimpleNamespace(step_task=lambda state, code: (state, {}))
    return solver, initial, task, calls, events


def test_v15_shadow_executes_despite_abandon_advice_and_persists_terminal():
    solver, initial, task, calls, events = _v15_repair_solver()
    _, path, metric = solver.debug_cycle({}, task, initial)
    assert len(calls) == 1
    assert len(path) == 2
    assert metric == 0.9
    assert events[0]["proposed_action"] == "abandon"
    assert events[0]["actual_action"] == "debug_once"
    assert initial.metric.info["debug_gate_events"][0] == events[0]
    assert events[-1]["event"] == "terminal"
    assert events[-1]["outcome"] == "recovered"
    assert events[-1]["repair_attempts"] == 1
    assert events[-1]["total_exec_time_seconds"] == 3
    assert solver.state.current_step == 2  # Metadata writes are not new search steps.


def test_v15_initial_gate_abandon_has_durable_zero_repair_terminal():
    solver, initial, task, calls, events = _v15_repair_solver("enforce")
    _, path, metric = solver.debug_cycle({}, task, initial)
    assert calls == []
    assert path == [initial]
    assert metric is None
    assert events[0]["actual_action"] == "abandon"
    assert events[-1]["outcome"] == "gate_abandon"
    assert events[-1]["repair_attempts"] == 0


def test_v15_shadow_records_outer_depth_exhaustion():
    solver, initial, task, calls, events = _v15_repair_solver(succeeds=False)
    solver.debug_cycle({}, task, initial)
    assert len(calls) == 2
    assert events[-1]["outcome"] == "depth_limit"
    assert events[-1]["recovered"] is False
    assert events[-1]["total_exec_time_seconds"] == 5


def test_v15_interrupted_generation_records_terminal_then_propagates():
    solver, initial, task, calls, events = _v15_repair_solver()
    def interrupted(parent):
        raise RuntimeError("Search budget reached")
    solver._debug = interrupted
    with pytest.raises(RuntimeError, match="Search budget"):
        solver.debug_cycle({}, task, initial)
    assert events[-1]["event"] == "terminal"
    assert events[-1]["outcome"] == "generation_interrupted"


def test_v15_parse_failure_does_not_report_unexecuted_zero_cost_repair():
    solver, initial, task, calls, events = _v15_repair_solver()
    task.step_task = lambda state, code: (state, {EXECUTION_OUTPUT: ExecutionResult(term_out=["ok"], exec_time=7, exit_code=0)})
    def parse_failed(node, eval_result):
        raise ValueError("bad parsed metric")
    solver.parse_eval_result = parse_failed
    solver.debug_cycle({}, task, initial)
    assert events[-1]["outcome"] == "parse_exception"
    assert events[-1]["repair_attempts_started"] == 1
    assert events[-1]["total_exec_time_seconds"] == 8
    assert events[-1]["attempted_node_id"] != initial.id


def test_v15_execution_exception_reports_unknown_total_instead_of_zero_cost():
    solver, initial, task, calls, events = _v15_repair_solver()
    def step_failed(state, code):
        raise OSError("transport dropped after execution")
    task.step_task = step_failed
    solver.debug_cycle({}, task, initial)
    assert events[-1]["outcome"] == "execution_exception"
    assert events[-1]["repair_attempts_started"] == 1
    assert events[-1]["total_exec_time_seconds"] is None
    assert events[-1]["cost_complete"] is False


def test_evo_parent_selection_switches_between_original_and_experience_modes():
    class Logger:
        def info(self, *args, **kwargs):
            pass

        def debug(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    def make_search_node(score: float, official_score: float) -> Node:
        node = Node(code="print('ok')")
        node.metric = MetricValue(
            score,
            maximize=True,
            info={
                "score": official_score,
                "raw_score": official_score,
                "validation_score": score,
                "status": "success",
                "status_code": 200,
            },
        )
        node.experience_card = {
            "node_id": node.id,
            "method_family_auto": "lightgbm",
            "fitness": score,
            "status": "success",
            "is_buggy": False,
        }
        return node

    nodes = [make_search_node(0.9, 0.1), make_search_node(0.7, 0.99)]

    original_db = SolutionsDatabase(
        num_islands=1,
        max_size=10,
        lower_is_better=False,
        logger=Logger(),
        experience_config={"enabled": False},
    )
    original_db.seed_islands_with_nodes(nodes, [0, 0])
    original_db.sample_in_context({"improve": 1}, temperature=1.0, crossover_prob=0.0)
    assert original_db.last_parent_selection["enabled"] is False
    assert original_db.last_parent_selection["candidates"] == []

    experience_db = SolutionsDatabase(
        num_islands=1,
        max_size=10,
        lower_is_better=False,
        logger=Logger(),
        experience_config={
            "enabled": True,
            "parent_selection": {
                "enabled": True,
                "weights": {"score": 1.0, "delta": 0.0, "novelty": 0.0},
            },
        },
    )
    experience_db.seed_islands_with_nodes(nodes, [0, 0])
    experience_db.sample_in_context(
        {"improve": 1},
        temperature=1.0,
        crossover_prob=0.0,
    )
    trace = experience_db.last_parent_selection

    assert trace["enabled"] is True
    assert len(trace["candidates"]) == 2
    assert all(
        candidate["score_source"] == "self_validation"
        for candidate in trace["candidates"]
    )
    assert all(
        candidate["official_score_used"] is False
        for candidate in trace["candidates"]
    )


def test_evo_parent_selection_uses_full_journal_cards_for_offspring_history():
    class Logger:
        def info(self, *args, **kwargs):
            pass

        def debug(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    def make_search_node(score: float, family: str) -> Node:
        node = Node(code=f"import {family}")
        node.metric = MetricValue(
            score,
            maximize=True,
            info={"status": "success", "status_code": 200},
        )
        node.experience_card = {
            "node_id": node.id,
            "method_family_auto": family,
            "fitness": score,
            "status": "success",
            "is_buggy": False,
        }
        return node

    productive = make_search_node(0.8, "lightgbm")
    neutral = make_search_node(0.8, "xgboost")
    completed_child_outside_island = {
        "node_id": "completed-child",
        "operator": "improve",
        "parent_node_ids": [productive.id],
        "fitness": 1.0,
        "status": "success",
        "is_buggy": False,
        "method_family_auto": "lightgbm",
        "parent_selection_trace": {
            "operator": "improve",
            "selected_node_ids": [productive.id],
            "candidates": [
                {
                    "node_id": productive.id,
                    "method_family_auto": "lightgbm",
                    "fitness": 0.8,
                    "score_component": 0.5,
                },
                {
                    "node_id": neutral.id,
                    "method_family_auto": "xgboost",
                    "fitness": 0.0,
                    "score_component": 0.0,
                },
            ],
        },
    }
    full_journal_cards = [
        productive.experience_card,
        neutral.experience_card,
        completed_child_outside_island,
    ]
    database = SolutionsDatabase(
        num_islands=1,
        max_size=10,
        lower_is_better=False,
        logger=Logger(),
        experience_config={
            "enabled": True,
            "parent_selection": {
                "enabled": True,
                "weights": {
                    "score": 0.0,
                    "delta": 0.0,
                    "novelty": 0.0,
                    "offspring_history": 1.0,
                },
            },
        },
    )
    database.seed_islands_with_nodes([productive, neutral], [0, 0])

    database.sample_in_context(
        {"improve": 1},
        temperature=1.0,
        crossover_prob=0.0,
        previous_cards=full_journal_cards,
    )

    trace = database.last_parent_selection
    by_id = {candidate["node_id"]: candidate for candidate in trace["candidates"]}
    assert trace["offspring_history"]["task_prior_strength"] == pytest.approx(5.0)
    assert by_id[productive.id]["offspring_node_attempts"] == pytest.approx(1.0)
    assert by_id[neutral.id]["offspring_node_attempts"] == pytest.approx(0.0)


def test_operation_router_shadow_preserves_operator_and_parent_sampling():
    class Logger:
        def info(self, *args, **kwargs):
            pass

        def debug(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    def make_search_node(score: float, family: str) -> Node:
        node = Node(code=f"import {family}")
        node.metric = MetricValue(
            score,
            maximize=True,
            info={"status": "success", "status_code": 200},
        )
        node.experience_card = {
            "node_id": node.id,
            "method_family_auto": family,
            "fitness": score,
            "status": "success",
            "is_buggy": False,
        }
        return node

    nodes = [
        make_search_node(0.9, "lightgbm"),
        make_search_node(0.8, "xgboost"),
        make_search_node(0.7, "catboost"),
    ]
    parent_selection = {
        "enabled": True,
        "weights": {
            "score": 0.0,
            "delta": 0.0,
            "novelty": 0.0,
            "offspring_history": 1.0,
        },
    }
    without_router = SolutionsDatabase(
        num_islands=1,
        max_size=10,
        lower_is_better=False,
        logger=Logger(),
        experience_config={
            "enabled": True,
            "parent_selection": parent_selection,
            "operation_router": {"enabled": False},
        },
    )
    shadow_router = SolutionsDatabase(
        num_islands=1,
        max_size=10,
        lower_is_better=False,
        logger=Logger(),
        experience_config={
            "enabled": True,
            "parent_selection": parent_selection,
            "operation_router": {"enabled": True, "mode": "shadow"},
        },
    )
    without_router.seed_islands_with_nodes(nodes, [0, 0, 0])
    shadow_router.seed_islands_with_nodes(nodes, [0, 0, 0])

    random.seed(314159)
    numpy.random.seed(314159)
    original_nodes, original_island, original_operator = without_router.sample_in_context(
        {"improve": 1, "crossover": 2},
        temperature=1.0,
        crossover_prob=0.5,
    )
    random.seed(314159)
    numpy.random.seed(314159)
    shadow_nodes, shadow_island, shadow_operator = shadow_router.sample_in_context(
        {"improve": 1, "crossover": 2},
        temperature=1.0,
        crossover_prob=0.5,
    )

    assert shadow_operator == original_operator
    assert shadow_island == original_island
    assert [node.id for node in shadow_nodes] == [node.id for node in original_nodes]
    router_trace = shadow_router.last_parent_selection["operation_router"]
    assert router_trace["mode"] == "shadow"
    assert router_trace["actually_executed"] == original_operator
    assert router_trace["final_probabilities"] == router_trace["current_policy"]
    assert router_trace["action_router_applied"] is False
    assert router_trace["action_router_propensity"] == pytest.approx(1.0)
    assert router_trace["action_sampler"] == "offspring_history"


def test_operation_router_mixed_can_override_base_operation(monkeypatch):
    class Logger:
        def info(self, *args, **kwargs):
            pass

        def debug(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    def make_search_node(score: float, family: str) -> Node:
        node = Node(code=f"import {family}")
        node.metric = MetricValue(
            score,
            maximize=True,
            info={"status": "success", "status_code": 200},
        )
        node.experience_card = {
            "node_id": node.id,
            "method_family_auto": family,
            "fitness": score,
            "status": "success",
            "is_buggy": False,
        }
        return node

    productive = make_search_node(0.8, "lightgbm")
    regressive = make_search_node(0.8, "xgboost")
    improve_outcome = {
        "node_id": "improve-child",
        "operator": "improve",
        "parent_node_ids": [productive.id],
        "fitness": 1.0,
        "status": "success",
        "status_code": 200,
        "is_buggy": False,
        "model_plus_sandbox_time_used": 10.0,
        "parent_selection_trace": {
            "operator": "improve",
            "selected_node_ids": [productive.id],
            "candidates": [
                {
                    "node_id": productive.id,
                    "method_family_auto": "lightgbm",
                    "fitness": 0.8,
                    "score_component": 0.5,
                },
                {
                    "node_id": regressive.id,
                    "method_family_auto": "xgboost",
                    "fitness": 0.0,
                    "score_component": 0.0,
                },
            ],
        },
    }
    crossover_outcome = {
        "node_id": "crossover-child",
        "operator": "crossover",
        "parent_node_ids": [productive.id, regressive.id],
        "fitness": None,
        "status": "failed",
        "status_code": 500,
        "is_buggy": True,
        "model_plus_sandbox_time_used": 100.0,
        "parent_selection_trace": {
            "operator": "crossover",
            "selected_node_ids": [productive.id, regressive.id],
            "candidates": [
                {
                    "node_id": productive.id,
                    "method_family_auto": "lightgbm",
                    "fitness": 0.8,
                    "score_component": 0.5,
                },
                {
                    "node_id": regressive.id,
                    "method_family_auto": "xgboost",
                    "fitness": 0.8,
                    "score_component": 0.5,
                },
            ],
        },
    }
    database = SolutionsDatabase(
        num_islands=1,
        max_size=10,
        lower_is_better=False,
        logger=Logger(),
        experience_config={
            "enabled": True,
            "parent_selection": {"enabled": True},
            "operation_router": {
                "enabled": True,
                "mode": "mixed",
                "mix_alpha": 1.0,
                "minimum_probability": 0.15,
                "weights": {
                    "expected_quality": 0.0,
                    "validity": 0.0,
                    "attempt_saturation": 0.0,
                    "family_complementarity": 0.0,
                    "recent_operator_outcome": 4.0,
                    "expected_cost": 4.0,
                },
            },
        },
    )
    database.seed_islands_with_nodes([productive, regressive], [0, 0])

    monkeypatch.setattr(random, "random", lambda: 0.49)
    nodes, _, operator = database.sample_in_context(
        {"improve": 1, "crossover": 2},
        temperature=1.0,
        crossover_prob=0.5,
        previous_cards=[
            productive.experience_card,
            regressive.experience_card,
            improve_outcome,
            crossover_outcome,
        ],
    )

    router_trace = database.last_parent_selection["operation_router"]
    assert router_trace["base_operation"] == "crossover"
    assert router_trace["recommended_operation"] == "improve"
    assert router_trace["actually_executed"] == "improve"
    assert router_trace["propensity"] == pytest.approx(
        router_trace["final_probabilities"]["improve"]
    )
    assert operator == "improve"
    assert len(nodes) == 1


def test_operation_router_mixed_selects_crossover_from_bounded_pair_actions(monkeypatch):
    class Logger:
        def info(self, *args, **kwargs):
            pass

        def debug(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    def make_search_node(score: float, family: str) -> Node:
        node = Node(code=f"import {family}")
        node.metric = MetricValue(
            score,
            maximize=True,
            info={"status": "success", "status_code": 200},
        )
        node.experience_card = {
            "node_id": node.id,
            "method_family_auto": family,
            "fitness": score,
            "status": "success",
            "is_buggy": False,
        }
        return node

    nodes = [
        make_search_node(0.9, "lightgbm"),
        make_search_node(0.8, "xgboost"),
        make_search_node(0.7, "catboost"),
    ]
    database = SolutionsDatabase(
        num_islands=1,
        max_size=10,
        lower_is_better=False,
        logger=Logger(),
        experience_config={
            "enabled": True,
            "parent_selection": {"enabled": True},
            "operation_router": {
                "enabled": True,
                "mode": "mixed",
                "mix_alpha": 1.0,
                "weights": {
                    "expected_quality": 0.0,
                    "validity": 0.0,
                    "attempt_saturation": 0.0,
                    "family_complementarity": 8.0,
                    "recent_operator_outcome": 0.0,
                    "expected_cost": 0.0,
                },
            },
        },
    )
    database.seed_islands_with_nodes(nodes, [0, 0, 0])

    monkeypatch.setattr(random, "random", lambda: 0.01)
    selected, _, operator = database.sample_in_context(
        {"improve": 1, "crossover": 2},
        temperature=1.0,
        crossover_prob=0.5,
        previous_cards=[node.experience_card for node in nodes],
    )

    router_trace = database.last_parent_selection["operation_router"]
    selected_action = router_trace["selected_action"]
    assert operator == "crossover"
    assert len(selected) == 2
    assert selected_action["operation"] == "crossover"
    assert selected_action["in_router_candidates"] is True
    assert {node.id for node in selected} == set(selected_action["node_ids"])
    assert len(router_trace["actions"]["crossover"]) <= 32
    assert "parent_candidates" not in router_trace


def test_operation_router_action_only_mixes_router_and_offspring_sampling(monkeypatch):
    class Logger:
        def info(self, *args, **kwargs):
            pass

        def debug(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

    def make_search_node(score: float, family: str) -> Node:
        node = Node(code=f"import {family}")
        node.metric = MetricValue(
            score,
            maximize=True,
            info={"status": "success", "status_code": 200},
        )
        node.experience_card = {
            "node_id": node.id,
            "method_family_auto": family,
            "fitness": score,
            "status": "success",
            "is_buggy": False,
        }
        return node

    nodes = [
        make_search_node(0.9, "lightgbm"),
        make_search_node(0.8, "xgboost"),
        make_search_node(0.7, "catboost"),
    ]
    database = SolutionsDatabase(
        num_islands=1,
        max_size=10,
        lower_is_better=False,
        logger=Logger(),
        experience_config={
            "enabled": True,
            "parent_selection": {"enabled": True},
            "operation_router": {
                "enabled": True,
                "mode": "shadow",
                "operation_control_enabled": False,
                "action_control_enabled": True,
                "action_mix_alpha": 0.25,
            },
        },
    )
    database.seed_islands_with_nodes(nodes, [0, 0, 0])

    draws = iter([0.01, 0.10])
    monkeypatch.setattr(random, "random", lambda: next(draws))
    selected, _, operator = database.sample_in_context(
        {"improve": 1, "crossover": 2},
        temperature=1.0,
        crossover_prob=0.5,
        previous_cards=[node.experience_card for node in nodes],
    )

    router_trace = database.last_parent_selection["operation_router"]
    assert router_trace["base_operation"] == "crossover"
    assert router_trace["actually_executed"] == "crossover"
    assert router_trace["operation_control_enabled"] is False
    assert router_trace["action_control_enabled"] is True
    assert router_trace["action_mix_alpha"] == pytest.approx(0.25)
    assert router_trace["action_router_draw"] == pytest.approx(0.10)
    assert router_trace["action_router_applied"] is True
    assert router_trace["action_sampler"] == "router"
    assert operator == "crossover"
    assert {node.id for node in selected} == set(
        router_trace["selected_action"]["node_ids"]
    )

    draws = iter([0.01, 0.90])
    monkeypatch.setattr(random, "random", lambda: next(draws))
    _, _, operator = database.sample_in_context(
        {"improve": 1, "crossover": 2},
        temperature=1.0,
        crossover_prob=0.5,
        previous_cards=[node.experience_card for node in nodes],
    )
    router_trace = database.last_parent_selection["operation_router"]
    assert operator == "crossover"
    assert router_trace["action_router_draw"] == pytest.approx(0.90)
    assert router_trace["action_router_applied"] is False
    assert router_trace["action_router_propensity"] == pytest.approx(0.75)
    assert router_trace["action_sampler"] == "offspring_history"


def test_evolutionary_memory_manager_wrappers_keep_one_canonical_card():
    solver = Evolutionary.__new__(Evolutionary)
    calls = []

    class FakeManager:
        def observe(self, *, card, node):
            calls.append(("observe", card, node))
            card["memory_v1"] = {"audit": {"valid": True}}
            return card

        def restore(
            self,
            cards,
            nodes,
            usage_ledger=None,
            accounting_cards=None,
        ):
            calls.append(
                (
                    "restore",
                    cards,
                    nodes,
                    usage_ledger,
                    accounting_cards,
                )
            )

        def audit_state(self):
            return {"backend": "node_card_v1", "semantic_calls": 1}

    solver.task_memory_manager = FakeManager()
    solver.journal = Journal()
    node = Node(code="print('ok')")
    card = {"node_id": node.id}
    orphan_card = {"node_id": "orphan"}
    usage_ledger = {"semantic_calls": 2}

    observed = solver.observe_experience_card(card, node)
    solver.restore_prompt_memory(
        [card],
        usage_ledger=usage_ledger,
        accounting_cards=[card, orphan_card],
    )

    assert observed is card
    assert node.experience_card is card
    assert calls[0] == ("observe", card, node)
    assert calls[1] == (
        "restore",
        [card],
        solver.journal.nodes,
        usage_ledger,
        [card, orphan_card],
    )
    assert solver.prompt_memory_audit_state()["semantic_calls"] == 1


def test_evolutionary_setup_operators_passes_node_card_client_model_id(monkeypatch):
    captured = {}
    expected_model_id = "Qwen/Qwen3-30B-A3B-Thinking-2507"

    def operator_config(model_id):
        return OperatorConfig(
            llm=GenericLLMConfig(client=ClientConfig(model_id=model_id))
        )

    class FakeGenericLLM:
        def __init__(self, cfg):
            self.cfg = cfg

    class FakeManager:
        def __init__(self, *args, model_id, **kwargs):
            captured["model_id"] = model_id

        def render(self, **kwargs):
            return ""

    monkeypatch.setattr(evo_module, "GenericLLM", FakeGenericLLM)
    monkeypatch.setattr(evo_module, "TaskMemoryManagerV1", FakeManager)
    monkeypatch.setattr(evo_module, "create_memory_op", lambda cfg: object())

    solver = Evolutionary.__new__(Evolutionary)
    operators = {
        name: operator_config(f"Qwen/non-node-card-{name}")
        for name in ("draft", "improve", "debug", "crossover", "analyze")
    }
    operators["node_card_extract_v1"] = operator_config(expected_model_id)
    solver.cfg = SimpleNamespace(
        operators=operators,
        experience={
            "enabled": True,
            "prompt_memory": {
                "enabled": True,
                "backend": "node_card_v1",
                "use_base_memory": False,
            },
        },
        memory={},
        debug_memory={},
    )
    solver.task_desc = "task"
    solver.lower_is_better = False
    solver.logger = logging.getLogger("node-card-setup-test")
    solver.prompt_context = {}

    solver.setup_operators()

    assert captured["model_id"] == expected_model_id


class _AnalyzePromptTemplate:
    def __init__(self):
        self.last_data = None

    def format(self, **data):
        self.last_data = data
        return (
            f"TASK={data['task_desc']}\n"
            f"CODE={data['code']}\n"
            f"OUTPUT={data['execution_output']}\n"
            f"FORMAT={data['output_format']}"
        )


class _RejectSystemOnlyAnalyzeLLM:
    client_content_key = "content"

    def __init__(self):
        self.system_message_prompt_template = _AnalyzePromptTemplate()
        self.call = None
        self.effective_messages = None

    def __call__(self, **kwargs):
        self.call = kwargs
        messages = kwargs.get("messages")
        if messages is None:
            query_data = kwargs.get("query_data")
            messages = [
                {
                    "role": "system",
                    "content": self.system_message_prompt_template.format(**query_data),
                }
            ]
            if not kwargs.get("no_user_message", False):
                messages.append({"role": "user", "content": "initial user"})
        if not any(message.get("role") == "user" for message in messages):
            raise ValueError("No user query found in messages.")
        self.effective_messages = messages
        return (
            {"is_bug": True, "summary": "runtime failed", "metric": None},
            {"usage": {}},
        )


@pytest.mark.parametrize("fetch_metric", [False, True])
def test_analyze_op_sends_system_and_user_turn(fetch_metric):
    llm = _RejectSystemOnlyAnalyzeLLM()
    node = SimpleNamespace(code="print('hello')", term_out=["Traceback: boom\n"])

    result = analyze_op(
        llm,
        {"experience": {"enabled": False}},
        "task description",
        node,
        fetch_metric=fetch_metric,
    )

    assert result[0]["summary"] == "runtime failed"
    assert [message["role"] for message in llm.effective_messages] == [
        "system",
        "user",
    ]
    assert llm.effective_messages[1]["content"] == (
        "Return the required JSON review now."
    )
    assert llm.system_message_prompt_template.last_data["task_desc"] == (
        "task description"
    )
    assert "```python\nprint('hello')\n```" in llm.effective_messages[0]["content"]
    assert "Traceback: boom" in llm.effective_messages[0]["content"]

    call = llm.call
    assert call["function_name"] == "submit_review"
    assert call["function_description"] == (
        "Submit a review evaluating the output of the training script."
    )
    schema = json.loads(call["json_schema"])
    expected_required = (
        {"is_bug", "summary", "metric"}
        if fetch_metric
        else {"is_bug", "summary"}
    )
    assert set(schema["required"]) == expected_required


def test_evolutionary_memory_manager_wrappers_are_noops_for_legacy_backend():
    solver = Evolutionary.__new__(Evolutionary)
    solver.task_memory_manager = None
    node = Node(code="print('ok')")
    card = {"node_id": node.id}

    assert solver.observe_experience_card(card, node) is card
    assert node.experience_card is card
    solver.restore_prompt_memory([card])
    solver.set_prompt_memory_usage_persist_callback(lambda ledger: None)
    assert solver.prompt_memory_audit_state() is None


def test_evolutionary_memory_manager_forwards_persist_callback():
    solver = Evolutionary.__new__(Evolutionary)
    callbacks = []

    class FakeManager:
        def set_persist_callback(self, callback):
            callbacks.append(callback)

    solver.task_memory_manager = FakeManager()

    def callback(card):
        return None

    solver.set_prompt_memory_persist_callback(callback)

    assert callbacks == [callback]


def test_evolutionary_memory_manager_forwards_usage_persist_callback():
    solver = Evolutionary.__new__(Evolutionary)
    callbacks = []

    class FakeManager:
        def set_usage_persist_callback(self, callback):
            callbacks.append(callback)

    solver.task_memory_manager = FakeManager()

    def callback(ledger):
        return None

    solver.set_prompt_memory_usage_persist_callback(callback)

    assert callbacks == [callback]


def test_improve_operator_uses_manager_renderer_without_legacy_memory_mix():
    captured = {}
    legacy_calls = []
    renderer_calls = []

    def llm(*, query_data):
        captured.update(query_data)
        return "ok"

    def legacy_memory(journal, node):
        legacy_calls.append((journal, node))
        return "legacy-memory"

    def renderer(**kwargs):
        renderer_calls.append(kwargs)
        return "managed-global-and-parent-memory"

    cfg = SimpleNamespace(
        available_packages=[],
        execution_timeout=30,
        step_limit=10,
        data_preview=False,
        experience={
            "enabled": True,
            "prompt_memory": {
                "enabled": True,
                "backend": "node_card_v1",
                "use_base_memory": False,
            },
        },
    )
    parent = Node(code="import lightgbm")
    parent.absorb_exec_result(
        ExecutionResult(term_out=["validation complete"], exec_time=1.0, exit_code=0)
    )
    journal = Journal()

    result = improve_op(
        llm,
        cfg,
        legacy_memory,
        {"lower_is_better": False},
        "task",
        journal,
        parent,
        1,
        60,
        targeted_memory_renderer=renderer,
    )

    assert result == "ok"
    assert captured["memory"] == "managed-global-and-parent-memory"
    assert captured["memory_guidance"] == "\n".join(
        (
            "Use the selected parent memory to preserve what already works.",
            "Use vertical ancestor memory to understand the recent evolution path and which changes helped or hurt.",
            "Use horizontal sibling memory to avoid repeating nearby failed alternatives and to borrow useful details.",
            "Use board stats only as weak global guidance; prioritize evidence from the selected parent branch.",
        )
    )
    assert legacy_calls == []
    assert renderer_calls[0]["operator"] == "improve"
    assert renderer_calls[0]["parent_nodes"] == [parent]


def test_draft_operator_uses_manager_renderer_without_legacy_memory_mix():
    captured = {}
    legacy_calls = []
    renderer_calls = []

    def llm(*, query_data):
        captured.update(query_data)
        return "ok"

    def legacy_memory(journal, node):
        legacy_calls.append((journal, node))
        return "legacy-memory"

    def renderer(**kwargs):
        renderer_calls.append(kwargs)
        return "managed-global-memory"

    cfg = SimpleNamespace(
        available_packages=[],
        execution_timeout=30,
        step_limit=10,
        data_preview=False,
    )
    journal = Journal()

    result = draft_op(
        llm,
        cfg,
        legacy_memory,
        {},
        "task",
        journal,
        0,
        60,
        targeted_memory_renderer=renderer,
    )

    assert result == "ok"
    assert captured["memory"] == "managed-global-memory"
    assert legacy_calls == []
    assert renderer_calls == [
        {"operator": "draft", "parent_nodes": [], "journal": journal}
    ]


def test_debug_operator_uses_manager_renderer_without_legacy_memory_mix():
    captured = {}
    legacy_calls = []
    renderer_calls = []

    def llm(*, query_data):
        captured.update(query_data)
        return "ok"

    def legacy_memory(journal, node):
        legacy_calls.append((journal, node))
        return "legacy-memory"

    def renderer(**kwargs):
        renderer_calls.append(kwargs)
        return "managed-repair-memory"

    cfg = SimpleNamespace(
        available_packages=[],
        execution_timeout=30,
        step_limit=10,
        data_preview=False,
        experience={
            "enabled": True,
            "prompt_memory": {
                "enabled": True,
                "backend": "node_card_v1",
                "use_base_memory": False,
            },
        },
    )
    parent = Node(code="raise ValueError('bad shape')")
    parent.absorb_exec_result(
        ExecutionResult(term_out=["ValueError: bad shape"], exec_time=1.0, exit_code=1)
    )
    journal = Journal()

    result = debug_op(
        llm,
        cfg,
        legacy_memory,
        {},
        "task",
        journal,
        parent,
        1,
        60,
        targeted_memory_renderer=renderer,
    )

    assert result == "ok"
    assert captured["memory"] == "managed-repair-memory"
    assert legacy_calls == []
    assert renderer_calls == [
        {
            "operator": "debug",
            "parent_nodes": [parent],
            "journal": journal,
            "current_node": parent,
        }
    ]


def test_crossover_operator_uses_manager_renderer_without_legacy_memory_mix():
    captured = {}
    legacy_calls = []
    renderer_calls = []

    def llm(*, query_data):
        captured.update(query_data)
        return "ok"

    def legacy_memory(journal, node):
        legacy_calls.append((journal, node))
        return "legacy-memory"

    def renderer(**kwargs):
        renderer_calls.append(kwargs)
        return "managed-pair-memory"

    cfg = SimpleNamespace(
        available_packages=[],
        execution_timeout=30,
        step_limit=10,
        data_preview=False,
        experience={
            "enabled": True,
            "prompt_memory": {
                "enabled": True,
                "backend": "node_card_v1",
                "use_base_memory": False,
            },
        },
    )
    parent_a = Node(code="import lightgbm")
    parent_b = Node(code="import xgboost")
    for parent in (parent_a, parent_b):
        parent.absorb_exec_result(
            ExecutionResult(term_out=["validation complete"], exec_time=1.0, exit_code=0)
        )
    journal = Journal()

    result = crossover_op(
        llm,
        cfg,
        legacy_memory,
        {},
        "task",
        journal,
        parent_a,
        parent_b,
        1,
        60,
        targeted_memory_renderer=renderer,
    )

    assert result == "ok"
    assert captured["memory"] == "managed-pair-memory"
    assert legacy_calls == []
    assert renderer_calls == [
        {
            "operator": "crossover",
            "parent_nodes": [parent_a, parent_b],
            "journal": journal,
        }
    ]


def test_node_card_operator_bounds_combined_task_and_observation_input():
    captured = {}

    def llm(**kwargs):
        captured.update(kwargs["query_data"])
        return "ok"

    cfg = {
        "experience": {
            "enabled": True,
            "prompt_memory": {
                "enabled": True,
                "backend": "node_card_v1",
                "node_card_v1": {
                    "semantic": {
                        "max_observation_chars": 800,
                        "max_task_description_chars": 500,
                        "max_total_input_chars": 1000,
                    }
                },
            },
        }
    }
    observation = {"node_id": "n1", "code_evidence": "x" * 800}

    node_card_extract_v1_op(llm, cfg, "task" * 1000, observation)

    assert len(captured["observation"]) + len(captured["task_description"]) <= 1000
    assert captured["observation"].endswith("}")


def test_node_card_operator_rejects_oversized_observation_instead_of_truncating_json():
    calls = []

    def llm(**kwargs):
        calls.append(kwargs)
        return "ok"

    cfg = {
        "experience": {
            "enabled": True,
            "prompt_memory": {
                "enabled": True,
                "backend": "node_card_v1",
                "node_card_v1": {
                    "semantic": {
                        "max_observation_chars": 512,
                        "max_task_description_chars": 0,
                        "max_total_input_chars": 512,
                    }
                },
            },
        }
    }
    observation = {"node_id": "n1", "code_evidence": "x" * 800}

    with pytest.raises(ValueError, match="refusing to send truncated JSON"):
        node_card_extract_v1_op(llm, cfg, "", observation)

    assert calls == []
