import pytest

import dojo.solvers.evo.search_brain_history as search_brain_history_module
from dojo.core.solvers.utils.journal import Journal, Node
from dojo.core.solvers.utils.metric import MetricValue, WorstMetricValue
from dojo.solvers.evo.direction_registry import (
    build_direction_registry,
    render_direction_registry,
)
from dojo.solvers.evo.search_brain_history import build_search_brain_attempt_history
from dojo.solvers.evo.search_brain_tools import (
    SEARCH_BRAIN_TOOL_DEFINITIONS,
    SearchBrainToolbox,
)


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

HYBRID_CODE = LIGHTGBM_CODE + "\nfrom catboost import CatBoostClassifier\ndonor = CatBoostClassifier()\n"


def make_node(
    node_id: str,
    code: str,
    score: float | None,
    *,
    parents: list[Node] | None = None,
    proposal: dict | None = None,
    is_buggy: bool = False,
    exec_time: float = 10.0,
    operators: list[str] | None = None,
) -> Node:
    metric = WorstMetricValue(maximize=True) if score is None else MetricValue(score, maximize=True)
    return Node(
        id=node_id,
        code=code,
        plan=f"operation-plan-{node_id}",
        parents=parents or [],
        direction_proposal=proposal,
        metric=metric,
        is_buggy=is_buggy,
        exec_time=exec_time,
        analysis=f"analysis-{node_id}",
        operators_used=operators or [],
    )


def brain_decision(operation: str, **overrides) -> dict:
    decision = {
        "operation": operation,
        "mode": None,
        "parent_key": None,
        "donor_keys": [],
        "source_keys": [],
        "model_families": ["lightgbm"],
        "primary_mechanism": "Apply one bounded mechanism.",
        "optimization_plan": "Improve the selected direction and verify the evaluation contract.",
        "preserve": ["validation split"],
        "required_checks": ["submission.csv exists"],
    }
    decision.update(overrides)
    return decision


def direction_for_node(registry: dict, node_id: str) -> dict:
    direction_id = registry["node_index"][node_id]["direction_id"]
    return next(
        direction
        for direction in registry["directions"]
        if direction["direction_id"] == direction_id
    )


def test_registry_compact_card_reports_latest_brain_advice_and_result():
    journal = Journal()
    parent = make_node("parent", LIGHTGBM_CODE, 0.80)
    plan = "Add leakage-safe aggregate features. " * 30
    child = make_node(
        "child",
        LIGHTGBM_CODE.replace("LGBMClassifier()", "LGBMClassifier(num_leaves=63)"),
        0.84,
        parents=[parent],
        proposal=brain_decision(
            "improve_direction",
            parent_key="D01",
            optimization_plan=plan,
        ),
        operators=["improve"],
    )
    untouched = make_node("cat", CATBOOST_CODE, 0.70)
    for node in (parent, child, untouched):
        journal.append(node)

    registry = build_direction_registry(journal.nodes, lower_is_better=False)
    improved_direction = direction_for_node(registry, "parent")
    untouched_direction = direction_for_node(registry, "cat")
    attempt = improved_direction["last_brain_attempt"]

    assert attempt["operation"] == "improve_direction"
    assert attempt["generated_node_id"] == "child"
    assert attempt["baseline_score"] == pytest.approx(0.80)
    assert attempt["result_score"] == pytest.approx(0.84)
    assert attempt["score_delta"] == pytest.approx(0.04)
    assert attempt["outcome"] == "improved"
    assert len(attempt["plan_summary"]) < len(plan)
    assert "code" not in attempt
    assert untouched_direction["last_brain_attempt"] is None

    rendered = render_direction_registry(
        registry,
        max_chars=20_000,
        max_code_chars_per_direction=0,
    )
    assert '"last_brain_attempt"' in rendered
    assert '"outcome": "improved"' in rendered
    assert "previous Search Brain optimization_plan" in rendered
    assert "positive score_delta always means better" in rendered


def test_history_tool_returns_full_plan_without_code_and_code_tool_is_separate():
    journal = Journal()
    parent = make_node("parent", LIGHTGBM_CODE, 0.80)
    plan = "Use ordered aggregate features with fold-local fitting. " * 20
    child = make_node(
        "child",
        LIGHTGBM_CODE.replace("LGBMClassifier()", "LGBMClassifier(max_depth=5)"),
        0.82,
        parents=[parent],
        proposal=brain_decision(
            "improve_direction",
            parent_key="D01",
            optimization_plan=plan,
        ),
        operators=["improve"],
    )
    journal.append(parent)
    journal.append(child)
    registry = build_direction_registry(journal.nodes, lower_is_better=False)
    direction = direction_for_node(registry, "parent")
    toolbox = SearchBrainToolbox(
        journal=journal,
        lower_is_better=False,
        registry=registry,
    )

    history = toolbox.inspect_direction_history(direction["direction_key"], limit=5)
    exemplar = toolbox.get_exemplar_code(direction["direction_key"])

    assert history["attempt_count"] == 1
    assert "previous Search Brain optimization_plan" in history["history_note"]
    assert "automatic debug" in history["history_note"]
    assert history["attempts"][0]["optimization_plan"] == plan
    assert history["attempts"][0]["roles"] == ["parent", "primary", "result"]
    assert all("code" not in attempt for attempt in history["attempts"])
    assert exemplar["node_id"] == "child"
    assert exemplar["code"] == child.code
    assert {definition["function"]["name"] for definition in SEARCH_BRAIN_TOOL_DEFINITIONS} == {
        "check_direction_novelty",
        "check_mechanism_history",
        "compare_directions",
        "estimate_execution_cost",
        "get_exemplar_code",
        "inspect_direction_history",
    }
    assert toolbox.call(
        "inspect_direction_history",
        {"direction_key": direction["direction_id"], "limit": 1},
    ) == history


def test_component_transfer_history_attributes_debugged_result_and_related_donor():
    journal = Journal()
    parent = make_node("parent", LIGHTGBM_CODE, 0.80)
    donor = make_node("donor", CATBOOST_CODE, 0.75)
    generated = make_node(
        "generated",
        HYBRID_CODE,
        None,
        parents=[parent, donor],
        proposal=brain_decision(
            "crossover",
            mode="component_transfer",
            parent_key="D01",
            donor_keys=["D02"],
            model_families=["catboost", "lightgbm"],
            optimization_plan="Transfer only the donor's calibrated categorical statistics.",
        ),
        is_buggy=True,
        exec_time=10,
        operators=["crossover"],
    )
    debug_one = make_node(
        "debug-one",
        HYBRID_CODE,
        None,
        parents=[generated],
        is_buggy=True,
        exec_time=15,
        operators=["debug"],
    )
    debug_two = make_node(
        "debug-two",
        HYBRID_CODE,
        0.83,
        parents=[debug_one],
        exec_time=25,
        operators=["debug"],
    )
    for node in (parent, donor, generated, debug_one, debug_two):
        journal.append(node)

    registry = build_direction_registry(journal.nodes, lower_is_better=False)
    parent_direction = direction_for_node(registry, "parent")
    donor_direction = direction_for_node(registry, "donor")
    attempt = parent_direction["last_brain_attempt"]
    toolbox = SearchBrainToolbox(journal, False, registry)

    assert attempt["result_node_id"] == "debug-two"
    assert attempt["initial_valid"] is False
    assert attempt["valid"] is True
    assert attempt["debug_attempts"] == 2
    assert attempt["runtime_seconds"] == pytest.approx(50)
    assert attempt["result_score"] == pytest.approx(0.83)
    assert attempt["score_delta"] == pytest.approx(0.03)
    assert attempt["outcome"] == "improved"

    related = toolbox.inspect_direction_history(
        donor_direction["direction_key"],
        limit=5,
    )
    primary_only = toolbox.inspect_direction_history(
        donor_direction["direction_key"],
        limit=5,
        include_related=False,
    )
    assert related["attempts"][0]["roles"] == ["donor"]
    assert primary_only["attempts"] == []


def test_history_delta_is_improvement_oriented_for_minimize_and_new_direction_has_no_baseline():
    minimize_journal = Journal()
    parent = make_node("parent", CATBOOST_CODE, 0.20)
    child = make_node(
        "child",
        CATBOOST_CODE.replace("CatBoostClassifier()", "CatBoostClassifier(depth=7)"),
        0.15,
        parents=[parent],
        proposal=brain_decision(
            "improve_direction",
            parent_key="D01",
            model_families=["catboost"],
        ),
    )
    minimize_journal.append(parent)
    minimize_journal.append(child)
    minimize_registry = build_direction_registry(
        minimize_journal.nodes,
        lower_is_better=True,
    )
    minimized = direction_for_node(minimize_registry, "parent")["last_brain_attempt"]

    draft_journal = Journal()
    root = make_node("root", "", None, is_buggy=True)
    draft = make_node(
        "draft",
        CATBOOST_CODE,
        0.71,
        parents=[root],
        proposal=brain_decision(
            "new_direction",
            model_families=["catboost"],
            optimization_plan="Draft a genuinely new CatBoost direction.",
        ),
        operators=["draft"],
    )
    draft_journal.append(root)
    draft_journal.append(draft)
    draft_registry = build_direction_registry(draft_journal.nodes, lower_is_better=False)
    drafted = direction_for_node(draft_registry, "draft")["last_brain_attempt"]

    assert minimized["score_delta"] == pytest.approx(0.05)
    assert minimized["outcome"] == "improved"
    assert drafted["baseline_score"] is None
    assert drafted["score_delta"] is None
    assert drafted["outcome"] == "new_result"


def test_history_builder_orders_attempts_and_limits_tool_results_to_most_recent():
    journal = Journal()
    parent = make_node("parent", LIGHTGBM_CODE, 0.80)
    journal.append(parent)
    previous = parent
    for index, score in enumerate((0.81, 0.79, 0.83), start=1):
        child = make_node(
            f"child-{index}",
            LIGHTGBM_CODE.replace("LGBMClassifier()", f"LGBMClassifier(max_depth={index + 2})"),
            score,
            parents=[previous],
            proposal=brain_decision(
                "improve_direction",
                parent_key="D01",
                optimization_plan=f"attempt-{index}",
            ),
        )
        journal.append(child)
        previous = child

    registry = build_direction_registry(journal.nodes, lower_is_better=False)
    history = build_search_brain_attempt_history(
        journal.nodes,
        registry=registry,
        lower_is_better=False,
    )
    direction = direction_for_node(registry, "parent")
    recent = SearchBrainToolbox(journal, False, registry).inspect_direction_history(
        direction["direction_key"],
        limit=2,
    )

    assert [attempt["generated_node_id"] for attempt in history] == [
        "child-1",
        "child-2",
        "child-3",
    ]
    assert [attempt["generated_node_id"] for attempt in recent["attempts"]] == [
        "child-3",
        "child-2",
    ]
    assert direction["last_brain_attempt"]["generated_node_id"] == "child-3"


def test_toolbox_rejects_unknown_tools_and_direction_keys():
    journal = Journal([make_node("parent", LIGHTGBM_CODE, 0.80)])
    toolbox = SearchBrainToolbox(journal, False)

    with pytest.raises(ValueError, match="unknown direction key"):
        toolbox.inspect_direction_history("D99")
    with pytest.raises(ValueError, match="unsupported Search Brain tool"):
        toolbox.call("delete_history", {})

    history = toolbox.inspect_direction_history("D01")
    assert "code" not in history
    assert all("code" not in attempt for attempt in history["attempts"])


def test_v11_evidence_summary_reports_frontier_hits_and_operation_calibration():
    journal = Journal()
    parent = make_node("parent", LIGHTGBM_CODE, 0.80)
    improved = make_node(
        "improved",
        LIGHTGBM_CODE,
        0.82,
        parents=[parent],
        proposal=brain_decision("improve_direction", parent_key="D01"),
        operators=["improve"],
        exec_time=20,
    )
    regressed = make_node(
        "regressed",
        LIGHTGBM_CODE,
        0.81,
        parents=[improved],
        proposal=brain_decision("improve_direction", parent_key="D01"),
        operators=["improve"],
        exec_time=30,
    )
    crossed = make_node(
        "crossed",
        HYBRID_CODE,
        0.84,
        parents=[regressed],
        proposal=brain_decision(
            "crossover",
            mode="component_transfer",
            parent_key="D01",
            donor_keys=["D02"],
        ),
        operators=["crossover"],
        exec_time=40,
    )
    for node in (parent, improved, regressed, crossed):
        journal.append(node)

    registry = build_direction_registry(journal.nodes, lower_is_better=False)
    evidence = search_brain_history_module.build_search_brain_evidence_summary(
        journal.nodes,
        registry=registry,
        lower_is_better=False,
    )

    assert evidence["attempt_count"] == 3
    assert evidence["valid_rate"] == pytest.approx(1.0)
    assert evidence["improve_rate"] == pytest.approx(2 / 3)
    assert evidence["frontier_hit_rate"] == pytest.approx(2 / 3)
    assert evidence["consecutive_non_frontier_attempts"] == 0
    assert evidence["by_operation"]["improve_direction"] == {
        "attempts": 2,
        "valid_rate": pytest.approx(1.0),
        "improve_rate": pytest.approx(0.5),
        "frontier_hit_rate": pytest.approx(0.5),
        "median_score_delta": pytest.approx(0.005),
        "median_runtime_seconds": pytest.approx(25.0),
    }
    assert evidence["by_operation"]["crossover"]["frontier_hit_rate"] == pytest.approx(1.0)


def test_registry_attributes_generation_before_auxiliary_memory_and_analysis():
    failed = make_node("failed", LIGHTGBM_CODE, None, is_buggy=True, operators=["draft", "analysis"])
    repaired = make_node(
        "repaired", LIGHTGBM_CODE, 0.82, parents=[failed],
        operators=["debug", "analysis", "rich_memory_summary"],
    )
    improved = make_node(
        "improved", LIGHTGBM_CODE, 0.83, parents=[repaired],
        operators=["debug", "improve", "portfolio_search_brain", "rich_memory_summary"],
    )
    registry = build_direction_registry([failed, repaired, improved], lower_is_better=False)
    direction = direction_for_node(registry, "failed")

    assert registry["node_index"]["repaired"]["operator"] == "debug"
    assert registry["node_index"]["improved"]["operator"] == "improve"
    assert direction["debug_count"] == 1
    assert direction["debug_recovery_rate"] == 1.0


def test_history_and_registry_do_not_treat_success_as_failure_evidence():
    successful = make_node(
        "successful", LIGHTGBM_CODE, 0.82,
        proposal=brain_decision("new_direction"), operators=["draft"],
    )
    successful.metric.info = {
        "status": "success", "status_code": 200,
        "error_signature": "timeout",  # Stale metadata must not override the evaluated result.
        "raw_run_log": "[HB] avoid no_change_timeout bug [HB]",
    }
    registry = build_direction_registry([successful], lower_is_better=False)
    history = build_search_brain_attempt_history([successful], registry=registry, lower_is_better=False)

    assert registry["node_index"]["successful"]["error_signature"] is None
    assert direction_for_node(registry, "successful")["error_counts"] == {}
    assert history[0]["failure_signatures"] == []


def test_history_retains_initial_abandon_without_any_debug_child():
    failed = make_node(
        "initial", LIGHTGBM_CODE, None, is_buggy=True,
        proposal=brain_decision("new_direction"), operators=["draft", "analysis"],
    )
    failed.metric.info = {
        "status": "failed", "raw_run_log": "NameError: name 'labels' is not defined",
        "debug_gate": {"action": "abandon", "reason": "same_error", "signature": "name_error"},
    }
    registry = build_direction_registry([failed], lower_is_better=False)
    history = build_search_brain_attempt_history([failed], registry=registry, lower_is_better=False)
    attempt = history[0]

    assert attempt["debug_attempts"] == 0
    assert attempt["failure_signatures"] == ["name_error"]
    assert attempt["debug_gate_decisions"] == [{
        "node_id": "initial", "mode": "legacy", "action": "abandon",
        "proposed_action": "abandon", "actual_action": "abandon",
        "reason": "same_error", "signature": "name_error",
    }]
    assert direction_for_node(registry, "initial")["last_brain_attempt"]["debug_gate_decisions"] == attempt["debug_gate_decisions"]


def test_history_collects_new_gate_events_and_terminal_result_without_duplicate_legacy():
    failed = make_node(
        "initial", LIGHTGBM_CODE, None, is_buggy=True,
        proposal=brain_decision("new_direction"), operators=["draft"],
    )
    failed.metric.info = {
        "status": "failed", "raw_run_log": "NameError: name 'labels' is not defined",
        "debug_gate_events": [{
            "event_id": "initial:0", "mode": "enforce", "proposed_action": "debug",
            "actual_action": "debug", "reason": "allow_repair", "signature": "name_error",
            "raw_run_log": "large private run log" * 1000,
        }],
    }
    failed.metric.info["debug_gate"] = dict(failed.metric.info["debug_gate_events"][0])
    repaired = make_node(
        "repaired", LIGHTGBM_CODE, 0.82, parents=[failed],
        operators=["debug", "analysis", "rich_memory_summary"],
    )
    repaired.metric.info = {"status": "success", "debug_gate_events": [{
        "event_id": "initial:1", "mode": "enforce", "event": "cycle_end",
        "proposed_action": "complete", "actual_action": "complete", "reason": "recovered",
        "terminal": "success", "repair_attempts": 1, "total_exec_time_seconds": 20,
    }]}
    registry = build_direction_registry([failed, repaired], lower_is_better=False)
    history = build_search_brain_attempt_history([failed, repaired], registry=registry, lower_is_better=False)
    events = history[0]["debug_gate_decisions"]

    assert len(events) == 2
    assert [event["node_id"] for event in events] == ["initial", "repaired"]
    assert events[0]["mode"] == "enforce"
    assert events[0]["proposed_action"] == "debug"
    assert events[0]["actual_action"] == "debug"
    assert events[-1]["terminal"] == "success"
    assert history[0]["failure_signatures"] == ["name_error"]
    assert all("raw_run_log" not in event for event in events)


def test_history_does_not_extend_debug_chain_through_a_later_improve():
    initial = make_node(
        "initial", LIGHTGBM_CODE, None, is_buggy=True,
        proposal=brain_decision("new_direction"), operators=["draft"],
    )
    repaired = make_node("repaired", LIGHTGBM_CODE, 0.80, parents=[initial], operators=["debug"])
    unrelated = make_node(
        "unrelated", LIGHTGBM_CODE, 0.90, parents=[repaired],
        operators=["debug", "improve", "analysis"],
    )
    registry = build_direction_registry([initial, repaired, unrelated], lower_is_better=False)
    history = build_search_brain_attempt_history([initial, repaired, unrelated], registry=registry, lower_is_better=False)

    assert history[0]["result_node_id"] == "repaired"
    assert history[0]["debug_attempts"] == 1


def test_compact_history_bounds_new_failure_and_gate_metadata():
    attempt = {
        "optimization_plan": "plan " * 1000,
        "failure_signatures": [f"error_{index}" for index in range(20)],
        "debug_gate_decisions": [
            {"event_id": f"root:{index}", "node_id": f"n-{index}", "reason": "r" * 2000, "raw_run_log": "x" * 100_000}
            for index in range(20)
        ],
    }
    compact = search_brain_history_module.compact_search_brain_attempt(attempt)

    assert len(compact["failure_signatures"]) <= 5
    assert len(compact["debug_gate_decisions"]) <= 3
    assert compact["debug_gate_decisions"][-1]["node_id"] == "n-19"
    assert "event_id" not in compact["debug_gate_decisions"][-1]
    assert len(compact["debug_gate_decisions"][-1]["reason"]) <= 300
    assert all("raw_run_log" not in event for event in compact["debug_gate_decisions"])


def test_history_preserves_distinct_event_ids_even_when_the_decision_repeats():
    failed = make_node(
        "initial", LIGHTGBM_CODE, None, is_buggy=True,
        proposal=brain_decision("new_direction"), operators=["draft"],
    )
    repeated = {"mode": "enforce", "proposed_action": "debug", "actual_action": "debug", "reason": "retry"}
    failed.metric.info = {
        "status": "failed", "debug_gate_events": [
            dict(repeated, event_id="initial:0"), dict(repeated, event_id="initial:1"),
        ],
        "debug_gate": repeated,
    }
    registry = build_direction_registry([failed], lower_is_better=False)
    history = build_search_brain_attempt_history([failed], registry=registry, lower_is_better=False)

    assert len(history[0]["debug_gate_decisions"]) == 2
    assert all("event_id" not in event for event in history[0]["debug_gate_decisions"])
    assert [event["event_id"] for event in failed.metric.info["debug_gate_events"]] == ["initial:0", "initial:1"]


def test_history_and_registry_reparse_semantic_failure_instead_of_stale_signature():
    failed = make_node(
        "initial", LIGHTGBM_CODE, None, is_buggy=True,
        proposal=brain_decision("new_direction"), operators=["draft"],
    )
    failed.metric.info = {
        "status": "code_execution_error", "status_code": 200,
        "error_signature": "timeout",
        "raw_run_log": "[HB] avoid no_change_timeout bug [HB]\nNameError: name 'labels' is not defined",
    }
    registry = build_direction_registry([failed], lower_is_better=False)
    history = build_search_brain_attempt_history([failed], registry=registry, lower_is_better=False)

    assert history[0]["failure_signatures"] == ["name_error"]
    assert registry["node_index"]["initial"]["error_signature"] == "name_error"
    assert direction_for_node(registry, "initial")["timeout_rate"] == 0.0


@pytest.mark.parametrize("mode", ["repair", "disabled", "enforce"])
def test_cold_start_repair_terminal_is_visible_without_inventing_brain_advice(mode):
    failed = make_node("initial", LIGHTGBM_CODE, None, is_buggy=True, operators=["draft"])
    repaired = make_node(
        "repaired", LIGHTGBM_CODE, 0.82, parents=[failed],
        operators=["debug", "analysis", "rich_memory_summary"],
    )
    terminal = {
        "event_id": "initial:1", "node_id": "repaired", "root_node_id": "initial",
        "event": "terminal", "mode": mode, "outcome": "recovered", "recovered": True,
        "repair_attempts": 1, "total_exec_time_seconds": 20,
    }
    repaired.metric.info = {
        "status": "success", "debug_gate_events": [terminal],
        "debug_gate": {"action": "debug", "reason": "older_decision"},
    }
    registry = build_direction_registry([failed, repaired], lower_is_better=False)
    direction = direction_for_node(registry, "initial")
    recent = next(item for item in direction["recent_attempts"] if item["node_id"] == "repaired")

    assert direction["brain_attempt_count"] == 0
    assert direction["last_brain_attempt"] is None
    assert recent["operator"] == "debug"
    assert recent["latest_debug_gate"] == {key: value for key, value in terminal.items() if key != "event_id"}
    assert search_brain_history_module.compact_search_brain_attempt({
        "debug_gate_decisions": [terminal],
    })["debug_gate_decisions"][0]["recovered"] is True


def model_views(journal):
    registry = build_direction_registry(journal.nodes, lower_is_better=False)
    return {
        "registry": registry,
        "rendered": render_direction_registry(registry, max_chars=30_000, max_code_chars_per_direction=0),
        "history": SearchBrainToolbox(journal, False, registry).inspect_direction_history("D01"),
    }


@pytest.mark.parametrize("with_proposal", [False, True])
def test_shadow_gate_does_not_change_model_visible_cards_or_history(with_proposal):
    failed = make_node(
        "initial", LIGHTGBM_CODE, None, is_buggy=True, operators=["draft"],
        proposal=brain_decision("new_direction") if with_proposal else None,
    )
    failed.metric.info = {"status": "failed", "raw_run_log": "NameError: labels"}
    journal = Journal([failed])
    without_gate = model_views(journal)
    shadow_events = [{
        "event_id": "initial:0", "event": "decision", "mode": "shadow",
        "proposed_action": "abandon", "actual_action": "debug", "reason": "same_error",
    }, {
        "event_id": "initial:1", "event": "terminal", "mode": "shadow",
        "outcome": "depth_limit", "recovered": False, "repair_attempts": 0,
    }]
    failed.metric.info.update(debug_gate_events=shadow_events, debug_gate=shadow_events[0])

    assert model_views(journal) == without_gate
    assert failed.metric.info["debug_gate_events"] == shadow_events
    assert failed.metric.info["debug_gate"]["proposed_action"] == "abandon"
    assert search_brain_history_module.compact_search_brain_attempt({
        "debug_gate_decisions": shadow_events,
    })["debug_gate_decisions"] == []


@pytest.mark.parametrize("with_proposal", [False, True])
def test_shadow_observation_does_not_change_independent_repair_feedback(with_proposal):
    failed = make_node(
        "initial", LIGHTGBM_CODE, None, is_buggy=True, operators=["draft"],
        proposal=brain_decision("new_direction") if with_proposal else None,
    )
    terminal = {
        "event_id": "initial:0", "event": "terminal", "mode": "repair",
        "outcome": "generation_interrupted", "recovered": False, "repair_attempts": 0,
        "total_exec_time_seconds": 10,
    }
    failed.metric.info = {"status": "failed", "debug_gate_events": [terminal]}
    journal = Journal([failed])
    repair_only = model_views(journal)
    shadow = {
        "event_id": "initial:0", "event": "decision", "mode": "shadow",
        "proposed_action": "abandon", "actual_action": "debug", "reason": "same_error",
    }
    observed_terminal = dict(terminal, event_id="initial:1")
    failed.metric.info.update(debug_gate_events=[shadow, observed_terminal], debug_gate=shadow)

    assert model_views(journal) == repair_only
    assert failed.metric.info["debug_gate_events"][0]["mode"] == "shadow"
    assert failed.metric.info["debug_gate_events"][-1]["event_id"] == "initial:1"
