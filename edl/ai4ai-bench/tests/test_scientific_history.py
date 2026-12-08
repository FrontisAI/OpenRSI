"""Scientific memory and phase continuity; fixtures never claim GPU results."""
import json
import argparse

import pytest

from rsi import history_library as library
from rsi.cc_planning import planning_prompt
from scripts.method_design_runner import TimeAwareAgentSpec
from scripts.research_stage_hook import check_tool
from test_search import bare_controller, ALL_TASKS


def scientific_node(score=5.6):
    return {
        "node_id": 1, "mode": "improve", "parent_ids": [0],
        "status": "complete", "archive_ready": True, "valid": True,
        "technical_valid": True, "metric": score,
        "action_plan": {"research_question": "Does a robust estimator help?",
                        "mechanism_hypothesis": "Reduce outlier influence."},
        "evaluation": {"runs": [{"metric": score, "valid": True, "seed": 4,
                                   "payload": {"mean_clip_alignment": 0.3}}]},
        "implementation_review": library.normalize_scientific_review({
            "method": {"family": "robust_estimator", "summary": "Uses clipped per-prompt advantages.",
                       "tags": ["robust_statistics"]},
            "implementation_executed": True, "plan_alignment": "partial",
            "limitations": ["Proposed adaptive threshold was not tested."],
            "baseline_equivalent": False, "lessons": [], "evidence": ["source/algorithm.py:4"]}),
    }


def report(node, direction="max"):
    baseline = {"metric": 5.4, "valid": True}
    return library.build_report(node, task="ddpo_sd15_aesthetic", metric="aesthetic",
                                direction=direction, parents={0: baseline}, baseline=baseline)


def test_report_preserves_original_untested_intent_and_measured_outcome():
    result = report(scientific_node())
    assert "Reduce outlier influence" in result["intent"]
    assert result["method"]["summary"] == "Uses clipped per-prompt advantages."
    assert result["limitations"] == ["Proposed adaptive threshold was not tested."]
    assert result["result"]["valid"] is True
    assert result["result"]["variance"] is None
    assert result["result"]["variance_status"] == "not_estimated"
    assert result["result"]["auxiliary"][0]["metrics"]["mean_clip_alignment"] == 0.3
    assert not {"fitness", "version", "manifest", "mechanism", "actual_summary"}.intersection(result)


def test_unknown_is_not_false_and_zero_score_is_not_missing():
    node = scientific_node(0)
    node["implementation_review"] = {}
    result = report(node)
    assert result["implementation_executed"] is None
    assert result["result"]["valid"] is True and result["result"]["score"] == 0
    assert "family" not in result.get("method", {})


def test_descriptive_sentence_is_not_split_into_characters():
    payload = {"method": {"family": "robust", "summary": "Uses a robust estimator.",
                           "tags": "winsorization"},
               "implementation_executed": None, "limitations": "Mechanism is unproven."}
    normalized = library.normalize_scientific_review(payload)
    assert normalized["implementation"]["method_tags"] == ["winsorization"]
    assert normalized["limitations"] == ["Mechanism is unproven."]
    payload["method"].pop("family")
    assert "name" not in library.normalize_scientific_review(payload)["family"]


def test_report_accepts_unambiguous_boolean_strings_from_real_cc_output():
    payload = {"method": {"family": "robust", "summary": "Uses a robust estimator."},
               "implementation_executed": "true", "baseline_equivalent": "false"}
    result = library.normalize_scientific_review(payload)
    assert result["implementation_executed"] is True
    assert result["family"]["baseline_equivalent"] is False
    payload["implementation_executed"] = "unknown"
    assert library.normalize_scientific_review(payload)["implementation_executed"] is None
    payload["implementation_executed"] = 1
    with pytest.raises(ValueError):
        library.normalize_scientific_review(payload)


def test_research_failure_prefers_root_and_targeted_result_over_wrappers():
    failure = {"attempt_id": 1, "failure_stage": "training", "error_type": "training_failed",
               "errors": ["outer wrapper traceback"], "recovered": True,
               "exception_source": {"log": "native", "exception": "TypeError: expected Tensor, got float"},
               "repair_report": {"passed": True, "observed_before": "tensor type mismatch",
                                 "observed_after": "The targeted tensor construction test passes."}}
    result = library.research_failure(failure)
    assert result["problem"] == failure["exception_source"]["exception"]
    assert result["targeted_result"] == failure["repair_report"]["observed_after"]
    assert "errors" not in result and "exception_source" not in result


def test_citations_resolve_inside_public_archive():
    assert library.archive_citation("/review-evidence/source/x.py:5 fact") == "source/x.py:5 fact"
    assert library.archive_citation("attempts/attempt-000/runtime.json:3 fact") == "details/attempts/attempt-000/runtime.json:3 fact"
    assert library.archive_citation("/review-evidence/references/parent-002/source/x.py:7 fact") == "../node-002/source/x.py:7 fact"
    assert library.archive_citation("/review-evidence/proxy-evaluation.json:3 score") == "details/evaluation.json:3 score"
    assert library.archive_citation("/workspace/x.py:8 branch") == "source/x.py:8 branch"
    assert library.archive_citation("attempts/attempt-002/proxy-evaluation.json:3 score") == "details/attempts/attempt-002/evaluation.json:3 score"
    assert library.archive_citation("attempts/attempt-002/proxy.json:3 score") == "details/attempts/attempt-002/evaluation.json:3 score"


@pytest.mark.parametrize("direction,expected", [("max", 0.2), ("min", -0.2)])
def test_direction_aligned_delta(direction, expected):
    assert report(scientific_node(), direction)["result"]["delta_vs_baseline"] == pytest.approx(expected)


def test_repeat_variance_and_original_repeats_are_preserved():
    node = scientific_node()
    node["evaluation"]["runs"] = [{"metric": m, "valid": True} for m in (5.5, 5.6, 5.7)]
    result = report(node)["result"]
    assert result["repeats"] == [5.5, 5.6, 5.7]
    assert result["variance"] is not None and result["variance"] > 0


def test_meta_groups_actual_families_and_keeps_wall_clock_separate():
    one = report(scientific_node())
    two = dict(one, node_id=2, operation="crossover")
    one["runtime"] = {"phase_seconds": {"agent": 100}}
    two["runtime"] = {"phase_seconds": {"agent": 100}}
    baseline = report(dict(scientific_node(), node_id=0))
    meta = library.build_meta([baseline, one, two], direction="max", wall_clock=110, remaining=500)
    assert meta["global"]["nodes"] == 2
    assert meta["global"]["phase_seconds"]["agent"] == 200
    assert meta["budget"]["wall_clock_seconds"] == 110
    assert meta["methods"]["robust_estimator"]["node_ids"] == [1, 2]
    assert meta["operations"]["crossover"]["nodes"] == 1


def test_meta_keeps_baseline_as_best_and_only_uses_primary_parent_gain():
    root = report(dict(scientific_node(5.8), node_id=0))
    candidate = report(scientific_node(5.6))
    candidate["operation"] = "crossover"
    candidate["parent_ids"] = [0, 2]
    candidate["result"]["delta_vs_parents"] = {"0": -0.2, "2": 0.8}
    meta = library.build_meta([root, candidate], direction="max", wall_clock=10, remaining=20)
    assert meta["global"]["best_node"] == 0
    assert meta["global"]["nodes"] == 1
    assert meta["global"]["mean_parent_delta"] == -0.2
    assert meta["global"]["parent_improvements"] == 0
    candidate["operation"] = "new_direction"
    meta = library.build_meta([root, candidate], direction="max", wall_clock=10, remaining=20)
    assert "mean_parent_delta" not in meta["operations"]["new_direction"]
    assert "mean_baseline_delta" in meta["operations"]["new_direction"]


def test_meta_does_not_confuse_implementation_with_valid_scoring():
    candidate = report(scientific_node())
    candidate["result"].update(valid=False, score=None)
    meta = library.build_meta([candidate], direction="max", wall_clock=10, remaining=20)
    assert "implemented" not in meta["global"]
    assert meta["global"]["scored"] == 0
    assert "best_node" not in meta["global"]


def test_phase_costs_use_attempts_when_not_summarized_and_do_not_double_count():
    node = scientific_node()
    node["phases"] = {"agent": {"elapsed_seconds": 80}}
    node["attempts"] = [
        {"phases": {"training": {"elapsed_seconds": 30}}},
        {"phases": {"agent": {"elapsed_seconds": 20}, "training": {"elapsed_seconds": 100},
                    "evaluation": {"elapsed_seconds": 10}}},
    ]
    result = report(node)
    assert result["runtime"]["phase_seconds"] == {"agent": 80, "training": 130, "evaluation": 10}


def test_archive_one_node_one_report_immutable_and_no_sessions(tmp_path):
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    node = scientific_node()
    state = {"baseline": {"status": "complete", "metric": 5.4, "valid": True},
             "nodes": [node], "elapsed_seconds": 10}
    reports = library.publish_history(controller, state)
    history = controller.run_root / "history"
    assert set(p.name for p in history.iterdir()) == {"nodes", "experience_cards.jsonl", "failure.json", "meta.json", "scientific_capabilities.json"}
    assert [json.loads(s) for s in (history / "experience_cards.jsonl").read_text().splitlines()] == reports
    package = history / "nodes/node-001"
    assert set(p.name for p in package.iterdir()) == {"report.json", "source", "details"}
    assert json.loads((package / "report.json").read_text()) == reports[1]
    original = (package / "report.json").read_bytes()
    node["metric"] = 99  # mutable controller audit cannot silently rewrite a finished experiment
    library.publish_history(controller, state)
    assert (package / "report.json").read_bytes() == original
    assert not any(p.name in {"claude-home", "session.json", "state.json"} for p in history.rglob("*"))
    assert not (package / "details/controller-record.json").exists()
    baseline_details = history / "nodes/node-000/details"
    assert not (baseline_details / "intent/research-plan.json").exists()
    assert not (baseline_details / "intent/proposal.json").exists()
    assert not (baseline_details / "review.json").exists()


def test_partial_nodes_are_not_published(tmp_path):
    controller = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    node = scientific_node()
    node["archive_ready"] = False
    reports = library.publish_history(controller, {"nodes": [node]})
    assert reports == []


@pytest.mark.parametrize("task", ALL_TASKS)
def test_review_prompt_is_from_zero_score_aware_without_old_contract(task):
    text = library.scientific_review_prompt(task, 1, 1000)
    assert "official proxy" in text
    assert "system-owned scores" in text
    assert "staging_dir" not in text and "changed_components" not in text
    assert "actual mechanism label" in text and "untested" in text
    assert "read" in text.lower() and "do not edit code" in text


def test_planning_is_file_based_not_inline_card_dump():
    initial = {"task": "ddpo", "metric": "aesthetic", "direction": "higher is better",
               "target_deadline_unix": 900, "hard_deadline_unix": 1000,
               "total_remaining_seconds": 9000, "gpu": "0", "timing": {},
               "portfolio_request": {"min_plan_count": 1, "max_plan_count": 2},
               "directions": ["SHOULD_NOT_DUMP_HISTORY"], "task_description": "Scientific goal."}
    text = planning_prompt(initial, joint_drafts=False)
    assert "SHOULD_NOT_DUMP_HISTORY" not in text
    for name in ("meta.json", "failure.json", "experience_cards.jsonl"):
        assert "/history/" + name in text
    assert "Scientific goal." in text
    assert "not a compact index" in text


def test_stage_tools_cannot_write_or_escape_readonly_roots():
    roots = ["/history", "/review-evidence"]
    assert check_tool({"tool_name": "Read", "tool_input": {"file_path": "/history/meta.json"}}, roots) is None
    assert check_tool({"tool_name": "Bash", "tool_input": {}}, roots)
    assert check_tool({"tool_name": "Read", "tool_input": {"file_path": "/etc/passwd"}}, roots)
    assert check_tool({"tool_name": "Glob", "tool_input": {"path": "/history", "pattern": "../*"}}, roots)


class FakeClaude:
    def new_session_id(self): return "child-uuid"
    def run_command(self, *args, **kwargs): return "claude --bare -p fresh"
    def resume_command(self, session_id, model, output, prompt):
        return f"claude --bare --resume {session_id} -p design"


def test_single_plan_resumes_and_parallel_plans_fork_independent_sessions():
    parent = {"session_id": "planning-uuid", "home": "/private/session", "fork": False}
    spec = TimeAwareAgentSpec(FakeClaude(), workspace_prep=True, research_session=parent)
    assert spec.new_session_id() == "planning-uuid"
    assert "--resume planning-uuid" in spec.run_command("instruction", "model", session_id=spec.new_session_id())
    assert "--fork-session" not in spec.run_command("instruction", "model", session_id=spec.new_session_id())
    spec = TimeAwareAgentSpec(FakeClaude(), workspace_prep=True, research_session=dict(parent, fork=True))
    assert spec.new_session_id() == "child-uuid"
    text = spec.run_command("instruction", "model", session_id=spec.new_session_id())
    assert "--resume planning-uuid" in text and "--fork-session --session-id child-uuid" in text
    assert "--bare" not in text


def test_real_cli_uses_cc_credentials_without_legacy_rest_planner(tmp_path, monkeypatch):
    import rsi.search as search
    from rsi.tasks import get_task

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", action="append")
    search.add_common_args(parser)
    args = parser.parse_args([
        "--task", "ddpo_sd15_aesthetic", "--ai4ai-root", str(tmp_path),
        "--assets", str(tmp_path),
        "--run-root", str(tmp_path),
    ])
    monkeypatch.setattr(type(get_task(args.task[0])), "task_dir", lambda *a: tmp_path)
    monkeypatch.setattr(type(get_task(args.task[0])), "resolve_assets", lambda *a: tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-secret")
    monkeypatch.delenv("RSI_PLANNER_MODEL", raising=False)
    monkeypatch.delenv("RSI_PLANNER_BASE_URL", raising=False)

    calls = []
    monkeypatch.setattr(search, "run_one_task", lambda ns, name: calls.append(name))
    assert search.run_selected(args) == 0
    assert calls == ["ddpo_sd15_aesthetic"]
