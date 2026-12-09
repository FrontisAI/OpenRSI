"""Decision reports preserve scientific facts without default raw-log dumps."""
from copy import deepcopy
import json

import pytest

from rsi.experience import build_experience_card
from rsi.node_reports import node_report, safe_detail
from rsi.oec.history import build_history
from test_search import ALL_TASKS, bare_controller


def sample():
    return {
        "node_id": 1, "status": "complete", "valid": True, "metric": 5.6,
        "mode": "improve", "parent_ids": [0],
        "proposal": {"hypothesis": "a concrete hypothesis", "mechanism": "full proposal mechanism"},
        "implementation_executed": True,
        "implementation_review": {
            "review_status": "complete", "implementation_executed": True,
            "plan_alignment": "partial", "family": {"name": "actual_family"},
            "implementation": {"summary": "The intervention ran, but one update was rejected.",
                               "method_tags": ["actual_tag"]},
            "evidence": ["long source citations" * 200],
        },
        "evaluation": {"metric_variance": 0.01, "runs": [
            {"index": 0, "seed": 7, "metric": 5.5, "valid": True,
             "payload": {"clip_alignment": 0.3, "pairwise_image_distance": 0.4}},
            {"index": 1, "seed": 8, "metric": 5.7, "valid": True},
        ]},
        "runtime_receipt": {"completed_units": 999},
        "attempts": [{"attempt": 1, "runtime_receipt": {
            "completed_units": 2, "counters": {"optimizer_steps": 8},
            "metrics": {"peak_memory_mib": 0}, "unit_times": [10, 20],
            "process": {"method_environment": {"BATCH_SIZE": "1", "API_KEY": "private"},
                        "log_tail": "log deliberately absent from the default report"},
        }}],
    }


def test_report_is_a_non_mutating_projection_not_a_summary_model():
    owner = sample()
    saved = deepcopy(owner)
    card = build_experience_card(owner=owner, task="ddpo_sd15_aesthetic", direction="max", previous_cards=[])
    report = node_report(card, owner)
    assert owner == saved
    assert report["actual_summary"] == owner["implementation_review"]["implementation"]["summary"]
    assert report["hypothesis"] == owner["proposal"]["hypothesis"]
    assert report["evaluation_runs"][0]["seed"] == 7
    assert report["evaluation_runs"][0]["auxiliary_metrics"]["clip_alignment"] == 0.3
    assert report["evaluation_runs"][1]["metric"] == 5.7
    assert report["metric_variance"] == 0.01
    assert node_report(report) == report
    assert "long source citations" not in json.dumps(report)
    assert "log deliberately" not in json.dumps(report)
    assert "private" not in json.dumps(report)
    facts = report["execution_facts"]
    assert facts["completed_units"] == 2 and facts["counters"]["optimizer_steps"] == 8
    assert facts["injected_configuration"]["method_environment"] == {"BATCH_SIZE": "1"}
    assert "peak_memory_mib" not in facts


def test_selected_detail_redacts_inline_credentials_not_training_token_limits():
    value = safe_detail({"api_key": "secret", "MAX_NEW_TOKENS": 12288,
                         "log": "API_KEY=private\nAuthorization: Bearer private-jwt\nPASSWORD=private"})
    assert "api_key" not in value and "private" not in value["log"]
    assert value["MAX_NEW_TOKENS"] == 12288


def test_unknown_variance_and_long_qualified_summary_are_not_fabricated():
    owner = sample()
    owner["evaluation"] = {"runs": owner["evaluation"]["runs"][:1]}
    summary = "The planned change was not retained; evidence is incomplete. " * 200
    owner["implementation_review"]["implementation"]["summary"] = summary
    card = build_experience_card(owner=owner, direction="max", previous_cards=[])
    report = node_report(card, owner)
    assert report["actual_summary"] == summary
    assert report["metric_variance"] is None and report["metric_variance_status"] == "not_estimated_single_evaluation"


@pytest.mark.parametrize("task", ALL_TASKS)
def test_single_payload_auxiliary_metrics_remain_available(task):
    owner = sample()
    owner["evaluation"] = {"score": 5.6, "section_scores": {"Chat": 80.0},
                           "proxy_forget_progress": 0.7, "length_clipped": 3,
                           "artifact_description": {"hash": "huge identity " * 500},
                           "recomputed": {"actual_sparsity": 0.7},
                           "stdout": "unbounded logging"}
    report = node_report(build_experience_card(owner=owner, task=task, direction="max", previous_cards=[]), owner)
    assert report["evaluation_evidence"]["section_scores"] == {"Chat": 80.0}
    assert report["evaluation_evidence"]["proxy_forget_progress"] == 0.7
    assert "stdout" not in report["evaluation_evidence"]
    assert "artifact_description" not in report["evaluation_evidence"]
    assert report["evaluation_evidence"]["recomputed"]["actual_sparsity"] == 0.7


def test_raw_detail_does_not_pollute_history():
    owner = sample()
    owner["attempts"][0]["runtime_receipt"]["process"]["log_tail"] = "native diagnostic; " * 3000
    original = {"baseline": {"status": "complete", "valid": True, "metric": 5.4}, "nodes": [owner]}
    saved = deepcopy(original)
    history = build_history(original, "ddpo_sd15_aesthetic", "max")
    assert "native diagnostic" not in json.dumps(history)
    report = history["reports"]["1"]
    assert "native diagnostic" not in json.dumps(report)
    assert original == saved


def test_persisted_card_jsonl_and_node_query_share_core_fields(tmp_path):
    c = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    state = {"baseline": {"node_id": 0, "status": "complete", "valid": True, "metric": 5.4},
             "nodes": [sample()], "elapsed_seconds": 0}
    state["nodes"][0]["archive_ready"] = True
    c.rebuild_experience_artifacts(state)
    persisted = json.loads((c.run_root / "history/nodes/node-001/report.json").read_text())
    exported = [json.loads(row) for row in (c.run_root / "history/experience_cards.jsonl").read_text().splitlines()]
    assert exported[1] == persisted
    history = build_history(state, c.spec.name, c.spec.direction)
    queried = history["reports"]["1"]
    assert queried["score"] == persisted["results"][0]["score"]
    assert queried["actual_summary"] == persisted["method"]["summary"]
    assert queried["method_family"] == persisted["method"]["family"]


def test_crossover_comparisons_keep_primary_and_best_parent_distinct():
    owners = [{"node_id": 1, "metric": 6, "valid": True, "status": "complete", "parent_ids": [0]},
              {"node_id": 2, "metric": 7, "valid": True, "status": "complete", "parent_ids": [0]},
              {"node_id": 3, "metric": 6.5, "valid": True, "status": "complete", "parent_ids": [1, 2], "mode": "crossover"}]
    history = build_history({"baseline": {"metric": 5, "valid": True}, "nodes": owners}, "ddpo_sd15_aesthetic", "max")
    report = history["reports"]["3"]
    assert report["delta_vs_primary_source"] == 0.5
    assert report["delta_vs_best_parent"] == -0.5


def test_failed_node_roots_are_brief_but_full_trace_is_retrievable():
    owner = sample()
    owner["attempts"].insert(0, {"attempt": 0, "valid": False, "failure_stage": "training",
                               "errors": ["training failed"], "diagnostics": {"training": "Traceback\nValueError: wrong shape\n" + "detail " * 1000},
                               "repair_report": {"observed_before": "shape mismatch", "observed_after": "one import/load test passed", "passed": True}})
    history = build_history({"baseline": {}, "nodes": [owner]}, "ddpo_sd15_aesthetic", "max")
    failure = history["reports"]["1"]["failures"][0]
    assert failure["exception_source"]["exception"] == "ValueError: wrong shape"
    assert failure["targeted_test_report"]["observed_after"] == "one import/load test passed"
    assert "detail detail" not in json.dumps(failure)
    assert history["reports"]["1"]["details"] == "/history/nodes/node-001/details/"
