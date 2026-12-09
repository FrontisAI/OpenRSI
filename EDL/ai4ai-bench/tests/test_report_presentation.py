"""Presentation changes preserve scientific content and the complete archive."""
from copy import deepcopy
import json

import pytest

from rsi import history_library as library
from rsi.report_presentation import decision_report
from test_scientific_history import scientific_node, report
from test_search import bare_controller, ALL_TASKS


def rich_report():
    value = report(scientific_node())
    value["evidence"]["citations"] = ["details/native.log:42 — a complete observation"]
    value["failures"] = [{"attempt_id": 1, "problem": "wrong shape", "recovered": True,
                          "targeted_result": "two-layer test transcript", "details": "details/attempts/attempt-001/"}]
    value["runtime"] = {
        "observations": {"reported_adapter_sha256": "x" * 64, "wall_clock_stop": False},
        "actual_parameters": {"controller_environment": {"RSI_OUTPUT_ROOT": "/out/work", "RSI_RUNTIME_ACTIVE": "1", "MAX_STEPS": "512"},
                              "method_environment": {"LORA_R": "128", "DRIFT_LAMBDA": "0.02"}},
        "phase_seconds": {"training": 1080}, "completed_units": 158,
    }
    value["result"]["auxiliary"] = [{"seed": 42, "metrics": {
        "correct": 56, "length_clipped": 17, "direction": "maximize",
        "artifact": {"path": "/out/checkpoints/checkpoint-158", "weight_sha256": "y" * 64,
                     "adapter": {"r": 128}, "kind": "peft_adapter"},
        "gpu": {"devices": [{"name": "L20X"}]},
        "gpu_telemetry": {"gpu_uuid": "device", "source": "monitor", "sample_count": 402, "peak_memory_used_mib": 4715},
        "contract": {"forget_projection_sha256": "z" * 64, "forget_rows": 400},
        "future_scientific_diagnostic": {"false": False, "zero": 0, "observations": list(range(40))},
    }}]
    return value


def test_projection_is_pure_idempotent_and_keeps_scientific_prose():
    full = rich_report()
    original = deepcopy(full)
    result = decision_report(full)
    assert full == original
    assert decision_report(result) == result
    for field in ("lessons", "limitations", "parent_ids", "operation"):
        assert result.get(field) == original.get(field)
    assert result["method"]["summary"] == original["method"]["summary"]
    assert result["intent_ref"] == "details/intent.json"
    assert not {"implementation_executed", "plan_alignment", "intent"} & result.keys()
    for field in ("score", "repeats", "variance", "variance_status", "delta_vs_parents", "delta_vs_baseline"):
        assert result["results"][0].get(field) == original["result"].get(field)
    assert result["results"][0]["protocol_valid"] == original["result"]["valid"]


def test_only_known_identity_fields_are_removed():
    result = decision_report(rich_report())
    assert "evidence" not in result
    assert "targeted_result" not in result["failures"][0]
    assert result["failures"][0]["problem"] == "wrong shape"
    assert result["failures"][0]["recovered"] is True
    training = result["results"][0]["training"]
    assert training["observations"] == {"wall_clock_stop": False}
    assert training["actual_parameters"]["controller_environment"] == {"MAX_STEPS": "512"}
    assert training["actual_parameters"]["method_environment"] == {"LORA_R": "128", "DRIFT_LAMBDA": "0.02"}
    metrics = result["results"][0]["auxiliary"][0]["metrics"]
    assert "gpu" not in metrics and "direction" not in metrics
    assert metrics["artifact"] == {"adapter": {"r": 128}, "kind": "peft_adapter"}
    assert metrics["gpu_telemetry"] == {"peak_memory_used_mib": 4715}
    assert metrics["contract"] == {"forget_rows": 400}
    assert metrics["correct"] == 56 and metrics["length_clipped"] == 17
    assert metrics["future_scientific_diagnostic"]["observations"] == list(range(40))


def test_projection_keeps_meta_statistics_identical():
    full = rich_report()
    kwargs = dict(direction="max", wall_clock=1200, remaining=300)
    assert library.build_meta([full], **kwargs) == library.build_meta([decision_report(full)], **kwargs)


def test_unknown_fields_and_non_path_artifact_labels_survive():
    full = rich_report()
    full["result"]["auxiliary"] = {"artifact": "new scientific representation", "custom": "x" * 3000}
    assert decision_report(full)["results"][0]["auxiliary"] == full["result"]["auxiliary"]


def test_no_empty_placeholders_are_created():
    full = rich_report()
    full["runtime"]["observations"] = {"reported_adapter_sha256": "x" * 64}
    full["result"]["auxiliary"] = {"artifact": {"path": "/out/checkpoint"}, "contract": {"forget_projection_sha256": "x"},
                                 "gpu_telemetry": {"gpu_uuid": "device"}}
    out = decision_report(full)
    assert "observations" not in out["results"][0]["training"]
    assert "auxiliary" not in out["results"][0]


@pytest.mark.parametrize("task", ALL_TASKS)
def test_all_task_diagnostics_survive(task):
    full = rich_report()
    full["result"]["metric"] = task
    diagnostics = {"section_scores": {"Safety": 73.5}, "mean_clip_alignment": 0.1,
                   "mean_pairwise_clip_distance": 0.05, "clip_rate": 0.06,
                   "candidate": {"forget_answer_nll": 1.0, "retain_answer_nll": 1.0},
                   "nll": 45.05, "actual_global_sparsity": 0.7}
    full["result"]["auxiliary"] = [{"metrics": diagnostics}]
    assert decision_report(full)["results"][0]["auxiliary"][0]["metrics"] == diagnostics


def test_publisher_retains_full_report_and_resolvable_detail_index(tmp_path):
    c = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    node = scientific_node()
    node["implementation_review"]["evidence"] = ["source/algorithm.py:4 — actual method"]
    state = {"nodes": [node], "elapsed_seconds": 10}
    reports = library.publish_history(c, state)
    p = c.run_root / "history/nodes/node-001"
    full = json.loads((p / "details/full-report.json").read_text())
    assert full["evidence"]["citations"]
    assert reports == [decision_report(full)]
    assert json.loads((p / "report.json").read_text()) == reports[0]
    assert [json.loads(l) for l in (c.run_root / "history/experience_cards.jsonl").read_text().splitlines()] == reports
    index = json.loads((p / "details/index.json").read_text())["full_report"]
    assert (p / "details" / index["path"]).is_file()
    assert (p / "details" / index["paths_relative_to"]).resolve() == p.resolve()


def test_old_search_policy_cannot_be_resumed():
    from rsi.search import SearchController
    with pytest.raises(RuntimeError, match="v6.9.6 requires a new run"):
        SearchController.validate_search_policy_identity({"baseline": {"metric": 1}, "search_policy_version": "6.9.5"})
