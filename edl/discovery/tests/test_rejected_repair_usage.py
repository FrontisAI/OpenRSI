import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/aira-evo/src"))
SPEC = importlib.util.spec_from_file_location(
    "rejected_repair_runner", ROOT / "third_party/aira-evo/examples/mle_bench/single_task_runner.py",
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def event(identity="root:root:0", *, accepted=False):
    return {
        "event_id": identity, "node_id": "root", "root_node_id": "root",
        "event": "preflight", "accepted": accepted,
        "repair_contract": {"model_call_count": 2, "retry_count": 1, "final_status": "invalid_candidate"},
        "usage": {"cost": 3.0, "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "latency": 7.0},
    }


def node(events):
    return SimpleNamespace(id="root", metric=SimpleNamespace(info={"debug_gate_events": events}))


def test_only_rejected_preflights_are_counted_and_event_ids_are_unique():
    rejected = event()
    accepted = event("accepted:0", accepted=True)
    terminal = {**event("terminal:0"), "event": "terminal"}
    usage = runner._sum_rejected_repair_usage([
        node([rejected, accepted, terminal]), node([dict(rejected)]),
    ])
    assert usage == {
        "event_count": 1, "model_call_count": 2,
        "cost": 3.0, "prompt_tokens": 100.0, "completion_tokens": 20.0,
        "total_tokens": 120.0, "latency": 7.0,
    }


def test_distinct_rejected_generations_with_identical_usage_are_not_collapsed():
    usage = runner._sum_rejected_repair_usage([node([event("first:0"), event("second:0")])])
    assert usage["event_count"] == 2
    assert usage["model_call_count"] == 4
    assert usage["total_tokens"] == 240


def test_final_totals_add_rejected_usage_once_outside_executed_node_totals():
    steps = [{"cost": 10.0, "prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230, "model_time_used": 11.0}]
    memory = {"cost": 2.0, "prompt_tokens": 40, "completion_tokens": 5, "total_tokens": 45, "latency": 6.0}
    rejected = runner._sum_rejected_repair_usage([node([event()])])
    result = runner._summarize_task_model_usage(steps, memory, rejected)
    assert result["operator_total_cost"] == 10.0
    assert result["total_cost"] == 15.0
    assert result["total_prompt_tokens"] == 340
    assert result["total_completion_tokens"] == 55
    assert result["total_tokens"] == 395
    assert result["operator_total_model_time"] == 11.0
    assert result["total_model_time"] == 24.0
    assert result["rejected_repair_usage"] == rejected


def test_no_rejections_preserve_original_totals():
    steps = [{"cost": 10.0, "prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230, "model_time_used": 11.0}]
    rejected = runner._sum_rejected_repair_usage([node([event(accepted=True)])])
    result = runner._summarize_task_model_usage(steps, {}, rejected)
    assert result["total_cost"] == result["operator_total_cost"] == 10.0
    assert result["total_model_time"] == result["operator_total_model_time"] == 11.0
    assert rejected["event_count"] == rejected["model_call_count"] == 0


def test_resume_restores_rejected_usage_without_double_counting(tmp_path):
    rejected = event()
    target = node([])
    target.step = 1
    (tmp_path / "repair_events.jsonl").write_text(json.dumps(rejected) + "\n")
    runner._restore_repair_events(tmp_path, [target], experience_cards=[], step_stats=[])
    runner._restore_repair_events(tmp_path, [target], experience_cards=[], step_stats=[])
    usage = runner._sum_rejected_repair_usage([target])
    assert usage["event_count"] == 1
    assert usage["total_tokens"] == 120


def test_failed_metric_truthiness_does_not_hide_rejected_usage():
    class FailedMetric:
        info = {"debug_gate_events": [event()]}

        def __bool__(self):
            return False

    usage = runner._sum_rejected_repair_usage([SimpleNamespace(metric=FailedMetric())])
    assert usage["event_count"] == 1
