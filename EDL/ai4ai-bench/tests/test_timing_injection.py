from __future__ import annotations

import argparse
import json
import time

import pytest

from rsi.baseline_cache import baseline_timing_compatible, select_cache_entry
from rsi.oec.briefing import planning_timing
from rsi.search import (
    add_common_args, baseline_method_identity, run_selected, task_spec_from_args,
)
from rsi.tasks import TASKS, get_task
from test_search import bare_controller


TASK = "ddpo_sd15_aesthetic"
LONG = {
    "optimization_seconds": 2400,
    "checkpoint_reserve_seconds": 180,
    "training_watchdog_seconds": 3000,
}


def test_injection_does_not_change_registry_or_other_tasks():
    default = get_task(TASK)
    resolved = get_task(TASK, timing_overrides=LONG)
    assert resolved is not default
    assert resolved.timing.training_budget_seconds == 2580
    assert resolved.timing.training_seed == default.timing.training_seed
    assert resolved.timing.evaluation_seeds == default.timing.evaluation_seeds
    assert get_task(TASK) is default
    assert default.timing.optimization_seconds == 540
    assert len(TASKS) == 8


@pytest.mark.parametrize("overrides", [
    {"optimization_seconds": True}, {"optimization_seconds": 0},
    {"optimization_seconds": 2.5}, {"training_seed": 999},
    {"agent_target_seconds": 3600}, {"optimization_seconds": 900},
    {"evaluation_expected_seconds": 601},
])
def test_invalid_time_or_scientific_override_is_rejected(overrides):
    with pytest.raises(ValueError):
        get_task(TASK, timing_overrides=overrides)


def test_one_resolved_profile_reaches_prompt_training_planner_and_cache(tmp_path):
    c = bare_controller(TASK, tmp_path)
    c.spec = get_task(TASK, timing_overrides=LONG)
    c.budget = 43200
    c.formal_budget_seconds = 21600
    c.assets = tmp_path / "assets"
    c.image = "fixed-image"
    c.contract = {"image": "fixed-image", "assets": {}}
    assert c.explore_admission_budget_seconds == 41400
    assert c.remaining({"elapsed_seconds": 100}) == 41300
    shell = c.training_shell(False, baseline=True)
    assert "optimization = 2400" in shell and "reserve = 180" in shell
    assert "MAX_WALL_TIME_SECONDS=2580" in shell
    assert "DEADLINE_RESERVE_SECONDS=180" in shell
    now = int(time.time())
    deadline = c.prepare_deadline(tmp_path / "deadline", 3000, stage="training",
        optimization_seconds=2400, checkpoint_reserve_seconds=180)
    assert deadline["checkpoint_deadline_unix"] - deadline["started_unix"] == 2580
    node = c.nodes_dir / "node-001"
    (node / "worker-logs").mkdir(parents=True)
    prompt = c.make_prompt({"elapsed_seconds": 0, "nodes": [], "baseline": {
        "node_id": 0, "valid": True, "metric": 5.0,
    }}, "improve", [0], node, {
        "started_unix": now, "target_deadline_unix": now + 900,
        "hard_deadline_unix": now + 1800,
    }).read_text()
    assert "optimization lasts 2400s" in prompt
    assert "180s reserved" in prompt and "watchdog is 3000s" in prompt
    assert "configured\n21600s Formal watchdog" in prompt
    assert "41400" in prompt
    planning = planning_timing(c)
    assert planning["optimization_seconds"] == 2400
    assert planning["formal_budget_seconds"] == 21600
    cache = c.baseline_cache_match_fields()
    assert cache["timing_profile"]["optimization_seconds"] == 2400
    assert cache["baseline_method"]["schedule_environment"]["NUM_EPOCHS"] == "2147483647"
    assert cache["baseline_method"]["schedule_environment"]["RSI_SCHEDULE_NUM_EPOCHS"] == "54"
    assert cache["baseline_method"] != baseline_method_identity(TASK)
    assert not baseline_timing_compatible(get_task(TASK).timing.payload(), c.spec.timing.payload())


def test_old_short_baseline_is_not_reused_for_long_training():
    old = {"timing_profile": get_task(TASK).timing.payload()}
    new = {"timing_profile": get_task(TASK, timing_overrides=LONG).timing.payload()}
    assert select_cache_entry({"entries": {"short": old}}, task=TASK,
        cache_key="long", expected=new, observed_overlay={}) is None


def test_cli_loads_injected_spec_before_dry_run(tmp_path, monkeypatch, capsys):
    import rsi.search as search
    config = tmp_path / "timing.json"
    config.write_text(json.dumps({TASK: LONG}))
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", action="append")
    add_common_args(parser)
    args = parser.parse_args([
        "--task", TASK, "--ai4ai-root", str(tmp_path),
        "--assets", str(tmp_path),
        "--run-root", str(tmp_path), "--timing-config", str(config),
        "--budget-seconds", "43200", "--dry-run",
    ])
    monkeypatch.setattr(type(get_task(TASK)), "task_dir", lambda *a: tmp_path)
    monkeypatch.setattr(type(get_task(TASK)), "resolve_assets", lambda *a: tmp_path)
    def payload(ns, task):
        spec = task_spec_from_args(ns, task)
        return {"budget": ns.budget_seconds, "optimization": spec.timing.optimization_seconds}
    monkeypatch.setattr(search, "dry_run_payload", payload)
    assert run_selected(args) == 0
    assert json.loads(capsys.readouterr().out) == {"budget": 43200, "optimization": 2400}
    assert get_task(TASK).timing.optimization_seconds == 540


def test_cli_timing_defaults():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args(["--ai4ai-root", ".",
        "--assets", ".", "--run-root", "."])
    assert args.budget_seconds == 14400 and args.timing_config is None
    assert task_spec_from_args(args, TASK) is get_task(TASK)
