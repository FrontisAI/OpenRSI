from __future__ import annotations

import json
import time
from pathlib import Path

from rsi.formal_design import (
    FORMAL_DESIGN_WATCHDOG_SECONDS,
    audit_formal_design_prompt,
    build_formal_design_evidence,
    explore_admission_budget,
    formal_design_prompt,
)
from rsi.search import SearchController


def test_explore_reserves_exactly_half_hour_for_formal_design() -> None:
    assert explore_admission_budget(14_400) == 12_600
    assert FORMAL_DESIGN_WATCHDOG_SECONDS == 1_800
    controller = object.__new__(SearchController)
    controller.budget = 14_400
    assert controller.remaining({"elapsed_seconds": 12_599.5}) == 0.5
    assert controller.remaining({"elapsed_seconds": 12_600.0}) == 0.0


def test_formal_evidence_contains_every_node_but_not_checkpoints(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    nodes = run_root / "nodes"
    for node_id, metric in ((1, 0.4), (2, 0.5)):
        artifacts = nodes / f"node-{node_id:03d}" / "artifacts"
        artifacts.mkdir(parents=True)
        (artifacts / "method.patch").write_text(f"node {node_id}\n")
        (artifacts / "proxy.json").write_text(json.dumps({"score": metric}))
        for folder in ("review-agent/claude-home/projects", "review-evidence/attempts"):
            nested = artifacts / folder
            nested.mkdir(parents=True)
            (nested / "session.jsonl").write_text("old conversation")
        diagnostics = artifacts / "diagnostics"
        diagnostics.mkdir()
        (diagnostics / "training_metrics.json").write_text('{"updates": 7}')
        checkpoint = nodes / f"node-{node_id:03d}" / "training-out" / "checkpoints"
        checkpoint.mkdir(parents=True)
        (checkpoint / "weights.bin").write_bytes(b"weights")
    (run_root / "strategy_board.json").write_text("{}\n")
    (run_root / "experience_cards.jsonl").write_text("{}\n")
    state = {
        "baseline": {"node_id": 0, "valid": True, "metric": 0.3},
        "nodes": [
            {"node_id": 1, "mode": "improve", "valid": True, "metric": 0.4},
            {"node_id": 2, "mode": "crossover", "valid": True, "metric": 0.5},
        ],
    }

    evidence = build_formal_design_evidence(
        run_root=run_root,
        nodes_dir=nodes,
        state=state,
        destination=run_root / "formal-design" / "evidence",
        task="example",
        proxy_metric="score",
        direction="max",
        source_node_id=2,
        formal_timing={"optimization_seconds": 6_000},
    )

    context = json.loads((evidence / "context.json").read_text())
    assert [item["node_id"] for item in context["nodes"]] == [1, 2]
    assert (evidence / "nodes/node-001/artifacts/method.patch").is_file()
    assert (evidence / "nodes/node-002/artifacts/proxy.json").is_file()
    assert not list(evidence.rglob("weights.bin"))
    assert not list(evidence.rglob("session.jsonl"))
    assert (evidence / "nodes/node-001/artifacts/diagnostics/training_metrics.json").is_file()
    assert "checkpoints and model weights" in context["policy"]["excluded"]


def test_formal_prompt_exposes_h_without_hard_coding_current_trial() -> None:
    prompt = formal_design_prompt(
        scientific_brief="# Task\n\nScientific objective.\n",
        task="example_task",
        proxy_metric="proxy_score",
        direction="max",
        source_node_id=3,
        target_deadline_unix=100,
        hard_deadline_unix=200,
        formal_budget_seconds=7_200,
        formal_max_wall_time_seconds=6_600,
        formal_optimization_seconds=6_000,
        formal_reserve_seconds=600,
        stable_entries=("rsi_method/candidate_solution/train.py",),
        execution_mode="fixed_time_training",
        task_method_contract="",
    )
    audit_formal_design_prompt(prompt, task="example_task", metric="proxy_score")
    assert "Formal horizon H" in prompt
    assert "7200s" in prompt and "6000s useful optimization" in prompt
    assert "never hard-code this particular trial horizon" in prompt
    assert "every Explore node" in prompt
    assert "Distinguish observed facts" in prompt
    assert "waiting, repeated saving" in prompt
    assert "Keep one continuous trainer process alive" not in prompt


def test_interrupted_formal_design_does_not_reopen_or_charge_explore(tmp_path: Path) -> None:
    controller = object.__new__(SearchController)
    controller.budget = 14_400
    controller.run_root = tmp_path
    controller.state_path = tmp_path / "state.json"
    now = time.time()
    attempt = {
        "status": "running",
        "started_unix": now - 10,
        "deadline_unix": now + 100,
        "charged": False,
    }
    state = {
        "elapsed_seconds": 12_700.0,
        "phase_seconds": {},
        "nodes": [],
        "formal_design": {
            "phases": {"agent": {"attempts": [attempt]}},
        },
    }

    controller.recover_interrupted_phases(state)

    assert state["elapsed_seconds"] == 12_700.0
    assert attempt["charged_seconds"] == 0.0
    assert attempt["charge_mode"] == "reserved_formal_design_stage"
