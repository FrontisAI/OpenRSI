"""Behavioral tests for the planner-only projection and prompt clarification."""
from copy import deepcopy
import hashlib
import json
import subprocess
import sys
import time

import pytest

from rsi.oec.briefing import direction_briefs, planner_evidence, planning_timing
from rsi.oec.history import build_history, build_search_evidence
from rsi.oec.prompt import WORKER_HANDOFF
from rsi.formal_design import formal_design_prompt, audit_formal_design_prompt
from rsi.overlay import OVERLAY_VERSION
from test_oec import toolbox, plan, source, state
from test_search import bare_controller, ALL_TASKS


ERROR_CONTRACT = """Implementation exceptions must fail the run with their original traceback. Catching them to log
or clean up is allowed only if the error is re-raised or the process exits non-zero. Never turn an
exception into a successful baseline or parent artifact export, even if the error is logged.
Planned algorithmic rejection is allowed after the method actually completes its comparison;
record why the update was rejected and which artifact was retained."""


def test_projection_preserves_all_numbers_failures_and_qualifiers():
    original = state()
    node = original["nodes"][0]
    summary = "The change ran but was not retained; the intended intervention was NOT executed. Evidence is insufficient. " * 30
    node["implementation_review"] = {
        "review_status": "complete", "implementation_executed": True,
        "plan_alignment": "diverged", "family": {"name": "observed_mechanism", "baseline_equivalent": False},
        "implementation": {"summary": summary, "method_tags": ["tag"]},
    }
    history = build_history(original, "ddpo_sd15_aesthetic", "max")
    saved = deepcopy(history)
    evidence = build_search_evidence(history, remaining_seconds=5000, fallback_node_seconds=1000)
    saved_evidence = deepcopy(evidence)
    compact = planner_evidence(history, evidence)
    from rsi.report_contract import without_judgments, OBSOLETE_JUDGMENTS
    evidence = without_judgments(evidence)
    for key, value in evidence.items():
        if key not in {"recent_actual_implementations", "by_operation"}:
            assert compact[key] == value
    for operation, value in evidence["by_operation"].items():
        assert {k: compact["by_operation"][operation][k] for k in value} == value
        assert "outcomes" not in compact["by_operation"][operation]
        for key in ("best_hits", "parent_gains", "global_best_gains"):
            assert compact["by_operation"][operation][key] == history["operations"][operation][key]
    cards = direction_briefs(history)
    records = {row["node_id"]: row for row in history["records"]}
    for card, old in zip(cards, history["directions"]):
        for key in old:
            if key not in {"representative_proposal", "representative_implementation", "representative_node", "best_score"} | OBSOLETE_JUDGMENTS:
                assert card[key] == old[key]
        if old["representative_node"] is not None:
            representative = card["representative"]
            assert representative["node_id"] == old["representative_node"]
            row = records[representative["node_id"]]
            assert representative["science"]["actual_summary"] == row["actual_summary"]
            assert representative["result"]["score"] == old["best_score"]
            assert representative["result"]["evaluation_metrics"] == row["evaluation_metrics"]
        else:
            assert "representative" not in card
    assert any(card.get("representative", {}).get("science", {}).get("actual_summary") == summary for card in cards)
    compact_failures = [f for c in cards for row in c["failure_evidence"] for f in row["failures"]]
    raw_failures = [f for row in history["records"] for f in row["failures"]]
    assert len(compact_failures) == len(raw_failures)
    for small, raw in zip(compact_failures, raw_failures):
        assert small["error_type"] == raw["error_type"]
        if raw.get("exception_source"):
            assert small["exception_source"] == raw["exception_source"]
            assert "errors" not in small
        else:
            assert small["errors"] == raw["errors"]
        assert small["recovered"] == raw["recovered"]
    assert history == saved and evidence == without_judgments(saved_evidence)


def test_unread_reservation_is_pinned_and_source_mutation_rejected():
    box = toolbox()
    assert box.reserve([plan()])["accepted"]
    assert box.memory["reserved_source_hashes"]["0"] == hashlib.sha256(source(0)["code"].encode()).hexdigest()
    box.source = lambda node, path=None: {"code": "changed", "files": []}
    with pytest.raises(ValueError, match="reserved source changed"):
        box.reserve([plan()])


def test_factual_runtime_assignment_is_not_implementation_instruction():
    p = plan(); p["evidence_basis"] = ["The previous run used MAX_STEPS=324 and retained no change."]
    assert toolbox().validate([p])[0]["evidence_basis"] == p["evidence_basis"]
    p["mechanism_hypothesis"] = "set max_steps=324"
    with pytest.raises(ValueError, match="implementation detail"):
        toolbox().validate([p])


@pytest.mark.parametrize("task", ALL_TASKS)
def test_actual_formal_timing_and_three_prompt_scopes(tmp_path, task):
    c = bare_controller(task, tmp_path / task)
    c.formal_budget_seconds = 21600
    timing = planning_timing(c)
    assert timing["formal_budget_seconds"] == 21600
    assert timing["formal_max_wall_time_seconds"] == c.formal_max_wall_time_seconds
    assert timing["formal_optimization_seconds"] == c.formal_optimization_seconds
    assert c.spec.timing_profile().payload()["formal_budget_seconds"] == 43200
    now = int(time.time())
    for mode in ("improve", "crossover", "draft"):
        directory = c.nodes_dir / mode
        directory.mkdir(parents=True)
        text = c.make_prompt({"elapsed_seconds": 0, "nodes": []}, mode, [0], directory,
                            {"started_unix": now, "target_deadline_unix": now+100,
                             "hard_deadline_unix": now+200}).read_text()
        assert "this proves only entry, import and contract connectivity" in text
        assert "not automatically observed" in text and "not a\nseparately rewritten mock" in text
        assert "CPU import checks and the fixed self-test may total at most 60s" in text
        assert text.count("## 3. EDITABLE METHOD INTERFACE") == 1
        assert text.count("Run /opt/harness/submit.sh exactly once") == 1
        assert text.count(ERROR_CONTRACT) == 1
        assert "Do not silently fall back" not in text
    # Exercise the real same-session repair renderer, not a replacement fixture.
    directory = c.nodes_dir / "repair"
    agent = directory / "worker-logs" / "agent"
    agent.mkdir(parents=True)
    artifacts = directory / "artifacts"
    artifacts.mkdir()
    (artifacts / "worker-candidate.patch").write_text("patch\n")
    (agent / "state.json").write_text(json.dumps({"session_id": "original", "status": "completed",
        "attempts": [{"workspace_sha256": "a"*64}]}))
    failed = directory / "attempts" / "attempt-001"
    failed.mkdir(parents=True)
    repair, errors = c.prepare_repair_session({"node_id": 1, "proposal": {}}, directory,
        {"attempt": 2, "root": str(directory / "attempts" / "attempt-002")},
        {"deadline_unix": now+60}, failed)
    assert not errors
    assert "actual repaired implementation" in repair.read_text()
    assert "not algorithm correctness" in repair.read_text()
    assert repair.read_text().count(ERROR_CONTRACT) == 1
    formal = formal_design_prompt(scientific_brief="# Task\n\nScientific goal.\n", task=task,
        proxy_metric=c.spec.proxy_metric, direction=c.spec.direction, source_node_id=0,
        target_deadline_unix=now+100, hard_deadline_unix=now+200,
        formal_budget_seconds=21600, formal_max_wall_time_seconds=c.formal_max_wall_time_seconds,
        formal_optimization_seconds=c.formal_optimization_seconds,
        formal_reserve_seconds=c.spec.timing_profile().formal_reserve_seconds,
        stable_entries=("rsi_method/candidate_solution/train.py",),
        execution_mode=c.spec.timing_profile().execution_mode,
        task_method_contract=c.task_method_contract())
    audit_formal_design_prompt(formal, task=task, metric=c.spec.proxy_metric)
    assert "not algorithm correctness" in formal and "actual submitted implementation" in formal
    assert formal.count(ERROR_CONTRACT) == 1


def test_brain_handoff_does_not_duplicate_execution_contract():
    assert "submit.sh" not in WORKER_HANDOFF and "/workspace" not in WORKER_HANDOFF


@pytest.mark.parametrize("task", ALL_TASKS)
def test_unhandled_implementation_error_skips_scoring_and_is_repairable(tmp_path, task):
    """Exercise the existing replay router with a real failed CPU subprocess.

    This does not simulate a scientific score or claim GPU benchmark success.
    The missing __len__ is the concrete failure seen in Model Soup node-4.
    """
    c = bare_controller(task, tmp_path / task)
    artifacts = tmp_path / task / "artifacts"
    artifacts.mkdir(parents=True)
    patch = artifacts / "candidate.patch"
    patch.write_text("diagnostic patch\n")
    attempt_root = tmp_path / task / "attempt-001"
    (attempt_root / "artifacts").mkdir(parents=True)
    evaluated = []
    c.run_preflight_phase = lambda *args: []

    def training(state, owner, root, retained_patch, *, baseline):
        out = root / "training-out"
        out.mkdir()
        process = subprocess.run(
            [sys.executable, "-c", "class IngredientStore:\n    pass\nlen(IngredientStore())\n"],
            capture_output=True, text=True, timeout=10,
        )
        assert process.returncode != 0 and "TypeError" in process.stderr
        (root / "training.log").write_text(process.stderr)
        owner["phases"] = {"training": {"exit_code": process.returncode}}
        profile = c.spec.timing_profile()
        started = time.time()
        deadline = {
            "started_unix": started,
            "optimization_deadline_unix": started + profile.optimization_seconds,
            "checkpoint_deadline_unix": started + profile.optimization_seconds + profile.checkpoint_reserve_seconds,
            "hard_deadline_unix": started + profile.training_watchdog_seconds,
        }
        receipt = {
            "source": "controller_continuous_process_protocol", "task": task,
            "overlay_version": OVERLAY_VERSION, "execution_mode": profile.execution_mode,
            "status": "failed", "exit_reason": "exception", "exit_code": process.returncode,
            "checkpoint_valid": False, "completed_units": 0,
            "checkpoint_errors": [process.stderr],
        }
        for name, data in (
            ("runtime-deadline.json", deadline),
            ("rsi_runtime_receipt.json", receipt),
            ("training_completion.json", {"status": "failed", "run_exit_code": process.returncode}),
        ):
            (out / name).write_text(json.dumps(data))
        return out, c.training_errors(owner, out, baseline=baseline)

    c.run_training_phase = training
    c.run_evaluation_phase = lambda *args: evaluated.append(True)
    attempt = {"attempt": 1, "root": str(attempt_root)}
    payload, metric, errors, code, *_ = c._replay_candidate_attempt(
        {}, {"node_id": 1}, attempt, attempt_root, artifacts, patch,
        c.spec.timing_profile(), 0,
    )
    assert payload is None and metric is None and code != 0 and not evaluated
    assert attempt["failure_stage"] == "training"
    assert any("TypeError" in error for error in errors)
    assert not (attempt_root / "training-out" / "checkpoint").exists()
    assert c.repairable_execution_failure(
        errors, metric, attempt.get("diagnostics") or {},
        candidate_admitted=True, failure_stage=attempt["failure_stage"],
    )
