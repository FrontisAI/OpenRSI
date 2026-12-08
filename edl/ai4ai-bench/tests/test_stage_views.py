"""Presentation is truthful, non-mutating and excludes private sessions."""
import json

import pytest

from rsi.stage_views import GLOBAL_FILES, link, refresh_stage_views
from rsi.storage import atomic_json
from rsi.cc_planning import planning_prompt


def text(path, content="scientific material"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def fixture(tmp_path):
    for name in GLOBAL_FILES:
        text(tmp_path / "history" / name, "{}")
    runtime = tmp_path / "nodes/node-001"
    planning = tmp_path / "planning/draft-001"
    node = {"node_id": 1, "status": "running", "attempts": [],
            "research_session": {"planning_root": str(planning)}}
    return runtime, planning, {"nodes": [node]}


def test_global_files_are_same_bytes_and_real_phase_prompts(tmp_path):
    runtime, planning, state = fixture(tmp_path)
    text(planning / "instruction.md", "actual planning prompt")
    text(runtime / "instruction.md", "actual design prompt")
    text(runtime / "evidence/context.json", "{}")
    before = json.dumps(state, sort_keys=True)
    refresh_stage_views(tmp_path, state)
    for name in GLOBAL_FILES:
        assert (tmp_path / name).samefile(tmp_path / "history" / name)
    view = tmp_path / "node-001"
    assert (view / "planning/prompt.md").read_text() == "actual planning prompt"
    assert (view / "implement/prompt.md").samefile(runtime / "instruction.md")
    assert (view / "implement/history").samefile(tmp_path / "history")
    assert not (view / "repair").exists()
    assert not (view / "summary").exists()
    assert before == json.dumps(state, sort_keys=True)
    refresh_stage_views(tmp_path, state)  # idempotent


def test_planning_initial_and_correction_prompts_kept_separately(tmp_path):
    _, planning, state = fixture(tmp_path)
    text(planning / "instruction.md", "latest correction")
    text(planning / "prompt-001.md", "first prompt")
    text(planning / "prompt-002.md", "correction")
    refresh_stage_views(tmp_path, state)
    view = tmp_path / "node-001/planning"
    assert (view / "prompt.md").read_text() == "first prompt"
    assert (view / "prompts/prompt-002.md").read_text() == "correction"


def test_repair_prompts_are_attempt_specific_and_source_not_mislabeled(tmp_path):
    runtime, _, state = fixture(tmp_path)
    text(runtime / "artifacts/stage-source/algorithm.py", "original design")
    attempts = []
    for number in (1, 2, 3):
        root = runtime / "attempts" / f"attempt-{number:03d}"
        text(root / "artifacts/failure.json", "{}")
        record = {"attempt": number, "root": str(root)}
        if number > 1:
            record["repair_session"] = {"mode": "resume_original_session"}
            text(root / "artifacts/repair-instruction.md", f"actual repair {number}")
            text(root / "repair-evidence/context.json", "{}")
        attempts.append(record)
    state["nodes"][0]["attempts"] = attempts
    refresh_stage_views(tmp_path, state)
    view = tmp_path / "node-001/repair"
    assert (view / "attempt-002/prompt.md").read_text() == "actual repair 2"
    assert (view / "attempt-003/prompt.md").read_text() == "actual repair 3"
    assert not (view / "attempt-002/workspace").exists()
    maps = json.loads((view / "attempt-002/sandbox.json").read_text())["materials"]
    assert any(m["path"] == "/failed-run" and m["kind"] == "scientific_evidence_subset" for m in maps)


def test_submission_allowlist_no_sessions_credentials_or_checkpoints(tmp_path):
    runtime, _, state = fixture(tmp_path)
    text(runtime / "instruction.md")
    atomic_json(runtime / "worker-out/proposal.json", {"hypothesis": "robust estimate", "api_key": "secret"})
    text(runtime / "worker-out/claude-home/session.json", "private")
    text(runtime / "worker-out/checkpoint/model.safetensors", "weights")
    text(runtime / "worker-out/.env", "private")
    refresh_stage_views(tmp_path, state)
    out = tmp_path / "node-001/implement/out"
    assert set(p.name for p in out.iterdir()) == {"proposal.json"}
    assert json.loads((out / "proposal.json").read_text()) == {"hypothesis": "robust estimate"}


def test_summary_workspace_matches_actual_review_bind_mount(tmp_path):
    runtime, _, state = fixture(tmp_path)
    text(runtime / "artifacts/implementation-review-prompt.md", "actual review")
    text(runtime / "artifacts/review-evidence/source/algorithm.py", "final source")
    atomic_json(tmp_path / "history/nodes/node-001/report.json", {"score": 5.5})
    refresh_stage_views(tmp_path, state)
    view = tmp_path / "node-001/summary"
    assert (view / "workspace").samefile(runtime / "artifacts/review-evidence/source")
    assert (view / "report.json").samefile(tmp_path / "history/nodes/node-001/report.json")
    assert (tmp_path / "node-001/package").samefile(tmp_path / "history/nodes/node-001")
    assert json.loads((view / "sandbox.json").read_text())["materials"][-1]["access"] == "read_only"


def test_summary_history_view_follows_actual_launch_receipt(tmp_path):
    runtime, _, state = fixture(tmp_path)
    text(runtime / "artifacts/implementation-review-prompt.md", "actual review")
    text(runtime / "artifacts/review-evidence/source/algorithm.py", "final source")
    receipt = runtime / "artifacts/review-agent/control/stage.json"
    atomic_json(receipt, {"stage": "review", "roots": ["/history", "/review-evidence", "/workspace"]})
    refresh_stage_views(tmp_path, state)
    view = tmp_path / "node-001/summary"
    assert (view / "history").samefile(tmp_path / "history")
    atomic_json(receipt, {"stage": "review", "roots": ["/review-evidence", "/workspace"]})
    refresh_stage_views(tmp_path, state)
    assert not (view / "history").is_symlink()
    assert (tmp_path / "history/meta.json").is_file()
    maps = json.loads((view / "sandbox.json").read_text())["materials"]
    assert {row["path"] for row in maps} == {"/review-evidence", "/workspace"}


def test_baseline_is_not_given_invented_agent_stages(tmp_path):
    _, _, state = fixture(tmp_path)
    text(tmp_path / "history/nodes/node-000/report.json", "{}")
    refresh_stage_views(tmp_path, state)
    assert set(p.name for p in (tmp_path / "node-000").iterdir()) == {"package"}
    assert not (tmp_path / "node-001").exists()


def test_unfinished_submission_is_not_presented_as_json_null(tmp_path):
    runtime, _, state = fixture(tmp_path)
    text(runtime / "instruction.md")
    text(runtime / "worker-out/proposal.json", '{"hypothesis":')
    refresh_stage_views(tmp_path, state)
    assert not (tmp_path / "node-001/implement/out/proposal.json").exists()


def test_refuses_to_overwrite_user_material(tmp_path):
    original = text(tmp_path / "custom", "keep me")
    target = text(tmp_path / "source")
    with pytest.raises(FileExistsError):
        link(original, target)
    assert original.read_text() == "keep me"


def test_planning_prompt_navigates_global_scientific_index():
    initial = {"task": "ddpo", "metric": "score", "direction": "higher is better",
               "target_deadline_unix": 900, "hard_deadline_unix": 1800,
               "total_remaining_seconds": 9000, "gpu": "0", "timing": {},
               "portfolio_request": {"min_plan_count": 1, "max_plan_count": 2}}
    assert "/history/scientific_capabilities.json" in planning_prompt(initial, joint_drafts=False)
