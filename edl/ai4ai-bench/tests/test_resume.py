import argparse
import json

import pytest

from rsi.overlay import OVERLAY_VERSION, load_runtime_overlay
from rsi.search import (
    EXPERIENCE_POLICY_VERSION,
    SEARCH_POLICY_VERSION,
    SearchController,
    add_common_args,
    run_selected,
)
from rsi.storage import atomic_json, sha256_file
from rsi.tasks import TaskSpec, get_task


TASK = "dpo_preference_alignment"


def cli_args(tmp_path, path, *options):
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", action="append")
    add_common_args(parser)
    return parser.parse_args([
        "--task", TASK, "--ai4ai-root", str(tmp_path), "--assets", str(tmp_path),
        "--run-root", str(tmp_path / "runs"), "--resume", str(path), "--model", "model-a",
        *options,
    ])


@pytest.mark.parametrize("options", [[], ["--dry-run"]])
def test_missing_resume_never_creates_a_run(tmp_path, options):
    with pytest.raises(SystemExit, match="state.json"):
        run_selected(cli_args(tmp_path, tmp_path / "missing", *options))
    assert list(tmp_path.iterdir()) == []


def saved_state():
    return {"task": TASK, "config": {"task": TASK, "model": "model-a", "reasoning_effort": "medium"}}


@pytest.mark.parametrize(("section", "key", "value"), [
    ("state", "task", "other-task"),
    ("config", "task", "other-task"),
    ("config", "model", "model-b"),
    ("config", "reasoning_effort", "high"),
    ("config", "initial_drafts", 2),
    ("config", "budget_seconds", 3600),
    ("config", "image", "other-image"),
    ("state", "timing_profile", {}),
    ("state", "search_policy_version", "other-policy"),
])
def test_cli_rejects_identity_change_before_acquiring_gpu(tmp_path, monkeypatch, section, key, value):
    monkeypatch.setattr(TaskSpec, "official_image", lambda *_: "image")
    public = tmp_path / "search"
    path = public / ".runtime/state.json"
    state = saved_state()
    (state if section == "state" else state[section])[key] = value
    atomic_json(path, state)
    original = path.read_bytes()
    with pytest.raises(SystemExit, match=key):
        run_selected(cli_args(tmp_path, public))
    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]
    assert not (tmp_path / "runs").exists()


def controller(tmp_path, path, monkeypatch):
    monkeypatch.setattr(TaskSpec, "contract", lambda *_: {"image": "image"})
    (tmp_path / "models").mkdir(exist_ok=True)
    (tmp_path / "tasks" / TASK).mkdir(parents=True)
    return SearchController(
        spec=get_task(TASK), ai4ai_root=tmp_path, assets=tmp_path, run_root=tmp_path / "runs",
        resume_root=path, gpu=1, model="model-a", effort="medium", budget=14400,
        source_check="warn", image_check="strict", hardware_check="warn",
        auto_formal=True, formal_budget_seconds=7200,
    )


@pytest.mark.parametrize("data", [
    b"{", b"{}", b"[]",
    json.dumps({"task": TASK, "config": {}}).encode(),
    json.dumps({"task": TASK, "config": {"model": "model-b"}}).encode(),
])
def test_constructor_rejects_unusable_state_before_opening_store(tmp_path, monkeypatch, data):
    root = tmp_path / "search"
    root.mkdir()
    path = root / "state.json"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="cannot resume"):
        controller(tmp_path, root, monkeypatch)
    assert list(root.iterdir()) == [path]
    assert path.read_bytes() == data


@pytest.mark.parametrize("layout", ["flat", "public", "direct-runtime"])
def test_resume_allows_formal_options_and_reuses_selection(tmp_path, monkeypatch, layout):
    public = tmp_path / "search"
    root = public if layout == "flat" else public / ".runtime"
    overlay = root / "runtime-overlay"
    overlay.mkdir(parents=True)
    patch = overlay / "runtime_overlay.patch"
    patch.write_text("saved patch")
    atomic_json(overlay / "runtime_overlay.json", {
        "overlay_version": OVERLAY_VERSION, "task": TASK,
        "sha256": sha256_file(patch), "solution_sha256": "source",
    })
    state = saved_state()
    del state["config"]["reasoning_effort"]
    state["config"].update(gpu=0, auto_formal=False, formal_budget_seconds=43200)
    state.update(
        task_id="original", status="formal_running", baseline={"valid": True},
        search_policy_version=SEARCH_POLICY_VERSION, experience_policy_version=EXPERIENCE_POLICY_VERSION,
        timing_profile=get_task(TASK).timing_profile().payload(),
        runtime_overlay=load_runtime_overlay(overlay).identity(),
        formal={"status": "complete", "exit_code": 0},
    )
    atomic_json(root / "state.json", state)
    atomic_json(root / "selection.json", {"winner": {}})
    c = controller(tmp_path, root if layout == "direct-runtime" else public, monkeypatch)
    assert c.run(resume=True) == public
    result = json.loads((root / "state.json").read_text())
    assert result["status"] == "complete"
    assert result["task_id"] == "original"
    assert result["config"]["auto_formal"] and result["config"]["gpu"] == 1
