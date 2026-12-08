"""Direct implementation inputs preserve intent, context and live legacy runs."""
import json
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from rsi.implementation_inputs import parent_material_mounts, write_implementation_plan
from rsi.stage_views import refresh_stage_views
from rsi.storage import atomic_json
from scripts.method_design_runner import implementation_input_mounts
import scripts.method_design_runner as design_runner


def test_merge_preserves_scientific_operation_and_separates_launch_context(tmp_path):
    plan = {"operation": "new_direction", "primary_node": 0,
            "research_question": "Improve the estimator"}
    context = {"operation": "improve", "history_host": str(tmp_path / "history"),
               "parents": [{"node_id": 0}], "research_session": {"session_id": "same-session"}}
    path = write_implementation_plan(tmp_path / "action_plan.json", plan, context)
    record = json.loads(path.read_text())
    assert record == {**plan, "context": context}
    original_time = path.stat().st_mtime_ns
    write_implementation_plan(path, plan, context)
    assert path.stat().st_mtime_ns == original_time
    assert "context" not in plan


def test_only_two_files_are_mounted_not_the_artifacts_directory(tmp_path):
    context = {"history_host": str(tmp_path / "history")}
    write_implementation_plan(tmp_path / "action_plan.json", {}, context)
    atomic_json(tmp_path / "scientific_capabilities.json", {"task": "ddpo"})
    (tmp_path / "private-controller-file").write_text("not mounted")
    result, mounts = implementation_input_mounts(tmp_path)
    assert result == context
    assert mounts == [(tmp_path / "action_plan.json", "/action_plan.json"),
                      (tmp_path / "scientific_capabilities.json", "/scientific_capabilities.json")]
    assert all(source.is_file() for source, _ in mounts)


def test_missing_or_unmerged_plan_is_rejected_before_launch(tmp_path):
    with pytest.raises(SystemExit, match="implementation inputs are incomplete"):
        implementation_input_mounts(tmp_path)
    atomic_json(tmp_path / "action_plan.json", {"operation": "improve"})
    atomic_json(tmp_path / "scientific_capabilities.json", {})
    with pytest.raises(SystemExit, match="implementation plan context is incomplete"):
        implementation_input_mounts(tmp_path)


def test_script_entry_resolves_project_imports_without_pythonpath(tmp_path):
    inputs = tmp_path / "inputs"
    write_implementation_plan(inputs / "action_plan.json", {},
                             {"history_host": str(tmp_path / "history")})
    atomic_json(inputs / "scientific_capabilities.json", {"task": "ddpo"})
    missing_prep = tmp_path / "missing-prep"
    result = subprocess.run(
        [sys.executable, "-I", str(Path(design_runner.__file__).resolve()),
         "--implementation-inputs", str(inputs),
         "--workspace-prep-context", str(missing_prep)],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    # The deliberately missing next input stops before Docker or model calls.
    assert result.returncode == 1
    assert f"workspace preparation is incomplete: {missing_prep}" in result.stderr
    assert "ModuleNotFoundError" not in result.stderr


def test_actual_runner_builds_read_only_file_mounts_identical_to_display(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    ai4ai = tmp_path / "AI4AI-Bench"
    task = ai4ai / "tasks/task"
    task.mkdir(parents=True)
    (ai4ai / "orchestrator").mkdir()
    (ai4ai / "orchestrator/runner.py").write_text("# intercepted by the test")
    runtime = tmp_path / "search/nodes/node-001"
    runtime.mkdir(parents=True)
    (runtime / "instruction.md").write_text("Read /action_plan.json")
    history = tmp_path / "search/history"
    history.mkdir()
    parent = history / "nodes/node-000"
    parent.mkdir(parents=True)
    atomic_json(parent / "report.json", {"node_id": 0})
    atomic_json(history / "failure.json", {})
    inputs = runtime / "artifacts"
    plan = write_implementation_plan(inputs / "action_plan.json", {"operation": "improve_direction"},
                                     {"history_host": str(history),
                                      "parents": [{"node_id": 0, "package": "/parents/primary"}]})
    atomic_json(inputs / "scientific_capabilities.json", {"task": "task"})
    prep = runtime / "controller-prep"
    prep.mkdir()
    (prep / "workspace-prep.sh").write_text("# not executed")

    @dataclass
    class Mount:
        source: Path
        target: str
        read_only: bool = True

    @dataclass
    class Spec:
        mounts: tuple = ()

    captured = []
    official = SimpleNamespace(build=lambda **kwargs: Spec(),
                               agent=SimpleNamespace(run_agent=lambda *args, **kwargs: 0))
    def run():
        captured.extend(official.build().mounts)
        return 0
    official.main = run
    monkeypatch.setitem(sys.modules, "runner", official)
    monkeypatch.setitem(sys.modules, "container", SimpleNamespace(
        Mount=Mount, ContainerSpec=SimpleNamespace(argv=lambda self: [])))
    monkeypatch.setattr(sys, "argv", ["method_design_runner.py", "explore", "--task", str(task),
                                    "--implementation-inputs", str(inputs),
                                    "--workspace-prep-context", str(prep),
                                    "--hardware-check", "strict"])
    assert design_runner.main() == 0
    by_target = {mount.target: mount for mount in captured}
    assert set(by_target) == {"/action_plan.json", "/scientific_capabilities.json", "/rsi-prep", "/history",
                              "/parents/primary", "/failure.json"}
    assert all(mount.read_only for mount in captured)
    assert by_target["/action_plan.json"].source == plan
    refresh_stage_views(tmp_path / "search", {"nodes": [{"node_id": 1, "attempts": []}]})
    view = tmp_path / "search/node-001/implement"
    for name in ("action_plan.json", "scientific_capabilities.json", "parents/primary", "failure.json"):
        assert (view / name).samefile(by_target[f"/{name}"].source)
    assert not (view / "evidence").exists()


def test_crossover_parents_are_exact_packages_not_family_directories(tmp_path):
    for number in (4, 7):
        (tmp_path / f"nodes/node-{number:03d}").mkdir(parents=True)
    atomic_json(tmp_path / "failure.json", {})
    context = {"history_host": str(tmp_path), "parents": [
        {"node_id": 4, "package": "/parents/primary"},
        {"node_id": 7, "package": "/parents/secondary"}]}
    assert parent_material_mounts(context) == [
        (tmp_path / "nodes/node-004", "/parents/primary"),
        (tmp_path / "nodes/node-007", "/parents/secondary"),
        (tmp_path / "failure.json", "/failure.json")]
    context["parents"][1]["node_id"] = 8
    with pytest.raises(FileNotFoundError, match="parent package is unavailable"):
        parent_material_mounts(context)


def test_legacy_parent_navigation_does_not_claim_new_mounts(tmp_path):
    context = {"history_host": str(tmp_path), "parents": [
        {"node_id": 0, "package": "/history/nodes/node-000"}]}
    assert parent_material_mounts(context) == []


@pytest.mark.parametrize("parents", [
    [{"node_id": 0, "package": "/parents/secondary"}],
    [{"node_id": "../private", "package": "/parents/primary"}],
    [{"node_id": -1, "package": "/parents/primary"}],
])
def test_direct_parent_mounts_do_not_accept_misrouted_paths(tmp_path, parents):
    with pytest.raises(ValueError, match="invalid direct parent"):
        parent_material_mounts({"history_host": str(tmp_path), "parents": parents})


def test_stage_view_moves_plan_to_implement_and_removes_only_old_links(tmp_path):
    runtime = tmp_path / "nodes/node-001"
    planning = tmp_path / "planning/plan-001"
    planning.mkdir(parents=True)
    (planning / "instruction.md").write_text("actual planning prompt")
    runtime.mkdir(parents=True)
    (runtime / "instruction.md").write_text("actual implementation prompt")
    history = tmp_path / "history"
    history.mkdir()
    context = {"history_host": str(history)}
    plan = write_implementation_plan(runtime / "artifacts/action_plan.json",
                                     {"operation": "new_direction"}, context)
    capabilities = runtime / "artifacts/scientific_capabilities.json"
    atomic_json(capabilities, {"task": "ddpo"})
    # Old display links are removed, not the files they pointed at.
    old_evidence = runtime / "evidence"
    old_evidence.mkdir()
    view = tmp_path / "node-001"
    for phase in ("planning", "implement"):
        (view / phase).mkdir(parents=True)
    (view / "planning/action_plan.json").symlink_to(plan)
    (view / "implement/evidence").symlink_to(old_evidence)
    state = {"nodes": [{"node_id": 1, "attempts": [],
                        "research_session": {"planning_root": str(planning)}}]}
    refresh_stage_views(tmp_path, state)
    assert not (view / "planning/action_plan.json").exists()
    assert not (view / "implement/evidence").exists()
    assert old_evidence.is_dir()
    assert (view / "implement/action_plan.json").samefile(plan)
    assert (view / "implement/scientific_capabilities.json").samefile(capabilities)
    material = json.loads((view / "implement/sandbox.json").read_text())["materials"]
    assert {item["path"] for item in material} == {
        "/history", "/action_plan.json", "/scientific_capabilities.json"}
    assert all(item["access"] == "read_only" for item in material)


def test_live_legacy_view_retains_actual_mounts_without_cosmetic_merging(tmp_path):
    runtime = tmp_path / "nodes/node-001"
    runtime.mkdir(parents=True)
    prompt = runtime / "instruction.md"
    prompt.write_text("Read /evidence/context.json")
    atomic_json(runtime / "artifacts/action_plan.json", {"operation": "draft"})
    old = runtime / "evidence/context.json"
    atomic_json(old, {"operation": "improve", "history_host": str(tmp_path / "history")})
    atomic_json(runtime / "evidence/scientific_capabilities.json", {"task": "ddpo"})
    originals = {p: p.read_bytes() for p in (old, prompt, runtime / "artifacts/action_plan.json")}
    refresh_stage_views(tmp_path, {"nodes": [{"node_id": 1, "attempts": []}]})
    view = tmp_path / "node-001/implement"
    assert not (view / "action_plan.json").exists()
    assert not (view / "scientific_capabilities.json").exists()
    assert (view / "evidence").samefile(runtime / "evidence")
    assert all(p.read_bytes() == original for p, original in originals.items())
    material = json.loads((view / "sandbox.json").read_text())["materials"]
    assert {item["path"] for item in material} == {"/evidence"}


def test_regular_user_material_is_not_deleted_as_an_obsolete_alias(tmp_path):
    runtime = tmp_path / "nodes/node-001"
    runtime.mkdir(parents=True)
    (runtime / "instruction.md").write_text("prompt")
    user_folder = tmp_path / "node-001/implement/evidence"
    user_folder.mkdir(parents=True)
    user_file = user_folder / "custom.txt"
    user_file.write_text("keep")
    refresh_stage_views(tmp_path, {"nodes": [{"node_id": 1, "attempts": []}]})
    assert user_file.read_text() == "keep"
