"""Launch from a separate working directory using only local task configuration."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from rsi.tasks import get_task
from test_overlay import make_task, TASK


@pytest.fixture
def launcher(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    task_root = tmp_path / "benchmark/tasks" / TASK
    task_root.parent.mkdir(parents=True)
    make_task(tmp_path).rename(task_root)
    (task_root / "task.toml").write_text(
        f'name = "{TASK}"\n[environment]\nimage = "official"\n[metadata]\n'
        f'fast_metric = "{get_task(TASK).proxy_metric}"\nfast_direction = "max"\n'
        'final_metric = "score"\nfinal_direction = "max"\n'
    )
    (tmp_path / "fixture assets/data").mkdir(parents=True)
    (tmp_path / "launch.env").write_text(
        "AI4AI_ROOT=benchmark\nAI4AI_ASSETS='fixture assets'\nRSI_RUN_ROOT='local runs'\n"
    )
    env = {"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1", "RSI_ENV_FILE": "launch.env"}
    return [str(repo / "start_task.sh"), "test-model", TASK], env


def test_dry_run_resolves_caller_paths_and_needs_no_services(tmp_path, launcher):
    command, env = launcher
    def run(*options):
        result = subprocess.run([*command, "--dry-run", *options], cwd=tmp_path, env=env,
                                check=True, capture_output=True, text=True)
        return json.loads(result.stdout)

    default = run()
    assert default["requested_source_check"] == "strict"
    assert default["image"] == "official"
    assert default["assets"] == str(tmp_path / "fixture assets")
    assert default["run_root"] == str(tmp_path / "local runs")
    assert default["initial_drafts"]["count"] == 2
    assert default["budget"]["baseline_mode"] == "execute"
    assert not default["formal_replay"]["automatic"]

    (tmp_path / "images.json").write_text(json.dumps({TASK: "local-image"}))
    env["RSI_IMAGE_MAP"] = "images.json"
    custom = run("--auto-formal", "--initial-drafts", "3")
    assert custom["image"] == "local-image" and custom["formal_replay"]["automatic"]
    assert custom["initial_drafts"]["count"] == 3
    assert not (tmp_path / "local runs").exists()


@pytest.mark.parametrize("options", [[], ["--check"]])
def test_preflight_rejects_source_drift_and_missing_assets(tmp_path, launcher, options):
    command, env = launcher
    bench = tmp_path / "benchmark"
    task = bench / "tasks" / TASK
    (bench / "orchestrator").mkdir()
    (bench / "orchestrator/task.py").write_text("def source_hash(task): return 'fixture-source'\n")
    (bench / "tools").mkdir()
    (bench / "tools/verify_assets.py").write_text(
        "def verify_task(task, assets, *, include_hashes):\n"
        f"    assert task.name == {TASK!r} and assets.name == 'fixture assets'\n"
        "    assert include_hashes is False\n"
        "    return {'status': 'invalid', 'aliases': [{'alias': 'models/policy_start', "
        "'status': 'missing', 'problems': ['path does not exist']}]}\n"
    )
    def invoke():
        return subprocess.run([*command, *options], cwd=tmp_path, env=env, capture_output=True, text=True)

    result = invoke()
    assert result.returncode != 0 and "source hash check failed" in result.stderr
    declaration = task / "task.toml"
    declaration.write_text(declaration.read_text().replace(
        "[environment]", '[environment]\nsource_sha256 = "fixture-source"'))
    result = invoke()
    assert result.returncode != 0 and "models/policy_start: path does not exist" in result.stderr
    assert not (tmp_path / "local runs").exists()
