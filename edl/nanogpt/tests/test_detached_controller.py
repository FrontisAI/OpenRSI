"""Exercise the parent/child startup handshake with real processes and run locks."""
import json
import os
from pathlib import Path
import shutil
import sys

import pytest

from nanorsi.storage import read_json
from scripts import launch, resume, run_search
from tests.oec_fixtures import BASELINE, PROJECT


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (tmp_path / "baseline").mkdir()
    shutil.copyfile(BASELINE, tmp_path / "baseline/train_gpt_simple.py")
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=fixture\nANTHROPIC_MODEL=glm-5.2\nANTHROPIC_BASE_URL=https://example.invalid\n")
    for cli in (launch, resume):
        monkeypatch.setattr(cli, "__file__", str(scripts / (cli.__name__.split(".")[-1] + ".py")))
        monkeypatch.setattr(cli, "require_api_preflight", lambda *_: None)
        monkeypatch.setattr(cli, "require_gpu_preflight", lambda *_: None)
    # Keep the real controller, on-disk state, locks, receipts and STOP implementation.
    # Replace external prerequisites and GPU calibration in the detached interpreter.
    (scripts / "run_search.py").write_text(f"""
import os, sys, time
from pathlib import Path
sys.path.insert(0, {str(PROJECT)!r})
from scripts import run_search
run_search.__file__ = __file__
run_search.require_gpu_preflight = lambda *_: None
run_search.require_api_preflight = lambda *_: None
def data(project):
    if (project / "missing-data").exists():
        raise SystemExit("fixture data unavailable")
run_search.require_data = data
def calibrate(search):
    deadline = time.monotonic() + 10
    while not (search.run / "STOP").exists() and time.monotonic() < deadline:
        if (search.run / "crash").exists():
            os._exit(7)
        time.sleep(0.01)
    raise KeyboardInterrupt()
run_search.Search.calibrate_baseline = calibrate
run_search.main()
""")
    return tmp_path, env


def invoke(cli, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [cli.__name__, *map(str, args)])
    cli.main()


def test_launch_and_resume_confirm_live_owner_and_recover_crash(checkout, monkeypatch):
    project, env = checkout
    public = project / "experiment"
    run = public / ".runtime"
    invoke(launch, monkeypatch, "--env", env, "--run", public)
    first = read_json(run / "controller.json")
    assert first["pid"] == read_json(project / "current-run.json")["controller_pid"]
    (run / "crash").touch()
    _, status = os.waitpid(first["pid"], 0)
    assert os.waitstatus_to_exitcode(status) == 7
    assert read_json(run / "state.json")["status"] == "running"
    (run / "crash").unlink()

    invoke(run_search, monkeypatch, "stop", "--run", public)
    pointer = (project / "current-run.json").read_bytes()
    (project / "missing-data").touch()
    with pytest.raises(SystemExit, match="startup failed"):
        invoke(resume, monkeypatch, "--env", env, "--run", public)
    assert (run / "STOP").exists()
    assert (project / "current-run.json").read_bytes() == pointer
    assert "fixture data unavailable" in (run / "controller.log").read_text()

    (project / "missing-data").unlink()
    invoke(resume, monkeypatch, "--env", env, "--run", public)
    second = read_json(run / "controller.json")
    assert second["controller_id"] != first["controller_id"]
    assert second["pid"] == read_json(project / "current-run.json")["controller_pid"]
    assert not (run / "STOP").exists()
    invoke(run_search, monkeypatch, "stop", "--run", public)
    _, status = os.waitpid(second["pid"], 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert read_json(run / "state.json")["status"] == "stopped"


@pytest.mark.parametrize("exit_zero", [False, True])
def test_launch_reports_child_exit_without_replacing_current_run(checkout, monkeypatch, exit_zero):
    project, env = checkout
    old = json.dumps({"run_root": str(project / "previous"), "controller_pid": None})
    pointer = project / "current-run.json"
    pointer.write_text(old)
    if exit_zero:
        (project / "scripts/run_search.py").write_text('print("fixture child returned early")\n')
    else:
        (project / "missing-data").touch()
    with pytest.raises(SystemExit, match="startup failed"):
        invoke(launch, monkeypatch, "--env", env, "--run", project / "failed")
    assert pointer.read_text() == old
    expected = "fixture child returned early" if exit_zero else "fixture data unavailable"
    assert expected in (project / "failed/.runtime/controller.log").read_text()
