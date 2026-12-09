from pathlib import Path

import pytest

from nanorsi.client import Credentials
from nanorsi.storage import Lease, atomic_json, digest
from scripts.run_search import require_gpu_preflight
from nanorsi.version import HARNESS_VERSION, source_manifest


def test_gpu_launch_gate_is_bound_to_current_runtime(tmp_path):
    for name in ("baseline/train_gpt_simple.py", "nanorsi/sandbox.py", "runtime/inner.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    with pytest.raises(SystemExit, match="blocked"):
        require_gpu_preflight(tmp_path)
    atomic_json(tmp_path / "preflight/gpu-ready.json", {"completed": True, "baseline_sha256": digest(tmp_path / "baseline/train_gpt_simple.py"), "sandbox_sha256": digest(tmp_path / "nanorsi/sandbox.py"), "inner_sha256": digest(tmp_path / "runtime/inner.py")})
    atomic_json(tmp_path / "preflight/gpu-stop-ready.json", {"completed": True, "sandbox_sha256": digest(tmp_path / "nanorsi/sandbox.py")})
    require_gpu_preflight(tmp_path)
    (tmp_path / "nanorsi/sandbox.py").write_text("changed")
    with pytest.raises(SystemExit):
        require_gpu_preflight(tmp_path)


def test_credentials_repr_is_secret_free():
    c = Credentials("TOP-SECRET-FAKE", "model", "https://example.invalid/v1")
    assert "TOP-SECRET-FAKE" not in repr(c)
    assert "TOP-SECRET-FAKE" not in str(c.public())


def test_resume_preserves_history_and_releases_controller_lock(tmp_path, monkeypatch):
    from scripts import resume
    import sys
    run = tmp_path / "runs/existing"
    run.mkdir(parents=True)
    credentials = Credentials("FAKE", "model", "https://example.invalid/v1")
    state = {"status": "stopped", "configuration": credentials.public(), "nodes": ["preserved"],
             "harness_version": HARNESS_VERSION, "harness_manifest": source_manifest(tmp_path)}
    atomic_json(run / "state.json", state)
    (run / "STOP").touch()
    (run / "controller.log").write_text("history\n")
    monkeypatch.setattr(resume, "__file__", str(tmp_path / "scripts/resume.py"))
    monkeypatch.setattr(resume, "require_gpu_preflight", lambda _: None)
    monkeypatch.setattr(resume, "require_api_preflight", lambda *_: None)
    monkeypatch.setattr(resume.Credentials, "load", lambda _: credentials)
    monkeypatch.setattr(sys, "argv", ["resume.py", "--run", str(run)])
    def spawn(project, internal, env_file):
        with Lease(run / "controller.lock"):
            pass
        assert internal == run
        return 123456
    monkeypatch.setattr(resume, "start_detached", spawn)
    resume.main()
    assert not (run / "STOP").exists()
    assert (run / "controller.log").read_text() == "history\n"
    assert __import__("json").loads((run / "state.json").read_text()) == state


def test_resume_refuses_live_child_without_removing_stop(tmp_path, monkeypatch):
    from scripts import resume
    import sys
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(resume, "__file__", str(tmp_path / "scripts/resume.py"))
    credentials = Credentials("FAKE", "model", "https://example.invalid/v1")
    atomic_json(run / "state.json", {"status": "stopped", "configuration": credentials.public(),
                                     "harness_version": HARNESS_VERSION, "harness_manifest": source_manifest(Path(resume.__file__).resolve().parents[1])})
    atomic_json(run / "active.json", {"pid": 123456})
    (run / "STOP").touch()
    monkeypatch.setattr(resume, "require_gpu_preflight", lambda _: None)
    monkeypatch.setattr(resume, "require_api_preflight", lambda *_: None)
    monkeypatch.setattr(resume.Credentials, "load", lambda _: credentials)
    monkeypatch.setattr(resume, "recorded_alive", lambda receipt: bool(receipt.get("pid")))
    monkeypatch.setattr(sys, "argv", ["resume.py", "--run", str(run)])
    with pytest.raises(SystemExit, match="still alive"):
        resume.main()
    assert (run / "STOP").exists()


def test_resume_version_guard_does_not_remove_old_stop(tmp_path, monkeypatch):
    from scripts import resume
    import sys
    run = tmp_path / "old-run"
    run.mkdir()
    monkeypatch.setattr(resume, "__file__", str(tmp_path / "scripts/resume.py"))
    credentials = Credentials("FAKE", "model", "https://example.invalid/v1")
    atomic_json(run / "state.json", {"status": "stopped", "configuration": credentials.public()})
    (run / "STOP").touch()
    monkeypatch.setattr(resume, "require_gpu_preflight", lambda _: None)
    monkeypatch.setattr(resume, "require_api_preflight", lambda *_: None)
    monkeypatch.setattr(resume.Credentials, "load", lambda _: credentials)
    monkeypatch.setattr(sys, "argv", ["resume.py", "--run", str(run)])
    with pytest.raises(SystemExit, match="harness policy/source changed"):
        resume.main()
    assert (run / "STOP").exists()


def test_launch_refuses_previous_live_controller_before_creating_new_run(tmp_path, monkeypatch):
    from scripts import launch
    import sys
    old = tmp_path / "old"
    new = tmp_path / "new"
    atomic_json(tmp_path / "current-run.json", {"run_root": str(old)})
    atomic_json(old / "controller.json", {"pid": 123456})
    monkeypatch.setattr(launch, "__file__", str(tmp_path / "scripts/launch.py"))
    monkeypatch.setattr(launch, "require_gpu_preflight", lambda _: None)
    monkeypatch.setattr(launch, "recorded_alive", lambda receipt: bool(receipt.get("pid")))
    monkeypatch.setattr(sys, "argv", ["launch.py", "--run", str(new)])
    with pytest.raises(SystemExit, match="previous run"):
        launch.main()
    assert not new.exists()


def test_native_preflight_exercises_query_and_design_before_authorizing_launch(tmp_path, monkeypatch):
    import shutil
    import sys
    from nanorsi.client import ToolClient
    from scripts import lite_native_smoke
    from scripts.run_search import require_api_preflight

    project = tmp_path / "checkout"
    baseline = Path(__file__).resolve().parents[1] / "baseline/train_gpt_simple.py"
    (project / "baseline").mkdir(parents=True)
    shutil.copyfile(baseline, project / "baseline/train_gpt_simple.py")
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY_NN=fixture\nANTHROPIC_MODEL=glm-5.2\nANTHROPIC_BASE_URL=https://example.invalid\n")
    output = project / "preflight/model-check"
    monkeypatch.setattr(lite_native_smoke, "__file__", str(project / "scripts/lite_native_smoke.py"))
    monkeypatch.setattr(sys, "argv", ["lite_native_smoke.py", "--env", str(env), "--output", str(output)])
    plan = {"operation": "improve_direction", "implementation": "edit", "primary_node": 0,
            "train_steps": 2, "intent_text": "Test a shorter cooldown with cooldown_frac=0.6."}
    calls = []
    replies = iter([
        ("inspect", {"kind": "index"}),
        ("commit_decision", {"plans": [plan]}),
        ("apply_edits", {"edits": [{"old": "cooldown_frac=0.7", "new": "cooldown_frac=0.6"}],
                         "method": {"family": "muon_adamw_linear_cooldown", "summary": "Shorter cooldown",
                                    "tags": ["schedule"]}}),
    ])

    def call(client, role, system, messages, *, api_tools, **metadata):
        calls.append(role)
        name, args = next(replies)
        assert name in {tool["name"] for tool in api_tools}
        return {"content": [{"type": "tool_use", "id": str(len(calls)), "name": name, "input": args}]}

    monkeypatch.setattr(ToolClient, "call", call)
    lite_native_smoke.main()
    assert calls == ["planning", "planning", "design"]
    require_api_preflight(project, Credentials.load(env))
    assert not (output / "evaluations").exists()


@pytest.mark.parametrize(("receipt", "current", "expected_calls"), [
    ({"pid": 731, "start_ticks": "42", "boot_id": "boot"}, {"start_ticks": "42", "boot_id": "boot"},
     ["open", "identity", "signal", "close"]),
    ({"pid": 731, "start_ticks": "42", "boot_id": "boot"}, {"start_ticks": "43", "boot_id": "boot"},
     ["open", "identity", "close"]),
    ({"pid": 731, "start_ticks": "42", "boot_id": "boot"}, {"start_ticks": "42", "boot_id": "other"},
     ["open", "identity", "close"]),
    ({"pid": 731, "start_ticks": "42", "boot_id": "boot"}, {}, ["open", "identity", "close"]),
    ({"pid": 731}, {}, []),
    ({"pid": None}, {}, []),
])
def test_stop_pins_and_verifies_controller(tmp_path, monkeypatch, receipt, current, expected_calls):
    import os
    import signal
    import sys
    from nanorsi import sandbox
    from scripts import run_search

    atomic_json(tmp_path / "controller.json", receipt)
    calls = []
    pinned = []

    def pin(pid):
        assert (tmp_path / "STOP").is_file() and pid == 731
        calls.append("open")
        pinned.append(os.open(os.devnull, os.O_RDONLY))
        return pinned[0]

    def identity(pid):
        assert pid == 731
        calls.append("identity")
        return current

    def send(fd, sig):
        assert sig == signal.SIGTERM
        os.fstat(fd)
        calls.append("signal")

    close_fd = os.close
    def close(fd):
        if pinned and fd == pinned[0]:
            calls.append("close")
        close_fd(fd)

    monkeypatch.setattr(sys, "argv", ["run_search.py", "stop", "--run", str(tmp_path)])
    monkeypatch.setattr(sandbox.os, "pidfd_open", pin, raising=False)
    monkeypatch.setattr(sandbox.signal, "pidfd_send_signal", send, raising=False)
    monkeypatch.setattr(sandbox, "controller_identity", identity)
    monkeypatch.setattr(sandbox.os, "close", close)
    monkeypatch.setattr(os, "kill", lambda *_: pytest.fail("stop used an unpinned PID"))
    run_search.main()
    assert (tmp_path / "STOP").is_file()
    assert calls == expected_calls


@pytest.mark.parametrize("failure", ["unavailable", "exited", "denied"])
def test_stop_keeps_marker_if_pidfd_unavailable(tmp_path, monkeypatch, failure):
    import os
    import signal
    import sys
    from scripts import run_search

    def pin(pid):
        raise ProcessLookupError

    def send(fd, sig):
        raise PermissionError

    if failure == "denied":
        pin = lambda pid: os.open(os.devnull, os.O_RDONLY)
    expected = {"start_ticks": "42", "boot_id": "boot"}
    atomic_json(tmp_path / "controller.json", {"pid": 731, **expected})
    monkeypatch.setattr(sys, "argv", ["run_search.py", "stop", "--run", str(tmp_path)])
    monkeypatch.setattr("nanorsi.sandbox.controller_identity", lambda pid: expected)
    monkeypatch.setattr(os, "pidfd_open", None if failure == "unavailable" else pin, raising=False)
    monkeypatch.setattr(signal, "pidfd_send_signal", send, raising=False)
    monkeypatch.setattr(os, "kill", lambda *_: pytest.fail("stop used an unpinned PID"))
    run_search.main()
    assert (tmp_path / "STOP").is_file()
