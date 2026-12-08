from nanorsi.sandbox import SANDBOX_UID, namespace
from nanorsi.sandbox import own_tree
import pytest


def test_gpu_exception_does_not_weaken_worker(tmp_path, monkeypatch):
    monkeypatch.setattr("nanorsi.sandbox.shutil.which", lambda name: "/usr/bin/" + name)
    worker = namespace(tmp_path, tmp_path / "work")
    gpu = namespace(tmp_path, tmp_path / "snapshot", gpu=True, writable=False)
    assert "--unshare-pid" in worker
    assert "--unshare-pid" not in gpu
    assert worker[worker.index("/proc") - 1] == "--ro-bind"
    assert gpu[gpu.index("/proc") - 1] == "--bind"
    for command in (worker, gpu):
        assert f"--reuid={SANDBOX_UID}" in command
        assert "--unshare-user" in command
        assert "--unshare-net" in command
        assert "--clearenv" in command
        assert command.count("/opt/inner.py") == 1  # read-only bind; caller executes this entry
    assert gpu[gpu.index(str(tmp_path / "snapshot")) - 1] == "--ro-bind"
    assert gpu[gpu.index(str(tmp_path / "assets/fineweb10B")) - 1] == "--ro-bind"
    assert "CUDA_VISIBLE_DEVICES" in worker


def test_ownership_never_follows_workspace_symlink(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("not to be mutated")
    (work / "link").symlink_to(outside)
    (work / "real").write_text("own workspace")
    calls = []
    monkeypatch.setattr("nanorsi.sandbox.os.chown", lambda *args, **kw: calls.append((args, kw)))
    own_tree(work)
    assert calls and all(kw == {"follow_symlinks": False} for args, kw in calls)
    assert all(str(args[0]) != str(outside) for args, kw in calls)
    with pytest.raises(RuntimeError, match="must not be a symlink"):
        own_tree(work / "link")


def test_tree_shutdown_handles_independent_sessions_and_pid_reuse(monkeypatch):
    from nanorsi import sandbox
    original = [{"pid": 100, "ppid": 1, "start_ticks": "1", "state": "S"},
                {"pid": 200, "ppid": 100, "start_ticks": "2", "state": "S"},
                {"pid": 300, "ppid": 200, "start_ticks": "3", "state": "S"}]
    current = {item["pid"]: dict(item) for item in original}
    # PID 200 has been reused after capture, so it must NOT be signalled.
    current[200]["start_ticks"] = "different"
    signals = []
    monkeypatch.setattr(sandbox, "process_tree", lambda _: original)
    monkeypatch.setattr(sandbox, "process_identity", lambda pid: current.get(pid))
    def kill(pid, sig):
        signals.append(pid)
        current[pid]["state"] = "Z"
    monkeypatch.setattr(sandbox.os, "kill", kill)
    sandbox.terminate_group(100)
    assert signals == [300, 100]


def test_real_detached_child_cleanup_linux():
    import subprocess
    import sys
    from nanorsi.sandbox import process_identity, terminate_group, same_live_process
    if not sys.platform.startswith("linux"):
        pytest.skip("host PID ancestry implementation is Linux")
    script = "import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True); print(p.pid,flush=True); time.sleep(60)"
    parent = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True, start_new_session=True)
    child = int(parent.stdout.readline())
    identity = process_identity(child)
    try:
        targets = terminate_group(parent.pid)
        parent.wait(timeout=10)
        assert child in {x["pid"] for x in targets} and not same_live_process(identity)
    finally:
        if parent.poll() is None:
            parent.kill()
