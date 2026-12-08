from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from nanorsi.storage import atomic_json, now, read_json

SANDBOX_UID = 620081


def namespace(project, work, *, writable=True, gpu=False, output=None):
    project = Path(project).resolve()
    bwrap = shutil.which("bwrap")
    setpriv = shutil.which("setpriv")
    if not bwrap or not setpriv:
        raise RuntimeError("Linux sandbox requires bwrap (bubblewrap) and setpriv (util-linux) on PATH")
    # A dedicated unprivileged host UID prevents access to host root process memory/environ.
    argv = [setpriv, f"--reuid={SANDBOX_UID}", f"--regid={SANDBOX_UID}", "--clear-groups", str(bwrap), "--die-with-parent", "--new-session", "--unshare-user", "--uid", "0", "--gid", "0", "--unshare-pid", "--unshare-net", "--unshare-ipc", "--unshare-uts", "--cap-add", "CAP_NET_ADMIN", "--clearenv"]
    if gpu:
        # CUDA names host-visible threads via procfs.
        # Keep the dedicated host UID, mount/user/network isolation and dropped capabilities.
        argv.remove("--unshare-pid")
    for source in ("/usr", "/sys"):
        argv += ["--ro-bind", source, source]
    for link in ("bin", "sbin", "lib", "lib64"):
        argv += ["--symlink", "usr/" + link, "/" + link]
    # GPU processes write their thread names through procfs under the sandbox UID.
    argv += ["--bind" if gpu else "--ro-bind", "/proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/run", "--dir", "/home", "--dir", "/home/agent", "--dir", "/etc", "--dir", "/opt"]
    for item in ("/etc/ssl", "/etc/ld.so.cache", "/etc/localtime", "/etc/alternatives", "/etc/hosts", "/etc/nsswitch.conf"):
        if Path(item).exists():
            argv += ["--ro-bind", item, item]
    argv += ["--ro-bind", str(project / "runtime/inner.py"), "/opt/inner.py"]
    argv += ["--bind" if writable else "--ro-bind", str(Path(work).resolve()), "/workspace"]
    if output:
        output = Path(output).resolve()
        (output / "logs").mkdir(parents=True, exist_ok=True)
        own_tree(output / "logs")
        # Compiler artifacts need local POSIX semantics. CPFS/FUSE can invalidate
        # file handles while concurrent ranks compile. All ranks/trials in this
        # sandbox share this private tmpfs; it is reclaimed when the sandbox exits.
        argv += ["--bind", str(output / "logs"), "/workspace/logs", "--tmpfs", "/cache"]
    if gpu:
        argv += ["--dir", "/dev/char"]
        for device in Path("/dev").glob("nvidia*"):
            argv += ["--dev-bind", str(device), str(device)]
            if device.is_char_device():
                number = device.stat().st_rdev
                argv += ["--symlink", "../" + device.name, f"/dev/char/{os.major(number)}:{os.minor(number)}"]
        if Path("/proc/driver/nvidia").exists():
            argv += ["--ro-bind", "/proc/driver/nvidia", "/proc/driver/nvidia"]
        argv += ["--ro-bind", str(project / "assets/fineweb10B"), "/workspace/data/fineweb10B"]
    env = {"HOME": "/home/agent", "USER": "agent", "LOGNAME": "agent", "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "TERM": "xterm-256color", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "8", "NCCL_SOCKET_IFNAME": "lo", "NCCL_IB_DISABLE": "1", "MASTER_ADDR": "127.0.0.1", "TRITON_CACHE_DIR": "/cache/triton", "TORCHINDUCTOR_CACHE_DIR": "/cache/inductor", "HF_HUB_OFFLINE": "1"}
    if gpu:
        # Triton also locates driver libraries through the system linker cache.
        driver = next(Path("/usr/lib").glob("*-linux-gnu/libcuda.so.1"), None)
        if driver is not None:
            env["TRITON_LIBCUDA_PATH"] = str(driver.parent)
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    for key, value in env.items():
        argv += ["--setenv", key, value]
    return argv + ["--chdir", "/workspace"]


def own_tree(path):
    if Path(path).is_symlink():
        raise RuntimeError("sandbox ownership root must not be a symlink")
    # A CPU worker can create dangling/venv symlinks. Never chown their host targets.
    for root, directories, files in os.walk(path, followlinks=False):
        os.chown(root, SANDBOX_UID, SANDBOX_UID, follow_symlinks=False)
        for name in files:
            os.chown(Path(root) / name, SANDBOX_UID, SANDBOX_UID, follow_symlinks=False)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def process_identity(pid):
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rpartition(") ")[2].split()
        return {"pid": pid, "ppid": int(fields[1]), "start_ticks": fields[19], "state": fields[0]}
    except (OSError, IndexError, ValueError):
        return None


def controller_identity(pid):
    identity = process_identity(pid)
    if identity is None:
        return {}
    result = {"start_ticks": identity["start_ticks"]}
    try:
        result["boot_id"] = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        pass
    return result


def recorded_alive(receipt):
    pid = receipt.get("pid")
    if type(pid) is not int or pid <= 0 or not alive(pid):
        return False
    identity = process_identity(pid)
    if identity and identity["state"] in {"Z", "X"}:
        return False
    current = controller_identity(pid)
    # An older receipt with only a live PID is ambiguous. Refuse overlapping work.
    return all(receipt[key] == value for key, value in current.items() if key in receipt)


def signal_controller(receipt):
    """Wake the recorded controller through a pinned descriptor. STOP is already set."""
    if not isinstance(receipt, dict):
        return
    pid = receipt.get("pid")
    if type(pid) is not int or not 0 < pid <= 2**31 - 1:
        return
    expected = {key: receipt.get(key) for key in ("start_ticks", "boot_id")}
    if not all(isinstance(value, str) and value for value in expected.values()):
        return
    open_pid = getattr(os, "pidfd_open", None)
    send = getattr(signal, "pidfd_send_signal", None)
    if open_pid is None or send is None:
        return
    try:
        # Pin before reading procfs. PID reuse after comparison cannot redirect SIGTERM.
        fd = open_pid(pid)
        try:
            if controller_identity(pid) == expected:
                send(fd, signal.SIGTERM)
        finally:
            os.close(fd)
    except OSError:
        # The controller exited, permissions changed, or the kernel lacks pidfds.
        return


def process_tree(pid):
    """Host PID ancestry, including torchrun ranks that each call setsid()."""
    table = {int(p.name): identity for p in Path("/proc").glob("[0-9]*") if (identity := process_identity(int(p.name)))}
    root = table.get(pid)
    if not root:
        return []
    found = {pid}
    ordered = [root]
    while True:
        children = [identity for key, identity in table.items() if key not in found and identity["ppid"] in found]
        if not children:
            return ordered
        ordered.extend(children)
        found.update(item["pid"] for item in children)


def same_live_process(identity):
    current = process_identity(identity["pid"])
    return bool(current and current["start_ticks"] == identity["start_ticks"] and current["state"] not in {"Z", "X"})


def terminate_group(pid):
    # Capture ancestry BEFORE killing bubblewrap. GPU ranks have independent sessions;
    # killpg(wrapper) alone leaves them running. Never global pkill/killall or reused PIDs.
    targets = process_tree(pid)
    for target in reversed(targets):
        if same_live_process(target):
            try:
                os.kill(target["pid"], signal.SIGTERM)
            except ProcessLookupError:
                pass
    started = time.monotonic()
    while any(same_live_process(target) for target in targets) and time.monotonic() - started < 10:
        time.sleep(0.1)
    for target in reversed(targets):
        if same_live_process(target):
            try:
                os.kill(target["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass
    return [{k: item[k] for k in ("pid", "ppid", "start_ticks")} for item in targets]


def run_process(argv, log, active_path, stop_path, *, kind, identity):
    previous = read_json(active_path)
    if previous and recorded_alive(previous):
        raise RuntimeError("recorded child is still alive; refusing duplicate launch")
    started = time.monotonic()
    terminated = []
    with Path(log).open("wb") as handle:
        process = subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        atomic_json(active_path, {"pid": process.pid, **controller_identity(process.pid), "kind": kind, "identity": identity, "started_at": now(), "log": str(log)})
        try:
            while process.poll() is None:
                if Path(stop_path).exists():
                    terminated = terminate_group(process.pid)
                    raise KeyboardInterrupt("STOP requested")
                time.sleep(1)
            return {"exit_code": process.returncode, "wall_seconds": time.monotonic() - started}
        except BaseException:
            if process.poll() is None:
                terminated = terminate_group(process.pid)
                process.wait()
            raise
        finally:
            if process.poll() is not None:
                atomic_json(active_path, {"pid": None, "last_kind": kind, "identity": identity, "finished_at": now(), "exit_code": process.returncode, "terminated_process_tree": terminated})
