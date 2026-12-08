"""Start a detached controller and publish its location after its own startup receipt."""
import json
import os
from pathlib import Path
import subprocess
import sys

from nanorsi.research_views import public_root
from nanorsi.sandbox import signal_controller
from nanorsi.storage import atomic_json, read_json


def start_detached(project, run, env_file):
    public = public_root(run)
    log_path = run / "controller.log"
    reader, writer = os.pipe()
    with os.fdopen(reader, "r") as ready:
        try:
            with log_path.open("ab") as log:
                child = subprocess.Popen(
                    [sys.executable, str(project / "scripts/run_search.py"), "run",
                     "--run", str(public), "--env", str(Path(env_file).resolve()),
                     "--startup-fd", str(writer)],
                    cwd=project, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    stdin=subprocess.DEVNULL, pass_fds=(writer,),
                )
        finally:
            os.close(writer)
        # EOF without a line includes errors in argument parsing, preflight and locking.
        line = ready.readline()
    try:
        receipt = json.loads(line) if line else {}
    except ValueError:
        receipt = {}
    exit_code = child.poll()
    if (not isinstance(receipt, dict) or receipt.get("pid") != child.pid
            or receipt.get("run_root") != str(run) or not receipt.get("controller_id")
            or receipt != read_json(run / "controller.json", {}) or exit_code is not None):
        status = f" (exit {exit_code})" if exit_code is not None else ""
        raise SystemExit(f"Controller startup failed{status}; see {log_path}")
    try:
        atomic_json(project / "current-run.json", {
            "run_root": str(public), "runtime_root": str(run), "controller_pid": child.pid,
        })
    except OSError:
        (run / "STOP").touch()
        signal_controller(receipt)
        raise
    return child.pid
