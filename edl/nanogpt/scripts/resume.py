#!/usr/bin/env python3
"""Explicitly resume a stopped/paused run without deleting its history or changing sources."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanorsi.client import Credentials
from nanorsi.sandbox import recorded_alive
from nanorsi.controller import start_detached
from nanorsi.storage import Lease, read_json
from nanorsi.version import HARNESS_VERSION, source_manifest
from nanorsi.research_views import runtime_root, public_root
from scripts.run_search import require_api_preflight, require_gpu_preflight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--env", default=Path(".env"), type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    run = runtime_root(args.run)
    with Lease(project / "preflight/startup.lock"), Lease(run / "resume.lock"):
        require_gpu_preflight(project)
        require_api_preflight(project, Credentials.load(args.env))
        state = read_json(run / "state.json")
        if not state or state["status"] not in {"initialized", "running", "stopped", "paused_error"}:
            raise SystemExit("run has no resumable controller state")
        if state["configuration"] != Credentials.load(args.env).public():
            raise SystemExit("model/endpoint changed; use a separate run")
        if state.get("harness_version") != HARNESS_VERSION or state.get("harness_manifest") != source_manifest(project):
            raise SystemExit("harness policy/source changed; resume refused without touching STOP/history")
        for filename in ("controller.json", "active.json"):
            if recorded_alive(read_json(run / filename, {})):
                raise SystemExit("recorded controller/child still alive; resume refused")
        marker = run / "STOP"
        with Lease(run / "controller.lock"):
            had_stop = marker.exists()
            marker.unlink(missing_ok=True)
        try:
            pid = start_detached(project, run, args.env)
        except BaseException:
            if had_stop:
                marker.touch()
            raise
    print(json.dumps({"run_root": str(public_root(run)), "controller_pid": pid, "resumed": True}))


if __name__ == "__main__":
    main()
