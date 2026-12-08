#!/usr/bin/env python3
"""Detach exactly one controller. No retries or time cap are imposed."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanorsi.client import Credentials
from nanorsi.controller import start_detached
from nanorsi.sandbox import recorded_alive
from nanorsi.storage import Lease, read_json
from nanorsi.version import HARNESS_VERSION
from nanorsi.research_views import runtime_root, create_runtime_layout
from scripts.run_search import require_api_preflight, require_gpu_preflight


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", type=Path, default=Path(".env"))
    p.add_argument("--run", type=Path)
    args = p.parse_args()
    project = Path(__file__).resolve().parents[1]
    with Lease(project / "preflight/startup.lock"):
        require_gpu_preflight(project)
        previous = read_json(project / "current-run.json", {})
        if previous.get("run_root"):
            old = runtime_root(previous["run_root"])
            for filename in ("controller.json", "active.json"):
                if recorded_alive(read_json(old / filename, {})):
                    raise SystemExit("previous run still has a live controller/child; new launch refused")
        c = Credentials.load(args.env)
        require_api_preflight(project, c)
        name = "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in c.model)
        run = (args.run or project / "runs" / (HARNESS_VERSION + "+" + name + "__" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))).resolve()
        run.mkdir(parents=True, exist_ok=False)
        internal = create_runtime_layout(run)
        pid = start_detached(project, internal, args.env)
    print(json.dumps({"run_root": str(run), "controller_pid": pid, "model": c.model, "harness_version": HARNESS_VERSION, "time_limit": None}))


if __name__ == "__main__":
    main()
