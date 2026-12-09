#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanorsi.client import Client, Credentials
from nanorsi.data import require_data
from nanorsi.ledger import Ledger
from nanorsi.sandbox import signal_controller
from nanorsi.search import Search
from nanorsi.storage import digest, read_json
from nanorsi.version import source_manifest
from nanorsi.research_views import runtime_root


def require_gpu_preflight(project):
    ready = read_json(project / "preflight/gpu-ready.json", {})
    expected = {"baseline_sha256": digest(project / "baseline/train_gpt_simple.py"), "sandbox_sha256": digest(project / "nanorsi/sandbox.py"), "inner_sha256": digest(project / "runtime/inner.py")}
    if ready.get("completed") is not True or any(ready.get(k) != v for k, v in expected.items()):
        raise SystemExit("current sandbox GPU preflight has not passed; formal search launch is blocked")
    stop = read_json(project / "preflight/gpu-stop-ready.json", {})
    if stop.get("completed") is not True or stop.get("sandbox_sha256") != expected["sandbox_sha256"]:
        raise SystemExit("current CUDA process-tree STOP preflight has not passed; search launch blocked")


def require_api_preflight(project, credentials):
    lite = read_json(project / 'preflight/lite-ready.json', {})
    if (lite.get('completed') is not True or lite.get('mode') != 'live-native-infrastructure-only'
            or lite.get('harness_manifest') != source_manifest(project)
            or lite.get('configuration') != credentials.public()
            or lite.get('api_effort') != credentials.effort
            or not all(lite.get(k) is True for k in ('native_tool_loop','exact_edit_delivery'))):
        raise SystemExit('native API tools/edit preflight has not passed; offline tests do not authorize launch')


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "status", "probe", "stop"])
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--env", type=Path, default=Path(".env"))
    p.add_argument("--startup-fd", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    args.run = runtime_root(args.run)
    project = Path(__file__).resolve().parents[1]
    if args.command == "status":
        state = read_json(args.run / "state.json", {})
        print(json.dumps({"state": {k: state.get(k) for k in ("status", "phase", "round", "record", "updated_at", "error")}, "nodes": [{k: n.get(k) for k in ("node_id", "status", "revision", "train_steps", "method_families")} for n in state.get("nodes", [])], "active": read_json(args.run / "active.json"), "usage": Ledger(args.run).summary()}, ensure_ascii=False, indent=2))
    elif args.command == "stop":
        args.run.mkdir(parents=True, exist_ok=True)
        (args.run / "STOP").touch()
        try:
            controller = read_json(args.run / "controller.json", {})
        except (OSError, ValueError):
            controller = {}
        signal_controller(controller)
        print("STOP requested for this run only")
    elif args.command == "probe":
        c = Credentials.load(args.env)
        client = Client(c, Ledger(args.run))
        print(json.dumps(c.public()))
        print(client.call("authentication_probe", "Return only the word READY.", [{"role": "user", "content": "Confirm API transport."}], reasoning=False))
    else:
        require_gpu_preflight(project)
        require_api_preflight(project, Credentials.load(args.env))
        require_data(project)
        search = Search(project, args.run, args.env)
        if args.startup_fd is None:
            search.start()
        else:
            with os.fdopen(args.startup_fd, "w") as ready:
                search.start(ready=ready)
        if search.state["status"] == "paused_error":
            raise SystemExit(search.state.get("error") or "Controller paused")


if __name__ == "__main__":
    main()
