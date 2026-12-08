#!/usr/bin/env python3
"""Verify STOP kills actual torchrun ranks with independent sessions, not just wrapper."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanorsi.sandbox import process_tree, terminate_group
from nanorsi.storage import atomic_json, digest, now, read_json


def gpu_pids():
    value = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    return {int(line) for line in value.splitlines() if line.strip().isdigit()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    if gpu_pids():
        raise RuntimeError("GPUs occupied; no stop test launched")
    with (root / "test-controller.log").open("wb") as handle:
        process = subprocess.Popen([sys.executable, str(project / "scripts/gpu_smoke.py"), "--root", str(root)], cwd=project, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
    observed = set()
    started = time.monotonic()
    try:
        while process.poll() is None and time.monotonic() - started < 120:
            active = read_json(root / "active.json", {})
            if active.get("pid"):
                observed = gpu_pids()
                if len(observed) == 8:
                    descendants = {x["pid"] for x in process_tree(active["pid"])}
                    if not observed.issubset(descendants):
                        raise RuntimeError("GPU processes are not descendants of recorded wrapper; no unscoped kill")
                    break
            time.sleep(0.5)
        else:
            raise RuntimeError("eight actual CUDA ranks not observed in startup fault window")
        (root / "STOP").touch()
        process.wait(timeout=25)
        active = read_json(root / "active.json", {})
        terminated = {item["pid"] for item in active.get("terminated_process_tree", [])}
        if active.get("pid") or not observed.issubset(terminated):
            raise RuntimeError("STOP did not record all observed CUDA rank identities")
        deadline = time.monotonic() + 15
        while gpu_pids() and time.monotonic() < deadline:
            time.sleep(0.5)
        if gpu_pids():
            raise RuntimeError("CUDA processes remain after STOP")
        receipt = {"completed": True, "at": now(), "observed_gpu_ranks": sorted(observed), "terminated_process_tree": active["terminated_process_tree"],
                   "gpu_empty_after_stop": True, "sandbox_sha256": digest(project / "nanorsi/sandbox.py"), "root": str(root), "record_claim": False}
        atomic_json(root / "stop-result.json", receipt)
        atomic_json(project / "preflight/gpu-stop-ready.json", receipt)
        print(json.dumps(receipt), flush=True)
    finally:
        if process.poll() is None:
            (root / "STOP").touch()
            terminate_group(process.pid)
            process.wait(timeout=15)


if __name__ == "__main__":
    main()
