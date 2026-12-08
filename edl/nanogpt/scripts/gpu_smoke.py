#!/usr/bin/env python3
"""Real frozen-loop two-trial smoke. Not a research node or record claim."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanorsi.protocol import validate_code
from nanorsi.runner import evaluate
from nanorsi.search import Search
from nanorsi.storage import atomic_json, digest, now


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    args = p.parse_args()
    project = Path(__file__).resolve().parents[1]
    from nanorsi.data import require_data
    require_data(project)
    work = args.root / "snapshot"
    work.mkdir(parents=True, exist_ok=True)
    code = (project / "baseline/train_gpt_simple.py").read_text().replace("    train_steps = 3290", "    train_steps = 2")
    (work / "train_gpt_simple.py").write_text(code)
    Search.prepare_snapshot(work)
    node = {"node_id": -1, "revision": 0, "code_path": "snapshot/train_gpt_simple.py", "evaluations": [], **validate_code(work / "train_gpt_simple.py", project / "baseline/train_gpt_simple.py")}
    result = evaluate(project, args.root, node, 2, "infrastructure_smoke_not_research", save=lambda: atomic_json(args.root / "smoke-state.json", node))
    print(json.dumps({k: result.get(k) for k in ("completed", "n", "seeds", "loss_mean", "wall_seconds", "failure", "native_log_path")}, indent=2))
    if not result["completed"]:
        raise SystemExit(1)
    atomic_json(project / "preflight/gpu-ready.json", {"completed": True, "at": now(), "trial_count": 2, "evaluation_id": result["evaluation_id"], "baseline_sha256": digest(project / "baseline/train_gpt_simple.py"), "sandbox_sha256": digest(project / "nanorsi/sandbox.py"), "inner_sha256": digest(project / "runtime/inner.py"), "record_claim": False})


if __name__ == "__main__":
    main()
