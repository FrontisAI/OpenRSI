#!/usr/bin/env python3
"""Apply and self-test the immutable v6 skeleton in official task images."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.overlay import RUNTIME_DIRECTORY, build_runtime_overlay
from rsi.tasks import TASKS, get_task


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ai4ai-root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--image-map", type=Path, required=True)
    parser.add_argument("--docker-runtime", default="docker")
    parser.add_argument("--scratch-root", type=Path, default=Path("/tmp"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--task", action="append", choices=sorted(TASKS))
    args = parser.parse_args()

    images = json.loads(args.image_map.read_text(encoding="utf-8"))
    runner = args.ai4ai_root / "orchestrator" / "runner.py"
    environment = os.environ | {"AI4AI_DOCKER": args.docker_runtime}
    results: list[dict[str, object]] = []
    args.scratch_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="superrsi-v6-image-check-", dir=args.scratch_root) as tmp:
        root = Path(tmp)
        for task_name in args.task or sorted(TASKS):
            spec = get_task(task_name)
            task_dir = spec.task_dir(args.ai4ai_root)
            out, logs = root / task_name / "out", root / task_name / "logs"
            out.mkdir(parents=True)
            logs.mkdir(parents=True)
            overlay = build_runtime_overlay(task_dir, task_name, root / task_name / "overlay")
            (out / "runtime_overlay.patch").write_bytes(overlay.path.read_bytes())
            mock_output = out / "fast-eval-mock.json"
            mock_output_flag = (
                "--output"
                if task_name == "openunlearning_tofu_npo_llama3p2_1b"
                else "--out"
            )
            mock_extra = "--questions 1" if task_name == "opd_math_1p5b" else ""
            shell = (
                "set -euo pipefail\n"
                "git -C /workspace apply --check /out/runtime_overlay.patch\n"
                "git -C /workspace apply /out/runtime_overlay.patch\n"
                "bash -n /workspace/run.sh\n"
                f"PYTHONPATH=/workspace python3 -m {RUNTIME_DIRECTORY}.protocol "
                f"--task {shlex.quote(task_name)} --self-test\n"
                "python3 /opt/harness/fast_eval.py --mock "
                f"{mock_output_flag} /out/{mock_output.name} {mock_extra}\n"
                f"test -s /out/{mock_output.name}\n"
            )
            command = [
                "python3", str(runner), "explore",
                "--task", str(task_dir), "--image", str(images[task_name]),
                "--assets", str(spec.resolve_assets(args.assets)),
                "--out", str(out), "--logs", str(logs), "--gpu", str(args.gpu),
                "--timeout", str(args.timeout), "--source-check", "warn",
                "--image-check", "strict", "--hardware-check", "off",
                "--image-pull-policy", "missing", "--", "bash", "-lc", shell,
            ]
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=args.timeout + 60,
                env=environment,
            )
            valid = (
                completed.returncode == 0
                and '"ok": true' in completed.stdout.lower()
                and mock_output.is_file()
                and mock_output.stat().st_size > 0
            )
            results.append({
                "task": task_name,
                "image": images[task_name],
                "overlay_sha256": overlay.sha256,
                "valid": valid,
                "fast_eval_mock": "pass" if mock_output.is_file() else "missing",
                "exit_code": completed.returncode,
                "log_tail": (completed.stdout + completed.stderr)[-2000:],
            })
            print(f"{task_name}: {'PASS' if valid else 'FAIL'}", flush=True)

    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if all(item["valid"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
