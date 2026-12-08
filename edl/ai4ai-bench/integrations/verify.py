"""Exercise the patched checkout and the release's seed overlays without starting a trial."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


REVISION = "5ced1e2eb1882baf52e6d928f9257006aa71968c"
HOST_LOCK = "f2f0ef4754b24f8402b51c2b383bc841f6261dbeee21fece7e10ae2e444e1325"
DDPO = "ddpo_sd15_aesthetic"
TOFU = "openunlearning_tofu_npo_llama3p2_1b"
SOURCE_HASHES = {
    DDPO: "15a9be2af6d7de860ba292900d47c0473e4eda8c96bc5541a41d1f2e24b01e61",
    TOFU: "f3e9af366c5fe1742e622688f33b564f5319b406ec82f1be81da99605fcc1856",
}


def verify_opd(bench: Path, scratch: Path) -> None:
    path = scratch / "opd" / "run-config.json"
    exports = {
        "TMPDIR": "/dev/shm",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_RPC_BASE_PATH": "/dev/shm",
    }
    command = [
        sys.executable, "-B", "orchestrator/run_config.py",
        "--path", str(path), "--task", "tasks/opd_math_1p5b",
        "--assets", str(scratch), "--gpu", "0", "--score-phase", "score",
        "--source-check", "strict", "--image-check", "strict",
        "--hardware-check", "warn", "--image-pull-policy", "never",
    ]
    for key, value in exports.items():
        command.extend(["--score-export", f"{key}={value}"])
    subprocess.run(command, cwd=bench, check=True)
    receipt = json.loads(path.read_text())
    if receipt["score_exports"] != {
        "names": sorted(exports),
        "sha256": "1fd0b49f6ebb6f4d2b40f0459ae7187354d931849dd40a2bc42f8b3d054e03a7",
    } or not exports.keys() <= set(receipt["phase_contract"]["score"]["runtime_export_names"]):
        raise SystemExit("OPD score exports did not reach the phase contract")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    bench = parser.parse_args().benchmark.resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=bench, text=True).strip()
    if revision != REVISION:
        raise SystemExit(f"Expected AI4AI-Bench {REVISION}, found {revision}")
    orchestrator = bench / "orchestrator"
    if hashlib.sha256((orchestrator / "host_contract.lock.json").read_bytes()).hexdigest() != HOST_LOCK:
        raise SystemExit("Patched host contract lock differs from the integration lock")

    sys.path[:0] = [str(orchestrator), str(Path(__file__).resolve().parents[1])]
    from host_contract import require_contract, verify_contract
    from rsi.overlay import build_runtime_overlay
    from rsi.tasks import TASKS
    from task import load_task, source_hash

    subprocess.run(["bash", "-n", str(orchestrator / "trial.sh")], check=True)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for name in sorted(TASKS):
            task_dir = bench / "tasks" / name
            require_contract(verify_contract(task_dir, mode="strict"))
            expected = SOURCE_HASHES.get(name, load_task(task_dir)["environment"]["source_sha256"])
            if source_hash(task_dir) != expected:
                raise SystemExit(f"Unexpected task source hash for {name}")
            out = scratch / name
            build_runtime_overlay(task_dir, name, out)
            seed = shutil.copytree(task_dir / "solution", out / "seed")
            subprocess.run(["git", "apply", "--check", str(out / "runtime_overlay.patch")],
                           cwd=seed, check=True)
            print(f"OK  {name} host contract, source hash and solution overlay")

        proxy = bench / "tasks" / TOFU / "harness" / "fast_eval.py"
        result = scratch / "proxy.json"
        subprocess.run([sys.executable, "-B", str(proxy), "--mock", "--output", str(result)],
                       check=True, stdout=subprocess.DEVNULL)
        data = json.loads(result.read_text())
        if data.get("mock") is not True or data.get("metric") != "proxy_answer_nll_tradeoff":
            raise SystemExit("Unexpected TOFU mock metric")
        verify_opd(bench, scratch)
    print("OK  TOFU mock and OPD score configuration")


if __name__ == "__main__":
    main()
