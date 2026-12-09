#!/usr/bin/env bash
set -euo pipefail
umask 077

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
env_file=${RSI_ENV_FILE:-"$repo/.env"}
if [[ -n ${RSI_ENV_FILE:-} || -f $env_file ]]; then
    set -a
    source "$env_file"
    set +a
fi
exec python3 - "$repo" "$@" <<'PY'
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

repo = Path(sys.argv.pop(1))
sys.path.insert(0, str(repo))
from rsi.run_layout import runtime_root
from rsi.tasks import TASKS


def configured_path(name, default):
    return Path(os.environ.get(name) or default).expanduser().resolve()


parser = argparse.ArgumentParser(
    prog="start_task.sh",
    description="Launch a CC OEC Explore search in the background.",
    epilog="Paths: AI4AI_ROOT, AI4AI_ASSETS, RSI_RUN_ROOT, "
           "RSI_IMAGE_MAP, RSI_BASELINE_CACHE, AI4AI_DOCKER. "
           "Optional shell configuration: RSI_ENV_FILE (default: repository .env).",
)
parser.add_argument("model", help="model identifier passed to Claude Code")
parser.add_argument("task", choices=sorted(TASKS))
parser.add_argument("output", nargs="?", type=Path, help="run root (default: RSI_RUN_ROOT or repo/runs)")
parser.add_argument("--reasoning-effort", default="medium")
parser.add_argument("--initial-drafts", type=int, choices=range(4), default=2)
parser.add_argument("--explore-seconds", type=int, default=14400)
parser.add_argument("--formal-seconds", type=int, default=21600)
parser.add_argument("--timing-config", type=Path)
parser.add_argument("--auto-formal", action=argparse.BooleanOptionalAction, default=False)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--dry-run", action="store_true", help="print search configuration as JSON")
mode.add_argument("--check", action="store_true", help="check local launch prerequisites and exit")
args = parser.parse_args()
model, task = args.model, args.task
if not model.strip():
    parser.error("model must be nonempty")
effort, initial_drafts = args.reasoning_effort, args.initial_drafts
explore_seconds, formal_seconds = args.explore_seconds, args.formal_seconds
auto_formal, timing_config = args.auto_formal, args.timing_config
output = (args.output or configured_path("RSI_RUN_ROOT", repo / "runs")).expanduser().resolve()
ai4ai = configured_path("AI4AI_ROOT", repo / ".local" / "AI4AI-Bench")
assets = configured_path("AI4AI_ASSETS", repo / ".local" / "assets")
docker = os.environ.get("AI4AI_DOCKER") or "docker"
cmd = [sys.executable, "-u", str(repo / "scripts/run_search.py"),
       "--task", task, "--model", model, "--reasoning-effort", effort,
       "--ai4ai-root", str(ai4ai),
       "--assets", str(assets), "--run-root", str(output),
       "--gpu", "auto", "--budget-seconds", str(explore_seconds),
       "--initial-drafts", str(initial_drafts), "--formal-budget-seconds", str(formal_seconds),
       "--docker-runtime", docker, "--source-check", "strict",
       "--auto-formal" if auto_formal else "--no-auto-formal"]
if os.environ.get("RSI_BASELINE_CACHE"):
    cmd += ["--baseline-cache", str(Path(os.environ["RSI_BASELINE_CACHE"]).expanduser().resolve())]
if os.environ.get("RSI_IMAGE_MAP"):
    cmd += ["--image-map", str(Path(os.environ["RSI_IMAGE_MAP"]).expanduser().resolve())]
if timing_config:
    cmd += ["--timing-config", str(timing_config.expanduser().resolve())]
if args.dry_run:
    os.execv(cmd[0], cmd + ["--dry-run"])


def fail(message):
    raise SystemExit("Launch failed: " + message)


try:
    result = subprocess.run(cmd + ["--dry-run"], stdout=subprocess.PIPE, text=True, timeout=60)
    if result.returncode:
        fail("invalid search configuration (see dry-run error above)")
    config = json.loads(result.stdout)
    from rsi.search import SearchController
    task_dir = Path(config["task_dir"])
    SearchController.audit_task_source(task_dir)
    sys.path.insert(0, str(ai4ai / "tools"))
    from verify_assets import verify_task
    report = verify_task(task_dir, Path(config["assets"]), include_hashes=False)
    if report["status"] != "ok":
        fail("invalid task assets: " + "; ".join(
            f"{row['alias']}: {', '.join(row['problems'])}"
            for row in report["aliases"] if row["status"] != "ok"))
    if not config["gpu_pool"]:
        fail("no GPU reported by nvidia-smi")
    subprocess.run([docker, "info"], stdout=subprocess.DEVNULL, check=True, timeout=20)
    subprocess.run([docker, "image", "inspect", config["image"]], stdout=subprocess.DEVNULL,
                   check=True, timeout=20)
    orchestrator = ai4ai / "orchestrator"
    if not (orchestrator / "runner.py").is_file():
        fail(f"missing AI4AI runner in {orchestrator}")
    sys.path.insert(0, str(orchestrator))
    import agent
    spec = agent.resolve("claude")
    if not spec.api_key():
        fail("configure ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN")
    if not os.access(spec.binary, os.X_OK):
        fail(f"Claude Code executable is unavailable: {spec.binary}")
except (OSError, ImportError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
    fail(str(exc))

profile = config["timing_profile"]
print(f"Task={task} model={model} effort={effort} output={output}", flush=True)
print(f"Admission window={config['budget']['explore_admission_seconds']}s, "
      f"baseline={config['budget']['baseline_mode']} (configuration estimate), "
      f"auto-formal={auto_formal}, formal budget={formal_seconds}s", flush=True)
if args.check:
    print("Local preflight passed. No model calls or training were started.")
    raise SystemExit(0)

launch = output / 'launches' / (task + '-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
                              + '-' + uuid.uuid4().hex[:8])
launch.mkdir(parents=True, exist_ok=False)
(launch / 'timing.json').write_text(json.dumps({
    'budget': config['budget'], 'timing_profile': profile,
    'formal_replay': config['formal_replay'],
}, ensure_ascii=False, indent=2) + '\n')
log_path = launch / 'controller.log'
task_root = output / task
before = set(task_root.glob('search-*'))
try:
    with log_path.open('xb') as log:
        process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
except OSError:
    fail(f'could not start controller; see {log_path}')
(launch / 'controller.pid').write_text(str(process.pid) + '\n')
(launch / 'launch.json').write_text(json.dumps({
    'pid': process.pid, 'model': model, 'reasoning_effort': effort, 'task': task,
    'auto_formal': auto_formal,
    'formal_budget_seconds': formal_seconds,
    'explore_budget_seconds': explore_seconds,
    'timing_config': str(timing_config.expanduser().resolve()) if timing_config else None,
    'timing_profile': profile,
    'initial_drafts': initial_drafts,
    'output': str(output), 'command': cmd,
    'started_unix': time.time(), 'log': str(log_path),
}, ensure_ascii=False, indent=2) + '\n')
print(f'Controller PID: {process.pid}\nLog: {log_path}', flush=True)
print('Waiting up to 30 seconds for initialization.', flush=True)
for _ in range(30):
    if process.poll() is not None:
        fail(f'controller exited with status {process.returncode}; see {log_path}')
    for search in set(task_root.glob('search-*')) - before:
        state_file = runtime_root(search) / 'state.json'
        try:
            state = json.loads(state_file.read_text())
        except (OSError, ValueError):
            continue
        if state.get('controller_pid') != process.pid:
            continue
        planning = list(state.get('planning', {}).values())
        if any(x.get('status') == 'planner_failed' for x in planning):
            fail(f'planning failed; see {runtime_root(search)}/planning and {log_path}')
        if state.get('baseline') and (planning or state.get('nodes')):
            print(f'Search initialized.\n'
                  f'GPU: {state.get("gpu")}\nRun: {search}', flush=True)
            raise SystemExit(0)
    time.sleep(1)
print(f'Controller is running; initialization is pending. See {log_path}')
PY
