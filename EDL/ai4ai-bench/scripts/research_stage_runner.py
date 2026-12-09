#!/usr/bin/env python3
"""CPU-only CC planning/review, with durable same-node conversation identity."""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsi.storage import atomic_json, read_json
from scripts.research_stage_hook import read_submission, submission_stat


def session_metrics(path: Path) -> dict:
    calls = []
    result = {}
    for line in path.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        for item in (event.get("message") or {}).get("content") or []:
            if isinstance(item, dict) and item.get("type") == "tool_use":
                calls.append({"id": item.get("id"), "name": item.get("name"), "input": item.get("input")})
        if event.get("type") == "result":
            result = event
    return {"tool_calls": calls, "tool_call_count": len(calls),
            "api_duration_ms": result.get("duration_api_ms"),
            "num_turns": result.get("num_turns"), "usage": result.get("usage")}


def file_delivery_prompt(instruction, target):
    instruction = instruction.replace('Only Read/Grep/Glob are available.',
        'Read/Grep/Glob inspect evidence; Write is limited to the submission file.')
    instruction = instruction.replace('Return JSON', f'Write JSON to {target}')
    instruction = instruction.replace('Return one JSON object', f'Write one JSON object to {target}')
    return instruction + f'''\nFILE SUBMISSION CONTRACT
Use Write to save the complete JSON object to {target}
You may Read and correct this file before ending. Evidence and source stay read-only.
The controller reads the file, never extracts JSON from your final reply.
End with a brief completion message, not another copy of the JSON.
A missing or invalid file blocks completion while time remains.
If the controller requests a correction, fix only the named delivery problem in
this same session. The original deadline and scientific task remain unchanged.
'''


def collect_stage_report(invoke, *, stage, instruction, output, evidence, deadline):
    """Correct one binding/content error in the same session and time window."""
    from rsi.report_contract import normalize_report_payload, REPORT_CONTRACT_REVISION
    from rsi.history_library import normalize_scientific_review
    for attempt in range(2):
        try:
            raw = invoke(instruction, attempt > 0)
            if stage != 'review':
                return raw
            atomic_json(output / f'raw-result-{attempt + 1:03d}.json', raw)
            result, warnings = normalize_report_payload(raw, evidence)
            normalize_scientific_review(result)
        except ValueError as exc:
            atomic_json(output / 'report-validation.json', {
                'revision': REPORT_CONTRACT_REVISION, 'status': 'rejected',
                'corrections': attempt, 'error': str(exc),
            })
            if attempt or time.time() >= deadline:
                raise
            expected = (read_json(evidence / 'evaluation-binding.json')['evaluation_id']
                        if stage == 'review' else None)
            instruction = (
                f'Correct the previous submission file only: {exc}.\n'
                + (f'The designated evaluation_id is {expected}. ' if expected else '')
                + 'Keep supported scientific content. Use Write to correct the file within the '
                'original deadline. Do not repeat JSON in the reply or rerun experiments.'
            )
            atomic_json(output / 'report-correction.json', {'instruction': instruction})
            continue
        atomic_json(output / 'report-validation.json', {
            'revision': REPORT_CONTRACT_REVISION, 'status': 'accepted',
            'corrections': attempt, 'warnings': warnings,
        })
        return result


def stage_materials(stage: str, history: Path, evidence: Path | None):
    """Planning sees the global library; review sees its self-contained bundle."""
    if stage == 'planning':
        return ['/history'], [(history, '/history', True)]
    if evidence is None or not (evidence / 'source').is_dir():
        raise ValueError('review requires its final source evidence bundle')
    return ['/review-evidence', '/workspace'], [
        (evidence, '/review-evidence', True),
        (evidence / 'source', '/workspace', True),
    ]


def planning_system_flags(stage, path):
    """Append the phase-scoped OEC policy without replacing CC's native system."""
    if path is None:
        return []
    if stage != 'planning':
        raise ValueError('planning-system is only valid for the planning stage')
    return ['--append-system-prompt', path.read_text(encoding='utf-8')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('ai4ai-root', 'history', 'output', 'instruction'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--evidence', type=Path)
    parser.add_argument('--stage', choices=['planning', 'review'], required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--effort', default='max')
    parser.add_argument('--docker-runtime', default='docker')
    parser.add_argument('--deadline-unix', type=float, required=True)
    parser.add_argument('--resume-home', type=Path)
    parser.add_argument('--resume-id')
    parser.add_argument('--planning-system', type=Path)
    args = parser.parse_args()
    system_flags = planning_system_flags(args.stage, args.planning_system)
    roots, scientific_mounts = stage_materials(args.stage, args.history, args.evidence)
    sys.path.insert(0, str(args.ai4ai_root / 'orchestrator'))
    import agent
    import egress
    spec = replace(agent.resolve('claude'), reasoning_effort=args.effort)
    key = spec.api_key()
    if not key: raise RuntimeError('Claude research stage has no configured credential')
    args.output.mkdir(parents=True, exist_ok=True)
    saved = read_json(args.output / 'session-state.json', {})
    resume_id = saved.get('session_id') or args.resume_id
    home = args.output / 'claude-home'
    if args.resume_home and not home.exists():
        if not args.resume_home.is_dir() or not resume_id:
            raise RuntimeError('same-node conversation is unavailable; no fresh-session fallback')
        shutil.copytree(args.resume_home, home)
    if resume_id and not home.is_dir():
        raise RuntimeError('conversation home missing; refusing a new session')
    session_id = resume_id or str(uuid.uuid4())
    uuid.UUID(session_id)
    control = args.output / 'control'
    control.mkdir(exist_ok=True)
    submission_root = args.output / 'submission' / args.stage
    submission_root.mkdir(parents=True, exist_ok=True)
    filename = 'action_plans.json' if args.stage == 'planning' else 'report.json'
    submission_path = submission_root / filename
    target = '/submission/' + filename
    atomic_json(control / 'stage.json', {'stage': args.stage, 'deadline_unix': args.deadline_unix,
                                       'roots': roots, 'submission': target, 'submission_kind': args.stage})
    shutil.copyfile(Path(__file__).with_name('research_stage_hook.py'), control / 'hook.py')
    handler = {'type': 'command', 'command': 'python3 /research-control/hook.py'}
    atomic_json(control / 'settings.json', {'hooks': {
        'PreToolUse': [{'matcher': '.*', 'hooks': [handler]}],
        'PostToolUse': [{'matcher': '.*', 'hooks': [handler]}],
        'Stop': [{'hooks': [handler]}],
    }})
    atomic_json(args.output / 'session-state.json', {'session_id': session_id, 'stage': args.stage, 'status': 'running'})
    network = 'rsi-research-' + uuid.uuid4().hex[:12]
    container = network
    runtime = shlex.split(args.docker_runtime)
    proxy = None
    started = time.time()
    log_path = args.output / ('session-' + uuid.uuid4().hex[:8] + '.jsonl')
    completed = None
    timed_out = False
    try:
        gateway = egress.create_network(network, runtime=args.docker_runtime)
        proxy = egress.EgressProxy(allowed_hosts=frozenset(spec.outbound_targets()), bind_host=gateway,
                                   log_path=args.output / 'egress.log')
        environment = spec.environment(key, proxy.start())
        environment.update(IS_SANDBOX='1', CLAUDE_CONFIG_DIR='/research-output/claude-home',
                           TMPDIR='/tmp', NVIDIA_VISIBLE_DEVICES='void', CUDA_VISIBLE_DEVICES='',
                           DISABLE_PROMPT_CACHING='1')
        mounts = [*scientific_mounts, (submission_root, '/submission', False),
                  (control, '/research-control', True),
                  (args.output, '/research-output', False), (spec.binary, spec.container_binary, True)]
        cmd = [*runtime, 'run', '--detach', '--rm', '--pull=never', '--read-only', '--name', container,
               '--network', network, '--cpus', '2', '--memory', '4g', '--pids-limit', '128',
               '--tmpfs', '/tmp:rw,nosuid,nodev,size=256m', '--workdir', '/workspace', '--entrypoint', 'sleep']
        if not args.evidence: cmd += ['--tmpfs', '/workspace:rw,nosuid,nodev,size=16m']
        for src, dst, ro in mounts:
            cmd += ['--mount', f'type=bind,src={src.resolve()},dst={dst}' + (',readonly' if ro else '')]
        for name in environment: cmd += ['--env', name]
        cmd += [args.image, 'infinity']
        launched = subprocess.run(cmd, env={**os.environ, **environment}, capture_output=True, timeout=30)
        if launched.returncode:
            raise RuntimeError('research container startup failed: ' + launched.stderr.decode(errors='replace')[-1200:])
        subprocess.run([*runtime, 'exec', container, 'bash', '-lc', spec.setup_command()],
                       check=True, capture_output=True, timeout=15)
        cli = [spec.container_binary, '--settings', '/research-control/settings.json', '--setting-sources', '',
               '--tools', 'Read,Grep,Glob,Write', '--allowedTools', 'Read', 'Grep', 'Glob', 'Write',
               '--dangerously-skip-permissions', '--disable-slash-commands', '--no-chrome',
               '--model', args.model, '--effort', args.effort, '--output-format', 'stream-json', '--verbose',
               *system_flags]
        def invoke(instruction, correction):
            nonlocal completed, timed_out
            prior_stat = submission_stat(submission_path)
            stage_config = read_json(control / 'stage.json')
            stage_config['submission_prior_stat'] = prior_stat
            atomic_json(control / 'stage.json', stage_config)
            instruction = file_delivery_prompt(instruction, target)
            if prior_stat is not None:
                instruction += ('\nThe previous submission is preserved. Read and rewrite it using Write; '
                                'an unchanged old file is not accepted.\n')
            injected = args.instruction if not correction else args.output / 'file-correction.md'
            injected.write_text(instruction, encoding='utf-8')
            session_args = ['--resume', session_id] if resume_id or correction else ['--session-id', session_id]
            command = [*runtime, 'exec', container, *cli, *session_args, '-p', instruction]
            with log_path.open('a') as log:
                try:
                    completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                               timeout=max(1, args.deadline_unix-time.time()))
                except subprocess.TimeoutExpired:
                    timed_out = True
                    completed = subprocess.CompletedProcess(command, 124)
                    # docker exec's client timeout does not stop its container process.
                    # Stop the writer before inspecting the final host-mounted file.
                    subprocess.run([*runtime, 'kill', container], check=True,
                                   capture_output=True, timeout=15)
            receipt = {'exit_code': completed.returncode, 'timed_out': timed_out,
                       'correction': correction, 'submission': filename}
            try:
                result = read_submission(submission_path, args.stage, prior_stat)
            except ValueError as exc:
                receipt.update(status='invalid', error=str(exc))
                raise
            else:
                receipt['status'] = 'received'
                return result
            finally:
                atomic_json(args.output / f'delivery-{2 if correction else 1:03d}.json', receipt)
        result = collect_stage_report(invoke, stage=args.stage, instruction=args.instruction.read_text(),
                                      output=args.output, evidence=args.evidence, deadline=args.deadline_unix)
        atomic_json(args.output / 'result.json', result)
        atomic_json(args.output / 'session-state.json', {'session_id': session_id, 'stage': args.stage,
                                                       'status': 'complete', 'log': log_path.name})
        return 0
    except subprocess.TimeoutExpired:
        timed_out = True
        raise
    finally:
        finished = time.time()
        atomic_json(args.output / 'timing.json', {'started_unix': started, 'finished_unix': finished,
                    'elapsed_seconds': finished-started, 'exit_code': completed.returncode if completed else None,
                    'timed_out': timed_out, 'session_id': session_id, 'resumed': bool(resume_id),
                    **(session_metrics(log_path) if log_path.is_file() else {})})
        subprocess.run([*runtime, 'rm', '-f', container], capture_output=True, timeout=15)
        if proxy: proxy.stop()
        egress.remove_network(network, runtime=args.docker_runtime)


if __name__ == '__main__':
    raise SystemExit(main())
