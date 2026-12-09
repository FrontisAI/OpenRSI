from __future__ import annotations

import subprocess
import copy
import time
import uuid
from pathlib import Path

from nanorsi.protocol import parse_log, validate_code, require_eight_seed_candidate, require_eight_seed_screen, NonfiniteLoss
from nanorsi.evaluation_policy import POLICY, existing_set, require_requestable
from nanorsi.sandbox import namespace, run_process
from nanorsi.storage import Lease, atomic_json, digest, now, read_json


class InfrastructureError(RuntimeError):
    pass


def evaluate(project, run, node, n, kind, *, save, plan_id=None):
    if type(n) is not int or not 1 <= n <= 8:
        raise ValueError("n must be 1..8")
    project, run = Path(project), Path(run)
    code = run / node["code_path"]
    audit = validate_code(code, project / "baseline/train_gpt_simple.py")
    if audit["code_sha256"] != node["code_sha256"] or audit["train_steps"] != node["train_steps"]:
        raise RuntimeError("immutable code/steps mismatch before evaluation")
    state = read_json(run/'state.json', {})
    independent = state.get('evaluation_protocol') == POLICY
    if state.get('evaluation_protocol') == 'cumulative-canonical-seeds-v1':
        raise ValueError('Resume cumulative evaluations with the original harness')
    if n == 8:
        if kind != "brain_requested":
            raise ValueError("n=8 is allowed only through explicit brain-requested evaluate_existing(8)")
        require_eight_seed_candidate(node["node_id"])
        if not independent:
            require_eight_seed_screen(node)
    if independent:
        nodes = state.get('nodes', [node])
        require_requestable(nodes, node, n)
        previous = existing_set(nodes, node, n)
        if previous:
            owner, original = previous
            if owner['node_id'] == node['node_id']:
                return next(e for e in node['evaluations'] if e['evaluation_id'] == original['evaluation_id'])
            reused = copy.deepcopy(original)
            reused.update(evaluation_id='eval-' + uuid.uuid4().hex[:12], revision=node['revision'],
                          kind=kind, plan_id=plan_id, measurement_reuse_only=True,
                          new_seed_count=0, reused_seed_count=n, wall_seconds=0, gpu_hours=0,
                          started_at=now(), finished_at=now(), was_record_at_completion=False,
                          reused_from=[{'node_id': owner['node_id'], 'evaluation_id': original['evaluation_id']}])
            reused['measurement_refs'] = original.get('measurement_refs') or [
                {'node_id': owner['node_id'], 'evaluation_id': original['evaluation_id'],
                 'seed': t['seed']} for t in original['trials']]
            node.setdefault('evaluations', []).append(reused)
            atomic_json(run/'evaluations'/reused['evaluation_id']/'receipt.json', reused)
            save()
            return reused
    event = {"evaluation_id": "eval-" + uuid.uuid4().hex[:12], "plan_id": plan_id, "revision": node["revision"], "n": n, "kind": kind, "train_steps": node["train_steps"], "code_sha256": node["code_sha256"], "protocol_valid": True, "completed": False, "status": "pending", "started_at": now()}
    if independent:
        event.update(evaluation_protocol=POLICY, requested_new_seed_count=n,
                     new_seed_count=0, reused_seed_count=0, seed_start=0, seed_stop=n)
    output = run / "evaluations" / event["evaluation_id"]
    output.mkdir(parents=True)
    log = output / "stdout.log"
    event["log_path"] = str(log.relative_to(run))
    node.setdefault("evaluations", []).append(event)
    save()
    execution_started = None
    try:
        # A server-wide lock serializes every trial set from this harness.
        with Lease("/tmp/superrsi-nanogpt-gpu-0-7.lock"):
            occupied = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
            if occupied:
                raise InfrastructureError("GPU compute processes already active; no launch, no code repair")
            event["status"] = "running"
            save()
            argv = namespace(project, code.parent, writable=False, gpu=True, output=output)
            argv += ["/usr/bin/python3", "/opt/inner.py", "--", "/usr/bin/env", "torchrun", "--nnodes=1", "--nproc_per_node=8", "--master_addr=127.0.0.1", "--master_port=29500", "train_gpt_simple.py", str(n)]
            execution_started = time.monotonic()
            outcome = run_process(argv, log, run / "active.json", run / "STOP", kind="training", identity={"node_id": node["node_id"], "evaluation_id": event["evaluation_id"]})
            event.update(outcome, gpu_hours=outcome["wall_seconds"] * 8 / 3600)
            if digest(code) != node["code_sha256"]:
                raise RuntimeError("code changed during evaluation")
            result = parse_log(log.read_text(errors="replace"), node["train_steps"], n)
            if outcome["exit_code"] != 0:
                raise RuntimeError(f"training exit {outcome['exit_code']}")
            native = list((output / "logs").glob("*.txt"))
            if len(native) != 1 or "with world_size 8" not in native[0].read_text(errors="replace"):
                raise RuntimeError("missing canonical 8-GPU native log")
            event.update(result, status="complete", native_log_path=str(native[0].relative_to(run)))
            if independent:
                event.update(new_seed_count=n, measurement_refs=[
                    {'evaluation_id': event['evaluation_id'], 'node_id': node['node_id'],
                     'revision': node['revision'], 'log_path': event['log_path'], 'seed': t['seed']}
                    for t in result['trials']])
    except KeyboardInterrupt:
        event.update(status="cancelled", completed=False, failure_origin="controller_stop",
                     cancellation_reason="Controller interrupted; incomplete trial retained, not scientific evidence")
        raise
    except InfrastructureError as error:
        event.update(status="infrastructure_blocked", failure=str(error), completed=False)
        raise
    except (RuntimeError, ValueError, subprocess.SubprocessError) as error:
        event.update(status="failed", failure=str(error), completed=False)
        if isinstance(error, NonfiniteLoss):
            event['failure_detail'] = error.diagnostic
    finally:
        if execution_started is not None and 'wall_seconds' not in event:
            event['wall_seconds'] = time.monotonic() - execution_started
            event['gpu_hours'] = event['wall_seconds'] * 8 / 3600
        event["finished_at"] = now()
        atomic_json(output / "receipt.json", event)
        save()
    return event
