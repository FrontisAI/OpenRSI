"""Public immutable scientific evidence, separated from private controller state."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from nanorsi.evidence import evaluation_brief
from nanorsi.protocol import RECORD_BAR, SCREEN_BAR, SEEDS
from nanorsi.storage import atomic_json, canonical, digest, now, read_json
from nanorsi.research_index import node_index, build_comparisons, build_meta
from nanorsi.research_views import refresh_views
from nanorsi.search_materials import publish_search_history, scientific_projection


def capabilities(state=None):
    result = {"objective": "fewest train_steps with complete canonical fresh n=8 mean<3.27859",
            "record_bar": RECORD_BAR, "screen_bar": SCREEN_BAR, "seeds": list(SEEDS), "gpu_count": 8,
            "automatic_verification": False,
            "eight_seed_policy": "brain-requested only; latest complete canonical n=1 for SAME code/revision/steps must have loss strictly <3.27859; passing is permission to consider, not a trigger. Baseline node 0 uses n=1 calibration only: do not request its n=8 verification or screen-to-eight offset calibration",
            "memory_roles": {"meta.json": "cross-experiment aggregates", "node_index.json": "navigation and current evidence state",
                             "comparisons.json": "deterministic source/result contrasts", "experience_cards.jsonl": "exact immutable node reports"},
            "editable": ["optimizer", "init/hyperparameters except W&B", "get_lr", "literal train_steps"],
            "frozen": ["architecture", "loader", "batch/sequence/validation", "seeds", "compile", "loops", "all logging/print0"],
            "submission": "host-saved complete immutable train_gpt_simple.py; native exact edits or mechanical step change; no independent model report",
            "time_limit": None, "formal": False, "metrics": "(steps,loss,n), not scalar gains or family best",
            "repair_permissions": {"repair": "API exact edits; synchronous isolated CPU checks; evidence read-only; no GPU/data/network"},
            "observation_policy": "Optional source-bound new observations, including negative findings and attribution limits; absence never hides measured evidence or blocks source eligibility."}
    if (state or {}).get('evaluation_protocol') == 'cumulative-canonical-seeds-v1':
        result.pop('screen_bar', None)
        result.update(evaluation_protocol='cumulative-canonical-seeds-v1', single_seed_admission_gate=False,
            eight_seed_policy='Explicit brain request; n is cumulative target 1..8. Reuse identical code/budget/protocol evidence, train only missing canonical seeds. No single-seed loss admission gate. Full fixed eight-seed mean strictly <3.27859 and lower steps is required for a record; no lucky repeats. Baseline remains n=1 reference.',
            evidence_dependence='Cumulative prefixes overlap; reused measurements are not independent replications.')
    if (state or {}).get('evaluation_protocol') == 'independent-canonical-seed-sets-v1':
        from nanorsi.evaluation_policy import POLICY, DESCRIPTION
        result.pop('screen_bar', None)
        result.update(evaluation_protocol=POLICY, single_seed_admission_gate=False,
                      eight_seed_policy=DESCRIPTION,
                      evidence_dependence='Separate evaluations may share seed identities; no cross-set pooling or best-repeat selection.')
    return result


def copy_evidence(run, node, target, *, lean=False):
    """Whitelist scientific files only. Never copy homes, proxy sockets or GPU caches."""
    run, target = Path(run), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    atomic_json(target / "intent.json", {k: v for k, v in node.get("plan", {}).items() if k != "research_session"})
    atomic_json(target / "evidence.json", {"node_id": node["node_id"], "revision": node.get("revision"),
        "status": node.get("status"), "code_sha256": node.get("code_sha256"), "train_steps": node.get("train_steps"),
        "protocol_valid": node.get("protocol_valid"), "original_intent": read_json(target / "intent.json"),
        "submission_missing": node.get("submission_missing", False),
        "existing_8_seed_result": node.get("existing_8_seed_result"),
        "evaluations": node.get("evaluations", []), "repair_history": node.get("repair_history", []),
        "delivery_history": node.get("delivery_history", []),
        "note": "Measured facts supplied by controller. Training completion does not prove all intended mechanism branches ran."})
    directory = run / "nodes" / f"node-{node['node_id']:04d}"
    cpu_tests, phases = [], []
    for stage in sorted((directory / "cc").glob("stage-*")):
        receipt = read_json(stage / "receipt.json", {})
        if receipt.get("phase") not in {"design", "repair"}:
            continue
        phases.append({k: receipt.get(k) for k in ("phase", "started_at", "finished_at", "exit_code", "wall_seconds", "status")})
        pending = {}
        stream = stage / "stream.jsonl"
        if not stream.exists():
            continue
        for line in stream.read_text(errors="replace").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            for block in item.get("message", {}).get("content", []) or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use" and block.get("name") == "Bash":
                    pending[block["id"]] = block.get("input", {})
                elif block.get("type") == "tool_result" and block.get("tool_use_id") in pending:
                    cpu_tests.append({"phase": receipt["phase"], "command": pending[block["tool_use_id"]],
                        "is_error": block.get("is_error"), "output": block.get("content"),
                        "scope": "Actual CPU tool receipt; code-at-test identity is not independently instrumented. Not a GPU score or proof of the final scientific mechanism."})
    # Only CPU test receipts, never full conversations, homes or model prompts.
    atomic_json(target / "cpu-tests.json", cpu_tests)
    atomic_json(target / "phase-receipts.json", phases)
    for folder in ("submissions", "snapshots"):
        if (directory / folder).is_dir():
            for path in (directory / folder).rglob("*"):
                if path.is_file() and not path.is_symlink() and path.name in {"train_gpt_simple.py", "proposal.json", "proposal.txt"}:
                    destination = target / "attempts" / path.relative_to(directory)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination)
    for evaluation in node.get("evaluations", []):
        out = target / "evaluations" / evaluation["evaluation_id"]
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(out / "receipt.json", evaluation)
        for key, name in (("log_path", "stdout.log"), ("native_log_path", "native.log")):
            if evaluation.get(key):
                source = (run / evaluation[key]).resolve()
                if not source.is_relative_to(run.resolve()):
                    raise RuntimeError("evidence escaped run")
                if source.is_file():
                    shutil.copyfile(source, out / name)
    if node.get("existing_8_seed_result"):
        reference = node["existing_8_seed_result"]
        receipt = run / "evaluations" / reference["evaluation_id"] / "receipt.json"
        atomic_json(target / "same-code-eight-seed-reference.json", read_json(receipt))
    for parent in node.get("parent_ids", []):
        report = run / "history/nodes" / f"node-{parent:04d}"
        if report.is_dir():
            shutil.copytree(report / "source", target / "parents" / f"node-{parent:04d}" / "source", dirs_exist_ok=True)
            atomic_json(target / "parents" / f"node-{parent:04d}" / "report.json", scientific_projection(read_json(report / "report.json")))
    # Curated selected-source family references, not a global-history mount in report.
    selected_reports = [read_json(p) for p in (target / "parents").glob("*/report.json")]
    atomic_json(target / "family-profiles.json", [{"family": r["science"]["method"]["family"],
        "selected_source": r["node_id"], "method": r["science"]["method"]} for r in selected_reports])
    if lean:
        for path in target.rglob('*.json'):
            atomic_json(path, scientific_projection(read_json(path)))


def normalize_report(value):
    if not isinstance(value, dict):
        raise ValueError("report must be a JSON object")
    method = value.get("method")
    if not isinstance(method, dict) or any(not isinstance(method.get(k), str) or not method[k].strip() for k in ("family", "summary")):
        raise ValueError("report requires one actual family and scientific summary")
    for container, key in ((method, "tags"), (value, "limitations"), (value, "evidence")):
        if not isinstance(container.get(key), list) or any(not isinstance(x, str) for x in container[key]):
            raise ValueError("invalid report " + key)
    if value.get("plan_alignment") not in {"matched", "partial", "diverged", "unknown"}:
        raise ValueError("invalid plan_alignment")
    if not isinstance(value.get("lessons"), list) or any(not isinstance(x, dict) or any(not isinstance(x.get(k), str) or not x[k].strip() for k in ("observation", "scope")) for x in value["lessons"]):
        raise ValueError("lessons must be empty or contain nonempty observation and scope")
    if value['lessons'] and not any(x.strip() for x in value['evidence']):
        raise ValueError("nonempty lessons require supporting evidence; omit unsupported insights")
    for key in ("implementation_executed", "baseline_equivalent"):
        v = value.get(key)
        if isinstance(v, str) and v.lower() in {"true", "false", "unknown", "null"}:
            v = {"true": True, "false": False, "unknown": None, "null": None}[v.lower()]
        if v is not None and type(v) is not bool:
            raise ValueError("report " + key + " must be bool or null")
        value[key] = v
    result = {k: value[k] for k in ("method", "implementation_executed", "plan_alignment", "baseline_equivalent", "limitations", "lessons", "evidence")}
    # Remove only exact repetitions. Distinct scoped findings are never merged/truncated.
    result['method'] = dict(result['method'])
    result['method']['tags'] = list(dict.fromkeys(result['method']['tags']))
    for key in ('limitations', 'evidence'):
        result[key] = list(dict.fromkeys(result[key]))
    result['lessons'] = list({canonical(x): x for x in result['lessons']}.values())
    return result


def factual_report(node, scientific, usage=None):
    return {"schema_version": "nanogpt-v695", "node_id": node["node_id"], "revision": node.get("revision"),
            "parent_ids": node.get("parent_ids", []), "operation": node.get("operation"),
            "intent": {k: v for k, v in node.get("plan", {}).items() if k != "research_session"},
            "science": scientific, "experiment": {"train_steps": node.get("train_steps"), "code_sha256": node.get("code_sha256"),
                "protocol_valid": node.get("protocol_valid"), "status": node.get("status"), "training_completed": node.get("training_completed"), "results": [evaluation_brief(e) for e in node.get("evaluations", [])]},
            "execution": {"repair_history": node.get("repair_history", []), "stage_seconds": node.get("stage_seconds", {}),
                "evaluations": [{k: e.get(k) for k in ("evaluation_id", "started_at", "finished_at", "wall_seconds", "gpu_hours")} for e in node.get("evaluations", [])], "token_usage": usage},
            "reported_at": now()}


def publish_node(run, node, scientific, usage=None):
    run = Path(run)
    target = run / "history/nodes" / f"node-{node['node_id']:04d}"
    if target.exists():
        return read_json(target / "report.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="publish-", dir=target.parent) as temp:
        temporary = Path(temp) / "package"
        (temporary / "source").mkdir(parents=True)
        code = run / node["code_path"]
        if code.is_symlink() or digest(code) != node["code_sha256"]:
            raise RuntimeError("cannot publish changed candidate")
        shutil.copyfile(code, temporary / "source/train_gpt_simple.py")
        copy_evidence(run, node, temporary / "details")
        report = factual_report(node, scientific, usage)
        atomic_json(temporary / "report.json", report)
        temporary.rename(target)
    return report


def publish_assessment(run, node, event, scientific=None, usage=None):
    run = Path(run)
    target = run / "history/evaluations" / event["evaluation_id"]
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="assessment-", dir=target.parent) as temp:
        directory = Path(temp) / "package"
        directory.mkdir()
        atomic_json(directory / "report.json", {"node_id": node["node_id"], "evaluation": evaluation_brief(event), "science": scientific, "token_usage": usage,
                    "source_ref": f"nodes/node-{node['node_id']:04d}/source/train_gpt_simple.py"})
        copy_evidence(run, node, directory / "details")
        directory.rename(target)


def publish_history(run, state, usage):
    from nanorsi.report_guard import failure_resolved, technical_failures
    root = Path(run) / "history"
    root.mkdir(exist_ok=True)
    atomic_json(root / "scientific_capabilities.json", capabilities(state))
    reports = [read_json(p) for p in sorted((root / "nodes").glob("node-*/report.json"))]
    # Exact immutable reports, not a second model-written compressed experience card.
    contents = "".join(canonical(r) + "\n" for r in reports)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=root, delete=False) as handle:
        handle.write(contents)
        temporary = Path(handle.name)
    temporary.replace(root / "experience_cards.jsonl")
    failures = []
    for node in state["nodes"]:
        for failure in technical_failures(node):
            failures.append({"node_id": node["node_id"], **{k: failure.get(k) for k in ("at", "revision", "stage", "error")},
                "resolved_by_later_full_training": failure_resolved(node, failure),
                "scope": "technical resolution only; not evidence of scientific improvement", "details": f"nodes/node-{node['node_id']:04d}/details/"})
    atomic_json(root / "failure.json", failures)
    index = node_index(run, state)
    comparisons = build_comparisons(run, state)
    atomic_json(root / "node_index.json", index)
    atomic_json(root / "comparisons.json", comparisons)
    atomic_json(root / "meta.json", build_meta(run, state, usage, index, comparisons))
    search_history = publish_search_history(run, root, state)
    refresh_views(run, state)
    return search_history
