#!/usr/bin/env python3
"""Exercise native planning, evidence inspection and exact edits without training."""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanorsi import executor, oec_loop
from nanorsi.client import Credentials, ToolClient
from nanorsi.evaluation_policy import POLICY as EVALUATION_POLICY
from nanorsi.history import publish_history
from nanorsi.ledger import Ledger
from nanorsi.protocol import validate_code
from nanorsi.research_index import budget_independent_ast
from nanorsi.science import POLICY, publish_facts
from nanorsi.storage import atomic_json, now, read_json
from nanorsi.version import source_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env", type=Path, required=True)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    root = args.output.resolve()
    if project / "preflight" not in root.parents:
        parser.error("--output must be a new directory under preflight/")
    credentials = Credentials.load(args.env)
    root.mkdir(parents=True, exist_ok=False)
    manifest = source_manifest(project)
    ledger = Ledger(root)
    reference = project / "baseline/train_gpt_simple.py"
    shutil.copyfile(reference, root / "baseline.py")
    baseline = {
        "node_id": 0, "revision": 0, "parent_ids": [], "operation": "baseline", "status": "baseline",
        "code_path": "baseline.py", "evaluations": [], "method_families": ["muon_adamw_linear_cooldown"],
        "mechanism": "Untrained infrastructure reference", **validate_code(root / "baseline.py", reference),
    }
    state = {
        "evidence_policy": POLICY, "evaluation_protocol": EVALUATION_POLICY, "nodes": [baseline],
        "round": 1, "status": "infrastructure", "record_events": [],
        "record": {"train_steps": 3290, "internally_verified": False},
        "decision_progress": (
            'First inspect(kind="index") to confirm the source. Submit the following single '
            'improve_direction experiment from node 0 with implementation="edit" and train_steps=2. '
            'Change the default cooldown_frac in set_hparams from 0.7 to 0.6 to test a shorter '
            'decay period. Preserve every other recipe setting. No measurements are available.'
        ),
    }
    publish_facts(root, state, baseline)
    publish_history(root, state, {})
    plans = oec_loop.plan(root, state, ToolClient(credentials, ledger), ledger, 1)
    expected_route = {"operation": "improve_direction", "primary_node": 0,
                      "implementation": "edit", "train_steps": 2}
    if len(plans) != 1 or any(plans[0].get(k) != value for k, value in expected_route.items()):
        raise RuntimeError("Preflight did not receive the requested experiment")
    node = {"node_id": 1, "revision": 0, "parent_ids": [0], "operation": "improve_direction",
            "plan": plans[0], "status": "created", "evaluations": [], "repair_history": []}
    state["nodes"].append(node)
    source, _, receipt = executor.implement(project, root, node, state, credentials, ledger)
    code = source.read_text()
    expected = reference.read_text().replace("cooldown_frac=0.7", "cooldown_frac=0.6")
    if (receipt["backend"] != "api-edits" or validate_code(source, reference)["train_steps"] != 2
            or budget_independent_ast(code) != budget_independent_ast(expected)):
        raise RuntimeError("Preflight candidate did not implement the requested cooldown edit")
    messages = read_json(root / "planning/round-00001/native-session.json")["messages"]
    inspect_ids = {b["id"] for m in messages if m["role"] == "assistant" for b in m["content"]
                   if b.get("name") == "inspect" and b["input"].get("kind") == "index"}
    if not any(b.get("tool_use_id") in inspect_ids and not b.get("is_error")
               for m in messages if m["role"] == "user" and isinstance(m["content"], list)
               for b in m["content"]):
        raise RuntimeError("Preflight requires a successful index query before planning the edit")
    if manifest != source_manifest(project):
        raise RuntimeError("Source changed during live preflight")
    atomic_json(project / "preflight/lite-ready.json", {
        "completed": True, "mode": "live-native-infrastructure-only", "configuration": credentials.public(),
        "harness_manifest": manifest, "api_effort": credentials.effort, "native_tool_loop": True,
        "exact_edit_delivery": True, "gpu_runs": 0, "finished_at": now(),
        "scope": "Native API planning and design. GPU execution and STOP are checked separately.",
    })


if __name__ == "__main__":
    main()
