import hashlib
import json
from pathlib import Path

import pytest

from nanorsi.brain import Toolbox
from nanorsi.evidence import context
from nanorsi.ledger import Ledger
from nanorsi.storage import Lease


def state(tmp_path):
    code = "complete code"
    (tmp_path / "a.py").write_text(code)
    sha = hashlib.sha256(code.encode()).hexdigest()
    return {"nodes": [{"node_id": i, "code_path": "a.py", "code_sha256": sha, "revision": 0, "parent_ids": [] if i == 0 else [0], "status": "baseline" if i == 0 else "complete", "method_families": ["same_family"], "train_steps": 3200 + i, "protocol_valid": True, "evaluations": []} for i in range(3)], "record": {"train_steps": 3290}}


def new_plan(**extra):
    return {"operation": "improve_direction", "primary_node": 1, "method_families": ["same_family"], "target_component": "schedule", "research_question": "Does the schedule help?", "mechanism_hypothesis": "Maintain early learning and cool down smoothly", "evidence_basis": ["node 1 is a completed screen"], "preserve": ["architecture"], "required_observations": ["final loss"], **extra}


def test_sources_are_not_unique_family_representatives(tmp_path):
    box = Toolbox(tmp_path, state(tmp_path), {})
    assert box.validate([new_plan()])  # Optional reading is not a source identity gate.
    assert box.validate([new_plan(operation="crossover", secondary_node=2, compatibility="share frozen architecture")])


def test_evaluate_existing_is_pure_and_arbitrary_n(tmp_path):
    s = state(tmp_path)
    from nanorsi.protocol import SEEDS
    node = s["nodes"][1]
    node["evaluations"].append({"n": 1, "completed": True, "protocol_valid": True,
                               "revision": node["revision"], "code_sha256": node["code_sha256"],
                               "train_steps": node["train_steps"], "seeds": [SEEDS[0]], "loss_mean": 3.277})
    before = json.dumps(s, sort_keys=True)
    box = Toolbox(tmp_path, s, {})
    plans = box.validate([{"operation": "evaluate_existing", "node_id": 1, "n": 8, "reason": "verify near-miss"}])
    assert plans[0]["n"] == 8
    assert json.dumps(s, sort_keys=True) == before
    with pytest.raises(ValueError):
        box.validate([{"operation": "evaluate_existing", "node_id": 1, "n": 9, "reason": "x"}])


def test_evidence_has_two_dimensional_candidates_not_scalar_meta(tmp_path):
    c = context(state(tmp_path), {})
    forbidden = {"score", "rank", "best_score", "representative_node", "delta_vs_parent", "delta_vs_global_best", "improve_rate", "selection_fitness", "novelty"}
    def keys(value):
        if isinstance(value, dict):
            return set(value) | set().union(*(keys(x) for x in value.values()))
        if isinstance(value, list):
            return set().union(*(keys(x) for x in value)) if value else set()
        return set()
    assert not keys(c) & forbidden
    assert c["method_families"][0]["node_ids"] == [0, 1, 2]
    assert c["protocol"]["time_limit"] is None


def test_tokens_no_double_count(tmp_path):
    ledger = Ledger(tmp_path)
    call = ledger.begin("brain", "model")
    ledger.finish(call, "brain", "model", usage={"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 20}, thinking_chars=80)
    summary = ledger.summary()
    assert summary["output_tokens"] == 50
    assert summary["thinking_tokens_estimate"] == 20
    assert summary["reported_cost"] is None
    assert summary["api_calls_started"] == summary["api_calls_finished"] == 1


def test_lease_prevents_overlap(tmp_path):
    with Lease(tmp_path / "lock"):
        with pytest.raises(RuntimeError):
            Lease(tmp_path / "lock")
