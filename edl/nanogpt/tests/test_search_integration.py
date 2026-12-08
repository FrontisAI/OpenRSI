from pathlib import Path
import copy
import pytest

from nanorsi.client import Credentials
from nanorsi.protocol import SEEDS
from nanorsi.search import Search
from nanorsi.storage import atomic_json
from nanorsi.storage import read_json
from nanorsi.version import HARNESS_VERSION

BASELINE = Path(__file__).resolve().parents[1] / "baseline/train_gpt_simple.py"


def make_search(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "baseline").mkdir(parents=True)
    (project / "baseline/train_gpt_simple.py").write_text(BASELINE.read_text())
    monkeypatch.setattr(Credentials, "load", lambda _: Credentials("not-a-real-key", "test-model", "https://example.invalid/v1"))
    search = Search(project, tmp_path / "run", tmp_path / "unused.env")
    # These tests isolate the controller/evaluation contract; the model transport and history are tested separately.
    monkeypatch.setattr(search, "calibrate_baseline", lambda: None)
    monkeypatch.setattr(search, "finish_node", lambda node, **kw: node.update(status="complete"))
    return search


@pytest.mark.parametrize("n", [3, 8])
def test_existing_evaluation_no_new_code_node_or_worker(tmp_path, monkeypatch, n):
    search = make_search(tmp_path, monkeypatch)
    node = copy.deepcopy(search.state["nodes"][0])
    node.update(node_id=1, operation="improve_direction", status="complete", parent_ids=[0])
    search.state["nodes"].append(node)
    node["evaluations"].append({"evaluation_id": "qualifying-screen", "n": 1, "completed": True, "protocol_valid": True,
                               "revision": node["revision"], "code_sha256": node["code_sha256"],
                               "train_steps": node["train_steps"], "seeds": [SEEDS[0]], "loss_mean": 3.277})
    before = (search.run / node["code_path"]).read_bytes()
    calls = []
    def evaluation(project, run, candidate, n, kind, *, save, plan_id=None):
        calls.append((candidate["node_id"], n, kind))
        result = {"evaluation_id": "test-existing", "revision":candidate['revision'], "plan_id": plan_id, "n": n, "completed": True, "protocol_valid": True, "seeds": list(SEEDS[:n]), "code_sha256": candidate["code_sha256"], "train_steps": candidate["train_steps"], "passes_record_bar": False, "loss_mean": 4.0, 'trials':[{'seed':s,'loss':4.0} for s in SEEDS[:n]]}
        candidate["evaluations"].append(result)
        return result
    monkeypatch.setattr("nanorsi.search.evaluate", evaluation)
    monkeypatch.setattr("nanorsi.search.implement", lambda *_args, **_kw: (_ for _ in ()).throw(AssertionError("worker must not run")))
    search.existing({"node_id": 1, "n": n, "reason": "uncertainty"}, "p1")
    search.existing({"node_id": 1, "n": n, "reason": "uncertainty"}, "p1")
    assert calls == [(1, n, "brain_requested")]
    assert len(search.state["nodes"]) == 2
    assert before == (search.run / node["code_path"]).read_bytes()


def test_candidate_screen_then_fresh_eight_and_record_event(tmp_path, monkeypatch):
    search = make_search(tmp_path, monkeypatch)
    calls = []
    def design(node, repair=None):
        node.update(status="submitted", train_steps=3200, code_sha256="frozen-hash", code_path="unused.py", protocol_valid=True)
    def evaluation(project, run, node, n, kind, *, save, plan_id=None):
        calls.append((n, kind, node["code_sha256"]))
        result = {"evaluation_id": f"eval-{n}", "revision": node["revision"], "n": n, "kind": kind, "completed": True, "status": "complete", "protocol_valid": True, "seeds": list(SEEDS[:n]), "trials": [{"seed": s, "loss": 3.277} for s in SEEDS[:n]], "code_sha256": node["code_sha256"], "train_steps": node["train_steps"], "passes_record_bar": n == 8, "loss_mean": 3.277}
        node["evaluations"].append(result)
        return result
    monkeypatch.setattr(search, "design", design)
    monkeypatch.setattr("nanorsi.search.evaluate", evaluation)
    proposal = {"primary_node": 0, "operation": "draft", "method_families": ["test_family"]}
    search.candidate(proposal, "p1")
    assert calls == [(1, "screen", "frozen-hash")]
    assert search.state["record"]["train_steps"] == 3290
    assert len(search.state["record_events"]) == 0
    search.candidate(proposal, "p1")
    assert len(calls) == 1
    search.existing({"node_id": 1, "n": 8, "reason": "Explicit brain certification decision"}, "p2")
    assert calls[-1] == (8, "brain_requested", "frozen-hash")
    assert search.state["record"]["train_steps"] == 3200
    assert len(search.state["record_events"]) == 1
    assert len(calls) == 2


@pytest.mark.parametrize("loss", [3.4, 3.27945, 3.27859])
def test_high_loss_is_valid_negative_not_repair(tmp_path, monkeypatch, loss):
    search = make_search(tmp_path, monkeypatch)
    designs, trials = [], []
    def design(node, repair=None):
        designs.append(node["revision"])
        node.update(status="submitted", train_steps=3200, code_sha256="hash", protocol_valid=True)
    def evaluation(project, run, node, n, kind, *, save, plan_id=None):
        trials.append(n)
        result = {"evaluation_id": "negative", "revision": node["revision"], "n": 1, "kind": kind, "completed": True, "status": "complete", "protocol_valid": True, "loss_mean": loss, "passes_record_bar": False,
                  'code_sha256':node['code_sha256'],'train_steps':node['train_steps'], 'seeds':[SEEDS[0]],'trials':[{'seed':SEEDS[0],'loss':loss}]}
        node["evaluations"].append(result)
        return result
    monkeypatch.setattr(search, "design", design)
    monkeypatch.setattr("nanorsi.search.evaluate", evaluation)
    search.candidate({"primary_node": 0, "operation": "draft", "method_families": ["x"]}, "p1")
    node = search.state["nodes"][1]
    assert designs == [0]
    assert trials == [1]
    assert node["status"] == "complete" and node["repair_history"] == []
    assert search.state["record"]["train_steps"] == 3290


def test_record_registration_is_idempotent_and_keeps_original_true(tmp_path, monkeypatch):
    search = make_search(tmp_path, monkeypatch)
    node = search.state["nodes"][0]
    node.update(train_steps=3200, code_sha256="hash")
    result = {"evaluation_id": "same-record", "completed": True, "protocol_valid": True, "n": 8,
              "seeds": list(SEEDS), "revision":node['revision'], "code_sha256": "hash", "train_steps": 3200, "passes_record_bar": True, "loss_mean": 3.277,
              'trials':[{'seed':s,'loss':3.277} for s in SEEDS]}
    node['evaluations'].append(result)
    search.register_result(node, result)
    search.register_result(node, result)
    assert len(search.state["record_events"]) == 1 and result["was_record_at_completion"] is True


def test_identical_code_does_not_rerun_completed_eight_on_new_node(tmp_path, monkeypatch):
    search = make_search(tmp_path, monkeypatch)
    old = {"node_id": 1, "revision": 0, "train_steps": 3200, "code_sha256": "same", "status": "complete", "evaluations": [
        {"evaluation_id": "old-eight", "revision": 0, "n": 8, "completed": True, "train_steps": 3200, "code_sha256": "same", "loss_mean": 3.279, "passes_record_bar": False}]}
    search.state["nodes"].append(old)
    def design(node, repair=None):
        node.update(train_steps=3200, code_sha256="same", status="submitted", protocol_valid=True)
    def evaluation(project, run, node, n, kind, **kw):
        assert n == 1
        event = {"evaluation_id": "new-screen", "revision": 0, "n": 1, "kind": "screen", "completed": True, "loss_mean": 3.277,
                 'protocol_valid':True,'code_sha256':node['code_sha256'],'train_steps':node['train_steps'],
                 'seeds':[SEEDS[0]],'trials':[{'seed':SEEDS[0],'loss':3.277}],'passes_record_bar':False}
        node["evaluations"].append(event)
        return event
    monkeypatch.setattr(search, "design", design)
    monkeypatch.setattr("nanorsi.search.evaluate", evaluation)
    search.candidate({"primary_node": 0, "operation": "new_direction", "method_families": ["x"]}, "new")
    assert "existing_8_seed_result" not in search.state["nodes"][-1]
    assert len(search.state["nodes"][-1]["evaluations"]) == 1


def test_explicit_resume_clears_stale_error_but_keeps_history(tmp_path, monkeypatch):
    search = make_search(tmp_path, monkeypatch)
    search.state.update(status="paused_error", error="old no-text failure")
    search.event("search_paused", failure=search.state["error"])

    def planning(root, state, *args):
        assert state["status"] == "running" and "error" not in state
        raise KeyboardInterrupt()

    monkeypatch.setattr("nanorsi.search.plan", planning)
    search.start()
    assert "error" not in search.state
    assert "old no-text failure" in (search.run / "events.jsonl").read_text()


def test_new_run_is_clean_and_harness_is_snapshotted(tmp_path, monkeypatch):
    search = make_search(tmp_path, monkeypatch)
    assert [n["node_id"] for n in search.state["nodes"]] == [0]
    assert search.state["record"]["train_steps"] == 3290
    assert search.state["record"]["internally_verified"] is False
    assert search.state["record_events"] == [] and search.state["round"] == 1
    assert search.state["harness_version"] == HARNESS_VERSION
    assert search.run == tmp_path / "run/.runtime"
    request = read_json(search.run / "brain-view.json")["portfolio_request"]
    assert request["max_plan_count"] == 5
    assert "portfolio_reason" in request["multiple_plans_require"]
    assert "two_plans_require" not in request
    manifest = read_json(search.run / "harness-source/manifest.json")
    assert manifest["files"] == search.state["harness_manifest"]
    assert (search.run / "harness-source/baseline/train_gpt_simple.py").read_bytes() == BASELINE.read_bytes()


def test_direct_initialization_preserves_preexisting_stop(tmp_path, monkeypatch):
    public = tmp_path / "run"
    public.mkdir()
    (public / "STOP").touch()
    search = make_search(tmp_path, monkeypatch)
    assert (search.run / "STOP").exists()
    assert (search.run / "state.json").is_file()
    assert not (public / "state.json").exists()


def test_old_run_or_changed_code_cannot_resume_or_mutate_history(tmp_path, monkeypatch):
    search = make_search(tmp_path, monkeypatch)
    saved = copy.deepcopy(search.state)
    saved.pop("harness_version")
    atomic_json(search.run / "state.json", saved)
    before = (search.run / "state.json").read_bytes()
    with pytest.raises(RuntimeError, match="harness policy/source changed"):
        Search(search.project, search.run, tmp_path / "unused.env")
    assert before == (search.run / "state.json").read_bytes()


@pytest.mark.parametrize("action", ["keep_remaining", "cancel_remaining", "replace_remaining"])
def test_first_result_feedback_precedes_remaining_plan_and_is_auditable(tmp_path, monkeypatch, action):
    search = make_search(tmp_path, monkeypatch)
    first = {"operation": "draft", "primary_node": 0, "method_families": ["x"], "source_hashes": {}}
    second = {"operation": "draft", "primary_node": 0, "method_families": ["y"], "source_hashes": {}}
    replacement = {"operation": "improve_direction", "primary_node": 1, "method_families": ["z"], "source_hashes": {}}
    executed, checkpoints = [], []

    def planning(root, state, *args, checkpoint=None):
        if state["round"] > 1:
            raise KeyboardInterrupt()
        if checkpoint is None:
            return [first, second]
        assert executed == [first]  # Actual completed result must already exist.
        assert state["nodes"][1]["status"] == "complete"
        assert state["latest_feedback"][0]["node_id"] == 1
        checkpoints.append(checkpoint)
        remaining = [] if action == "cancel_remaining" else [replacement if action == "replace_remaining" else second]
        return {"action": action, "reason": "Real first result changes the premise", "plans": remaining}

    def candidate(proposal, plan_id):
        executed.append(proposal)
        search.state["nodes"].append({"node_id": len(search.state["nodes"]), "plan_id": plan_id,
                                      "parent_ids": [0], "method_families": proposal["method_families"],
                                      "status": "complete", "operation": proposal["operation"], "evaluations": []})

    monkeypatch.setattr("nanorsi.search.plan", planning)
    monkeypatch.setattr(search, "candidate", candidate)
    search.start()
    assert len(checkpoints) == 1
    assert executed == ([first] if action == "cancel_remaining" else [first, replacement if action == "replace_remaining" else second])
    assert search.state["portfolio_decisions"][0]["original_remaining"] == [second]
    assert search.state["portfolio_decisions"][0]["action"] == action
    assert "portfolio_reconsidered" in (search.run / "events.jsonl").read_text()
    assert search.state["status"] == "stopped"


def test_wrong_comparison_budget_is_rejected_before_snapshot(tmp_path, monkeypatch):
    search = make_search(tmp_path, monkeypatch)
    code = tmp_path / "submitted.py"
    code.write_text(BASELINE.read_text())
    node = {"node_id": 1, "revision": 0, "parent_ids": [0], "plan": {"train_steps": 3200},
            "method_families": ["x"], "evaluations": [], "status": "created"}
    search.state["nodes"].append(node)
    monkeypatch.setattr("nanorsi.search.implement", lambda *args, **kw: (code, {}, {"wall_seconds": 1}))
    with pytest.raises(ValueError, match="comparison budget"):
        search.design(node)
    assert not (search.run / "nodes/node-0001/snapshots/r0").exists()


def test_start_records_identity_for_stop(tmp_path, monkeypatch):
    import os

    search = make_search(tmp_path, monkeypatch)
    identity = {"start_ticks": "42", "boot_id": "boot"}
    monkeypatch.setattr("nanorsi.search.controller_identity", lambda pid: identity)

    def stop_at_calibration():
        controller = read_json(search.run / "controller.json")
        assert controller["pid"] == os.getpid()
        assert all(controller[key] == value for key, value in identity.items())
        (search.run / "STOP").touch()

    monkeypatch.setattr(search, "calibrate_baseline", stop_at_calibration)
    search.start()
    assert read_json(search.run / "controller.json")["pid"] is None
