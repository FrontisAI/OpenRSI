from __future__ import annotations

import copy
import os
import shutil
import signal
import time
import uuid
from pathlib import Path

from nanorsi.oec_loop import plan
from nanorsi.client import ToolClient, Credentials
from nanorsi.evidence import context
from nanorsi.ledger import Ledger
from nanorsi.history import publish_history
from nanorsi.protocol import BASELINE_STEPS, certify, validate_code, require_eight_seed_screen
from nanorsi.runner import evaluate
from nanorsi.sandbox import controller_identity, recorded_alive
from nanorsi.storage import Lease, append_json, atomic_json, canonical, digest, now, read_json
from nanorsi.executor import implement, resolved_method
from nanorsi.errors import CandidateError, IntentError
from nanorsi.api_repair import RepairDeclined
from nanorsi.scientific_library import scientific_intent
from nanorsi.science import POLICY, method_for, publish_facts
from nanorsi.lean_report import validate_primary
from nanorsi.research_views import archive_node_view, create_runtime_layout, public_root, refresh_views, runtime_root
from nanorsi.version import HARNESS_VERSION, snapshot_harness, source_manifest


class Search:
    def __init__(self, project, run, env_file):
        self.project, self.run = Path(project).resolve(), runtime_root(run)
        if public_root(self.run) == self.run and not (self.run / "state.json").exists():
            stop = self.run / "STOP"
            self.run = create_runtime_layout(self.run)
            if stop.exists():
                (self.run / "STOP").touch()
        self.credentials = Credentials.load(env_file)
        self.ledger = Ledger(self.run)
        self.client = ToolClient(self.credentials, self.ledger)
        self.state = read_json(self.run / "state.json")
        manifest = source_manifest(self.project)
        if self.state is None:
            snapshot_harness(self.project, self.run, manifest)
            baseline = self.run / "baseline/train_gpt_simple.py"
            baseline.parent.mkdir(parents=True)
            shutil.copyfile(self.project / "baseline/train_gpt_simple.py", baseline)
            self.prepare_snapshot(baseline.parent)
            audit = validate_code(baseline, self.project / "baseline/train_gpt_simple.py")
            self.state = {"schema_version": 1, "status": "initialized", "created_at": now(), "created_unix": time.time(), "configuration": self.credentials.public(), "round": 1, "nodes": [{"node_id": 0, "revision": 0, "parent_ids": [], "operation": "baseline", "status": "baseline", "code_path": str(baseline.relative_to(self.run)), "method_families": ["muon_adamw_linear_cooldown"], "hypothesis": "official shipped baseline", "mechanism": "Muon plus auxiliary AdamW, linear cooldown", "evaluations": [], **audit}], "record": {"train_steps": BASELINE_STEPS, "node_id": None, "evaluation_id": None, "source": "external_published_baseline_anchor", "internally_verified": False}, "record_events": []}
            self.state.update(schema_version=2, harness_version=HARNESS_VERSION, harness_manifest=manifest)
            self.state.update(evidence_policy=POLICY, reasoning_effort=self.client.credentials.effort)
            self.state['initial_draft_target'] = 5
            self.state['evaluation_protocol'] = 'independent-canonical-seed-sets-v1'
            self.state["project_root"] = str(self.project)
            self.save()
            publish_history(self.run, self.state, self.ledger.summary())
        elif self.state["configuration"] != self.credentials.public():
            raise RuntimeError("model/endpoint changed; use a new run directory")
        elif self.state.get("harness_version") != HARNESS_VERSION or self.state.get("harness_manifest") != manifest:
            raise RuntimeError("harness policy/source changed; old run cannot resume under this code; use its original harness or a new run")

    @staticmethod
    def prepare_snapshot(path):
        (path / "logs").mkdir(parents=True, exist_ok=True)
        (path / "data/fineweb10B").mkdir(parents=True, exist_ok=True)
        (path / "train_gpt_simple.py").chmod(0o444)

    def save(self):
        self.state["updated_at"] = now()
        atomic_json(self.run / "state.json", self.state)
        usage = self.ledger.summary()
        usage["elapsed_seconds"] = time.time() - self.state["created_unix"]
        atomic_json(self.run / "usage-summary.json", usage)
        atomic_json(self.run / "brain-view.json", context(self.state, usage))
        refresh_views(self.run, self.state)

    def event(self, kind, **fields):
        append_json(self.run / "events.jsonl", {"at": now(), "event": kind, **fields})
        print(canonical({"at": now(), "event": kind, **fields}), flush=True)

    def register_result(self, node, event):
        if event.get('completed'):
            validate_primary(node, event)
        record_steps = self.state["record"]["train_steps"]
        prior_record = next((r for r in self.state["record_events"] if r["evaluation_id"] == event["evaluation_id"]), None)
        if prior_record:
            event["was_record_at_completion"] = True
            atomic_json(self.run / "evaluations" / event["evaluation_id"] / "receipt.json", event)
            self.save()
            return
        eligible = certify(event, node["code_sha256"], node["train_steps"], record_steps)
        event["was_record_at_completion"] = eligible
        if eligible:
            record = {"node_id": node["node_id"], "revision": node["revision"], "evaluation_id": event["evaluation_id"], "train_steps": node["train_steps"], "loss_mean": event["loss_mean"], "code_sha256": node["code_sha256"], "internally_verified": True, "source": "complete_canonical_8_seed_set", "at": now()}
            self.state["record"] = record
            self.state["record_events"].append(record)
            self.event("record_certified", **record)
        atomic_json(self.run / "evaluations" / event["evaluation_id"] / "receipt.json", event)
        self.save()

    def finish_node(self, node, *, assessment_id=None):
        node["training_completed"] = any(e.get("completed") and e["revision"] == node["revision"] for e in node["evaluations"])
        if assessment_id is None and node.get('operation') != 'baseline':
            node["status"] = "failed" if node.get("failure") else "complete"
        publish_facts(self.run, self.state, node)
        publish_history(self.run, self.state, self.ledger.summary())
        self.save()
        self.event("scientific_facts_published", node_id=node["node_id"], assessment_id=assessment_id)

    def calibrate_baseline(self):
        node = self.state["nodes"][0]
        if not any(e.get("completed") and e["kind"] == "baseline_calibration" for e in node["evaluations"]):
            self.state["phase"] = "baseline_calibration"
            self.save()
            result = evaluate(self.project, self.run, node, 1, "baseline_calibration", save=self.save)
            if not result["completed"]:
                raise RuntimeError("baseline calibration failed; search not started")
            self.register_result(node, result)
            self.event("baseline_calibrated", train_steps=node["train_steps"], loss=result["loss_mean"])
        node["training_completed"] = True
        self.finish_node(node)

    def design(self, node, repair=None):
        node["status"] = "repairing" if repair else "designing"
        self.save()
        self.event(node["status"], node_id=node["node_id"], revision=node["revision"])
        code, proposal, outcome = implement(self.project, self.run, node, self.state, self.credentials, self.ledger, repair=repair)
        submitted = self.run / "nodes" / f"node-{node['node_id']:04d}" / "submissions" / f"r{node['revision']}"
        submitted.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(code, submitted / "train_gpt_simple.py")
        if isinstance(proposal, str):
            (submitted / 'proposal.txt').write_text(proposal)
        else:
            atomic_json(submitted / "proposal.json", proposal)
        try:
            audit = validate_code(code, self.project / "baseline/train_gpt_simple.py")
        except ValueError as error:
            raise CandidateError(str(error)) from error
        if "train_steps" in node["plan"] and audit["train_steps"] != node["plan"]["train_steps"]:
            raise CandidateError("submitted train_steps differs from the brain's comparison budget")
        snapshot = self.run / "nodes" / f"node-{node['node_id']:04d}" / "snapshots" / f"r{node['revision']}"
        snapshot.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(code, snapshot / "train_gpt_simple.py")
        if isinstance(proposal, str):
            (snapshot / 'proposal.txt').write_text(proposal)
        else:
            atomic_json(snapshot / "proposal.json", proposal)
        self.prepare_snapshot(snapshot)
        metadata = proposal if isinstance(proposal, dict) else {}
        parent = next(n for n in self.state['nodes'] if n['node_id'] == node['parent_ids'][0])
        method = resolved_method((self.run / parent['code_path']).read_text(),
                                 code.read_text(), parent, method_for(node))
        node.update(audit, code_path=str((snapshot / "train_gpt_simple.py").relative_to(self.run)),
                    method_descriptor=method, mechanism=method['summary'], method_families=[method['family']],
                    component_tags=method.get('tags', []),
                    implementation_note=proposal if isinstance(proposal,str) else metadata.get('implementation_notes',''),
                    design_seconds=outcome["wall_seconds"], status="submitted")
        self.save()
        self.event("code_frozen", node_id=node["node_id"], revision=node["revision"], train_steps=node["train_steps"], code_sha256=node["code_sha256"])

    def archive_failed_submission(self, node):
        # Do not accidentally report an earlier valid revision as the last failed code.
        directory = self.run / "nodes" / f"node-{node['node_id']:04d}"
        work = directory / "work/train_gpt_simple.py"
        submitted = directory / "submissions" / f"r{node['revision']}"
        submitted.mkdir(parents=True, exist_ok=True)
        code = submitted / "train_gpt_simple.py"
        if work.is_file() and not work.is_symlink():
            shutil.copyfile(work, code)
            node["train_steps"] = None  # Unknown in a malformed/unaccepted submission.
            try:
                node["train_steps"] = validate_code(code, self.project / "baseline/train_gpt_simple.py")["train_steps"]
            except ValueError:
                pass
        else:
            primary = next(n for n in self.state["nodes"] if n["node_id"] == node["parent_ids"][0])
            shutil.copyfile(self.run / primary["code_path"], code)
            node["train_steps"] = None
            node["submission_missing"] = True
        node.update(code_path=str(code.relative_to(self.run)), code_sha256=digest(code), protocol_valid=False)
        code.chmod(0o444)

    def preserve_repair_input(self, node):
        """Retain the exact defective code before the repair worker edits its mutable workspace."""
        directory = self.run / 'nodes' / f"node-{node['node_id']:04d}"
        work = directory / 'work/train_gpt_simple.py'
        if not work.is_file() or work.is_symlink():
            return
        target = directory / 'submissions' / f"r{node['revision']}" / 'train_gpt_simple.py'
        if target.exists() and digest(target) != digest(work):
            raise RuntimeError('failed submission changed after archival')
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(work,target)
            target.chmod(0o444)
        node.setdefault('revision_sources',{})[str(node['revision'])] = {
            'code_path':str(target.relative_to(self.run)), 'code_sha256':digest(target)}

    def return_intent_to_planning(self, proposal, plan_id, error, remaining):
        """An unimplemented request is not a failed scientific experiment or draft slot."""
        node = next((n for n in self.state['nodes'] if n.get('plan_id') == plan_id), None)
        if node:
            if node.get('evaluations') or node.get('code_path') or node.get('revision', 0):
                raise RuntimeError('Intent error after implementation; preserve candidate for inspection')
            directory = self.run / 'nodes' / f"node-{node['node_id']:04d}"
            archive = self.run / 'intent-errors' / plan_id
            if directory.exists():
                archive.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(directory), str(archive))
            archive_node_view(self.run, node['node_id'], archive)
            self.state['nodes'].remove(node)
        self.state['intent_clarification'] = {
            'intent': scientific_intent(proposal), 'reason': str(error),
            'remaining_plans': [scientific_intent(p) for p in remaining],
            'instruction': 'Clarify the missing experimental change. Preserve other valid plans. No candidate was evaluated; no draft slot was consumed.'}
        self.event('intent_returned_to_planning', plan_id=plan_id, reason=str(error))
        self.save()

    def candidate(self, proposal, plan_id):
        # Persist a node before executing it; resume never creates a duplicate for a reserved plan.
        node = next((n for n in self.state["nodes"] if n.get("plan_id") == plan_id), None)
        if node is None:
            node = {"node_id": max(n["node_id"] for n in self.state["nodes"]) + 1, "revision": 0, "plan_id": plan_id, "plan": proposal, "parent_ids": [proposal["primary_node"]] + ([proposal["secondary_node"]] if proposal["operation"] == "crossover" else []), "operation": proposal["operation"], "status": "created", "method_families": proposal["method_families"], "evaluations": [], "repair_history": [], "created_at": now()}
            self.state["nodes"].append(node)
            self.save()
        if node["status"] in {"complete", "failed"}:
            return
        repair = node.get("pending_repair")
        while True:
            try:
                if node["status"] == "reporting":
                    self.finish_node(node)
                    return
                if node["status"] not in {"submitted", "screening", "verifying"}:
                    self.design(node, repair)
                screens = [e for e in node["evaluations"] if e["revision"] == node["revision"] and e["kind"] == "screen" and e.get("completed")]
                if screens:
                    screen = screens[-1]
                    self.register_result(node, screen)
                else:
                    node["status"] = "screening"
                    self.save()
                    screen = evaluate(self.project, self.run, node, 1, "screen", save=self.save)
                    if not screen["completed"]:
                        raise CandidateError(screen.get("failure", "screen failed"))
                    node["training_completed"] = True
                    self.register_result(node, screen)
                    self.event("screen_complete", node_id=node["node_id"], train_steps=node["train_steps"], loss=screen["loss_mean"])
                # A passing single seed is evidence for planning, never an automatic n=8.
                # Preserve registration of historical completed results without new trials.
                for previous in node["evaluations"]:
                    if previous.get("completed") and previous.get("n") == 8 and previous.get("revision") == node["revision"]:
                        self.register_result(node, previous)
                self.finish_node(node)
                node.pop("pending_repair", None)
                self.save()
                return
            except RepairDeclined as error:
                node.update(status='failed', failure='Repair requires a new scientific decision: ' + str(error))
                self.archive_failed_submission(node)
                self.finish_node(node)
                self.save()
                return
            except CandidateError as error:
                failure = {"at": now(), "revision": node["revision"], "stage": node["status"], "error": str(error)}
                node["repair_history"].append(failure)
                self.event("technical_failure", node_id=node["node_id"], **failure)
                if node["revision"] >= 2:
                    node.update(status="failed", failure=str(error))
                    self.archive_failed_submission(node)
                    self.finish_node(node)
                    self.save()
                    return
                self.preserve_repair_input(node)
                node["revision"] += 1
                node["status"] = "repairing"
                # Full failure log is local to this node, never another node's evolving code.
                if node["evaluations"] and node["evaluations"][-1].get("status") == "failed":
                    failure["log_tail"] = (self.run / node["evaluations"][-1]["log_path"]).read_text(errors="replace")[-12000:]
                node["pending_repair"] = failure
                repair = failure
                self.save()

    def existing(self, proposal, plan_id):
        node = next(n for n in self.state["nodes"] if n["node_id"] == proposal["node_id"])
        # STOP retains the receipt and the portfolio cursor. A later attempt for
        # this plan can itself have finished before the cursor was persisted.
        previous = next((e for e in reversed(node["evaluations"]) if e.get("plan_id") == plan_id), None)
        if previous and previous.get("status") == "cancelled":
            if previous.get("failure_origin") != "controller_stop":
                raise RuntimeError("cancelled evaluation requires diagnosis before retry")
            previous = None
        if previous:
            if previous.get('completed'):
                # Recovery can occur after training was saved but before record registration.
                self.register_result(node, previous)
            elif previous.get('status') in {'pending', 'running'}:
                raise RuntimeError('unfinished evaluation needs recovery; do not silently skip or retrain it')
            self.finish_node(node, assessment_id=previous['evaluation_id'])
            return
        if proposal["n"] == 8 and self.state.get('evaluation_protocol') not in {'cumulative-canonical-seeds-v1', 'independent-canonical-seed-sets-v1'}:
            require_eight_seed_screen(node)
        self.event("evaluate_existing", node_id=node["node_id"], n=proposal["n"], reason=proposal["reason"])
        result = evaluate(self.project, self.run, node, proposal["n"], "brain_requested", save=self.save, plan_id=plan_id)
        self.register_result(node, result)
        self.finish_node(node, assessment_id=result['evaluation_id'])
        self.event("evaluation_finished", node_id=node["node_id"], n=proposal["n"], completed=result["completed"], loss_mean=result.get("loss_mean"), failure=result.get("failure"))

    def start(self, *, ready=None):
        with Lease(self.project / "search.lock"), Lease(self.run / "controller.lock"):
            active = read_json(self.run / "active.json")
            if active and recorded_alive(active):
                raise RuntimeError("existing child is alive; resume refused to prevent interference")
            signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
            signal.signal(signal.SIGINT, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
            self.state["status"] = "running"
            # Historical failures remain in events/usage; do not display one as
            # the current error after a resume.
            self.state.pop("error", None)
            self.save()
            self.event("search_started", model=self.credentials.model, harness_version=HARNESS_VERSION, time_limit=None)
            try:
                pid = os.getpid()
                receipt = {"controller_id": uuid.uuid4().hex, "pid": pid, **controller_identity(pid),
                           "started_at": now(), "run_root": str(self.run)}
                atomic_json(self.run / "controller.json", receipt)
                if ready is not None and not (self.run / "STOP").exists():
                    ready.write(canonical(receipt) + "\n")
                    ready.flush()
                if not (self.run / "STOP").exists():
                    self.calibrate_baseline()
                while not (self.run / "STOP").exists():
                    round_id = self.state["round"]
                    pending = self.state.get("pending_portfolio")
                    if pending is None:
                        self.state["phase"] = "planning"
                        self.save()
                        proposals = plan(self.run, self.state, self.client, self.ledger, round_id)
                        pending = {"round": round_id, "plans": proposals, "cursor": 0}
                        self.state["pending_portfolio"] = pending
                        self.save()
                        self.event("portfolio_reserved", round=round_id, operations=[p["operation"] for p in proposals])
                    while pending["cursor"] < len(pending["plans"]) and not (self.run / "STOP").exists():
                        slot = pending["cursor"]
                        if slot > 0 and slot not in pending.get("feedback_applied", []):
                            decision = plan(self.run, self.state, self.client, self.ledger, round_id,
                                            checkpoint={"slot": slot, "remaining": pending["plans"][slot:]})
                            history = {"round": round_id, "after_slot": slot, "at": now(),
                                       "original_remaining": copy.deepcopy(pending["plans"][slot:]), **decision}
                            self.state.setdefault("portfolio_decisions", []).append(history)
                            pending["plans"][slot:] = decision["plans"]
                            pending.setdefault("feedback_applied", []).append(slot)
                            self.save()
                            self.event("portfolio_reconsidered", round=round_id, after_slot=slot,
                                       action=decision["action"], reason=decision["reason"])
                            if slot >= len(pending["plans"]):
                                break
                        proposal = pending["plans"][slot]
                        for source_id, pinned in proposal["source_hashes"].items():
                            source = next(n for n in self.state["nodes"] if n["node_id"] == int(source_id))
                            if digest(self.run / source["code_path"]) != pinned:
                                raise RuntimeError("reserved source hash changed; paused")
                        plan_id = f"round-{round_id:05d}-slot-{slot + 1}"
                        self.state["phase"] = proposal["operation"]
                        self.save()
                        try:
                            if proposal["operation"] == "evaluate_existing":
                                self.existing(proposal, plan_id)
                            else:
                                self.candidate(proposal, plan_id)
                        except IntentError as error:
                            self.return_intent_to_planning(proposal, plan_id, error,
                                                           pending['plans'][slot + 1:])
                            break
                        result_node = next(n for n in self.state["nodes"] if
                                           (n["node_id"] == proposal.get("node_id") if proposal["operation"] == "evaluate_existing"
                                            else n.get("plan_id") == plan_id))
                        result_node["token_usage"] = self.ledger.summary(node_id=result_node["node_id"])
                        feedback = [f for f in self.state.get("latest_feedback", []) if f.get("round") == round_id and f["plan_id"] != plan_id]
                        self.state["latest_feedback"] = feedback + [{"round": round_id, "node_id": result_node["node_id"], "plan_id": plan_id}]
                        pending["cursor"] = slot + 1
                        self.save()
                    if (self.run / "STOP").exists():
                        break
                    self.state.pop("pending_portfolio")
                    self.state["round"] += 1
                    self.save()
                self.state["status"] = "stopped"
            except KeyboardInterrupt:
                self.state["status"] = "stopped"
                self.event("search_stopped", reason="signal_or_STOP")
            except Exception as error:
                self.state["status"] = "paused_error"
                self.state["error"] = str(error).replace(self.credentials.key, "<redacted>")
                self.event("search_paused", failure=self.state["error"])
            finally:
                self.save()
                atomic_json(self.run / "controller.json", {"pid": None, "finished_at": now(), "status": self.state["status"]})
                publish_history(self.run, self.state, self.ledger.summary())
