from __future__ import annotations

from collections import Counter, defaultdict

from nanorsi.planning_contract import MAX_PLANS
from nanorsi.protocol import BASELINE_STEPS, RECORD_BAR, SEEDS
from nanorsi.search_materials import scientific_projection


def evaluation_brief(event):
    """A projection of recorded facts, never an inferred science score."""
    out = {k: event.get(k) for k in (
        "evaluation_id", "revision", "kind", "n", "seeds", "completed", "status",
        "train_steps", "code_sha256", "loss_mean", "loss_std", "protocol_valid",
        "passes_record_bar", "was_record_at_completion", "failure", "failure_detail",
        "evaluation_protocol", "new_seed_count", "reused_seed_count", "measurement_reuse_only", "reused_from",
    )}
    out["final_losses"] = [{k: t.get(k) for k in ("seed", "loss")} for t in event.get("trials", [])]
    n = event.get("n")
    if not event.get("completed"):
        evidence = "incomplete_not_certifiable"
    elif n == 1 and event.get("seeds") == list(SEEDS[:1]):
        evidence = "complete_single_seed"
    elif n == 8 and event.get("seeds") == list(SEEDS):
        evidence = "complete_canonical_8_seed_set"
    else:
        evidence = "complete_seed_prefix" if type(n) is int and 1 <= n <= 8 and event.get("seeds") == list(SEEDS[:n]) else "noncanonical_set"
    out["evidence_class"] = evidence
    return out


def node_index(node):
    out = {k: node.get(k) for k in (
        "node_id", "revision", "parent_ids", "operation", "method_families",
        "train_steps", "status", "protocol_valid",
    )}
    out["results"] = [{k: e.get(k) for k in (
        "evaluation_id", "revision", "n", "completed", "loss_mean", "loss_std",
        "evidence_class", "was_record_at_completion", "failure",
    )} for e in map(evaluation_brief, node.get("evaluations", []))]
    return out


def science(node):
    return {
        "research_question": node.get("plan", {}).get("research_question", node.get("hypothesis")),
        "actual_mechanism": node.get("mechanism"), "plan_alignment": node.get("plan_alignment"),
        "limitations": node.get("review_limitations", []),
        "training_completed": node.get("training_completed", node.get("implementation_executed")),
        "reviewed_implementation_executed": node.get("implementation_executed"),
        "runtime_mechanism_proof": "not instrumented; completed training is not proof that every intended branch was exercised",
    }


def execution(node):
    usage = node.get("token_usage")
    return {
        "created_at": node.get("created_at"), "design_seconds": node.get("design_seconds"),
        "failure": node.get("failure"),
        "token_usage": {k: usage.get(k) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                        "cache_creation_input_tokens", "api_calls_started", "api_calls_finished", "unfinished_calls",
                        "calls_missing_token_usage", "reported_cost")} if usage is not None else None,
        "token_scope": "node worker/review/repair only; shared planning costs are in the run ledger",
        "repairs": [{k: r.get(k) for k in ("at", "revision", "stage", "error")} for r in node.get("repair_history", [])],
        "evaluations": [{k: e.get(k) for k in (
            "evaluation_id", "started_at", "finished_at", "wall_seconds", "gpu_hours", "status", "failure",
        )} for e in node.get("evaluations", [])],
    }


def card(node):
    return {
        "node_id": node["node_id"], "revision": node.get("revision"), "status": node.get("status"),
        "science": science(node),
        "experiment": {"train_steps": node.get("train_steps"), "code_sha256": node.get("code_sha256"),
                       "protocol_valid": node.get("protocol_valid"),
                       "evaluations": [evaluation_brief(e) for e in node.get("evaluations", [])]},
        "execution": execution(node),
    }


def family_brief(state, family, *, details=False):
    nodes = [n for n in state["nodes"] if family in n.get("method_families", [])]
    # Stable chronological examples, not lowest loss/steps or an eligibility whitelist.
    anchors = [n for n in nodes if n.get("mechanism")][:2]
    out = {
        "family": family, "node_ids": [n["node_id"] for n in nodes],
        "mechanism_examples": [{"node_id": n["node_id"], "actual_mechanism": n["mechanism"]} for n in anchors],
        "tested_nodes": [n["node_id"] for n in nodes if any(e.get("completed") for e in n.get("evaluations", []))],
        "no_complete_8_seed_evidence": [n["node_id"] for n in nodes if not any(
            e.get("completed") and e.get("n") == 8 and e.get("code_sha256") == n.get("code_sha256")
            for e in n.get("evaluations", []))],
        "technical_failure_nodes": [n["node_id"] for n in nodes if n.get("failure") or n.get("repair_history")],
    }
    if details:
        out["node_results"] = [node_index(n) for n in nodes]
    return out


def context(state, usage):
    families = defaultdict(list)
    for node in state["nodes"]:
        for family in node.get("method_families", []):
            families[family].append(node["node_id"])
    recent_ids = {f["node_id"] for f in state.get("latest_feedback", [])}
    if not recent_ids:
        recent_ids = {n["node_id"] for n in state["nodes"][-2:] if n["node_id"] != 0}
    counts = Counter(e.get("n") for n in state["nodes"] for e in n.get("evaluations", []) if e.get("completed"))
    family_views = [family_brief(state, f) for f in families]
    science_ids = recent_ids | {example["node_id"] for f in family_views for example in f["mechanism_examples"]}
    for family in family_views:
        family["mechanism_examples"] = [{"node_id": e["node_id"], "science_ref": str(e["node_id"])} for e in family["mechanism_examples"]]
    latest = []
    for node in state["nodes"]:
        if node["node_id"] in recent_ids:
            brief = card(node)
            brief.pop("science")
            brief["science_ref"] = str(node["node_id"])
            latest.append(brief)
    token_keys = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
                  "api_calls_started", "api_calls_finished", "unfinished_calls", "calls_missing_token_usage", "reported_cost")
    return scientific_projection({
        "schema_version": 2, "harness_version": state.get("harness_version"),
        "objective": "minimize train_steps subject to complete canonical fresh 8-seed mean loss < 3.27859",
        "protocol": {"record_bar": RECORD_BAR, "single_seed_admission_gate": state.get('evaluation_protocol') not in {'cumulative-canonical-seeds-v1', 'independent-canonical-seed-sets-v1'}, "canonical_seeds": list(SEEDS),
                     "baseline_reference_steps": BASELINE_STEPS, "reference_is_external_not_internal_validation": True,
                     "gpu_count": 8, "serial_gpu_execution": True,
                     "editable": ["optimizer", "initialization", "hyperparameters", "schedule", "train_steps"],
                     "automatic_verification": False,
                     "eight_seed_policy": ("Separate complete n-seed sets starting at the first canonical seed; explicit brain request only; no single-seed loss admission gate; no cross-set pooling" if state.get('evaluation_protocol')=='independent-canonical-seed-sets-v1' else "Cumulative fixed seeds, n is target total; no single-seed loss gate; reuse completed measurements, explicit brain request only" if state.get('evaluation_protocol')=='cumulative-canonical-seeds-v1' else "explicit brain evaluate_existing(8) only; latest complete same-code canonical n=1 loss strictly <3.27859 is prerequisite, not trigger"),
                     "time_limit": None, "node_time_limit": None, "training_time_limit": None},
        "current_record": state.get("record"),
        "node_index": [node_index(n) for n in state["nodes"]],
        "method_families": family_views,
        "science_briefs": {str(n["node_id"]): science(n) for n in state["nodes"] if n["node_id"] in science_ids},
        "latest_results": latest,
        "completed_evaluations_by_n": dict(counts),
        "pending_candidates": [n["node_id"] for n in state["nodes"] if n["status"] not in {"baseline", "complete", "failed"}],
        "resources": {"elapsed_seconds": usage.get("elapsed_seconds"),
                      "token_ledger": {k: usage.get(k) for k in token_keys}, "budget": None,
                      "note": "No deadline. Costs are observations, not a scalar research score. Full ledger remains on disk."},
        "portfolio_request": {"min_plan_count": 1, "max_plan_count": MAX_PLANS,
                              "multiple_plans_require": "portfolio_reason explaining why each experiment can be planned before the others return"},
        "tools_note": "Use decision briefs first; query sections, source regions, validation curves or tail/line/search log slices only when they can change a decision. All historical sources remain eligible under protocol, not just family examples.",
    })
