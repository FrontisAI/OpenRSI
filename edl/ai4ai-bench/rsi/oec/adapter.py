"""Plan, persist and admit OEC portfolios for candidate execution."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from ..storage import atomic_json, read_json
from .capabilities import (
    compact_capability_index,
    load_capability_index,
    validate_capability_sources,
)
from .briefing import direction_briefs, planner_evidence, planning_timing
from .history import build_history, build_search_evidence
from .session import PlannerPaused
from ..cc_planning import run_cc_planning
from .sources import ImageSources


POLICY = "oec_micro_portfolio"


def planning_profile(agent_target):
    return {
        "target_seconds": 180 if agent_target <= 900 else 240,
        "watchdog_seconds": 1200,
        "transport": "claude_code",
        "max_execution_slots": 2,
        "repeat_count": 1,
    }


def _round_index(state):
    keys = [int(key) for key in (state.get("planning") or {}) if str(key).isdigit()]
    return max(keys, default=0) + 1


def _available_plan_slots(search_evidence):
    """Expose capacity, not a required portfolio size, to the planner."""

    estimate = search_evidence.get("estimated_remaining_nodes")
    return 1 if isinstance(estimate, int) and estimate <= 1 else 2


def _receipt(root, pending, owner, *, status):
    atomic_json(root / "receipt.json", {
        "status": status,
        "portfolio_id": pending["portfolio_id"],
        "plan_ids": [plan["plan_id"] for plan in pending["plans"]],
        "next_index": pending["next_index"],
        "consumed_node_ids": pending.get("consumed_node_ids", []),
        "elapsed_seconds": owner.get("elapsed_seconds", 0),
        "steps": pending.get("steps", 0),
        "inspected_source_hashes": pending.get("inspected_source_hashes", {}),
        "reserved_source_hashes": pending.get("reserved_source_hashes", {}),
        "inspected_capabilities": pending.get("inspected_capabilities", []),
        "completed_capability_sources": pending.get("completed_capability_sources", []),
        "unconsumed_reason": pending.get("unconsumed_reason"),
    })


def _consume_pending(controller, state):
    c = controller
    pending = state.get("pending_oec_portfolio")
    if not pending:
        return None
    if c.remaining(state) <= 0:
        close_pending_portfolio(c, state, reason="global admission deadline reached")
        return None
    slot = int(pending["next_index"])
    if slot >= len(pending["plans"]):
        state.pop("pending_oec_portfolio", None)
        c.save_state(state)
        return None
    plan = pending["plans"][slot]
    primary = c.program_for_node(plan["primary_node"])
    secondary = c.program_for_node(plan["secondary_node"]) if plan.get("secondary_node") is not None else None
    if primary is None or (plan["operation"] == "crossover" and secondary is None):
        raise PlannerPaused("reserved source program is missing; cannot create node")

    c._pending_action_plan = plan
    c._pending_planning_seconds = float(pending.get("planning_seconds_per_plan", 0))
    c._last_selection_receipt = {
        "search_policy_version": "6.9.6",
        "oec_policy_revision": "6.9.6.0",
        "policy": "joint_initial_draft" if pending.get("joint_drafts") else POLICY,
        "portfolio_id": pending["portfolio_id"],
        "portfolio_slot": slot + 1,
        "portfolio_size": len(pending["plans"]),
        "plan_id": plan["plan_id"],
        "requested_mode": plan["operation"],
        "selected_parent_ids": [plan["primary_node"]] + ([plan["secondary_node"]] if secondary is not None else []),
        "inspected_source_hashes": pending.get("inspected_source_hashes", {}),
        "reserved_source_hashes": pending.get("reserved_source_hashes", {}),
        "inspected_capabilities": pending.get("inspected_capabilities", []),
        "completed_capability_sources": pending.get("completed_capability_sources", []),
    }
    try:
        mode = "draft" if pending.get("joint_drafts") else ("crossover" if secondary else "improve")
        # new_node persists before the portfolio cursor does. A crash in that
        # small interval must not create a second Draft for the same intent.
        node = next((
            item for item in state.get("nodes", [])
            if (item.get("action_plan") or {}).get("plan_id") == plan["plan_id"]
        ), None)
        if node is None:
            node = c.new_node(state, mode, primary, secondary)
    finally:
        c._pending_action_plan = None
    if pending.get("cc_session_id"):
        node["research_session"] = {
            "session_id": pending["cc_session_id"],
            "home": pending["cc_home"],
            "fork": len(pending["plans"]) > 1,
            "planning_root": pending["root"],
        }
    pending["next_index"] = slot + 1
    pending.setdefault("consumed_node_ids", []).append(node["node_id"])
    if pending.get("joint_drafts"):
        companions = [p for i, p in enumerate(pending["plans"]) if i != slot]
        node["companion_intent"] = {
            key: "\n".join(p[key] for p in companions)
            for key in ("target_component", "research_question", "mechanism_hypothesis")
        }
        state["initial_draft_phase"] = {
            "configured_count": len(pending["plans"]),
            "created": pending["next_index"] >= len(pending["plans"]),
            "node_ids": list(pending["consumed_node_ids"]),
            "scientifically_independent": True,
            "parent_node": 0,
            "planner_used": True,
            "topic_selection": "joint_research_intents",
            "portfolio_id": pending["portfolio_id"],
        }
    owner = state["planning"][pending["owner_key"]]
    owner.update(status="partially_consumed", node_ids=list(pending["consumed_node_ids"]))
    root = Path(pending["root"])
    atomic_json(root / f"action_plan-{slot + 1:02d}.json", plan)
    if slot == 0:
        atomic_json(root / "action_plan.json", plan)
    if pending["next_index"] >= len(pending["plans"]):
        owner["status"] = "consumed"
        state.pop("pending_oec_portfolio", None)
        status = "consumed"
    else:
        status = "partially_consumed"
    _receipt(root, pending, owner, status=status)
    c.save_state(state)
    return node


def close_pending_portfolio(controller, state, *, reason):
    pending = state.get("pending_oec_portfolio")
    if not pending:
        return
    pending["unconsumed_reason"] = reason
    owner = state["planning"][pending["owner_key"]]
    owner.update(status="closed_with_unconsumed_plans", unconsumed_reason=reason)
    _receipt(Path(pending["root"]), pending, owner, status=owner["status"])
    state.setdefault("unconsumed_oec_portfolios", []).append(dict(pending))
    state.pop("pending_oec_portfolio", None)
    controller.save_state(state)


def plan_node(controller, state, *, joint_drafts=False):
    c = controller
    pending = _consume_pending(c, state)
    if pending is not None or state.get("pending_oec_portfolio"):
        return pending
    if c.remaining(state) <= 0:
        return None

    index = _round_index(state)
    portfolio_id = "draft-001" if joint_drafts else f"plan-{index:03d}"
    owner_key = "drafts" if joint_drafts else str(index)
    root = c.run_root / "planning" / portfolio_id
    root.mkdir(parents=True, exist_ok=True)
    path = root / "session.json"
    session = read_json(path, {})
    profile = planning_profile(c.spec.timing_profile().agent_target_seconds)
    capability_index = load_capability_index(c.spec.name)
    history = build_history(state, c.spec.name, c.spec.direction, c._experience_patch_text)
    remaining_before_plan = c.remaining(state)
    search_evidence = build_search_evidence(
        history,
        remaining_seconds=remaining_before_plan,
        fallback_node_seconds=c.spec.timing_profile().candidate_admission_seconds,
    )
    compact_evidence = planner_evidence(history, search_evidence)
    compact_directions = direction_briefs(history)
    available_plan_slots = c.initial_drafts if joint_drafts else _available_plan_slots(search_evidence)
    min_plan_count = available_plan_slots if joint_drafts else 1
    cold_start = not any(row["node_id"] != 0 for row in history["records"])
    metric_direction = {"min": "lower is better", "max": "higher is better"}[c.spec.direction]
    context = {
        "schema_version": 3,
        "search_policy_version": "6.9.6",
        "oec_policy_revision": "6.9.6.0",
        "task": c.spec.name,
        "metric": c.spec.proxy_metric,
        "direction": metric_direction,
        "artifact_evaluation_contract": c.artifact_evaluation_contract(),
        "remaining_seconds": remaining_before_plan,
        "portfolio_request": {
            "min_plan_count": min_plan_count,
            "max_plan_count": available_plan_slots,
            "cold_start": cold_start,
            "parallel_agent_design": available_plan_slots > 1,
            "serial_gpu_execution": True,
        },
        "search_evidence": compact_evidence,
        "direction_cards": compact_directions,
    }
    if joint_drafts:
        context["portfolio_request"]["planning_mode"] = "joint_initial_drafts"
    # state.json is the canonical raw record; context/session already freeze the
    # actual model input/output. Don't serialize a second full history per plan.
    atomic_json(root / "audit" / "history-index.json", {
        "source": "../../../state.json", "report_version": "1",
        "nodes": [row["node_id"] for row in history["records"]],
    })
    owner = state.setdefault("planning", {}).setdefault(owner_key, {})
    if owner.get("active_until") is not None:
        end = min(time.time(), owner["active_until"])
        if session.get("status") == "planned" and session.get("finished_unix") is not None:
            end = min(end, session["finished_unix"])
        charged = max(0, end - owner["charged_until"])
        c.charge(state, "planning", charged)
        owner["elapsed_seconds"] = owner.get("elapsed_seconds", 0) + charged
        owner["active_until"] = None
        c.save_state(state)
    allocation = min(profile["watchdog_seconds"] - owner.get("elapsed_seconds", 0), c.remaining(state))
    if allocation <= 0 and not session.get("plans"):
        state["status"] = "planner_failed"
        c.save_state(state)
        raise PlannerPaused("planner budget exhausted; retained session, no automatic numeric fallback")
    now = time.time()
    deadline = now + max(0, allocation)
    owner.update(
        active_until=deadline,
        charged_until=now,
        min_plan_count=min_plan_count,
        max_plan_count=available_plan_slots,
    )
    c.save_state(state)

    def charge(unix):
        elapsed = max(0, unix - owner["charged_until"])
        c.charge(state, "planning", elapsed)
        owner["elapsed_seconds"] = owner.get("elapsed_seconds", 0) + elapsed
        owner["charged_until"] = unix
        c.save_state(state)

    initial = dict(
        task=c.spec.name,
        metric=c.spec.proxy_metric,
        direction=metric_direction,
        artifact_evaluation_contract=context["artifact_evaluation_contract"],
        timing=planning_timing(c),
        gpu=c.gpu,
        data="fixed official task assets",
        total_remaining_seconds=c.remaining(state),
        target_deadline_unix=min(deadline, now + max(0, profile["target_seconds"] - owner.get("elapsed_seconds", 0))),
        hard_deadline_unix=deadline,
        portfolio_request=context["portfolio_request"],
        search_evidence=compact_evidence,
        directions=compact_directions,
    )
    from ..prompting import method_design_instruction
    initial["task_description"] = method_design_instruction((c.task_dir / "instruction.md").read_text())
    try:
        sources = ImageSources(c, state, root / "source-cache", deadline)
        resolved_capabilities = validate_capability_sources(capability_index, sources)
        existing_context = read_json(root / "context.json", {})
        old_capabilities = existing_context.get("scientific_capabilities") or {}
        if (
            (session.get("steps") or session.get("plans") or session.get("cc_session"))
            and (
                old_capabilities.get("index_digest")
                != resolved_capabilities["index_digest"]
                or old_capabilities.get("source_digest")
                != resolved_capabilities["source_digest"]
            )
        ):
            raise PlannerPaused(
                "scientific capability index changed; start a new planning session"
            )
        context["scientific_capabilities"] = resolved_capabilities
        atomic_json(root / "context.json", context)
        initial["scientific_capabilities"] = compact_capability_index(
            resolved_capabilities
        )
        c._planning_state = state
        plans = run_cc_planning(
            controller=c,
            root=root,
            session=session,
            history=history,
            initial=initial,
            source=sources,
            ancestor=lambda node_id: c.ancestor_ids(state, node_id),
            deadline=deadline,
            checkpoint=charge,
        )
        for plan in plans:
            for role in ("primary", "secondary"):
                node_id = plan.get(role + "_node")
                if node_id is None:
                    continue
                digest = hashlib.sha256(sources(node_id)["code"].encode()).hexdigest()
                if digest != session["tools"]["reserved_source_hashes"].get(str(node_id)):
                    raise PlannerPaused("reserved source changed before node creation")
    except Exception as error:
        charge(time.time())
        if c.remaining(state) <= 0:
            # An unfinished plan cannot admit a node after the global cutoff.
            # Closing admissions is normal; retain its failure evidence without
            # preventing the completed search from reaching Formal design.
            owner["status"] = "admission_closed"
            state["status"] = "explore_complete"
            atomic_json(root / "termination.json", {
                "reason": "global_admission_deadline_reached",
                "planner_failure_type": type(error).__name__,
                "elapsed_seconds": owner.get("elapsed_seconds", 0),
                "finished_unix": time.time(),
                "node_created": False,
            })
            return None
        state["status"] = "planner_failed"
        owner["status"] = "planner_failed"
        raise
    finally:
        charge(time.time())
        owner["active_until"] = None
        c.save_state(state)

    plans = [dict(plan, plan_id=f"{portfolio_id}-{slot:02d}") for slot, plan in enumerate(plans, 1)]
    pending = {
        "portfolio_id": portfolio_id,
        "owner_key": owner_key,
        "root": str(root),
        "plans": plans,
        "next_index": 0,
        "consumed_node_ids": [],
        "planning_seconds_per_plan": owner.get("elapsed_seconds", 0) / max(1, len(plans)),
        "steps": session.get("steps", 0),
        "cc_session_id": (session.get("cc_session") or {}).get("session_id"),
        "cc_home": session.get("cc_home"),
        "inspected_source_hashes": session.get("tools", {}).get("hashes", {}),
        "reserved_source_hashes": session.get("tools", {}).get("reserved_source_hashes", {}),
        "inspected_capabilities": session.get("tools", {}).get(
            "capabilities_inspected", []
        ),
        "completed_capability_sources": session.get("tools", {}).get(
            "source_files_completed", []
        ),
    }
    if joint_drafts:
        pending["joint_drafts"] = True
    state["pending_oec_portfolio"] = pending
    owner["status"] = "planned"
    atomic_json(root / "action_plans.json", plans)
    _receipt(root, pending, owner, status="planned")
    c.save_state(state)
    return _consume_pending(c, state)


def plan_nodes(controller, state, *, joint_drafts=False):
    """Create every node in one reserved micro-portfolio as an atomic batch.

    The controller may design this batch concurrently, but scientific execution
    remains serial.  Dynamic later portfolios use the same path automatically.
    """

    first = plan_node(controller, state, joint_drafts=True) if joint_drafts else plan_node(controller, state)
    if first is None:
        return []
    nodes = [first]
    while state.get("pending_oec_portfolio") and controller.remaining(state) > 0:
        node = _consume_pending(controller, state)
        if node is None:
            break
        nodes.append(node)
    return nodes
