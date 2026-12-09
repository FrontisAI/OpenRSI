"""Validate CC research proposals and pin their selected source identities.

Adapted from PortfolioSearchBrainToolbox / portfolio_search_brain_op in
Agentic-Brain f4ad1cc (CC BY-NC 4.0, third_party/oec/LICENSE).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Callable


class PlannerPaused(RuntimeError):
    """No valid plan. Preserve the session; never fall back to numeric routing."""


def canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


_IMPLEMENTATION_MECHANICS = re.compile(
    r"(?:\b(?:edit|modify|create|write|call|import|override)\s+(?:the\s+)?"
    r"(?:file|function|class|module|api|script)\b|\b(?:monkey[- ]?patch|sitecustomize|"
    r"subprocess|import hook|injection technique|fallback implementation)\b|"
    r"\b(?:lr|learning_rate|batch_size|max_steps|max_epochs)\s*=)",
    re.I,
)


def implementation_detail_instruction(plan: dict) -> str | None:
    """Reject implementation mechanics from the planner's intent-only contract."""

    values = [
        plan.get("research_question"),
        plan.get("mechanism_hypothesis"),
        plan.get("compatibility"),
        *(plan.get("preserve") or []),
        *(plan.get("required_observations") or []),
    ]
    for value in values:
        match = _IMPLEMENTATION_MECHANICS.search(str(value or ""))
        if match:
            return match.group(0)
    return None


class Toolbox:
    def __init__(self, history: dict, memory: dict, source: Callable, ancestor: Callable,
                 min_plan_count: int = 1, max_plan_count: int = 1,
                 joint_drafts: bool = False):
        self.history, self.memory, self.source, self.ancestor = history, memory, source, ancestor
        self.min_plan_count = int(min_plan_count)
        self.max_plan_count = int(max_plan_count)
        self.joint_drafts = bool(joint_drafts)
        limit = 3 if self.joint_drafts else 2
        if not 1 <= self.min_plan_count <= self.max_plan_count <= limit:
            raise ValueError(f"portfolio bounds must satisfy 1 <= min <= max <= {limit}")
        if self.joint_drafts and not (self.min_plan_count == self.max_plan_count in {2, 3}):
            raise ValueError("joint Draft planning requires exactly two or three intents")
        memory.setdefault("reserved_source_hashes", {})
        memory.setdefault("source_identities", {})

    def source_digest(self, node_id):
        digest = hashlib.sha256(self.source(node_id)["code"].encode()).hexdigest()
        previous = self.memory["source_identities"].get(str(node_id))
        if previous and previous != digest:
            raise ValueError("reserved source changed during planning")
        self.memory["source_identities"][str(node_id)] = digest
        return digest

    def direction(self, key):
        for value in self.history["directions"]:
            if value["direction_key"] == key:
                return value
        raise ValueError("unknown direction; consult supplied direction cards")

    @staticmethod
    def _tokens(value):
        return set(re.findall(r"[a-z0-9]+", str(value).lower())) - {
            "the", "a", "an", "to", "of", "and", "or", "for", "with", "by", "in",
        }

    @staticmethod
    def _principal_component(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("target_component must describe the principal research component")
        return value.strip()

    def _source_direction(self, node_id):
        """Resolve the controller-owned direction without asking the LLM to copy it."""
        if isinstance(node_id, int) and not isinstance(node_id, bool):
            for direction in self.history["directions"]:
                if direction["representative_node"] == node_id:
                    return direction
        raise ValueError("source must be a valid direction representative node")

    def _validate_one(self, plan):
        allowed = {"operation", "primary_direction", "primary_node", "secondary_direction", "secondary_node",
                   "target_component", "research_question", "mechanism_hypothesis", "evidence_basis", "preserve",
                   "required_observations", "repeat_count", "compatibility", "crossover_mode", "novelty_axis"}
        if set(plan) - allowed:
            raise ValueError("unknown plan fields: " + str(sorted(set(plan) - allowed)))
        operations = {"draft"} if self.joint_drafts else {"improve_direction", "crossover", "new_direction"}
        if plan.get("operation") not in operations:
            raise ValueError("unsupported operation")
        # These are execution facts, not scientific decisions. Old-shaped plans
        # remain accepted, but their duplicated fields cannot alter the route.
        plan["repeat_count"] = 1
        primary = self._source_direction(plan.get("primary_node"))
        plan["primary_direction"] = primary["direction_key"]
        if self.joint_drafts and plan["primary_node"] != 0:
            raise ValueError("joint Draft intents must start independently from the shipped baseline")
        if plan["operation"] == "crossover":
            secondary = self._source_direction(plan.get("secondary_node"))
            plan["secondary_direction"] = secondary["direction_key"]
            plan["crossover_mode"] = "component_transfer"
        else:
            if plan.get("secondary_node") is not None:
                raise ValueError("only crossover may have a donor")
            plan["secondary_node"] = None
            plan["secondary_direction"] = None
        plan["target_component"] = self._principal_component(plan.get("target_component"))
        for field in ("research_question", "mechanism_hypothesis"):
            if not isinstance(plan.get(field), str) or not plan[field].strip():
                raise ValueError(field + " must be nonempty text")
        for field in ("evidence_basis", "preserve", "required_observations"):
            if not isinstance(plan.get(field), list) or not all(isinstance(x, str) for x in plan[field]):
                raise ValueError(field + " must be a list of text")
        if not plan["evidence_basis"]:
            raise ValueError("evidence_basis must contain at least one observed fact")
        if not plan["required_observations"]:
            raise ValueError("required_observations must contain at least one measurable outcome")
        prose = canonical(plan)
        if any(marker in prose for marker in ("```", "subprocess.", "os.system(", "pip install ", "python -c ")):
            raise ValueError("plans must not contain executable code or commands")
        implementation_detail = implementation_detail_instruction(plan)
        if implementation_detail:
            raise ValueError(
                "plan crosses the research-intent boundary with implementation detail "
                f"({implementation_detail}); leave implementation decisions to the node Agent"
            )
        if plan["operation"] == "crossover":
            secondary = self.direction(plan.get("secondary_direction"))
            p, s = plan["primary_node"], plan.get("secondary_node")
            if (p == 0 or s in {None, 0} or s != secondary["representative_node"] or
                    secondary["direction_key"] == primary["direction_key"] or
                    p in self.ancestor(s) or s in self.ancestor(p)):
                raise ValueError("crossover needs two different non-baseline unrelated valid representatives")
            if plan.get("crossover_mode") != "component_transfer" or not plan.get("compatibility"):
                raise ValueError("component transfer needs a compatibility explanation")
        elif plan.get("secondary_node") is not None or plan.get("secondary_direction") is not None:
            raise ValueError("only crossover may have a donor")
        # A new mechanism may reuse any already-validated primary source above.
        # Scientific novelty is explained in the hypothesis, not inferred from
        # baseline ancestry or lexical overlap; a family label does not determine the operation.
        if (plan["operation"] != "new_direction" and not self.joint_drafts
                and plan.get("novelty_axis") not in {None, ""}):
            raise ValueError("novelty_axis is only valid for new_direction")
        return plan

    def validate(self, proposals):
        if (not isinstance(proposals, list)
                or not self.min_plan_count <= len(proposals) <= self.max_plan_count
                or not all(isinstance(plan, dict) for plan in proposals)):
            raise ValueError(
                f"portfolio must contain {self.min_plan_count}..{self.max_plan_count} plan(s)"
            )
        plans = [self._validate_one(dict(plan)) for plan in proposals]
        signatures = {
            canonical({
                "sources": [plan.get("primary_node"), plan.get("secondary_node")],
                "component": plan["target_component"].strip().lower(),
                "hypothesis": sorted(self._tokens(plan["mechanism_hypothesis"])),
            })
            for plan in plans
        }
        if len(signatures) != len(plans):
            raise ValueError("portfolio plans must be behaviorally distinct")
        return plans

    def reserve(self, proposals):
        plans = self.validate(proposals)
        if self.memory.get("reservation") and self.memory["reservation"] != plans:
            raise ValueError("reservation locks sources and experiment intent")
        # Pin full reconstructed sources independently of how much the LLM
        # chose to read. Reading progress is audit, not source identity.
        for node_id in {p[k] for p in plans for k in ("primary_node", "secondary_node") if p.get(k) is not None}:
            digest = self.source_digest(node_id)
            old = self.memory["reserved_source_hashes"].get(str(node_id))
            if old and old != digest:
                raise ValueError("reserved source changed during planning")
            self.memory["reserved_source_hashes"][str(node_id)] = digest
        self.memory["reservation"] = plans
        return {"accepted": True, "reservation_id": "R01", "plan_count": len(plans)}
