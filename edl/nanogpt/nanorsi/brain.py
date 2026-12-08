from __future__ import annotations

from pathlib import Path

from nanorsi.protocol import require_eight_seed_screen
from nanorsi.storage import canonical, digest


class Toolbox:
    def __init__(self, root, state, memory, remaining=None):
        self.root, self.state, self.memory = Path(root), state, memory
        self.remaining = remaining

    def node(self, node_id):
        if type(node_id) is int:
            for node in self.state["nodes"]:
                if node["node_id"] == node_id:
                    return node
        raise ValueError("unknown node_id; consult node_index")

    def source(self, node_id):
        node = self.node(node_id)
        path = (self.root / node["code_path"]).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise RuntimeError("frozen source escaped run directory")
        code = path.read_text()
        if digest(path) != node["code_sha256"]:
            raise RuntimeError("frozen source identity changed")
        return code

    def eligible(self, node_id):
        node = self.node(node_id)
        if not node.get("protocol_valid") or node["status"] not in {"baseline", "complete"}:
            raise ValueError("source must be protocol-valid completed node; failed histories remain readable")
        return node

    def validate(self, proposals, portfolio_reason=None):
        if not isinstance(proposals, list) or not 1 <= len(proposals) <= 2:
            raise ValueError("portfolio must contain 1..2 plans")
        if len(proposals) == 2 and (not isinstance(portfolio_reason, dict) or any(
                not isinstance(portfolio_reason.get(k), str) or not portfolio_reason[k].strip()
                for k in ("independence_reason", "complementarity_reason"))):
            raise ValueError("two plans require portfolio_reason with independence_reason and complementarity_reason; conditional plans must wait for first result")
        accepted = []
        cold = (sum(n.get('operation') == 'draft' for n in self.state['nodes']) < self.state['initial_draft_target']
                if self.state.get('initial_draft_target') else len(self.state['nodes']) == 1)
        for proposal in proposals:
            plan = dict(proposal)
            operation = plan.get("operation")
            if operation == "evaluate_existing":
                evaluation_node = self.eligible(plan.get("node_id"))
                if type(plan.get("n")) is not int or not 1 <= plan["n"] <= 8 or not isinstance(plan.get("reason"), str) or not plan["reason"].strip():
                    raise ValueError("evaluation requires n=1..8 and nonempty reason")
                if plan["n"] == 8 and self.state.get('evaluation_protocol') not in {'cumulative-canonical-seeds-v1', 'independent-canonical-seed-sets-v1'}:
                    require_eight_seed_screen(evaluation_node)
                if self.state.get('evaluation_protocol') == 'cumulative-canonical-seeds-v1':
                    from nanorsi.cumulative import require_extendable
                    require_extendable(self.state['nodes'],evaluation_node,plan['n'])
                if self.state.get('evaluation_protocol') == 'independent-canonical-seed-sets-v1':
                    from nanorsi.evaluation_policy import require_requestable
                    require_requestable(self.state['nodes'],evaluation_node,plan['n'])
                if plan["n"] == 8 and self.state.get('evaluation_protocol') not in {'cumulative-canonical-seeds-v1', 'independent-canonical-seed-sets-v1'} and any(e.get("completed") and e.get("n") == 8 and e.get("code_sha256") == evaluation_node["code_sha256"] for e in evaluation_node.get("evaluations", [])):
                    raise ValueError("complete fixed 8-seed result already exists for this code; cannot repeatedly seek a lucky record")
                if plan["n"] == 8 and self.state.get('evaluation_protocol') not in {'cumulative-canonical-seeds-v1', 'independent-canonical-seed-sets-v1'} and evaluation_node["train_steps"] >= self.state["record"]["train_steps"] and (
                        not isinstance(plan.get("why_not_smaller_n"), str) or not plan["why_not_smaller_n"].strip()):
                    raise ValueError("non-record-contender n=8 requires why_not_smaller_n to justify the evidence cost")
                self.source(evaluation_node["node_id"])
                why = plan.get("why_not_smaller_n")
                plan = {k: plan[k] for k in ("operation", "node_id", "n", "reason")}
                if why:
                    plan["why_not_smaller_n"] = why
                plan["source_hashes"] = {str(plan["node_id"]): self.node(plan["node_id"])["code_sha256"]}
            else:
                if operation not in {"draft", "improve_direction", "new_direction", "crossover"}:
                    raise ValueError("unknown search operator")
                primary = self.eligible(plan.get("primary_node"))
                if operation == "draft" and not cold:
                    raise ValueError("draft only during initialization")
                sources = [primary["node_id"]]
                if operation == "crossover":
                    secondary = self.eligible(plan.get("secondary_node"))
                    if secondary["node_id"] == primary["node_id"] or not plan.get("compatibility"):
                        raise ValueError("crossover requires two distinct sources and compatibility")
                    sources.append(secondary["node_id"])
                elif plan.get("secondary_node") is not None:
                    raise ValueError("donor only allowed for crossover")
                for key in ("target_component", "research_question", "mechanism_hypothesis"):
                    if not isinstance(plan.get(key), str) or not plan[key].strip():
                        raise ValueError(f"missing research intent: {key}")
                for key in ("method_families", "evidence_basis", "preserve", "required_observations"):
                    if not isinstance(plan.get(key), list) or not plan[key] or not all(isinstance(x, str) and x.strip() for x in plan[key]):
                        raise ValueError(f"nonempty text list required: {key}")
                plan["method_families"] = list(dict.fromkeys(plan["method_families"]))
                if "train_steps" in plan and (type(plan["train_steps"]) is not int or plan["train_steps"] <= 0):
                    raise ValueError("optional comparison train_steps must be a positive literal integer")
                plan["source_hashes"] = {}
                for node_id in sources:
                    actual_hash = self.node(node_id)["code_sha256"]
                    self.source(node_id)
                    plan["source_hashes"][str(node_id)] = actual_hash
            accepted.append(plan)
        if len({canonical(p) for p in accepted}) != len(accepted):
            raise ValueError("duplicate portfolio plans")
        return accepted

def check_identities(toolbox, plans):
    for item in plans:
        for source_id, pinned in item["source_hashes"].items():
            if toolbox.node(int(source_id))["code_sha256"] != pinned:
                raise RuntimeError("reserved source identity changed; never repin silently")
            toolbox.source(int(source_id))
