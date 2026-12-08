"""Concise OEC V11 adaptation; attribution: third_party/oec."""

WORKER_HANDOFF = """
## CURRENT EXPERIMENT — RESEARCH INTENT ONLY
The JSON below is a short question, hypothesis and component reminder. Read /action_plan.json for
the complete intent, preserve and required_observations; it locks the source nodes,
not possibly mistaken scientific assumptions. Read the
provided core implementation. If source facts contradict the intent, correct it and explain the
specific fact and revised experiment in proposal.json. You own the scientific implementation within
the sole node contract below; do not change sources or repeat global tree selection. Controller-owned identifiers
need not be copied into proposal.json. If infeasible, retain normal proposal fields, add a nonempty
infeasible_reason, leave implementation unchanged and submit normally; do not fabricate a method.
"""

DRAFT_HANDOFF = """
## INDEPENDENT DRAFT — YOU OWN INTENT AND IMPLEMENTATION
This independent cold-start node begins from shipped baseline with no search-brain plan. Choose
one worthwhile research question and causal hypothesis for the complete candidate method, then
implement it within the node contract. Related mechanisms may be combined to test that hypothesis.
Do not perform global tree selection. Describe actual intent and submitted method in proposal.json.
"""

JOINT_DRAFT_HANDOFF = """
## JOINTLY ASSIGNED DRAFT — INDEPENDENT IMPLEMENTATION
The cold-start research questions were selected together to reduce duplication. Implement
your assigned research intent independently from the shipped baseline. Read /action_plan.json for
the complete assigned intent and constraints. The companion question is
shown only to explain their complementarity; implement only your assigned question and do not request another
worker's code. You own formulas, parameters, internal structure and lightweight tests. Optimize
the complete candidate method; related mechanisms may be combined. Source facts may justify
correcting the assigned hypothesis; explain that correction in proposal.json rather than claiming
to have tested an unrealized original intent. Keep the assigned source nodes and fixed task contract.
The questions need not produce different method-family labels. Follow the sole node contract below.
"""
