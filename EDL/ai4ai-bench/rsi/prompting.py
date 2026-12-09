"""Pure prompt parsing, rendering checks, and node time-card helpers."""

from __future__ import annotations


def method_design_instruction(text: str) -> str:
    """Extract only the official scientific brief from a task instruction.

    Operational prose is intentionally excluded rather than rewritten. A new
    or renamed official section fails closed so it cannot silently reintroduce
    a second workspace, checkpoint, timing or submission contract.
    """

    lines = text.splitlines()
    if not lines or not lines[0].startswith("# "):
        raise ValueError("official instruction must start with exactly one task title")
    headings = [
        (index, line[3:].strip())
        for index, line in enumerate(lines)
        if line.startswith("## ")
    ]
    names = [name for _, name in headings]
    allowed_names = {
        "Evaluation boundary",
        "Evaluation and data boundary",
        "Shipped solution reference",
        "Work surface",
        "Running experiments",
        "Formal replay",
        "Submission",
    }
    unknown_names = sorted(set(names) - allowed_names)
    duplicate_names = sorted(name for name in set(names) if names.count(name) != 1)
    if unknown_names or duplicate_names:
        raise ValueError(
            "official instruction sections changed; "
            f"unknown={unknown_names}, duplicated={duplicate_names}"
        )
    evaluation_names = [
        name
        for name in names
        if name in {"Evaluation boundary", "Evaluation and data boundary"}
    ]
    if len(evaluation_names) != 1 or names.count("Shipped solution reference") != 1:
        raise ValueError(
            "official instruction must contain one evaluation boundary and one shipped reference"
        )

    first_heading = headings[0][0]
    preamble = lines[1:first_heading]
    first_paragraph: list[str] = []
    started = False
    for line in preamble:
        if not line.strip():
            if started:
                break
            continue
        started = True
        first_paragraph.append(line)
    if not first_paragraph:
        raise ValueError("official instruction has no scientific objective paragraph")

    sections: dict[str, list[str]] = {}
    for position, (start, name) in enumerate(headings):
        end = headings[position + 1][0] if position + 1 < len(headings) else len(lines)
        sections[name] = lines[start:end]
    selected = [
        lines[0],
        "",
        *first_paragraph,
        "",
        *sections[evaluation_names[0]],
        "",
        *sections["Shipped solution reference"],
    ]
    return "\n".join(selected).strip() + "\n"


def search_proxy_note(task: str) -> str:
    """Clarify current search proxies without rewriting the official brief."""

    if task == "digress_qm9_graph_diffusion":
        return "Explore maximizes the official validity_uniqueness_novelty score. Formal minimizes test NLL."
    if task == "openunlearning_tofu_npo_llama3p2_1b":
        return "Explore maximizes the official proxy_answer_nll_tradeoff score."
    return ""


def audit_method_prompt(
    text: str,
    *,
    task: str,
    metric: str,
    direction: str,
) -> None:
    """Reject generated method prompts with missing or conflicting contracts."""

    banned = {
        "Everything under `/workspace` is editable": "conflicting workspace ownership",
        "/out/checkpoints/checkpoint-": "candidate-visible official publication path",
        "staging_dir": "candidate-visible staging path",
        "ShippedMethod": "baseline-only implementation exposed to candidates",
        "runtime_overlay.patch": "manual runtime-overlay application",
        "seed.patch": "manual parent-patch application",
        "REPAIR CONTINUATION": "repair instructions embedded in a normal node",
        "You have up to four hours for exploration": "legacy single-session timing",
        "/evidence/candidates": "unbounded historical patch access",
        "all completed node patches": "unbounded historical patch access",
        "scan every candidate": "unbounded historical scan instruction",
        "implementation_suggestions": "obsolete planner implementation field",
        "Edit only /workspace/rsi_method/method.py": "obsolete editable bridge instruction",
        "/evidence/": "obsolete implementation evidence directory",
    }
    problems = [reason for needle, reason in banned.items() if needle in text]
    if text.count("## 3. EDITABLE METHOD INTERFACE") != 1:
        problems.append("editable interface is missing or duplicated")
    if text.count("The framework alone locates, validates and publishes the artifact") != 1:
        problems.append("checkpoint ownership is missing or duplicated")
    required = {
        "# RSI NODE TIME CARD — READ THIS FIRST": "node time card is missing",
        "## Shipped solution reference": "shipped reference is missing",
        "## 2. OPERATION AND READ-ONLY EVIDENCE": "operation/evidence section is missing",
        "/failure.json": "verified failure memory navigation is missing",
        "/parents/primary/report.json": "complete parent package navigation is missing",
        "/action_plan.json": "implementation research plan/context is missing",
        "/scientific_capabilities.json": "scientific capability navigation is missing",
        "## 4. TIME AND CLEAN REPLAY": "Explore timing section is missing",
        "Useful optimization lasts": "training optimization deadline is missing",
        "reserved for native export plus controller validation": "checkpoint reserve is missing",
        "training watchdog": "training watchdog is missing",
        "## 5. SCIENTIFIC FREEDOM, EVALUATION AND FORMAL": "Formal section is missing",
        "you own the formulas, learning algorithm": "node scientific implementation ownership is missing",
        "prepared CandidateMethod execution route": "controller-owned integration boundary is missing",
        "/workspace/rsi_method/candidate_solution/": "copied scientific solution path is missing",
        "/workspace/rsi_method/overrides/": "explicit library override path is missing",
        "Required stable entry files": "stable candidate entry contract is missing",
        "internal helper files": "internal implementation freedom is missing",
        "Do not modify rsi_method/method.py": "fixed CandidateMethod bridge boundary is missing",
        "only a research-intent contract": "planner/worker responsibility boundary is missing",
        "Formal watchdog": "Formal timing rule is missing",
        "not algorithm correctness": "interface self-test boundary is missing",
        "actual\nsubmitted implementation": "direct implementation test instruction is missing",
        "not automatically observed": "special algorithm observation responsibility is missing",
        "Implementation exceptions must fail the run": "implementation exception propagation rule is missing",
        "Planned algorithmic rejection is allowed": "normal algorithmic rejection boundary is missing",
        task: "task identity is missing",
        metric: "proxy metric is missing",
        direction: "metric direction is missing",
    }
    if not (
        "## Evaluation boundary" in text
        or "## Evaluation and data boundary" in text
    ):
        problems.append("evaluation/data boundary is missing")
    problems.extend(reason for needle, reason in required.items() if needle not in text)
    if problems:
        raise ValueError("generated method prompt conflicts: " + "; ".join(problems))


def audit_repair_prompt(text: str) -> None:
    """Reject repair prompts with missing or conflicting contracts."""

    problems = []
    required = {
        "IMPLEMENTATION REPAIR ONLY": "repair scope is missing",
        "/failed-run": "failed-attempt navigation is missing",
        "/out/repair_test.sh": "repair test contract is missing",
        "/out/repair_report.json": "repair report contract is missing",
        "controller owns and restores the original proposal.json": (
            "controller proposal ownership is missing"
        ),
        "actual repaired implementation": "direct repair implementation test instruction is missing",
        "not algorithm correctness": "repair test boundary is missing",
        "Implementation exceptions must fail the run": "repair exception propagation rule is missing",
        "Planned algorithmic rejection is allowed": "normal algorithmic rejection boundary is missing",
    }
    banned = {
        "Everything under `/workspace` is editable": "conflicting workspace ownership",
        "staging_dir": "candidate-visible staging path",
        "ShippedMethod": "baseline bridge exposed during repair",
        "/out/checkpoints/checkpoint-": "candidate-visible publication path",
        "REPAIR CONTINUATION": "legacy repair prompt",
    }
    problems.extend(reason for needle, reason in required.items() if needle not in text)
    problems.extend(reason for needle, reason in banned.items() if needle in text)
    if problems:
        raise ValueError("generated repair prompt conflicts: " + "; ".join(problems))


def node_time_card(
    *,
    target_seconds: int,
    watchdog_seconds: int,
    target_deadline_unix: int,
    hard_deadline_unix: int,
    remaining_total_seconds: float,
) -> str:
    """Separate new-node admission time from the admitted node's deadlines."""

    return f"""# RSI NODE TIME CARD — READ THIS FIRST

Required completion time: {target_seconds}s. Complete the code change, proposal.json, lightweight
self-test and final submit command by Unix {target_deadline_unix}.
Emergency watchdog: {watchdog_seconds}s, ending at Unix {hard_deadline_unix}. This is only a safety
margin for an unexpectedly slow tool or API response; it is not available analysis time and must
not be used as the planned finish time.
Time remaining to admit new nodes when this node started: {remaining_total_seconds:.1f}s.
This admitted node keeps the full target and watchdog deadlines above, even if the admission
window closes while it runs; the admission remainder does not shorten this node's allowance.
Start editing as soon as the central hypothesis is clear. Prefer a focused implementation and one
decisive lightweight check over exhaustive repository reading. Every successful or failed tool
result will carry an updated node-time reminder.

"""
