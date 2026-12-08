"""Prompt-only priorities must preserve execution and certification contracts."""
import json

from nanorsi.oec_prompts import RULES as COMMON
from nanorsi.oec_prompts import PLANNING, DRAFT_PLANNING
from nanorsi.oec_loop import tools_for_stage
from nanorsi.planning_contract import validate_plans
from tests.oec_fixtures import archive


def test_active_planning_balances_methods_probes_and_certification():
    assert "indefinitely postponing the efficiency" in PLANNING
    assert "A failed larger budget reduction does not rule out a useful intermediate budget probe" in PLANNING
    assert "do not infer endpoint performance from within-run curves" in PLANNING
    assert "Do not default to a sequence of" in PLANNING
    assert "Small code changes remain welcome" in PLANNING
    assert "it does not require an additional mechanism-discovery justification" in PLANNING
    assert "certification has automatic priority" in PLANNING
    assert "Neither screen passage nor a lower proposed step count automatically" in PLANNING
    assert "No operation quotas or forced novelty" in PLANNING
    assert "When several nearby parameter changes fail to improve results, broaden the mechanism" in PLANNING
    for removed in ("leave the exact boundary unresolved and return to method exploration",
                    "keep a queued informative method experiment unless",
                    "A potentially lower record is not, by itself, sufficient"):
        assert removed not in PLANNING


def test_resource_guidance_does_not_expose_accounting_or_change_objective():
    assert "No hard search/node/training time budget" in COMMON
    assert "Do not request detailed token/cost/time accounting logs for routing." in COMMON
    assert "not wall-clock leaderboard performance" in COMMON
    assert "ignore it for scientific choices" not in COMMON
    assert "Objective: minimize train_steps" in COMMON


def test_certification_science_and_tools_remain_available():
    for prompt in (PLANNING, DRAFT_PLANNING):
        assert "Single-seed loss does not" in prompt and "gate additional evidence" in prompt
        assert "Only complete canonical n=8 mean<3.27859 and lower steps certifies" in prompt
        assert "Comparative observations cite both sides" in prompt
        assert "inspect every selected parent/donor before committing" in prompt
        assert "Single-seed passage is neither an" in prompt
    assert {"inspect", "read_source", "commit_decision"} <= {t["name"] for t in tools_for_stage()}


def test_method_example_is_valid_without_a_new_execution_gate(archive):
    run, state, _ = archive
    example = json.JSONDecoder().raw_decode(PLANNING.split("Example commit_decision arguments:\n", 1)[1])[0]
    assert example["plans"][0]["implementation"] == "edit"
    assert example["plans"][0]["train_steps"] == 3290
    assert len(validate_plans(run, state, example["plans"], "")) == 1
    # A one-step budget probe remains executable.
    probe = {"operation": "improve_direction", "primary_node": 0,
             "train_steps": 3289, "implementation": "reuse_recipe",
             "intent_text": "A fixed-recipe budget probe."}
    assert len(validate_plans(run, state, [probe], "")) == 1


def test_initial_draft_contract_remains():
    assert "out of five initial candidates" in DRAFT_PLANNING
    assert "at exactly 3290 train_steps" in DRAFT_PLANNING
    assert "Do not request additional evaluations" in DRAFT_PLANNING
