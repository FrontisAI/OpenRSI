"""Validate research intent, source eligibility and normalized proposals."""
import pytest

from test_oec import plan, toolbox
from rsi.implementation_review import (
    _existing_family_profiles, validate_review_payload,
)


def ready_box():
    box = toolbox()
    return box


def test_controller_derives_duplicate_fields_and_preserves_intent():
    box = ready_box()
    minimal = plan()
    for field in ("primary_direction", "secondary_direction", "secondary_node", "repeat_count"):
        minimal.pop(field)
    assert box.validate([minimal]) == [plan()]
    copied_wrong = dict(minimal, primary_direction="mistyped-label", repeat_count=10)
    assert box.validate([copied_wrong]) == [plan()]
    assert minimal == {key: value for key, value in plan().items() if key in minimal}


@pytest.mark.parametrize("component", [
    "loss and its gradient estimator", "sampling + unbiased correction",
    "interacting components: " + "an explanatory phrase " * 10,
])
def test_principal_problem_is_not_a_punctuation_or_length_gate(component):
    p = plan()
    p["target_component"] = component
    assert ready_box().validate([p])[0]["target_component"] == component.strip()


@pytest.mark.parametrize("node_id", [False, "0", 999, None])
def test_illegal_sources_remain_rejected(node_id):
    p = plan()
    p["primary_node"] = node_id
    with pytest.raises(ValueError, match="valid direction representative"):
        ready_box().validate([p])


def test_crossover_source_constraints_and_controller_mode():
    box = ready_box()
    box.history["directions"] += [
        {"direction_key": "mechanism_one", "representative_node": 3},
        {"direction_key": "mechanism_two", "representative_node": 4},
    ]
    p = plan()
    p.update(operation="crossover", primary_node=3, secondary_node=4,
             compatibility="the estimator preserves the donor's output contract")
    accepted = box.validate([p])[0]
    assert accepted["primary_direction"] == "mechanism_one"
    assert accepted["secondary_direction"] == "mechanism_two"
    assert accepted["crossover_mode"] == "component_transfer"
    p["secondary_node"] = 0
    with pytest.raises(ValueError, match="non-baseline"):
        box.validate([p])
    p["secondary_node"] = 4
    box.ancestor = lambda node: {0, 3, node}
    with pytest.raises(ValueError, match="unrelated"):
        box.validate([p])


def test_new_mechanism_is_not_vetoed_by_lexical_overlap_or_missing_axis():
    box = ready_box()
    box.history["directions"].append({"direction_key": "objective", "representative_node": 3})
    p = plan()
    p["operation"] = "new_direction"
    assert box.validate([p])[0]["operation"] == "new_direction"
    p["primary_node"] = 3
    accepted = box.validate([p])[0]
    assert accepted["operation"] == "new_direction"
    assert accepted["primary_node"] == 3
    assert accepted["primary_direction"] == "objective"


def test_read_gate_removed_and_real_resource_boundaries_stay():
    box = toolbox()
    assert box.validate([plan()]) == [plan()]
    p = plan()
    p["extra_gpu"] = 1
    with pytest.raises(ValueError, match="unknown plan fields"):
        ready_box().validate([p])
    p = plan()
    p["mechanism_hypothesis"] = "pip install an extra package"
    with pytest.raises(ValueError, match="executable"):
        ready_box().validate([p])


def test_source_citation_is_not_an_instruction_to_edit_a_file():
    p = plan()
    p["evidence_basis"] = ["The learning signal in /workspace/train.py is unbounded."]
    assert ready_box().validate([p])[0]["evidence_basis"] == p["evidence_basis"]
    p["mechanism_hypothesis"] = "modify the file train.py to implement the estimator"
    with pytest.raises(ValueError, match="implementation detail"):
        ready_box().validate([p])


def test_normalized_reservation_is_stable_without_plan_echo():
    p = plan()
    p.pop("repeat_count")
    p.pop("primary_direction")
    box = ready_box()
    receipt = box.reserve([p])
    assert "proposals" not in receipt
    accepted = box.memory["reservation"]
    assert box.validate([p]) == accepted == [plan()]
    assert box.validate(accepted) == accepted


def review_payload():
    return {
        "implementation_executed": True, "plan_alignment": "matched",
        "implementation": {
            "summary": "Uses a bounded influence gradient update.",
            "changed_components": [f"component_{index}" for index in range(12)],
            "method_tags": ["bounded_update"] * 12,
        },
        "family": {
            "name": "bounded_influence_update", "closest": [],
            "rationale": "Different influence rule within pairwise learning.",
            "baseline_equivalent": False,
        },
        "evidence": [f"train.py:rule_{index}" for index in range(13)],
    }


def test_review_keeps_long_valid_lists_and_only_deduplicates():
    checked = validate_review_payload(review_payload(), [])
    assert len(checked["implementation"]["changed_components"]) == 12
    assert checked["implementation"]["method_tags"] == ["bounded_update"]
    assert len(checked["evidence"]) == 13


def test_reviewer_gets_mechanism_profiles_not_scores_or_macro_class_only():
    task = "ultrafeedback_bt_rm_rewardbench"
    review = dict(review_payload(), review_status="complete")
    node = {"node_id": 1, "metric": 12345.6789, "implementation_review": review}
    profiles = _existing_family_profiles({"nodes": [node]}, task)
    assert any(row["summary"] == review["implementation"]["summary"] for row in profiles)
    assert "score" not in str(profiles)


