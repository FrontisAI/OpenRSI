"""Review presentation must not discard a scientifically complete experiment."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsi.implementation_review import (
    normalize_review_payload,
    review_completed_implementation,
    validate_review_payload,
)


def review():
    return {
        "implementation_executed": True,
        "plan_alignment": "matched",
        "implementation": {"summary": "Grouped draws activated prompt-conditioned advantages."},
        "family": {
            "name": "grouped_per_prompt_advantages",
            "rationale": "Groups draws to activate the prompt-conditioned estimator.",
            "baseline_equivalent": False,
        },
        "evidence": ["/review-evidence/train.log:952: prompt-conditioned branch ran"],
    }


@pytest.mark.parametrize("value", [None, "advantage estimator", ["advantage estimator", "advantage estimator"]])
def test_descriptive_lists_are_optional_and_accept_a_single_string(value):
    payload = review()
    payload["implementation"]["changed_components"] = value
    payload["implementation"]["method_tags"] = value
    payload["family"]["closest"] = value
    original = copy.deepcopy(payload)
    checked = validate_review_payload(payload, [])
    expected = [] if value is None else ["advantage estimator"]
    assert checked["implementation"]["changed_components"] == expected
    assert checked["implementation"]["method_tags"] == expected
    assert checked["family"]["closest"] == expected
    assert payload == original


def test_missing_descriptive_lists_do_not_erase_execution_or_evidence():
    checked = validate_review_payload(review(), [])
    assert checked["implementation_executed"] is True
    assert checked["plan_alignment"] == "matched"
    assert checked["implementation"]["changed_components"] == []
    assert checked["implementation"]["method_tags"] == []
    assert checked["evidence"] == review()["evidence"]
    assert normalize_review_payload(checked) == checked


def test_unambiguous_spellings_are_canonicalized_without_guessing():
    payload = review()
    payload["implementation_executed"] = " TRUE "
    payload["plan_alignment"] = " Matched "
    payload["family"]["baseline_equivalent"] = " FALSE "
    payload["family"]["name"] = "Grouped-Per Prompt Advantages"
    payload["evidence"] = payload["evidence"][0]
    checked = validate_review_payload(payload, [])
    assert checked["implementation_executed"] is True
    assert checked["family"]["baseline_equivalent"] is False
    assert checked["family"]["name"] == "grouped_per_prompt_advantages"
    assert checked["plan_alignment"] == "matched"
    assert checked["evidence"] == review()["evidence"]


@pytest.mark.parametrize("field,value", [
    ("implementation_executed", None),
    ("implementation_executed", "probably"),
    ("plan_alignment", "unknown"),
    ("evidence", None),
])
def test_unknown_scientific_judgments_are_not_invented(field, value):
    payload = review()
    payload[field] = value
    with pytest.raises(ValueError):
        validate_review_payload(payload, [])


def test_unreadable_optional_description_does_not_discard_execution():
    payload = review()
    payload["implementation"]["changed_components"] = {"maybe": "estimator"}
    checked = validate_review_payload(payload, [])
    assert checked["implementation_executed"] is True
    assert checked["implementation"]["changed_components"] == []


def test_real_ddpo_top_level_fields_are_read_without_losing_claims():
    payload = review()
    payload["baseline_equivalent"] = payload["family"].pop("baseline_equivalent")
    payload["changed_components"] = ["shrinkage advantage estimator"]
    payload["method_tags"] = ["denoising_step_credit"]
    checked = validate_review_payload(payload, [])
    assert checked["family"]["baseline_equivalent"] is False
    assert checked["implementation"]["changed_components"] == payload["changed_components"]
    assert checked["implementation"]["method_tags"] == payload["method_tags"]
    assert normalize_review_payload(checked) == checked


def test_flat_review_and_label_presentation_are_accepted():
    payload = {
        "implementation_executed": "true", "plan_alignment": " Matched ",
        "summary": "The candidate applied robust advantages.",
        "name": "2-stage/Robust Advantages", "baseline_equivalent": "false",
        "evidence": "/review-evidence/train.log:952: robust advantages ran",
    }
    checked = validate_review_payload(payload, [])
    assert checked["implementation_executed"] is True
    assert checked["family"]["name"] == "2_stage_robust_advantages"
    assert checked["family"]["rationale"] == ""
    assert checked["family"]["baseline_equivalent"] is False


def test_missing_equivalence_is_unknown_not_automatically_baseline():
    payload = review()
    payload["family"].pop("baseline_equivalent")
    assert validate_review_payload(payload, [])["family"]["baseline_equivalent"] is None


def test_conflicting_equivalence_judgments_are_not_resolved_by_guessing():
    payload = review()
    payload["baseline_equivalent"] = True
    with pytest.raises(ValueError, match="conflicting"):
        validate_review_payload(payload, [])


@pytest.mark.parametrize("evidence", [None, [], ""])
def test_empty_evidence_still_requires_a_real_review(evidence):
    payload = review()
    payload["evidence"] = evidence
    with pytest.raises(ValueError):
        validate_review_payload(payload, [])


def test_runner_normalization_is_accepted_by_already_loaded_strict_parser():
    normalized = normalize_review_payload(review())
    for section, key in (("implementation", "changed_components"), ("implementation", "method_tags"), ("family", "closest")):
        assert isinstance(normalized[section][key], list)
    assert normalized["implementation_executed"] is True
    assert normalized["family"]["baseline_equivalent"] is False


def test_post_run_review_accepts_real_execution_with_missing_descriptive_lists(tmp_path: Path, monkeypatch):
    import rsi.implementation_review as module

    patch = tmp_path / "method.patch"
    patch.write_text("+candidate implementation\n")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    node = {
        "node_id": 7,
        "candidate_admission": {"accepted": True},
        "runtime_receipt": {
            "status": "success", "baseline": False,
            "source": "controller_continuous_process_protocol",
            "completed_units": 4, "checkpoint_valid": True,
            "metrics": {"implementation_path": "/workspace/rsi_method/method.py"},
        },
    }
    state = {"nodes": [node]}
    controller = SimpleNamespace(
        spec=SimpleNamespace(name="ddpo_sd15_aesthetic"),
        charge=lambda *_args: None,
    )
    monkeypatch.setattr(module, "build_review_evidence", lambda *_args, **_kwargs: tmp_path)
    (tmp_path / "evaluation-binding.json").write_text(json.dumps({"evaluation_id": "eval-fixture"}))
    monkeypatch.setattr(module, "run_cc_review", lambda *_args: {
        "evaluation_id": "eval-fixture", "method": {"family": "robust", "summary": "Robust estimator."}})
    result = review_completed_implementation(controller, state, node, artifacts, patch)
    assert result["review_status"] == "complete"
    assert "implementation_executed" not in result
    assert "scientific_valid" not in node
    assert "errors" not in result
    assert json.loads((artifacts / "implementation_review.json").read_text()) == result


@pytest.mark.parametrize("failure", ["unreadable_judgment", "agent_failure"])
def test_incomplete_review_never_invents_negative_scientific_judgments(tmp_path, monkeypatch, failure):
    import rsi.implementation_review as module

    patch = tmp_path / "method.patch"
    patch.write_text("+candidate implementation\n")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    node = {
        "node_id": 7, "metric": 5.7, "technical_valid": True,
        "candidate_admission": {"accepted": True},
        "runtime_receipt": {
            "status": "success", "baseline": False,
            "source": "controller_continuous_process_protocol",
            "completed_units": 4, "checkpoint_valid": True,
            "metrics": {"implementation_path": "/workspace/rsi_method/method.py"},
        },
    }
    controller = SimpleNamespace(spec=SimpleNamespace(name="ddpo_sd15_aesthetic"), charge=lambda *_args: None)
    monkeypatch.setattr(module, "build_review_evidence", lambda *_args, **_kwargs: tmp_path)
    def run(*_args):
        if failure == "agent_failure":
            raise RuntimeError("review agent did not return a report")
        return dict(review(), implementation_executed="unknown")
    monkeypatch.setattr(module, "run_cc_review", run)
    result = review_completed_implementation(controller, {"nodes": [node]}, node, artifacts, patch)
    assert result["review_status"] == "incomplete"
    assert "implementation_executed" not in result
    assert "plan_alignment" not in result and "family" not in result
    assert "implementation_executed" not in node and "scientific_valid" not in node
    assert node["metric"] == 5.7 and node["technical_valid"] is True
    assert node["phases"]["implementation_review"]["status"] == "incomplete"


def test_unknown_review_judgments_stay_unknown_in_cards_and_brain_history():
    from rsi.experience import build_experience_card
    from rsi.oec.history import build_history, build_search_evidence

    node = {
        "node_id": 1, "mode": "improve", "parent_ids": [0], "status": "complete",
        "metric": 5.7, "technical_valid": True, "scientific_valid": None,
        "implementation_executed": None, "valid": False,
        "implementation_review": {"review_status": "incomplete", "implementation_executed": None},
    }
    task = "ddpo_sd15_aesthetic"
    card = build_experience_card(owner=node, task=task, direction="max", previous_cards=[])
    assert card["status"] == "review_incomplete"
    assert card["implementation_executed"] is None
    assert card["scientific_valid"] is None and card["baseline_equivalent"] is None
    history = build_history({"baseline": {"valid": True, "metric": 5.4}, "nodes": [node]}, task, "max")
    row = next(row for row in history["records"] if row["node_id"] == 1)
    assert row["implementation_executed"] is None
    assert row["valid"] is True and row["baseline_equivalent"] is None
    quality = build_search_evidence(history, remaining_seconds=1000)["implementation_quality"]
    assert quality["reviewed_count"] == 0
    assert quality["implementation_execution_rate"] is None
