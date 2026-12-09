"""Planner cards explicitly scope node facts without changing source selection."""
from copy import deepcopy

import pytest

from rsi.oec.briefing import direction_briefs
from rsi.oec.history import build_history
from test_node_reports import sample


@pytest.mark.parametrize("direction, expected_node", [("max", 1), ("min", 2)])
def test_node_evidence_is_scoped_and_family_statistics_are_preserved(direction, expected_node):
    first = sample()
    second = deepcopy(first)
    second.update(node_id=2, metric=5.4, parent_ids=[1])
    second["implementation_review"]["implementation"]["summary"] = "A second concrete method."
    failed = deepcopy(first)
    failed.update(node_id=3, metric=None, valid=False, failure_stage="preflight", errors=["invalid patch"])
    state = {"baseline": {"valid": True, "metric": 5.0}, "nodes": [first, second, failed]}
    history = build_history(state, "ddpo_sd15_aesthetic", direction)
    before = deepcopy(history)

    cards = direction_briefs(history)
    card = next(card for card in cards if card["direction_key"] == "actual_family")
    original = next(card for card in history["directions"] if card["direction_key"] == "actual_family")
    row = next(row for row in history["records"] if row["node_id"] == expected_node)
    representative = card["representative"]
    assert representative["node_id"] == original["representative_node"] == expected_node
    assert representative["science"]["actual_summary"] == row["actual_summary"]
    assert representative["result"]["score"] == original["best_score"]
    assert representative["details"] == f"/history/nodes/node-{expected_node:03d}/report.json"
    assert card["attempts"] == 3 and card["failures"] == 1
    assert card["failure_evidence"]
    for key in ("science", "representative_result", "representative_node", "best_score", "details"):
        assert key not in card
    assert history == before


def test_failed_only_direction_has_no_placeholder_representative():
    failed = sample()
    failed.update(valid=False, metric=None, failure_stage="training", errors=["training failed"])
    history = build_history({"baseline": {"valid": True, "metric": 5.0}, "nodes": [failed]},
                            "ddpo_sd15_aesthetic", "max")
    card = next(card for card in direction_briefs(history) if card["direction_key"] == "actual_family")
    assert "representative" not in card
    assert card["attempts"] == card["failures"] == 1
    assert card["failure_evidence"]


def test_unverified_mechanism_remains_distinct_from_actual_summary():
    history = build_history({"baseline": {"valid": True, "metric": 5.0}, "nodes": [sample()]},
                            "ddpo_sd15_aesthetic", "max")
    row = next(row for row in history["records"] if row["node_id"] == 1)
    row["actual_summary"] = None
    row["mechanism"] = "A proposal, not an observed mechanism."
    card = next(card for card in direction_briefs(history) if card["direction_key"] == "actual_family")
    science = card["representative"]["science"]
    assert science["actual_summary"] is None
    assert science["proposed_mechanism"] == row["mechanism"]
