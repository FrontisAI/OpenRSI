"""Baseline routing hints and explicit corrections preserve measured evidence."""
import copy
import json

import pytest

from nanorsi.history import capabilities, publish_history
from nanorsi.planning_contract import PlanRuleError, validate_plans
from nanorsi.runner import evaluate
from nanorsi.protocol import require_eight_seed_screen
from nanorsi.research_index import verification_state
from nanorsi.research_views import snapshot_history
from nanorsi.science import prepare_observations, apply_decision_memory
from nanorsi.storage import read_json
from tests.oec_fixtures import archive
from tests.test_facts_first import add_node, normalize_archive


def cards(history):
    return [json.loads(line) for line in (history / 'experience_cards.jsonl').read_text().splitlines()]


def test_baseline_policy_agrees_across_decision_views(archive):
    run, state, history = normalize_archive(archive)
    baseline = state['nodes'][0]
    # A passing calibration remains evidence even though node 0 cannot request certification.
    assert require_eight_seed_screen(baseline)
    verdict = verification_state(baseline, state['nodes'])
    assert verdict['single_seed_below_bar'] is True
    assert verdict['can_request_eight_seed'] is False
    assert verdict['reason'] == 'baseline_single_seed_calibration_only'
    assert 0 not in read_json(history / 'meta.json')['verification_candidates']
    assert 0 not in read_json(history / 'meta.json')['record_contender_verification_candidates']
    assert read_json(history / 'node_index.json')['nodes'][0]['source_eligible'] is True
    policy = read_json(history / 'scientific_capabilities.json')['eight_seed_policy']
    assert policy == capabilities()['eight_seed_policy']
    assert 'Baseline node 0 uses n=1 calibration only' in policy


@pytest.mark.parametrize("protocol", [None, "cumulative-canonical-seeds-v1", "independent-canonical-seed-sets-v1"])
def test_baseline_eight_seed_request_is_rejected(archive, protocol):
    run, state, _ = normalize_archive(archive)
    state["evaluation_protocol"] = protocol
    baseline = state["nodes"][0]
    assert require_eight_seed_screen(baseline)
    plan = {"operation": "evaluate_existing", "node_id": 0, "n": 8, "intent_text": "Measure the reference."}
    with pytest.raises(PlanRuleError, match="Baseline node 0"):
        validate_plans(run, state, [plan])
    if protocol == "independent-canonical-seed-sets-v1":
        from nanorsi.storage import atomic_json
        atomic_json(run / "state.json", state)
        with pytest.raises(ValueError, match="Baseline node 0"):
            evaluate(state["project_root"], run, baseline, 8, "brain_requested", save=lambda: pytest.fail("evaluation started"))


def test_reduced_candidate_keeps_existing_screen_and_certification_rules(archive):
    node, history = add_node(archive, steps=3280, loss=3.27728)
    run, state, _ = archive
    meta = read_json(history / 'meta.json')
    assert meta['verification_candidates'] == [1]
    assert meta['record_contender_verification_candidates'] == [1]
    assert verification_state(node, state['nodes'])['can_request_eight_seed'] is True
    node['evaluations'][0]['loss_mean'] = 3.27859
    assert verification_state(node, state['nodes'])['can_request_eight_seed'] is False
    assert verification_state(state['nodes'][0], state['nodes'])['single_seed_below_bar'] is True


def test_supersedes_updates_reports_and_cards_without_erasing_audit_or_measurements(archive):
    node, history = add_node(archive, steps=3280, loss=3.27728)
    run, state, _ = archive
    original = {'node_id': 1,
                'observation': 'The crossing is strictly inside a measured budget interval.',
                'scope': 'A single seed; the unsupported boundary claim is retained for this regression.',
                'evidence_refs': ['eval-node-1']}
    old = prepare_observations(state, history, [original], 'old-decision')
    apply_decision_memory(run, state, old, [], 'old-decision', '')
    history = publish_history(run, state, {})
    snapshot, identity = snapshot_history(run, history, run / 'saved-input', 'portfolio')
    snapshot_card = (snapshot / 'experience_cards.jsonl').read_text()
    original_measurements = copy.deepcopy([n['evaluations'] for n in state['nodes']])
    corrected = {**original,
                 'observation': 'The measured shorter budget failed and this budget passed; unmeasured budgets remain unknown.',
                 'scope': 'These endpoints only; no monotonicity, repeatability or eight-seed certification inferred.',
                 'supersedes': [old[0]['observation_id']]}
    new = prepare_observations(state, history, [corrected], 'explicit-maintenance-correction')
    apply_decision_memory(run, state, new, [], 'explicit-maintenance-correction', '')
    apply_decision_memory(run, state, new, [], 'explicit-maintenance-correction', '')
    history = publish_history(run, state, {})
    assert len(state['scientific_observations']) == 2
    assert state['scientific_observations'][0] == old[0]
    assert new[0]['supersedes'] == [old[0]['observation_id']]
    assert [n['evaluations'] for n in state['nodes']] == original_measurements
    report = read_json(history / 'nodes/node-0001/report.json')
    assert len(report['lessons']) == 1
    assert report['lessons'][0]['observation'] == corrected['observation']
    current = cards(history)[1]['findings'][0]['observations']
    assert len(current) == 1 and current[0]['observation_id'] == new[0]['observation_id']
    assert (snapshot / 'experience_cards.jsonl').read_text() == snapshot_card
    assert old[0]['observation_id'] in snapshot_card
    assert new[0]['observation_id'] not in snapshot_card
