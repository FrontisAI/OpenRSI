"""Synthetic planner requests exercise format recovery and scientific reselection."""
import copy
from pathlib import Path

import pytest

from nanorsi import oec_loop
from nanorsi.ledger import Ledger
from nanorsi.planning_contract import (
    PlanRuleError, check_delivery_intent, commit_error_feedback, validate_plans,
)
from nanorsi.protocol import SEEDS
from nanorsi.storage import read_json
from tests.test_facts_first import add_node, native, plan_for
from tests.oec_fixtures import archive, ScriptedClient

FIXTURE = Path(__file__).parent / 'fixtures/planning-rule-recovery/invalid-portfolio.json'


def fixture_requests():
    return [copy.deepcopy(block['input'])
            for message in read_json(FIXTURE)['messages']
            if message.get('role') == 'assistant'
            for block in message.get('content', [])
            if block.get('type') == 'tool_use' and block.get('name') == 'commit_decision']


def certified_source(archive):
    node, _ = add_node(archive, node_id=49, steps=3210, loss=3.27827)
    trial = copy.deepcopy(node['evaluations'][0])
    trial.update(evaluation_id='eval-certified', n=8, seeds=list(SEEDS),
                 trials=[{'seed': seed, 'loss': 3.278345} for seed in SEEDS],
                 loss_mean=3.278345, passes_record_bar=True)
    node['evaluations'].append(trial)
    archive[1]['record'].update(train_steps=3210, node_id=49,
                               internally_verified=True, loss_mean=3.278345)
    return node


def test_format_error_preserves_intent_but_rule_error_unlocks(archive):
    run, state, _ = archive
    certified_source(archive)
    original = fixture_requests()[0]
    stage = {}
    with pytest.raises(ValueError) as caught:
        validate_plans(run, state, original['plans'])
    assert isinstance(caught.value, PlanRuleError)
    format_reply = commit_error_feedback(stage, original, caught.value)
    assert format_reply['error_type'] == 'execution_semantics_conflict'
    assert format_reply['original_request'] == original
    assert 'corrected_request' not in format_reply and 'delivery_correction' not in stage
    # Only an explicit new model choice may remove semantic execution fields.
    corrected = copy.deepcopy(original)
    corrected['plans'][0].pop('implementation', None)
    assert corrected['plans'][0]['intent_text'] == original['plans'][0]['intent_text']
    assert 'implementation' not in corrected['plans'][0]
    check_delivery_intent(stage, corrected)
    with pytest.raises(PlanRuleError, match='complete eight-seed') as caught:
        validate_plans(run, state, corrected['plans'])
    rule_reply = commit_error_feedback(stage, corrected, caught.value)
    assert rule_reply['error_type'] == 'plan_rejected'
    assert 'delivery_correction' not in stage and 'corrected_request' not in rule_reply
    replacement = fixture_requests()[-1]
    check_delivery_intent(stage, replacement)
    assert validate_plans(run, state, replacement['plans'])[0]['primary_node'] == 49


def test_format_error_alone_cannot_silently_redesign(archive):
    args = {'plans': [plan_for(edits=[{'old': 'a', 'new': 'b'}])]}
    stage = {}
    reply = commit_error_feedback(stage, args, ValueError('unknown execution fields: edits'))
    check_delivery_intent(stage, reply['corrected_request'])
    with pytest.raises(ValueError, match='preserve the original'):
        check_delivery_intent(stage, {'plans': [plan_for(intent_text='A different experiment.')]})


def test_missing_portfolio_explanation_locks_only_the_scientific_plans(archive):
    run, state, _ = archive
    args = {'plans': [plan_for(), plan_for(train_steps=3260)]}
    with pytest.raises(ValueError) as caught:
        validate_plans(run, state, args['plans'])
    stage = {}
    reply = commit_error_feedback(stage, args, caught.value)
    assert reply['error_type'] == 'delivery_error'
    assert reply['corrected_request']['plans'] == args['plans']
    with pytest.raises(ValueError, match='preserve the original'):
        check_delivery_intent(stage, {'plans': [plan_for(intent_text='Redesigned experiment.')]})
    corrected = reply['corrected_request']
    corrected['portfolio_reason'] = 'Both probes are specified independently.'
    check_delivery_intent(stage, corrected)
    assert len(validate_plans(run, state, corrected['plans'], corrected['portfolio_reason'])) == 2


def test_surplus_tail_preserves_every_complete_argument():
    import json
    from nanorsi.client import normalize_tool_inputs
    raw = read_json(FIXTURE.parent / 'surplus-tail-response.json')
    original = copy.deepcopy(raw)
    encoded = raw['content'][0]['input']
    expected, end = json.JSONDecoder().raw_decode(encoded)
    assert encoded[end:] == ']}'
    normalized = normalize_tool_inputs(raw)
    assert normalized['content'][0]['input'] == expected
    assert raw == original
    assert len(expected['plans']) == 2
    assert normalized['usage'] == raw['usage'] and normalized['id'] == raw['id']


@pytest.mark.parametrize('text', [
    '{"plans":[{"operation":"improve_direction"}',
    '{"plans":[],"progress":"unfinished',
    '{"plans":[]}] {"plans":[{}]}',
    '{"plans":[]}] trailing prose',
])
def test_tail_compatibility_never_accepts_incomplete_or_extra_transactions(text):
    from nanorsi.client import normalize_tool_inputs, ModelResponseError
    with pytest.raises(ModelResponseError):
        normalize_tool_inputs({'content': [{'type': 'tool_use', 'name': 'commit_decision',
                                           'input': text}]})


def test_native_loop_rejects_duplicate_evaluation_then_accepts_a_legal_replacement(archive):
    run, state, _ = archive
    certified_source(archive)
    before = copy.deepcopy(state['nodes'])
    requests = fixture_requests()
    original = requests[0]
    corrected = copy.deepcopy(original)
    corrected['plans'][0].pop('implementation')
    replacement = requests[-1]
    client = ScriptedClient([
        native('commit_decision', original),
        native('commit_decision', corrected),
        native('read_source', {'node_id': 49}),
        native('commit_decision', replacement),
    ])
    accepted = oec_loop.plan(run, state, client, Ledger(run), 34)
    assert len(client.calls) == 4 and accepted[0]['operation'] == 'improve_direction'
    assert accepted[0]['intent_text'] == replacement['plans'][0]['intent_text']
    assert state['nodes'] == before  # Planning cannot launch or duplicate training.
    session = read_json(run / 'planning/round-00034/native-session.json')
    assert 'delivery_correction' not in session['stages']['portfolio']
    assert oec_loop.plan(run, state, ScriptedClient([]), Ledger(run), 34) == accepted


@pytest.mark.parametrize('loss', [3.27859, 3.27860, float('nan')])
def test_failed_screen_stays_rejected_and_allows_reselection(archive, loss):
    run, state, _ = archive
    node, _ = add_node(archive, node_id=1, loss=3.278)
    node['evaluations'][0]['loss_mean'] = loss
    args = {'plans': [{'operation': 'evaluate_existing', 'node_id': 1, 'n': 8,
                       'intent_text': 'Request certification.'}]}
    with pytest.raises(PlanRuleError) as caught:
        validate_plans(run, state, args['plans'])
    stage = {'delivery_correction': copy.deepcopy(args)}
    assert commit_error_feedback(stage, args, caught.value)['error_type'] == 'plan_rejected'
    assert not stage


@pytest.mark.parametrize('n', [1, 2, 4, 7, 8])
def test_legal_evidence_sizes_are_unchanged(archive, n):
    run, state, _ = archive
    add_node(archive, node_id=1, loss=3.278)
    assert validate_plans(run, state, [{'operation': 'evaluate_existing', 'node_id': 1,
        'n': n, 'intent_text': 'Measure this immutable candidate.'}])[0]['n'] == n


def test_ineligible_source_is_a_rule_but_unknown_id_is_routing(archive):
    run, state, _ = archive
    node, _ = add_node(archive, node_id=1)
    node['status'] = 'failed'
    with pytest.raises(PlanRuleError):
        validate_plans(run, state, [plan_for(primary_node=1)])
    with pytest.raises(ValueError) as caught:
        validate_plans(run, state, [plan_for(primary_node=999)])
    assert not isinstance(caught.value, PlanRuleError)


def test_crossover_rule_still_rejects_ancestor_branches(archive):
    run, state, _ = archive
    add_node(archive, node_id=1)
    add_node(archive, node_id=2, steps=3240)
    state['nodes'][-1]['parent_ids'] = [1]
    with pytest.raises(PlanRuleError, match='non-ancestor'):
        validate_plans(run, state, [plan_for(operation='crossover', primary_node=1,
                                             secondary_node=2, implementation='edit')])


@pytest.mark.parametrize('kind', ['duplicate', 'over_capacity'])
def test_forbidden_portfolio_can_be_replaced_without_changing_limits(archive, kind):
    run, state, _ = archive
    plans = [plan_for(), plan_for()] if kind == 'duplicate' else [
        plan_for(train_steps=3200 + i) for i in range(6)]
    args = {'plans': plans, 'portfolio_reason': 'Recorded fixture portfolio.'}
    stage = {'delivery_correction': copy.deepcopy(args)}
    with pytest.raises(PlanRuleError) as caught:
        validate_plans(run, state, plans, args['portfolio_reason'])
    assert commit_error_feedback(stage, args, caught.value)['error_type'] == 'plan_rejected'
    assert not stage
