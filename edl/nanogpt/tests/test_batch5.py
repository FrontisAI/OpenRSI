"""Offline direction projection and bounded sequential portfolio regressions."""
import copy
import json

import pytest

from nanorsi.direction_cards import direction_cards
from nanorsi.history import publish_history
from nanorsi.ledger import Ledger
from nanorsi import oec_loop
from nanorsi.planning_contract import validate_plans
from nanorsi.protocol import SEEDS
from nanorsi.storage import read_json
from tests.oec_fixtures import archive, ScriptedClient
from tests.test_facts_first import normalize_archive, add_node, native, plan_for


def test_direction_cards_keep_scoped_negative_evidence_and_cross_family_attempts(archive):
    run, state, _ = normalize_archive(archive)
    original = {'observation': 'The joint variant lost the measured parent advantage.',
                'scope': 'Joint changes do not identify a component effect.',
                'evidence_refs': ['evaluations/eval-node-1/curve.json']}
    node, _ = add_node(archive, steps=3280, loss=3.279, note=original)
    node['implementation_note'] = 'Budget reduced; all optimizer settings retained.'
    node['plan']['implementation'] = 'reuse_recipe'
    node['method_families'] = ['muon_adamw_linear_cooldown']
    for i in (2, 3, 4, 5):
        child, _ = add_node(archive, node_id=i, steps=3280-i, loss=3.279+i/100000)
        child['parent_ids'] = [1]
        child['method_families'] = ['different_mechanism']
        child['implementation_note'] = 'Test an alternate optimizer mechanism.'
        child['evaluations'][0]['finished_at'] = f'2026-10-18T00:00:0{i}+00:00'
    # Completion time, rather than creation ID, determines the recent window.
    node['evaluations'][0]['finished_at'] = '2026-10-18T00:00:09+00:00'
    history = publish_history(run, state, {})
    meta = read_json(history / 'meta.json')
    card = meta['methods']['muon_adamw_linear_cooldown']
    assert card['description']['node_id'] == 0
    assert [x['node_id'] for x in card['recent_attempts']] == [4, 5, 1]
    assert card['recent_attempts'][0]['method_family'] == 'different_mechanism'
    row = card['recent_attempts'][-1]
    assert 'implementation_note' not in row
    assert row['code_change'].startswith('train_steps 3290 -> 3280')
    assert row['results'][0]['comparison']['delta']['loss_mean'] > 0
    # The bounded projection must not erase detailed science or older sources.
    report = read_json(history / 'nodes/node-0001/report.json')
    assert original in report['lessons']
    assert report['limitations']
    assert (history / 'nodes/node-0002/source/train_gpt_simple.py').is_file()


@pytest.mark.parametrize('fault', [None, 'revision', 'seeds', 'completed', 'protocol_valid', 'loss_mean'])
def test_direction_certification_only_uses_current_complete_canonical_evidence(archive, fault):
    node, _ = add_node(archive, steps=3250, loss=3.277)
    node['method_families'] = ['test']
    event = copy.deepcopy(node['evaluations'][0])
    event.update(evaluation_id='eval-eight', n=8, seeds=list(SEEDS),
                 trials=[{'seed': s, 'loss': 3.277} for s in SEEDS])
    if fault:
        event[fault] = {'revision': 9, 'seeds': [999], 'completed': False,
                        'protocol_valid': False, 'loss_mean': float('nan')}[fault]
    node['evaluations'].append(event)
    card = direction_cards({'test': {'node_ids': [1]}}, {1: node}, {})['test']
    assert ('lowest_certified' in card) == (fault is None)


def test_five_drafts_and_source_choice_are_not_restricted_to_baseline(archive):
    node, _ = add_node(archive, steps=3290, loss=3.277)
    run, state, _ = archive
    state['initial_draft_target'] = 5
    plans = [plan_for(operation='draft', primary_node=1, train_steps=3290,
                      implementation='edit', intent_text=f'Test optimizer mechanism {i}.') for i in range(5)]
    assert len(validate_plans(run, state, plans, 'Distinct already specified mechanisms.')) == 5
    assert len(validate_plans(run, state, plans[:1], '')) == 1
    state['nodes'][1]['operation'] = 'draft'
    with pytest.raises(ValueError, match='only 4 draft slot'):
        validate_plans(run, state, plans, 'Independent experiments.')


@pytest.mark.parametrize('action,count', [('keep_remaining', 4), ('cancel_remaining', 0), ('replace_remaining', 2)])
def test_five_plan_feedback_is_targeted_and_recoverable(archive, action, count):
    run, state, _ = normalize_archive(archive)
    plans = oec_loop.plan(run, state, ScriptedClient([native('commit_decision', {
        'plans': [plan_for(train_steps=3280-i) for i in range(5)],
        'portfolio_reason': 'Already specified fixed-recipe controls.'})]), Ledger(run), 1)
    add_node(archive, steps=3280, loss=3.279)
    checkpoint = {'slot': 1, 'remaining': plans[1:]}
    args = {'action': action, 'reason': 'Review only what the new result changes.'}
    if action == 'replace_remaining':
        args['plans'] = [plan_for(train_steps=3260-i) for i in range(2)]
    client = ScriptedClient([native('commit_decision', args)])
    result = oec_loop.plan(run, state, client, Ledger(run), 1, checkpoint=checkpoint)
    assert len(result['plans']) == count
    context = read_json(run / 'planning/round-00001/feedback-1-context.json')
    assert set(context) == {'new_results', 'pending_evidence', 'current_record', 'feedback', 'evaluation_cost'}
    assert [x['node_id'] for x in context['new_results']] == [1]
    assert len(context['feedback']['remaining']) == 4
    assert oec_loop.tools_for_stage(checkpoint)[-1]['input_schema']['properties']['plans']['maxItems'] == 4
    assert oec_loop.plan(run, state, ScriptedClient([]), Ledger(run), 1, checkpoint=checkpoint) == result
    assert {t['name'] for t in client.calls[0][3]['api_tools']} == {'inspect', 'read_source', 'commit_decision'}


def test_feedback_cannot_expand_and_keeps_original_remainder_after_correction(archive):
    run, state, _ = normalize_archive(archive)
    plans = oec_loop.plan(run, state, ScriptedClient([native('commit_decision', {
        'plans': [plan_for(train_steps=3280-i) for i in range(5)],
        'portfolio_reason': 'Specified controls.'})]), Ledger(run), 1)
    client = ScriptedClient([
        native('commit_decision', {'action': 'replace_remaining', 'reason': 'Expand.',
            'plans': [plan_for(train_steps=3260-i) for i in range(5)]}),
        native('commit_decision', {'action': 'keep_remaining', 'reason': 'Retain useful controls.'})])
    result = oec_loop.plan(run, state, client, Ledger(run), 1,
                           checkpoint={'slot': 1, 'remaining': plans[1:]})
    assert len(result['plans']) == 4 and len(client.calls) == 2
    assert 'cannot enlarge' in json.dumps(client.calls[1][2])


def test_controller_executes_five_slots_and_resumes_without_repeating_completed_work(tmp_path, monkeypatch):
    from tests.test_search_integration import make_search
    search = make_search(tmp_path, monkeypatch)
    plans = [{'operation': 'draft', 'primary_node': 0, 'method_families': ['test'],
              'source_hashes': {}, 'intent_text': f'Mechanism {i}.'} for i in range(5)]
    executed, checkpoints = [], []
    pause = [True]

    def planning(root, state, *args, checkpoint=None):
        if state['round'] > 1:
            raise KeyboardInterrupt()
        if checkpoint is None:
            assert not executed
            return copy.deepcopy(plans)
        assert len(executed) == checkpoint['slot']
        if checkpoint['slot'] == 2 and pause[0]:
            pause[0] = False
            raise KeyboardInterrupt()
        checkpoints.append(checkpoint['slot'])
        return {'action': 'keep_remaining', 'reason': 'New evidence preserves the remaining tests.',
                'plans': checkpoint['remaining']}

    def candidate(proposal, plan_id):
        assert plan_id not in executed
        executed.append(plan_id)
        search.state['nodes'].append({'node_id': len(search.state['nodes']), 'plan_id': plan_id,
            'parent_ids': [0], 'method_families': ['test'], 'status': 'complete',
            'operation': 'draft', 'evaluations': []})

    monkeypatch.setattr('nanorsi.search.plan', planning)
    monkeypatch.setattr(search, 'candidate', candidate)
    search.start()
    assert len(executed) == 2 and search.state['pending_portfolio']['cursor'] == 2
    search.start()
    assert executed == [f'round-00001-slot-{i}' for i in range(1, 6)]
    assert checkpoints == [1, 2, 3, 4]
    assert search.state['round'] == 2 and 'pending_portfolio' not in search.state
