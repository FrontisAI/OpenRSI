"""Lossless paper layout and unchanged native commit/correction lifecycle."""
import copy
import json

import pytest

from nanorsi import oec_loop
from nanorsi.ledger import Ledger
from nanorsi.oec_prompts import PLANNING, DRAFT_PLANNING
from nanorsi.prompt_layout import initial_message, initial_sections, planning_system
from nanorsi.storage import read_json
from tests.oec_fixtures import archive, ScriptedClient
from tests.test_facts_first import normalize_archive, native, plan_for


@pytest.mark.parametrize('instructions', [PLANNING, DRAFT_PLANNING])
def test_complete_original_system_and_source_are_preserved(instructions):
    baseline = '# original source\nassert 1 == 1\n'
    before = instructions + '\nFROZEN BASELINE SOURCE DATA\n' + baseline
    assert planning_system(instructions, baseline) == 'OEC SYSTEM INSTRUCTION\n' + before


@pytest.mark.parametrize('methods', [{}, None, {'test_family': {'node_ids': [0], 'count': 1}}])
def test_initial_partition_is_reversible_and_does_not_mutate_input(methods):
    before = {
        'capabilities': {'objective': 'loss < 3.27859', 'policy': ['unchanged']},
        'meta': {'methods': methods, 'current_record': {'loss': 3.277, 'n': 8}},
        'new_results': [{'node_id': 1, 'text': '原始观察\nunchanged'}],
        'pending_evidence': [], 'decision_progress': '',
        'initialization': {'drafts_remaining': 5}, 'future_field': None,
    }
    original = copy.deepcopy(before)
    sections = initial_sections(before)
    rebuilt = {}
    for title, value in sections:
        if title.startswith('Task '): rebuilt['capabilities'] = value
        elif title.startswith('Online '): rebuilt['meta'] = value
        elif title.startswith('Method-family '): rebuilt['meta']['methods'] = value
        elif title.startswith('New '): rebuilt['new_results'] = value
        elif title.startswith('Pending '): rebuilt['pending_evidence'] = value
        elif title.startswith('Current '): rebuilt['decision_progress'] = value
        else: rebuilt.update(value)
    assert rebuilt == original
    assert before == original
    text = initial_message(before)
    assert 'Available execution capacity' not in text
    assert 'Online search evidence' in text and 'Method-family direction registry' in text


def test_native_correction_commit_and_resume_survive_new_layout(archive):
    run, state, _ = normalize_archive(archive)
    valid = {'plans': [plan_for(train_steps=3280)]}
    invalid = copy.deepcopy(valid)
    invalid['plans'][0]['unknown_delivery_field'] = True
    client = ScriptedClient([native('commit_decision', invalid), native('commit_decision', valid)])
    accepted = oec_loop.plan(run, state, client, Ledger(run), 1)
    assert len(accepted) == 1 and len(client.calls) == 2
    path = run / 'planning/round-00001'
    session = read_json(path / 'native-session.json')
    first = session['messages'][0]['content']
    assert first.startswith('OEC INITIAL MESSAGE')
    assert (path / 'portfolio-message.txt').read_text() == first
    assert (path / 'system-instruction.txt').read_text() == session['system']
    assert 'unknown' in json.dumps(session['messages']).lower()
    assert {x['name'] for x in client.calls[0][3]['api_tools']} == {'inspect', 'read_source', 'commit_decision'}
    assert oec_loop.plan(run, state, ScriptedClient([]), Ledger(run), 1) == accepted
