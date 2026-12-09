"""Exercise draft delivery and intent recovery with synthetic tool calls."""
import copy
import json
from pathlib import Path

import jsonschema
import pytest

from nanorsi import executor, oec_loop
from nanorsi.client import ToolClient
from nanorsi.errors import IntentError
from nanorsi.ledger import Ledger
from nanorsi.planning_contract import (commit_error_feedback, initial_drafts_remaining,
    plan_schema, require_research_intent, validate_plans)
from nanorsi.science import publish_facts
from nanorsi.search import Search
from nanorsi.storage import read_json, atomic_json
from tests.test_facts_first import native, make_candidate
from tests.oec_fixtures import archive, PROJECT, ScriptedClient

FIXTURE = Path(__file__).parent / 'fixtures/phase-contract'


def draft_responses():
    session = read_json(FIXTURE / 'planning-session.json')
    return [{'stop_reason': 'tool_use', 'content': m['content']}
            for m in session['messages'] if m['role'] == 'assistant']


def first_args():
    return copy.deepcopy(next(b['input'] for b in draft_responses()[0]['content']
                              if b.get('type') == 'tool_use'))


def cleaned_args():
    stage = {}
    return commit_error_feedback(stage, first_args(), ValueError('unknown execution fields: edits'))['corrected_request']


def test_schema_and_validation_share_plan_fields():
    args = first_args()
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(args['plans'][0], plan_schema())
    for plan in cleaned_args()['plans']:
        jsonschema.validate(plan, plan_schema())
    schema = oec_loop.tools_for_stage()[-1]['input_schema']['properties']['plans']['items']
    assert schema == plan_schema()


def test_recovering_failed_calls_preserves_both_scientific_plans(archive):
    run, state, _ = archive
    state['initial_draft_target'] = 3
    state['nodes'][0]['evaluations'][0]['passes_record_bar'] = False
    publish_facts(run, state, state['nodes'][0])
    scripted = draft_responses()
    assert len(scripted) == 5
    # Two invalid submissions, two inspection turns, then a placeholder.
    corrected = cleaned_args()
    client = ScriptedClient(scripted + [native('commit_decision', corrected)])
    result = oec_loop.plan(run, state, client, Ledger(run), 1)
    assert len(client.calls) == 6
    assert [p['intent_text'] for p in result] == [p['intent_text'] for p in first_args()['plans']]
    assert len(result) == 2 and all(p['operation'] == 'draft' for p in result)
    assert 'cosine' in result[0]['intent_text'].lower()
    assert 'momentum' in result[1]['intent_text'].lower()
    stored = read_json(run / 'planning/round-00001/native-session.json')
    feedback = [json.loads(b['content']) for m in stored['messages'] if m['role'] == 'user'
                and isinstance(m['content'], list) for b in m['content']
                if b.get('is_error')]
    assert any('preserve the original plan count and intent_text' in x['error'] for x in feedback)
    assert feedback[0]['corrected_request']['plans'] == corrected['plans']
    assert [n['node_id'] for n in state['nodes']] == [0]


def test_placeholder_rejected_at_commit_and_before_design(archive, monkeypatch):
    run, state, _ = archive
    request = read_json(FIXTURE / 'design-request.json')
    placeholder = request['intent']
    with pytest.raises(ValueError, match='not experiments'):
        validate_plans(run, state, [placeholder])
    monkeypatch.setattr(ToolClient, 'call', lambda *a, **k: pytest.fail('Placeholder reached model'))
    node = {'plan': placeholder}
    with pytest.raises(IntentError):
        executor.implement(PROJECT, run, node, state, None, Ledger(run))
    assert not (run / 'nodes').exists()


@pytest.mark.parametrize('text', ['', 'TODO', 'placeholder', 'Schema probe: minimal plan to elicit required execution fields.'])
def test_explicit_missing_intent_is_not_science(text):
    with pytest.raises(ValueError):
        require_research_intent(text)


def test_worker_can_return_underspecified_intent_without_repair_or_draft_slot(archive, monkeypatch):
    run, state, _ = archive
    node = make_candidate(archive)
    state['initial_draft_target'] = 3
    node['operation'] = 'draft'
    node['plan_id'] = 'round-00001-slot-1'
    node['plan']['intent_text'] = 'Investigate early optimization stability.'
    node['plan']['operation'] = 'draft'
    node['plan']['train_steps'] = 3290
    # Preserve handoff identity while exercising a real code-phase clarification.
    handoff = run / node['plan']['research_session']['handoff']
    bundle = read_json(handoff)
    bundle['intent']['intent_text'] = node['plan']['intent_text']
    bundle['intent']['operation'] = 'draft'
    bundle['intent']['train_steps'] = 3290
    atomic_json(handoff, bundle)
    from nanorsi.storage import digest
    node['plan']['research_session']['handoff_sha256'] = digest(handoff)
    calls = []
    def respond(*args, **kwargs):
        calls.append(kwargs)
        return native('intent_error', {'reason': 'Specify the intended mechanism; no concrete change was selected.'})
    monkeypatch.setattr(ToolClient, 'call', respond)
    with pytest.raises(IntentError, match='Specify the intended mechanism') as caught:
        executor.implement(PROJECT, run, node, state, None, Ledger(run))
    assert len(calls) == 1 and 'intent_error' in {t['name'] for t in calls[0]['api_tools']}
    assert not (run / 'nodes/node-0001/work/train_gpt_simple.py').exists()
    search = Search.__new__(Search)
    search.run, search.state = run, state
    search.event = lambda *a, **k: None
    search.save = lambda: None
    search.return_intent_to_planning(node['plan'], node['plan_id'], caught.value, [])
    assert [n['node_id'] for n in state['nodes']] == [0]
    assert initial_drafts_remaining(state) == 3
    assert not (run / 'nodes/node-0001').exists()
    assert (run / 'intent-errors/round-00001-slot-1').is_dir()
    assert state['intent_clarification']['reason'].startswith('Specify')
