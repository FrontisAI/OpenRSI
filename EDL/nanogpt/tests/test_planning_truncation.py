"""Exercise planning truncation with synthetic transport responses."""
import copy
import json
from pathlib import Path

import pytest

from nanorsi import oec_loop
from nanorsi.client import Credentials, PlanningTruncatedError, ToolClient
from nanorsi.ledger import Ledger
from nanorsi.storage import read_json
from tests.oec_fixtures import archive, ScriptedClient
from tests.test_facts_first import native, plan_for, normalize_archive
from tests.test_client_recovery import Response

FIXTURE = Path(__file__).parent / 'fixtures/planning-max-tokens.json'


def truncated_response():
    return copy.deepcopy(read_json(FIXTURE)['response'])


def commit():
    response = native('commit_decision', {'plans': [plan_for(train_steps=3250)]})
    response.update(model='glm-5.2', usage={'input_tokens': 10, 'output_tokens': 20})
    return response


def test_truncated_planning_continues_once_and_retains_science(archive, monkeypatch):
    run, state, _ = normalize_archive(archive)
    replies = iter([truncated_response(), commit()]); requests = []
    def post(url, **kwargs):
        requests.append(copy.deepcopy(kwargs['json']))
        return Response(next(replies))
    monkeypatch.setattr('nanorsi.client.requests.post', post)
    ledger = Ledger(run)
    client = ToolClient(Credentials('offline-placeholder', 'glm-5.2', 'https://offline.invalid/v1'), ledger)
    plans = oec_loop.plan(run, state, client, ledger, 1)
    assert len(requests) == 2 and plans[0]['train_steps'] == 3250
    assert all('output_config' not in r and r['max_tokens'] == 32000 for r in requests)
    session = read_json(run / 'planning/round-00001/native-session.json')
    stage = session['stages']['portfolio']
    assert stage['truncation_retries'] == 1 and stage['accepted']
    assert session['source_reads']['0']
    assert session['messages'][0] == requests[0]['messages'][0]
    assert '32000 output-token limit' in requests[1]['messages'][-1]['content']
    failed_text = truncated_response()['content'][0]['text']
    assert failed_text not in json.dumps(requests[1]['messages'])
    assert failed_text not in json.dumps(session['messages'])
    assert list((run / 'api-diagnostics').glob('*.json'))
    assert [n['node_id'] for n in state['nodes']] == [0]
    assert ledger.summary()['output_tokens'] == 32020


def test_second_truncation_pauses_and_budget_survives_reload(archive):
    run, state, _ = normalize_archive(archive)
    error = PlanningTruncatedError('api-diagnostics/fixture.json', 32000)
    client = ScriptedClient([error, error])
    with pytest.raises(PlanningTruncatedError):
        oec_loop.plan(run, state, client, Ledger(run), 1)
    assert len(client.calls) == 2
    path = run / 'planning/round-00001/native-session.json'
    before = read_json(path)
    assert before['stages']['portfolio']['truncation_retries'] == 1
    again = ScriptedClient([error])
    with pytest.raises(PlanningTruncatedError):
        oec_loop.plan(run, state, again, Ledger(run), 1)
    after = read_json(path)
    assert len(again.calls) == 1 and before['messages'] == after['messages']
    assert 'accepted' not in after['stages']['portfolio']


def test_other_failures_do_not_trigger_truncation_retry(archive):
    run, state, _ = normalize_archive(archive)
    client = ScriptedClient([RuntimeError('HTTP failure')])
    with pytest.raises(RuntimeError, match='HTTP failure'):
        oec_loop.plan(run, state, client, Ledger(run), 1)
    assert len(client.calls) == 1
    assert not read_json(run / 'planning/round-00001/native-session.json')['stages']['portfolio'].get('truncation_retries')


@pytest.mark.parametrize('role,model,expected', [
    ('planning', 'glm-5.2', PlanningTruncatedError),
    ('design', 'glm-5.2', RuntimeError),
    ('planning', 'wrong-model', RuntimeError),
])
def test_only_pinned_planning_without_tool_call_is_recoverable(tmp_path, monkeypatch, role, model, expected):
    response = truncated_response(); response['model'] = model
    monkeypatch.setattr('nanorsi.client.requests.post', lambda *a, **k: Response(copy.deepcopy(response)))
    client = ToolClient(Credentials('offline-placeholder', 'glm-5.2', 'https://offline.invalid/v1'), Ledger(tmp_path))
    with pytest.raises(expected) as failure:
        client.call(role, 'offline', [], api_tools=[])
    assert isinstance(failure.value, PlanningTruncatedError) == (role == 'planning' and model == 'glm-5.2')


def test_complete_tool_delivery_survives_truncated_trailing_prose(tmp_path, monkeypatch):
    response = commit(); response['stop_reason'] = 'max_tokens'
    monkeypatch.setattr('nanorsi.client.requests.post', lambda *a, **k: Response(copy.deepcopy(response)))
    client = ToolClient(Credentials('offline-placeholder', 'glm-5.2', 'https://offline.invalid/v1'), Ledger(tmp_path))
    assert client.call('planning', 'offline', [], api_tools=[])['content'][0]['name'] == 'commit_decision'


@pytest.mark.parametrize('content', [
    {'invalid': 'content'},
    [{'type': 'tool_use', 'id': 'partial', 'name': 'commit_decision', 'input': '{"plans":['}],
])
def test_malformed_response_is_not_a_no_tool_truncation(tmp_path, monkeypatch, content):
    response = truncated_response(); response['content'] = content
    monkeypatch.setattr(ToolClient, 'RETRY_DELAYS', ())
    monkeypatch.setattr('nanorsi.client.requests.post', lambda *a, **k: Response(copy.deepcopy(response)))
    client = ToolClient(Credentials('offline-placeholder', 'glm-5.2', 'https://offline.invalid/v1'), Ledger(tmp_path))
    with pytest.raises(RuntimeError) as failure:
        client.call('planning', 'offline', [], api_tools=[])
    assert not isinstance(failure.value, PlanningTruncatedError)
