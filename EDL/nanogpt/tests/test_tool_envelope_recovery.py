"""Synthetic edit-envelope recovery with exact code and frozen-region guards."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from nanorsi.client import Credentials, ModelResponseError, ToolClient, normalize_tool_inputs
from nanorsi.executor import apply_edits
from nanorsi.ledger import Ledger
from nanorsi.protocol import validate_code
from tests.oec_fixtures import BASELINE

FIXTURE = Path(__file__).resolve().parent / 'fixtures/malformed-edit.json'


def response(value):
    return {'content': [{'type': 'tool_use', 'name': 'apply_edits', 'input': value}]}


def test_malformed_envelope_keeps_all_fields_and_code(tmp_path):
    raw = json.loads(FIXTURE.read_text())
    original = deepcopy(raw)
    with pytest.raises(json.JSONDecodeError):
        json.loads(raw['content'][0]['input'])
    normalized = normalize_tool_inputs(raw)
    tool = next(b for b in normalized['content'] if b['type'] == 'tool_use')
    args = tool['input']
    assert raw == original
    assert set(args) == {'edits', 'method', 'note'}
    assert args['edits'] == [{'old': 'mu=0.95, cooldown_frac=0.7)', 'new': 'mu=0.95, cooldown_frac=0.8)'}]
    assert args['method'] == {'family': 'schedule', 'summary': 'Change cooldown duration.', 'tags': ['cooldown']}
    assert args['note'] == 'Extend cooldown.'
    source = apply_edits(BASELINE.read_text(), [
        {'old': 'train_steps = 3290', 'new': 'train_steps = 3200'},
        {'old': '    optimizers = [optimizer1, optimizer2]',
         'new': '    optimizer2.param_groups[0].update(lr=0.02, weight_decay=0.05, mu=0.95, cooldown_frac=0.7)\n'
                '    optimizers = [optimizer1, optimizer2]'},
    ])
    candidate = apply_edits(source, args['edits'])
    assert candidate == source.replace(args['edits'][0]['old'], args['edits'][0]['new'], 1)
    path = tmp_path / 'candidate.py'
    path.write_text(candidate)
    assert validate_code(path, BASELINE)['train_steps'] == 3200


@pytest.mark.parametrize('value', [
    '{"edits":[{"old":"x","new":"y"}],"method":{"tags":["a"]}}}}',
    '{"edits":[{"old":"x","new":"y"}],"method":{"tags":["a"]}],"note":"ok"}',
    '{"edits":[{"old":"x","new":"y"}]],"note":"ok"}',
])
def test_surplus_root_delimiters_keep_complete_values(value):
    args = normalize_tool_inputs(response(value))['content'][0]['input']
    assert args['edits'] == [{'old': 'x', 'new': 'y'}]


def test_nested_arrays_unicode_and_code_delimiters_stay_verbatim():
    code = 'x = "]}],"\n# 中文\\test\n'
    args = {'edits': [{'old': code, 'new': code + 'pass\n'}],
            'method': {'summary': 'Unicode 中文', 'tags': ['a', 'b']}, 'note': 'why'}
    encoded = json.dumps(args, ensure_ascii=False).replace('}, "note"', '}], "note"')
    assert normalize_tool_inputs(response(encoded))['content'][0]['input'] == args


@pytest.mark.parametrize('value', [
    '{"edits":[{"old":"x","new":"y"}',
    '{"edits":[{"old":"x","new":"unfinished',
    '{"edits":] []}',
    '{"edits":[{"old":"x" "new":"y"}]}',
    '{"edits":[]],"edits":[{"old":"x","new":"z"}]}',
    '{"edits":[]} {"edits":[{"old":"x","new":"z"}]}',
    '{"edits":[]} prose',
    '{"edits":[]],}',
    'prefix {"edits":[]}',
    '[]',
])
def test_incomplete_ambiguous_or_nonobject_input_is_not_guessed(value):
    with pytest.raises(ModelResponseError):
        normalize_tool_inputs(response(value))


def test_recovered_envelope_still_cannot_edit_frozen_source():
    source = BASELINE.read_text()
    args = normalize_tool_inputs(response('{"edits":[{"old":"backend=\\"nccl\\"","new":"backend=\\"gloo\\""}]],"note":"ok"}'))['content'][0]['input']
    with pytest.raises(Exception, match='frozen'):
        apply_edits(source, args['edits'])


def test_recovered_transport_response_is_accepted_once_with_configured_effort_and_usage(tmp_path):
    data = json.loads(FIXTURE.read_text())

    class Reply:
        status_code = 200
        headers = {}
        text = ''

        def json(self):
            return deepcopy(data)

        def close(self):
            pass

    client = ToolClient(Credentials('offline-placeholder', 'deepseek-v4-flash-0731-cc', 'https://offline.invalid/v1'), Ledger(tmp_path))
    with patch('nanorsi.client.requests.post', return_value=Reply()) as post:
        result = client.call('design', 'offline', [{'role': 'user', 'content': 'same plan'}], api_tools=[])
    assert post.call_count == 1
    assert 'output_config' not in post.call_args.kwargs['json']
    assert isinstance(result['content'][-1]['input'], dict)
    records = [json.loads(line) for line in (tmp_path / 'usage.jsonl').read_text().splitlines()]
    finish = [r for r in records if r.get('event') == 'request_finished']
    assert len(finish) == 1 and finish[0]['status'] == 'ok'
    assert finish[0]['output_tokens'] == data['usage']['output_tokens']
