import json
import pytest
from nanorsi.client import ModelResponseError, normalize_tool_inputs


def envelope(text, name='apply_edits'):
    return {'content': [{'type': 'tool_use', 'name': name, 'input': text}]}


@pytest.mark.parametrize('tail', [': ', ''])
def test_complete_transaction_survives_empty_optional_note(tail):
    fields = {'edits': [{'old': 'x = 1\n', 'new': 'x = 2\n'}],
              'method': {'family': 'example', 'summary': 'Example', 'tags': []}}
    text = json.dumps(fields)[:-1] + ', "note":' + tail
    raw = envelope(text)
    result = normalize_tool_inputs(raw)
    assert result['content'][0]['input'] == fields
    assert raw['content'][0]['input'] == text


@pytest.mark.parametrize('text,name', [
    ('{"edits":[],"note":: ', 'apply_edits'),
    ('{"edits":[{"old":"incomplete', 'apply_edits'),
    ('{"edits":[],"method":{},"note":: ', 'inspect'),
    ('{"edits":[],"method":{},"extra":1,"note":: ', 'apply_edits'),
    ('{"edits":[],"method":{},"method":{},"note":: ', 'apply_edits'),
    ('{"edits":[],"method":{},"note":: "edits":[]}', 'apply_edits'),
    ('{"edits":[],"method":{},"note":"unfinished', 'apply_edits'),
])
def test_other_malformed_inputs_still_rejected(text, name):
    with pytest.raises(ModelResponseError):
        normalize_tool_inputs(envelope(text, name))
