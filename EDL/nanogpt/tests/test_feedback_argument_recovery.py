import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from nanorsi.client import Credentials, ModelResponseError, ToolClient, normalize_tool_inputs
from nanorsi.ledger import Ledger

FIXTURE = Path(__file__).parent / 'fixtures/malformed-feedback.json'


def envelope(value, name='commit_decision'):
    return {'content':[{'type':'tool_use','name':name,'input':value}]}


def test_malformed_feedback_commit_keeps_plan_and_prose():
    raw=json.loads(FIXTURE.read_text());before=copy.deepcopy(raw)
    normalized=normalize_tool_inputs(raw)
    tool=next(x for x in normalized['content'] if x['type']=='tool_use')
    args=tool['input']
    assert raw==before
    assert args['action']=='replace_remaining' and len(args['plans'])==1
    assert {k:args['plans'][0][k] for k in ('operation','primary_node','implementation','train_steps')}=={
        'operation':'improve_direction','primary_node':1,'implementation':'reuse_recipe','train_steps':3110}
    # The only repairs are redundant apostrophe escaping and one absent array ].
    original=next(x['input'] for x in raw['content'] if x['type']=='tool_use')
    with pytest.raises(json.JSONDecodeError):
        json.loads(original)
    expected=json.loads(original.replace("\\'", "'").replace('}, "progress":', '}], "progress":'))
    assert args==expected
    assert args['observations'][0]['node_id']==2
    assert args['observations'][0]['evidence_refs']==['eval-screen','eval-repeat']


def test_valid_json_and_literal_backslashes_unchanged():
    args={'plans':[{'intent_text':"parent's \\ path and \\\\' literal",'train_steps':3110}],
          'progress':'A string with }, "progress": inside is just text.'}
    assert normalize_tool_inputs(envelope(json.dumps(args)))['content'][0]['input']==args


def test_multiple_complete_plans_missing_closer():
    assert normalize_tool_inputs(envelope('{"plans":[{"train_steps":3110},{"train_steps":3100},"reason":"ok"}'))['content'][0]['input']=={
        'plans':[{'train_steps':3110},{'train_steps':3100}],'reason':'ok'}


@pytest.mark.parametrize('value',[
    '{"plans":[{"train_steps":311',
    '{"plans":[{"train_steps":3110}',
    '{"plans":[{"train_steps":3110,"intent_text":"unfinished',
    '{"plans":[{"train_steps":3110},"unknown":"not a root field"}',
    '{"plans":[{"train_steps":3110},"progress":',
    '{"plans":[{"train_steps":3110},"plans":[{"train_steps":3100}]}',
    '{"plans":[{"intent_text":"bad\\q escape"}],"progress":"ok"}',
    '{"plans":[{"train_steps":3110},"progress":"ok"} {"plans":[]}',
])
def test_truncation_ambiguity_and_unknown_escapes_rejected(value):
    with pytest.raises(ModelResponseError):normalize_tool_inputs(envelope(value))


def test_recovery_not_applied_to_code_delivery():
    with pytest.raises(ModelResponseError):
        normalize_tool_inputs(envelope('{"edits":[{"new":"x\\\'"}],"note":"ok"}', 'apply_edits'))


def test_transport_preserves_effort_and_accounts_once(tmp_path):
    raw=json.loads(FIXTURE.read_text())
    class Reply:
        status_code=200;headers={};text=''
        def json(self):return copy.deepcopy(raw)
        def close(self):pass
    client=ToolClient(Credentials('offline-placeholder','deepseek-v4.1-flash-1017','https://offline.invalid/v1'),Ledger(tmp_path))
    with patch('nanorsi.client.requests.post',return_value=Reply()) as post:
        result=client.call('planning','unchanged',[{'role':'user','content':'same decision'}],api_tools=[])
    assert post.call_count==1 and 'output_config' not in post.call_args.kwargs['json']
    assert next(x for x in result['content'] if x['type']=='tool_use')['input']['plans'][0]['train_steps']==3110
    rows=[json.loads(x) for x in (tmp_path/'usage.jsonl').read_text().splitlines()]
    finished=[x for x in rows if x['event']=='request_finished']
    assert len(finished)==1 and finished[0]['status']=='ok'
    assert finished[0]['output_tokens']==raw['usage']['output_tokens']
