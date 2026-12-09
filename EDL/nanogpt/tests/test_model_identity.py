import json

import pytest

from nanorsi.client import Credentials, ModelResponseError, ToolClient, validate_response_model
from nanorsi.ledger import Ledger


@pytest.mark.parametrize("returned", ["glm-5.2", "provider/GLM-5.2"])
def test_exact_version_with_optional_provider_prefix(returned):
    validate_response_model("glm-5.2", returned)


@pytest.mark.parametrize("returned", [None, "", "glm-5", "provider/glm-5.2-extra"])
def test_other_or_missing_identity_fails_closed(returned):
    with pytest.raises(ModelResponseError) as error:
        validate_response_model("glm-5.2", returned)
    assert not error.value.retryable


def test_credentials_load_selected_model_and_effort(tmp_path):
    env = tmp_path / '.env'
    env.write_text('ANTHROPIC_API_KEY_NN=offline-placeholder\nANTHROPIC_MODEL=example-model\nANTHROPIC_BASE_URL=https://offline.invalid\nANTHROPIC_REASONING_EFFORT=high\n')
    credentials = Credentials.load(env)
    assert credentials.model == 'example-model'
    assert credentials.effort == 'high'
    assert credentials.base_url == 'https://offline.invalid/v1'


@pytest.mark.parametrize(("settings", "selected"), [
    ("ANTHROPIC_API_KEY=standard-fixture", "standard-fixture"),
    ("ANTHROPIC_API_KEY_NN=legacy-fixture", "legacy-fixture"),
    ("ANTHROPIC_API_KEY=standard-fixture\nANTHROPIC_API_KEY_NN=legacy-fixture", "legacy-fixture"),
])
def test_dotenv_key_alias_preserves_resume_identity(tmp_path, settings, selected):
    env = tmp_path / ".env"
    env.write_text(settings + "\nANTHROPIC_MODEL=glm-5.2\nANTHROPIC_BASE_URL=https://offline.invalid\n")
    credentials = Credentials.load(env)
    assert credentials.key == selected
    assert credentials.public() == {
        "model": "glm-5.2", "base_url": "https://offline.invalid/v1",
    }


def test_tool_response_mismatch_is_audited_but_never_delivered(tmp_path, monkeypatch):
    response = {
        'model': 'deepseek-v4-flash-ga-260731', 'stop_reason': 'tool_use',
        'content': [{'type': 'tool_use', 'id': 'bad', 'name': 'commit_decision', 'input': {}}],
        'usage': {'input_tokens': 20, 'output_tokens': 10},
    }
    class Reply:
        status_code = 200
        headers = {}
        text = json.dumps(response)
        def json(self):
            return response
        def close(self):
            pass
    calls = []
    def post(*args, **kwargs):
        calls.append(kwargs['json'])
        return Reply()
    monkeypatch.setattr('nanorsi.client.requests.post', post)
    client = ToolClient(Credentials('offline-placeholder', 'glm-5.2', 'https://offline.invalid/v1'), Ledger(tmp_path))
    with pytest.raises(RuntimeError, match='model identity mismatch'):
        client.call('planning', 'offline', [{'role': 'user', 'content': 'offline'}], api_tools=[])
    assert len(calls) == 1
    assert 'output_config' not in calls[0]
    assert calls[0]['thinking'] == {'type': 'adaptive'}
    assert calls[0]['max_tokens'] == 32000
    assert len(list((tmp_path / 'api-responses').glob('*.json'))) == 1
    rows = [json.loads(line) for line in (tmp_path / 'usage.jsonl').read_text().splitlines()]
    assert rows[-1]['status'] == 'request_failed'
    assert rows[-1]['output_tokens'] == 10
    assert rows[-1]['response_metadata']['returned_model'] == response['model']
