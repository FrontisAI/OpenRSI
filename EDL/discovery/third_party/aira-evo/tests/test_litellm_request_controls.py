from types import SimpleNamespace

import httpx

from dojo.core.solvers.llm_helpers.backends import lite_llm
from dojo.core.solvers.llm_helpers.backends.lite_llm import LiteLLMClient


class FakeCompletion:
    def __init__(self):
        self.choices = [
            SimpleNamespace(
                message=SimpleNamespace(
                    content="ok",
                    reasoning_content=None,
                    provider_specific_fields=None,
                )
            )
        ]

    def to_dict(self):
        return {"usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def test_request_timeout_and_retry_can_be_overridden_per_operator(monkeypatch):
    captured = {}

    def fake_completion(*, messages, **kwargs):
        captured.update(kwargs)
        return FakeCompletion()

    monkeypatch.setattr(lite_llm, "completion_fn", fake_completion)
    monkeypatch.setenv("PRIMARY_KEY_TEST_MODEL", "secret")
    client = LiteLLMClient(
        SimpleNamespace(
            model_id="test-model",
            base_url="https://example.invalid/v1",
            use_azure_client=False,
            provider="selfhosted",
        )
    )

    output, _ = client.query(
        [{"role": "user", "content": "hello"}],
        request_timeout_seconds=123,
        num_retries=2,
    )

    assert output == "ok"
    assert isinstance(captured["request_timeout"], httpx.Timeout)
    assert captured["request_timeout"].read == 123
    assert captured["num_retries"] == 2
    assert "request_timeout_seconds" not in captured
