import copy
import json

import pytest
import requests

from nanorsi.client import Client, Credentials
from nanorsi.ledger import Ledger


KEY = "TEST-SECRET-KEY"


class Response:
    def __init__(self, data=None, status=200, body=None):
        self.data, self.status_code = data, status
        self.text = body if body is not None else json.dumps(data)
        self.headers = {"x-request-id": "gateway-request"}
        self.closed = False

    def json(self):
        if isinstance(self.data, Exception):
            raise self.data
        return self.data

    def close(self):
        self.closed = True


def message(content=None, output=11):
    return {"id": "msg-test", "stop_reason": "end_turn", "content": content if content is not None else [{"type": "text", "text": '{"type":"tool_request"}'}], "usage": {"input_tokens": 100, "output_tokens": output, "cache_read_input_tokens": 20}}


def harness(tmp_path, monkeypatch, responses):
    ledger = Ledger(tmp_path)
    client = Client(Credentials(KEY, "deepseek-model", "https://example.invalid/v1"), ledger)
    calls, sleeps = [], []
    remaining = iter(responses)

    def post(url, **kwargs):
        calls.append((url, copy.deepcopy(kwargs)))
        result = next(remaining)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr("nanorsi.client.requests.post", post)
    monkeypatch.setattr("nanorsi.client.time.sleep", sleeps.append)
    return client, ledger, calls, sleeps


def finishes(ledger):
    return [json.loads(x) for x in ledger.path.read_text().splitlines() if json.loads(x)["event"] == "request_finished"]


def test_thinking_only_retries_identical_max_request_and_counts_each_attempt(tmp_path, monkeypatch):
    first = Response(message([{"type": "thinking", "thinking": "private reasoning " + KEY}], output=7))
    second = Response(message())
    client, ledger, calls, sleeps = harness(tmp_path, monkeypatch, [first, second])
    messages = [{"role": "user", "content": "retained session"}]
    original = copy.deepcopy(messages)
    assert client.call("brain", "system", messages, round_id=8) == '{"type":"tool_request"}'
    assert messages == original and calls[0][1]["json"] == calls[1][1]["json"]
    payload = calls[0][1]["json"]
    assert payload["max_tokens"] == 32768 and payload["thinking"]["budget_tokens"] == 16000
    assert "output_config" not in payload
    assert sleeps == [2] and first.closed and second.closed
    rows = finishes(ledger)
    assert [x["status"] for x in rows] == ["request_failed", "ok"]
    assert [x["attempt"] for x in rows] == [1, 2]
    assert rows[0]["logical_request_id"] == rows[1]["logical_request_id"]
    assert rows[0]["response_metadata"]["content_types"] == ["thinking"]
    diagnostic = tmp_path / rows[0]["response_diagnostic_path"]
    assert "<redacted>" in diagnostic.read_text() and KEY not in diagnostic.read_text()
    assert diagnostic.stat().st_mode & 0o777 == 0o600
    summary = ledger.summary()
    assert summary["output_tokens"] == 18 and summary["api_calls_finished"] == 2
    assert summary["unfinished_calls"] == summary["calls_missing_token_usage"] == 0


@pytest.mark.parametrize("content", [[], [{"type": "text", "text": " \n "}], [{"type": "thinking", "thinking": '{"type":"final_portfolio"}'}], [{"type": "tool_use", "name": "not-requested", "input": {}}]])
def test_no_text_is_bounded_and_never_uses_thinking_or_native_tool_as_answer(tmp_path, monkeypatch, content):
    client, ledger, calls, sleeps = harness(tmp_path, monkeypatch, [Response(message(content)) for _ in range(3)])
    with pytest.raises(RuntimeError, match="no text response; exhausted 3"):
        client.call("brain", "system", [{"role": "user", "content": "same"}])
    assert len(calls) == 3 and sleeps == [2, 5]
    rows = finishes(ledger)
    assert [x["retry_scheduled"] for x in rows] == [True, True, False]
    assert ledger.summary()["output_tokens"] == 33 and ledger.summary()["unfinished_calls"] == 0


def test_transient_network_error_retries_without_exposing_secret(tmp_path, monkeypatch):
    client, ledger, calls, sleeps = harness(tmp_path, monkeypatch, [requests.Timeout(KEY), Response(message())])
    client.call("review", "system", [{"role": "user", "content": "same"}])
    assert len(calls) == 2 and sleeps == [2] and KEY not in ledger.path.read_text()
    assert finishes(ledger)[0]["status"] == "transport_failed"
    assert ledger.summary()["calls_missing_token_usage"] == 1


def test_transient_http_error_retries(tmp_path, monkeypatch):
    client, ledger, calls, sleeps = harness(tmp_path, monkeypatch, [Response(status=429, body="rate limited"), Response(message())])
    client.call("brain", "system", [])
    assert len(calls) == 2 and sleeps == [2]
    assert finishes(ledger)[0]["response_metadata"]["http_status"] == 429


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_http_failure_is_not_retried_and_is_redacted(tmp_path, monkeypatch, status):
    client, ledger, calls, sleeps = harness(tmp_path, monkeypatch, [Response(status=status, body="gateway echoed " + KEY)])
    with pytest.raises(RuntimeError, match=f"HTTP {status}") as failure:
        client.call("brain", "system", [])
    assert len(calls) == 1 and not sleeps
    assert KEY not in str(failure.value) and KEY not in ledger.path.read_text()
    diagnostic = tmp_path / finishes(ledger)[0]["response_diagnostic_path"]
    assert KEY not in diagnostic.read_text()


@pytest.mark.parametrize("data", [[], {"content": "invalid"}, {"content": [123]}, ValueError("bad JSON")])
def test_malformed_gateway_response_retries(tmp_path, monkeypatch, data):
    client, ledger, calls, sleeps = harness(tmp_path, monkeypatch, [Response(data, body="not valid"), Response(message())])
    assert client.call("brain", "system", [])
    assert len(calls) == 2 and sleeps == [2]


def test_diagnostic_write_failure_does_not_break_recovery_or_accounting(tmp_path, monkeypatch):
    client, ledger, calls, sleeps = harness(tmp_path, monkeypatch, [Response(message([])), Response(message())])
    monkeypatch.setattr("nanorsi.client.atomic_json", lambda *_: (_ for _ in ()).throw(PermissionError("denied")))
    assert client.call("brain", "system", [])
    assert finishes(ledger)[0]["response_diagnostic_error"] == "PermissionError"
    assert ledger.summary()["api_calls_finished"] == 2


def test_non_reasoning_probe_preserves_original_settings(tmp_path, monkeypatch):
    client, ledger, calls, sleeps = harness(tmp_path, monkeypatch, [Response(message())])
    client.call("authentication_probe", "system", [], reasoning=False)
    payload = calls[0][1]["json"]
    assert payload["max_tokens"] == 512 and "thinking" not in payload and "output_config" not in payload
    assert len(calls) == 1 and not sleeps
