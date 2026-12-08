from __future__ import annotations

import json
from copy import deepcopy
import time
import uuid
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import requests
from dotenv import dotenv_values

from nanorsi.storage import atomic_json


class ModelResponseError(RuntimeError):
    def __init__(self, message, *, retryable):
        super().__init__(message)
        self.retryable = retryable


class PlanningTruncatedError(RuntimeError):
    """A pinned-model planning response hit its output cap without any tool call."""
    def __init__(self, diagnostic_ref, max_tokens):
        super().__init__('planning output reached max_tokens without a tool call; response saved in the run diagnostics')
        self.diagnostic_ref = diagnostic_ref
        self.max_tokens = max_tokens


@dataclass(frozen=True)
class Credentials:
    key: str = field(repr=False)
    model: str
    base_url: str
    effort: str | None = None

    @classmethod
    def load(cls, path):
        data = dotenv_values(path)
        key = data.get("ANTHROPIC_API_KEY_NN") or data.get("ANTHROPIC_API_KEY")
        model, base = data.get("ANTHROPIC_MODEL"), data.get("ANTHROPIC_BASE_URL")
        if not all((key, model, base)):
            raise RuntimeError(".env requires ANTHROPIC_MODEL, ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY (or ANTHROPIC_API_KEY_NN)")
        url = urlsplit(base)
        if url.scheme != "https" or url.username or url.password or url.query:
            raise RuntimeError("model endpoint must be HTTPS without embedded credentials")
        base = base.rstrip("/")
        return cls(key, model, base if base.endswith("/v1") else base + "/v1", data.get("ANTHROPIC_REASONING_EFFORT") or None)

    def public(self):
        return {"model": self.model, "base_url": self.base_url, **({"effort": self.effort} if self.effort else {})}


class Client:
    MAX_TOKENS = 32768
    THINKING = {"type": "enabled", "budget_tokens": 16000}
    RETRY_DELAYS = (2, 5)  # Three attempts total; never retry indefinitely.
    RETRYABLE_HTTP = {408, 409, 425, 429, 500, 502, 503, 504, 529}

    def __init__(self, credentials, ledger):
        self.credentials, self.ledger = credentials, ledger

    def failure_diagnostic(self, call_id, response, response_data, response_metadata):
        """Keep response evidence only, never request headers, key or full prompt."""
        if response is None:
            return {}
        path = self.ledger.path.parent / "api-diagnostics" / f"{call_id}.json"
        value = {"response_metadata": response_metadata, "response": response_data if response_data is not None else {"body": response.text}}
        # Redact before truncation/serialization, including keys echoed by a gateway.
        value = json.loads(json.dumps(value, ensure_ascii=False).replace(self.credentials.key, "<redacted>"))
        try:
            atomic_json(path, value)
            path.chmod(0o600)
            return {"response_diagnostic_path": str(path.relative_to(self.ledger.path.parent))}
        except OSError as error:
            # A diagnostic write must not prevent accounting or a bounded retry.
            return {"response_diagnostic_error": type(error).__name__}

    def call(self, role, system, messages, *, reasoning=True, api_tools=None, **metadata):
        c = self.credentials
        payload = {"model": c.model, "system": system, "messages": messages, "max_tokens": self.MAX_TOKENS if reasoning else 512}
        if api_tools is not None:
            payload['tools'] = api_tools
        if reasoning:
            payload["thinking"] = dict(self.THINKING)
            if c.effort:
                payload["output_config"] = {"effort": c.effort}
        logical_request_id = uuid.uuid4().hex
        attempt_limit = len(self.RETRY_DELAYS) + 1
        for attempt in range(1, attempt_limit + 1):
            attempt_metadata = {**metadata, "logical_request_id": logical_request_id, "attempt": attempt, "attempt_limit": attempt_limit}
            call_id = self.ledger.begin(role, c.model, **attempt_metadata)
            usage, response, response_data = None, None, None
            thinking_chars, text = 0, ""
            response_metadata = {"requested_max_tokens": payload["max_tokens"], "requested_effort": c.effort if reasoning else None,
                                 "requested_thinking": payload.get("thinking"),
                                 "input_chars": len(system) + len(json.dumps(messages, ensure_ascii=False)),
                                 "tool_schema_chars": len(json.dumps(api_tools, ensure_ascii=False)) if api_tools is not None else 0}
            status, failure, retryable = "ok", None, False
            try:
                # Every attempt uses the exact same model, prompt and effort settings.
                # No thinking-only response is appended to the research session.
                response = requests.post(c.base_url + "/messages", headers={"x-api-key": c.key, "Authorization": "Bearer " + c.key, "anthropic-version": "2023-06-01"}, json=payload, timeout=(30, 900))
                response_metadata["http_status"] = response.status_code
                response_metadata["request_id"] = response.headers.get("x-request-id", response.headers.get("request-id"))
                if response.status_code != 200:
                    body = response.text.replace(c.key, "<redacted>")[:400]
                    raise ModelResponseError(f"model HTTP {response.status_code}: {body}", retryable=response.status_code in self.RETRYABLE_HTTP)
                response_data = response.json()
                if not isinstance(response_data, dict):
                    raise ModelResponseError("model returned invalid message JSON", retryable=True)
                data = response_data
                usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
                content = data.get("content") or []
                if not isinstance(content, list) or any(not isinstance(x, dict) for x in content):
                    raise ModelResponseError("model returned invalid content blocks", retryable=True)
                text = "\n".join(x.get("text", "") for x in content if x.get("type") == "text" and isinstance(x.get("text", ""), str))
                thinking_chars = sum(len(x["thinking"]) for x in content if x.get("type") == "thinking" and isinstance(x.get("thinking"), str))
                response_metadata.update(response_id=data.get("id"), stop_reason=data.get("stop_reason"), content_types=[x.get("type") for x in content], text_chars=len(text), thinking_chars=thinking_chars)
                response_metadata['tool_argument_chars'] = sum(
                    len(json.dumps(x.get('input'), ensure_ascii=False))
                    for x in content if x.get('type') == 'tool_use')
                response_metadata['visible_output_chars'] = len(text) + response_metadata['tool_argument_chars']
                response_metadata['returned_model'] = data.get('model')
                self.accept_response(call_id, payload, data)
                validate_response_model(c.model, data.get('model'))
                if not text.strip() and not (api_tools is not None and any(x.get('type') == 'tool_use' for x in content)):
                    raise ModelResponseError("model returned no text response", retryable=True)
            except ModelResponseError as error:
                status, failure, retryable = "request_failed", str(error), error.retryable
            except requests.RequestException as error:
                status, failure, retryable = "transport_failed", f"model transport failed ({type(error).__name__})", True
            except (ValueError, TypeError) as error:
                status, failure, retryable = "request_failed", f"model returned malformed response ({type(error).__name__})", True
            finally:
                if response is not None:
                    response.close()
            response_metadata = json.loads(json.dumps(response_metadata, ensure_ascii=False).replace(c.key, "<redacted>"))
            if failure is None:
                try:
                    tool_calls = int(json.loads(text).get("type") == "tool_request")
                except (ValueError, AttributeError):
                    tool_calls = 0
                if api_tools is not None:
                    tool_calls = sum(x.get('type') == 'tool_use' for x in content)
                self.ledger.finish(call_id, role, c.model, usage=usage, thinking_chars=thinking_chars, tool_calls=tool_calls, response_metadata=response_metadata, **attempt_metadata)
                return data if api_tools is not None else text
            diagnostic = self.failure_diagnostic(call_id, response, response_data, response_metadata)
            retry_scheduled = retryable and attempt < attempt_limit
            delay = self.RETRY_DELAYS[attempt - 1] if retry_scheduled else None
            self.ledger.finish(call_id, role, c.model, usage=usage, thinking_chars=thinking_chars, status=status, failure=failure, retry_scheduled=retry_scheduled, retry_backoff_seconds=delay, response_metadata=response_metadata, **diagnostic, **attempt_metadata)
            if not retry_scheduled:
                if (role == 'planning' and api_tools is not None
                        and response_metadata.get('http_status') == 200
                        and isinstance(response_data, dict)
                        and response_data.get('stop_reason') == 'max_tokens'
                        and isinstance(content, list)
                        and all(isinstance(x, dict) for x in content)
                        and not any(x.get('type') == 'tool_use' for x in content)):
                    # Never turn an identity mismatch into a planning retry.
                    validate_response_model(c.model, response_data.get('model'))
                    raise PlanningTruncatedError(
                        diagnostic.get('response_diagnostic_path'), payload['max_tokens']) from None
                raise RuntimeError(f"{failure}; exhausted {attempt} attempt(s), session preserved") from None
            time.sleep(delay)

    def accept_response(self, call_id, payload, data):
        """Extension point for a backend's response contract and private audit."""


def validate_response_model(requested, returned):
    """Fail closed on a different reported backend for the explicitly pinned run.

    A provider prefix is cosmetic; a different model/version or missing identity
    is not. This validates reported identity, not the provider's actual weights.
    """
    if requested in {'glm-5.2', 'kimi-k2.7-code'}:
        if not isinstance(returned, str) or returned.rsplit('/', 1)[-1].casefold() != requested:
            raise ModelResponseError(
                f'provider model identity mismatch: requested {requested}, returned {returned!r}; no scientific response accepted',
                retryable=False)
    if requested == 'deepseek-v4.1-flash-1017':
        aliases = {requested, 'deepseek-v4.1-flash-261017'}
        if not isinstance(returned, str) or returned.rsplit('/', 1)[-1].casefold() not in aliases:
            raise ModelResponseError(
                f'provider model identity mismatch: requested {requested}, returned {returned!r}; no scientific response accepted',
                retryable=False)


def _commit_apostrophes(text):
    """Remove only the invalid JSON escape \\' inside quoted commit prose.

    Valid JSON escapes, including literal backslashes, remain byte-for-byte intact.
    This compatibility step is never applied to code-edit transactions.
    """
    out, quoted, i = [], False, 0
    while i < len(text):
        char = text[i]
        if quoted and char == '\\' and i + 1 < len(text):
            following = text[i + 1]
            out.append("'" if following == "'" else char + following)
            i += 2
            continue
        if char == '"':
            quoted = not quoted
        out.append(char)
        i += 1
    return ''.join(out)


def _decode_complete_tool_members(text, *, allow_incomplete_note=False, allow_plan_boundary=False):
    """Read complete root members, tolerating surplus brackets only after a value.

    Commit plans may omit the array terminator only at an unambiguous root-field
    boundary after complete plan objects. Never recover truncated plan contents.
    Execution validators remain responsible for every field's semantics.
    """
    text = text.strip()
    if not text.startswith('{'):
        raise ValueError('tool envelope must start with an object')
    decoder, members, position = json.JSONDecoder(), {}, 1

    def whitespace(index):
        while index < len(text) and text[index].isspace():
            index += 1
        return index

    while True:
        position = whitespace(position)
        if position < len(text) and text[position] == '}' and not members:
            position += 1
            break
        key, position = decoder.raw_decode(text, position)
        if not isinstance(key, str) or key in members:
            raise ValueError('ambiguous tool member')
        position = whitespace(position)
        if position >= len(text) or text[position] != ':':
            raise ValueError('missing tool member separator')
        # This provider sometimes ends a complete apply_edits transaction with
        # `, "note":: ` (or a missing note value). Note is not executable input.
        # Discard only that exact empty tail, never code, required fields, a
        # partially generated string, unknown members, or later transactions.
        if (allow_incomplete_note and key == 'note'
                and set(members) == {'edits', 'method'}
                and text[position + 1:].strip() in {'', ':'}):
            return members
        value_start = whitespace(position + 1)
        try:
            value, position = decoder.raw_decode(text, value_start)
        except ValueError:
            if not (allow_plan_boundary and key == 'plans' and text[value_start:value_start+1] == '['):
                raise
            values, index = [], whitespace(value_start + 1)
            while True:
                item, index = decoder.raw_decode(text, index)
                if not isinstance(item, dict):
                    raise ValueError('plans must contain complete objects')
                values.append(item)
                index = whitespace(index)
                if text[index:index+1] != ',':
                    raise ValueError('incomplete plan array')
                next_start = whitespace(index + 1)
                if text[next_start:next_start+1] == '"':
                    root_key, end = decoder.raw_decode(text, next_start)
                    if (root_key not in {'action', 'observations', 'progress', 'reason', 'portfolio_reason'}
                            or text[whitespace(end):whitespace(end)+1] != ':'):
                        raise ValueError('ambiguous plan boundary')
                    value, position = values, index
                    break
                index = next_start
        members[key] = value
        position = whitespace(position)
        # At root-member boundaries no array is open. A closing ] here is surplus.
        while position < len(text) and text[position] == ']':
            position = whitespace(position + 1)
        if position < len(text) and text[position] == ',':
            position += 1
            continue
        if position < len(text) and text[position] == '}':
            position += 1
            break
        raise ValueError('incomplete tool object')
    # A fully decoded root object may have surplus closing delimiters. Never
    # discard incomplete members, nested values, or another root transaction.
    if text[position:].strip(' \t\r\n}]'):
        raise ValueError('unexpected trailing content')
    return members


def normalize_tool_inputs(data):
    """Decode one gateway JSON-object envelope; leave all research values verbatim."""
    normalized = deepcopy(data)
    for block in normalized.get('content', []):
        if block.get('type') != 'tool_use':
            continue
        value = block.get('input')
        if isinstance(value, str):
            if block.get('name') == 'commit_decision':
                value = _commit_apostrophes(value)
            try:
                value = json.loads(value)
            except ValueError:
                # Some gateways add surplus delimiters at root-member boundaries.
                # Complete nested values and all code strings are decoded verbatim.
                try:
                    value = _decode_complete_tool_members(
                        value, allow_incomplete_note=block.get('name') == 'apply_edits',
                        allow_plan_boundary=block.get('name') == 'commit_decision')
                except ValueError:
                    raise ModelResponseError('tool input is not a complete JSON object', retryable=False) from None
        if not isinstance(value, dict):
            raise ModelResponseError('tool input must decode to an object', retryable=False)
        block['input'] = value
    return normalized


class ToolClient(Client):
    """Native Messages tools with adaptive thinking and resumable content blocks."""
    MAX_TOKENS = 32000
    THINKING = {"type": "adaptive"}

    def accept_response(self, call_id, payload, data):
        path = self.ledger.path.parent / "api-responses" / (call_id + ".json")
        safe = json.loads(json.dumps(data, ensure_ascii=False).replace(self.credentials.key, "<redacted>"))
        atomic_json(path, safe)
        path.chmod(0o600)
        stop = data.get("stop_reason")
        if stop not in {"end_turn", "stop_sequence", "tool_use", "max_tokens"}:
            raise ModelResponseError("incomplete or unexpected API stop reason; no candidate accepted", retryable=False)
        normalized = normalize_tool_inputs(data)
        blocks = normalized.get("content", [])
        # A complete tool transaction can precede truncated trailing prose.
        if stop in {"tool_use", "max_tokens"} and not any(block.get("type") == "tool_use" for block in blocks):
            raise ModelResponseError("incomplete or unexpected API stop reason; no candidate accepted", retryable=False)
        data["content"] = blocks
