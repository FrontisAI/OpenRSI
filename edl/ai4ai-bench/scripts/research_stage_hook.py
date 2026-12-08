#!/usr/bin/env python3
"""Read-only stages share a conversation, not design-stage write permissions."""
import json
from pathlib import Path
import sys
import time


def check_tool(payload, roots, cwd=Path('/workspace'), submission=None):
    tool, args = payload.get('tool_name'), payload.get('tool_input') or {}
    if tool == 'Write' and submission:
        value = args.get('file_path')
        if not isinstance(value, str):
            return 'Write requires the designated submission file path.'
        path = (cwd / value).resolve() if not Path(value).is_absolute() else Path(value).resolve()
        if path != Path(submission).resolve():
            return f'Write only {submission}; evidence and code stay read-only.'
        return None
    if tool not in {'Read', 'Grep', 'Glob'}:
        return 'This research stage permits only Read, Grep and Glob.'
    value = args.get('file_path') if tool == 'Read' else args.get('path', str(cwd))
    if not isinstance(value, str):
        return 'A readable evidence path is required.'
    path = Path(value)
    path = (path if path.is_absolute() else cwd / path).resolve()
    if tool == 'Read' and submission and path == Path(submission).resolve():
        return None
    if not any(path.is_relative_to(Path(root).resolve()) for root in roots):
        return 'Read only the mounted history and current scientific evidence.'
    if tool == 'Glob':
        pattern = args.get('pattern', '')
        if not isinstance(pattern, str): return 'Invalid file pattern.'
        candidate = (path / pattern).resolve()
        if not any(candidate.is_relative_to(Path(root).resolve()) for root in roots):
            return 'The glob pattern escapes the read-only evidence.'
    return None


def submission_stat(path):
    try:
        stat = Path(path).stat()
    except FileNotFoundError:
        return None
    return [stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size]


def read_submission(path, kind, previous_stat=None):
    """Read the declared file only; never recover JSON from conversation text."""
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f'Submission file is missing or invalid JSON: {error}') from error
    if not isinstance(value, dict):
        raise ValueError('Submission must contain one JSON object.')
    if kind == 'planning' and not (
        isinstance(value.get('proposals'), list) and 1 <= len(value['proposals']) <= 3
    ):
        raise ValueError('Submission requires proposals: an array of 1–3 research plans; the controller enforces stage-specific bounds.')
    if kind == 'review' and not isinstance(value.get('evaluation_id'), str):
        raise ValueError('Report requires the designated evaluation_id.')
    if previous_stat is not None and submission_stat(path) == previous_stat:
        raise ValueError('Submission was not rewritten in this invocation. Read and update the existing file using Write.')
    return value


def main():
    payload = json.load(sys.stdin)
    config = json.loads(Path('/research-control/stage.json').read_text())
    event = payload.get('hook_event_name', 'PreToolUse')
    if event == 'Stop':
        error = None
        if config.get('submission') and time.time() < config['deadline_unix']:
            try:
                read_submission(config['submission'], config['submission_kind'],
                                config.get('submission_prior_stat'))
            except ValueError as exc:
                error = str(exc)
        print(json.dumps({'decision': 'block', 'reason': error + '\nUse Write to correct '
                          + config['submission'] + ' in this session; do not put JSON in the reply.'}
                         if error else {}))
        return 0
    output = {'hookEventName': event}
    if event == 'PreToolUse':
        error = check_tool(payload, config['roots'], submission=config.get('submission'))
        output.update(permissionDecision='deny' if error else 'allow')
        if error: output['permissionDecisionReason'] = error
    remaining = max(0, int(config['deadline_unix'] - time.time()))
    output['additionalContext'] = f"{config['stage']} remaining wall-clock: {remaining}s."
    print(json.dumps({'hookSpecificOutput': output}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
