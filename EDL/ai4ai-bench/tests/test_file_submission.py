"""No provider, Docker or GPU required: verify the new delivery boundary."""
import json
import os
from pathlib import Path
import sys
import time

import pytest

from scripts import research_stage_hook as hook
from scripts.research_stage_runner import collect_stage_report, file_delivery_prompt
from rsi.baseline_cache import baseline_timing_compatible
from rsi.tasks import TASKS
from rsi.oec.adapter import planning_profile
from rsi.implementation_review import IMPLEMENTATION_REVIEW_WATCHDOG_SECONDS
from rsi.formal_design import FORMAL_DESIGN_WATCHDOG_SECONDS


@pytest.mark.parametrize('kind,payload', [
    ('planning', {'proposals': [{'primary_node': 0}]}),
    ('review', {'evaluation_id': 'eval-current'}),
])
def test_file_is_the_only_delivery_and_old_file_is_preserved(tmp_path, kind, payload):
    path = tmp_path / 'submission.json'
    with pytest.raises(ValueError, match='missing'):
        hook.read_submission(path, kind)
    path.write_text('```json\n' + json.dumps(payload) + '\n```')
    with pytest.raises(ValueError, match='invalid JSON'):
        hook.read_submission(path, kind)
    path.write_text(json.dumps(payload))
    before = hook.submission_stat(path)
    with pytest.raises(ValueError, match='not rewritten'):
        hook.read_submission(path, kind, before)
    assert json.loads(path.read_text()) == payload
    path.write_text(json.dumps(payload))
    os.utime(path, ns=(before[0] + 1000000, before[0] + 1000000))
    assert hook.read_submission(path, kind, before) == payload


def test_write_is_limited_to_the_submission(tmp_path):
    target = str(tmp_path / 'submission.json')
    def check(tool, path):
        return hook.check_tool({'tool_name': tool, 'tool_input': {'file_path': path}},
                               [str(tmp_path / 'history')], submission=target)
    assert check('Write', target) is None
    assert check('Read', target) is None
    assert check('Write', str(tmp_path / 'history/source.py'))
    assert check('Write', target + '.')
    assert check('Bash', target)


def test_stop_blocks_missing_or_unchanged_submission(tmp_path, monkeypatch, capsys):
    config = {'deadline_unix': time.time() + 60, 'stage': 'planning', 'roots': [],
              'submission': str(tmp_path / 'plans.json'), 'submission_kind': 'planning'}
    original_read = Path.read_text
    def read(path, *args, **kwargs):
        if str(path) == '/research-control/stage.json':
            return json.dumps(config)
        return original_read(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', read)
    import io
    def stop():
        monkeypatch.setattr(sys, 'stdin', io.StringIO('{"hook_event_name":"Stop"}'))
        hook.main()
        return json.loads(capsys.readouterr().out)
    assert stop()['decision'] == 'block'
    Path(config['submission']).write_text('{"proposals":[{}]}')
    assert stop() == {}
    config['submission_prior_stat'] = hook.submission_stat(config['submission'])
    assert stop()['decision'] == 'block'


def test_file_correction_same_session_is_bounded(tmp_path):
    calls = []
    def invoke(prompt, correction):
        calls.append(correction)
        if not correction:
            raise ValueError('invalid submission')
        return {'proposals': [{}]}
    assert collect_stage_report(invoke, stage='planning', instruction='write', output=tmp_path,
                                evidence=None, deadline=float('inf')) == {'proposals': [{}]}
    assert calls == [False, True]
    prompt = file_delivery_prompt('Return JSON with proposals.', '/submission/action_plans.json')
    assert 'Return JSON' not in prompt
    assert 'never extracts JSON from your final reply' in prompt


def test_only_protection_limits_change_and_cached_science_remains_compatible():
    for spec in TASKS.values():
        profile = spec.timing_profile()
        assert planning_profile(profile.agent_target_seconds)['watchdog_seconds'] == 1200
        old = profile.payload()
        old['agent_watchdog_seconds'] //= 2
        old['evaluation_watchdog_seconds'] //= 2
        assert baseline_timing_compatible(old, profile.payload())
        assert profile.agent_watchdog_seconds >= profile.agent_target_seconds
    assert IMPLEMENTATION_REVIEW_WATCHDOG_SECONDS == 480
    assert FORMAL_DESIGN_WATCHDOG_SECONDS == 1800
