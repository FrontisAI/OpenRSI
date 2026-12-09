"""Controller-only regressions: no model, Docker, training or evaluation calls."""
import argparse
import json
import sys
import time
from types import SimpleNamespace

import pytest

from scripts import method_design_runner as design_runner
from scripts.method_design_runner import TimeAwareAgentSpec, correct_missing_submission
from scripts.repair_runner import RepairInstructionAgentSpec
from rsi.experience import normalize_error_type
from rsi.history_library import build_meta
from rsi.report_presentation import decision_report
from rsi.search import add_common_args
from test_scientific_history import report, scientific_node
from test_search import bare_controller


@pytest.fixture
def mounted_output(tmp_path, monkeypatch):
    # Actual layout: worker-logs/agent and worker-out, not logs/agent and out.
    out = tmp_path / 'worker-out'
    out.mkdir()
    monkeypatch.setattr(design_runner, 'submission_output_dir', lambda *_a, **_k: out)
    return out


@pytest.mark.parametrize('repair', [False, True])
def test_missing_delivery_corrects_once_in_same_workspace(tmp_path, monkeypatch, repair, mounted_output):
    logs = tmp_path / 'logs/agent'
    logs.mkdir(parents=True)
    out = mounted_output
    (out / 'proposal.json').write_text('{incomplete')
    state = {'status': 'completed', 'session_id': 'same-session',
             'attempts': [{'workspace_sha256': 'current-source'}]}
    (logs / 'state.json').write_text(json.dumps(state))
    restores = []
    official = SimpleNamespace(
        AGENT_STATE='state.json', DEFAULT_RUNTIME='docker',
        _workspace_fingerprint=lambda *_a, **_k: 'current-source',
        _checkpoint_workspace=lambda *_a, **_k: ('/logs/current-workspace.patch', 'snapshot-hash'),
        _restore_workspace_checkpoint=lambda *a, **k: restores.append(a) or True)
    original_restore = official._restore_workspace_checkpoint
    monkeypatch.setitem(sys.modules, 'agent', official)
    delegate = SimpleNamespace(setup_command=lambda: 'setup',
        resume_command=lambda *args: 'cc --bare -p ' + args[3])
    if repair:
        delegate = RepairInstructionAgentSpec(delegate, 'repair original problem')
    spec = TimeAwareAgentSpec(delegate, workspace_prep=not repair)
    first_setup = spec.setup_command()
    assert ('workspace-prep.sh' in first_setup) == (not repair)
    kwargs = {'agent_log_dir': logs, 'deadline_unix': time.time() + 60}
    calls = []
    def resumed(spec, container, **received):
        calls.append(received)
        assert received['deadline_unix'] == kwargs['deadline_unix']
        saved = json.loads((logs / 'state.json').read_text())
        assert saved['session_id'] == 'same-session'
        assert saved['attempts'][-1]['workspace_checkpoint'] == '/logs/current-workspace.patch'
        assert saved['attempts'][-1]['workspace_checkpoint_sha256'] == 'snapshot-hash'
        assert official._restore_workspace_checkpoint(container, '/logs/current-workspace.patch', runtime='docker')
        assert restores == []  # Current source is not patched a second time.
        assert official._restore_workspace_checkpoint('other-container', '/other.patch', runtime='docker')
        assert restores == [('other-container', '/other.patch')]
        assert 'workspace-prep.sh' not in spec.setup_command()
        assert 'STAGE: SUBMISSION CORRECTION.' in spec.resume_command('same-session', 'model', 'log', 'continue')
        assert (out / 'proposal.json').read_text() == '{incomplete'
        return 0
    assert correct_missing_submission(resumed, spec, 'container', kwargs, workspace_prep=not repair) == 0
    assert correct_missing_submission(resumed, spec, 'container', kwargs, workspace_prep=not repair) is None
    assert len(calls) == 1
    assert official._restore_workspace_checkpoint is original_restore


@pytest.mark.parametrize('case', ['expired', 'infeasible', 'identity_changed', 'max_attempts'])
def test_delivery_correction_does_not_reset_deadline_or_identity(tmp_path, monkeypatch, case, mounted_output):
    logs = tmp_path / 'logs/agent'
    logs.mkdir(parents=True)
    state = {'status': 'completed', 'session_id': 'same', 'attempts': [{'workspace_sha256': 'old'}]}
    (logs / 'state.json').write_text(json.dumps(state))
    if case == 'infeasible':
        (mounted_output / 'proposal.json').write_text('{"infeasible_reason":"Source contradicts intent"}')
    monkeypatch.setitem(sys.modules, 'agent', SimpleNamespace(
        AGENT_STATE='state.json', DEFAULT_RUNTIME='docker',
        _workspace_fingerprint=lambda *_a, **_k: 'changed' if case == 'identity_changed' else 'old',
        _checkpoint_workspace=lambda *_a, **_k: pytest.fail('must not checkpoint')))
    kwargs = {'agent_log_dir': logs, 'deadline_unix': time.time() + (-1 if case == 'expired' else 60),
              'max_attempts': 1 if case == 'max_attempts' else 0}
    assert correct_missing_submission(lambda *_a, **_k: pytest.fail('must not invoke'),
                                     SimpleNamespace(), 'container', kwargs, workspace_prep=True) is None


def test_output_path_comes_from_actual_container_mount(monkeypatch, tmp_path):
    out = tmp_path / 'unrelated/location/worker-out'
    def inspect(command, **kwargs):
        assert command == ['/custom/docker', 'inspect', '--format', '{{json .Mounts}}', 'live-container']
        return SimpleNamespace(stdout=json.dumps([
            {'Destination': '/logs', 'Source': '/different/logs'},
            {'Destination': '/out', 'Source': str(out)}]))
    monkeypatch.setattr(design_runner.subprocess, 'run', inspect)
    assert design_runner.submission_output_dir('live-container', runtime='/custom/docker') == out


def test_valid_delivery_at_mapped_path_does_not_trigger_correction(tmp_path, monkeypatch, mounted_output):
    import hashlib
    patch = b'actual patch'
    (mounted_output / 'candidate.patch').write_bytes(patch)
    (mounted_output / 'submit.json').write_text(json.dumps({
        'schema_version': 1, 'receipt_type': 'submission', 'origin': 'agent_explicit',
        'patch_bytes': len(patch), 'patch_sha256': hashlib.sha256(patch).hexdigest()}))
    (mounted_output / 'proposal.json').write_text(json.dumps({
        'hypothesis': 'test', 'mechanism': 'test', 'changed_components': ['objective'],
        'change_categories': ['objective'], 'run_params': {}}))
    logs = tmp_path / 'worker-logs/agent'
    logs.mkdir(parents=True)
    (logs / 'state.json').write_text(json.dumps({'status': 'completed', 'session_id': 'same',
                                              'attempts': [{'workspace_sha256': 'hash'}]}))
    monkeypatch.setitem(sys.modules, 'agent', SimpleNamespace(AGENT_STATE='state.json', DEFAULT_RUNTIME='docker'))
    assert not (logs.parent.parent / 'out').exists()
    assert correct_missing_submission(lambda *_a, **_k: pytest.fail('unnecessary correction'),
        SimpleNamespace(), 'container', {'agent_log_dir': logs, 'deadline_unix': time.time()+60},
        workspace_prep=True) is None
    assert not (logs / 'submission-correction.json').exists()


def test_design_outcome_and_limits_reach_public_meta_without_inventing_conclusions():
    node = {'node_id': 2, 'mode': 'improve', 'parent_ids': [0], 'valid': False,
            'failure_stage': 'agent_design',
            'proposal': {'infeasible_reason': 'Training inner_epochs is already 1.'},
            'errors': ['Design declined: Training inner_epochs is already 1.']}
    assert normalize_error_type(node) == 'design_infeasible'
    full = report(node)
    public = decision_report(full)
    assert public['design_outcome']['reason_source'] == 'agent_report'
    assert public['design_outcome']['reason'] == node['proposal']['infeasible_reason']
    kwargs = dict(direction='max', wall_clock=123, remaining=45)
    assert build_meta([full], **kwargs) == build_meta([public], **kwargs)
    valid = report(scientific_node())
    meta = build_meta([public, decision_report(valid)], **kwargs)
    assert meta['experiment_feedback'][0]['report_ref'] == 'nodes/node-002/report.json'
    assert meta['experiment_feedback'][1]['report_ref'] == 'nodes/node-001/report.json'
    assert 'reported_limitation' not in meta['experiment_feedback'][1]
    assert valid['limitations']  # Full observations remain in the node report.
    assert meta['budget']['wall_clock_seconds'] == 123


def test_cli_defaults_explore_only_medium_and_explicit_overrides():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    required = ['--ai4ai-root', '/a', '--assets', '/assets', '--run-root', '/run']
    default = parser.parse_args(required)
    assert default.auto_formal is False
    assert default.reasoning_effort == 'medium'
    assert default.budget_seconds == 14400
    explicit = parser.parse_args(required + ['--auto-formal', '--reasoning-effort', 'low'])
    assert explicit.auto_formal is True and explicit.reasoning_effort == 'low'


@pytest.mark.parametrize('automatic', [False, True])
def test_admitted_node_finishes_after_cutoff_without_automatic_formal(tmp_path, monkeypatch, automatic):
    from rsi.oec import adapter
    from rsi.search import PROTOCOL_VERSION
    controller = bare_controller('ddpo_sd15_aesthetic', tmp_path)
    controller.initial_drafts = 2
    controller.auto_formal = automatic
    controller.baseline_only = False
    controller.docker_runtime = 'docker'
    controller.image = 'test-image'
    controller.assets = tmp_path / 'assets'
    controller.baseline_cache_path = tmp_path / 'cache.json'
    controller.source_check = 'warn'
    controller._explore_source_audit = None
    controller.explore_source_check = lambda: 'warn'
    state = {'schema_version': PROTOCOL_VERSION, 'elapsed_seconds': 12599,
             'nodes': [{'node_id': 1, 'status': 'running'}]}
    controller.load_state = lambda: state
    controller.recover_interrupted_phases = lambda _: None
    controller.run_baseline = lambda _: None
    events = []
    def finish(state, node):
        events.append('finish-existing-node')
        state['elapsed_seconds'] = 13000
        node['status'] = 'complete'
    controller.run_candidate = finish
    controller.run_formal_design = lambda _: events.append('formal-agent')
    controller.finalize = lambda _: events.append('save-winner')
    controller.run_formal = lambda _: events.append('formal') if automatic else None
    monkeypatch.setattr(adapter, 'close_pending_portfolio', lambda *_a, **_k: None)
    monkeypatch.setattr(adapter, 'plan_nodes', lambda *_a, **_k: pytest.fail('must not admit after 3.5h'))
    controller.run()
    assert events == (['finish-existing-node', 'formal-agent', 'save-winner', 'formal']
                      if automatic else ['finish-existing-node', 'save-winner'])
    if not automatic:
        assert state['formal_design']['status'] == 'disabled'
