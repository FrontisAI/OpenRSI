import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from scripts.method_design_runner import checkpoint_completed_workspace
from rsi.search import SearchController


@pytest.mark.parametrize('changed', [False, True])
def test_completed_snapshot_keeps_recorded_identity(tmp_path, monkeypatch, changed):
    state = {'status': 'completed', 'session_id': 'original',
             'attempts': [{'workspace_sha256': 'final-workspace'}]}
    path = tmp_path / 'state.json'
    path.write_text(json.dumps(state))
    snapshots = []
    monkeypatch.setitem(sys.modules, 'agent', SimpleNamespace(
        AGENT_STATE='state.json', DEFAULT_RUNTIME='docker',
        _workspace_fingerprint=lambda *a, **k: 'changed' if changed else 'final-workspace',
        _checkpoint_workspace=lambda *a, **k: snapshots.append(a) or
            ('/logs/agent/checkpoints/attempt-001.patch', 'final-snapshot-hash')))
    if changed:
        with pytest.raises(RuntimeError, match='changed before'):
            checkpoint_completed_workspace('container', {'agent_log_dir': tmp_path})
        assert not snapshots
        assert json.loads(path.read_text()) == state
    else:
        checkpoint_completed_workspace('container', {'agent_log_dir': tmp_path})
        latest = json.loads(path.read_text())['attempts'][-1]
        assert latest['workspace_sha256'] == 'final-workspace'
        assert latest['workspace_checkpoint_source'] == 'completed_workspace'
        assert latest['workspace_checkpoint_sha256'] == 'final-snapshot-hash'


@pytest.mark.parametrize('tampered', [False, True])
def test_repair_restores_final_snapshot_not_stale_submission(tmp_path, tampered):
    controller = object.__new__(SearchController)
    controller.spec = SimpleNamespace(name='owl_wanda_opt6p7b_70pct')
    agent = tmp_path / 'worker-logs/agent'
    (agent / 'checkpoints').mkdir(parents=True)
    (tmp_path / 'artifacts').mkdir()
    (tmp_path / 'artifacts/worker-candidate.patch').write_text('stale submission')
    snapshot = agent / 'checkpoints/attempt-001.patch'
    snapshot.write_text('final session workspace')
    state = {'status': 'completed', 'session_id': 'original', 'attempts': [{
        'workspace_sha256': 'a' * 64,
        'workspace_checkpoint': '/logs/agent/checkpoints/attempt-001.patch',
        'workspace_checkpoint_sha256': 'wrong' if tampered else hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        'workspace_checkpoint_source': 'completed_workspace'}]}
    (agent / 'state.json').write_text(json.dumps(state))
    failed = tmp_path / 'attempts/attempt-001'
    failed.mkdir(parents=True)
    _, errors = controller.prepare_repair_session(
        {'node_id': 1, 'proposal': {}}, tmp_path,
        {'attempt': 2, 'root': str(tmp_path / 'attempts/attempt-002')},
        {'deadline_unix': 9999999999}, failed)
    if tampered:
        assert errors == ['completed workspace checkpoint hash does not match']
    else:
        assert not errors
        assert (agent / 'checkpoints/repair-source-002.patch').read_bytes() == snapshot.read_bytes()
        assert json.loads((agent / 'state.json').read_text())['attempts'][-1]['workspace_sha256'] == 'a' * 64
