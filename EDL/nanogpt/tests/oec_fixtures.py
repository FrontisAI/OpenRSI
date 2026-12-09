"""Shared offline history and native API test doubles."""
import copy
from pathlib import Path

import pytest

from nanorsi.history import publish_history, publish_node
from nanorsi.protocol import SEEDS, validate_code
from nanorsi.report_guard import baseline_science

PROJECT = Path(__file__).resolve().parents[1]
BASELINE = PROJECT / 'baseline/train_gpt_simple.py'
@pytest.fixture
def archive(tmp_path):
    run = tmp_path / 'run'; run.mkdir()
    (run / 'baseline.py').write_text(BASELINE.read_text())
    node = {'node_id': 0, 'revision': 0, 'parent_ids': [], 'operation': 'baseline', 'status': 'baseline',
            'code_path': 'baseline.py', 'method_families': ['muon_adamw_linear_cooldown'],
            'hypothesis': 'Baseline', 'mechanism': 'Muon plus AdamW and linear cooldown',
            **validate_code(run / 'baseline.py', BASELINE)}
    event = {'evaluation_id': 'eval-baseline', 'revision': 0, 'kind': 'baseline_calibration',
             'n': 1, 'seeds': list(SEEDS[:1]), 'completed': True, 'status': 'complete',
             'protocol_valid': True, 'train_steps': 3290, 'code_sha256': node['code_sha256'],
             'loss_mean': 3.27703, 'trials': [{'seed': SEEDS[0], 'loss': 3.27703}],
             'curve': [{'step': 3290, 'loss': 3.27703, 'seed': SEEDS[0]}]}
    node['evaluations'] = [event]
    state = {'project_root': str(PROJECT), 'round': 1, 'status': 'running', 'nodes': [node],
             'record': {'train_steps': 3290, 'internally_verified': False}, 'record_events': []}
    publish_node(run, node, baseline_science(node))
    history = publish_history(run, state, {})
    return run, state, history


class ScriptedClient:
    def __init__(self, replies):
        self.replies, self.calls = iter(replies), []

    def call(self, role, system, messages, **metadata):
        self.calls.append((role, system, copy.deepcopy(messages), metadata))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply
