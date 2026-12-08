"""Offline regression for the GLM N1 frozen-boundary delivery failure."""
import copy
import json
from pathlib import Path

import pytest

from nanorsi import api_repair, executor
from nanorsi.errors import DeliveryError
from nanorsi.ledger import Ledger
from nanorsi.protocol import frozen_difference, frozen_skeleton, validate_code
from nanorsi.storage import read_json
from tests.oec_fixtures import PROJECT, BASELINE, archive
from tests.test_facts_first import make_candidate

HEADER = '    # learning rate schedule: stable then decay\n    def set_hparams(step, cooldown_frac=0.7):'
FUNCTION = '    def set_hparams(step, cooldown_frac=0.7):'
LINEAR = '            eta = (1 - progress) / cooldown_frac'
COSINE = '            eta = 0.5 * (1 + math.cos(math.pi * (progress - (1 - cooldown_frac)) / cooldown_frac))'
METHOD = {'family': 'muon_adamw_cosine_cooldown', 'summary': 'Cosine cooldown', 'tags': ['cosine']}
BAD = [{'old': HEADER, 'new': '    import math\n' + HEADER}, {'old': LINEAR, 'new': COSINE}]
GOOD = [{'old': FUNCTION, 'new': FUNCTION + '\n        import math'}, {'old': LINEAR, 'new': COSINE}]


def unchecked_edits(code, edits):
    for edit in edits:
        assert code.count(edit['old']) == 1
        code = code.replace(edit['old'], edit['new'])
    return code


def test_rejects_real_n1_transaction_before_acceptance():
    source = BASELINE.read_text()
    with pytest.raises(DeliveryError, match='transaction rejected; no edit was applied') as failure:
        executor.apply_edits(source, BAD)
    assert '+    import math' in str(failure.value)
    assert 'inside set_hparams' in str(failure.value)
    assert BASELINE.read_text() == source


def test_valid_cosine_keeps_frozen_skeleton(tmp_path):
    source = BASELINE.read_text()
    valid = executor.apply_edits(source, GOOD)
    assert frozen_skeleton(valid) == frozen_skeleton(source)
    target = tmp_path / 'candidate.py'; target.write_text(valid)
    assert validate_code(target, BASELINE)['train_steps'] == 3290


def test_repair_restores_corrupted_frozen_text_atomically(tmp_path):
    baseline = BASELINE.read_text()
    failed = unchecked_edits(baseline, BAD)
    restore = [{'old': '    import math\n' + HEADER,
                'new': HEADER + '\n        import math'}]
    with pytest.raises(DeliveryError, match='frozen boundary'):
        executor.apply_edits(failed, restore)
    valid = executor.apply_edits(failed, restore, frozen_reference=baseline)
    assert valid == executor.apply_edits(baseline, GOOD)
    path = tmp_path / 'restored.py'; path.write_text(valid)
    assert validate_code(path, BASELINE)['protocol_valid']


@pytest.mark.parametrize('edit', [
    {'old': 'import os', 'new': 'import os\nimport math'},
    {'old': '    # W&B run for this trial', 'new': '    # W&B run for a different trial'},
    {'old': '#                Setup                 #', 'new': '# altered Setup #'},
])
def test_repair_cannot_change_trusted_frozen_text(edit):
    with pytest.raises(DeliveryError, match='no edit was applied'):
        executor.apply_edits(BASELINE.read_text(), [edit], frozen_reference=BASELINE.read_text())


def test_frozen_diagnostic_also_guards_final_validation(tmp_path):
    failed = unchecked_edits(BASELINE.read_text(), BAD)
    path = tmp_path / 'failed.py'; path.write_text(failed)
    with pytest.raises(ValueError, match='trusted frozen text'):
        validate_code(path, BASELINE)
    assert frozen_difference(BASELINE.read_text(), BASELINE.read_text()) is None


class Tools:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def call(self, role, system, messages, **kwargs):
        self.calls.append((role, copy.deepcopy(messages)))
        return {'content': next(self.replies)}


def call(name, **args):
    return [{'type': 'tool_use', 'id': 'offline-call', 'name': name, 'input': args}]


def test_design_corrects_same_delivery_without_repair(archive, monkeypatch):
    run, state, _ = archive
    node = make_candidate(archive)
    tools = Tools([call('apply_edits', edits=BAD, method=METHOD),
                   call('apply_edits', edits=GOOD, method=METHOD)])
    monkeypatch.setattr(executor, 'ToolClient', lambda *args: tools)
    path, _, receipt = executor.implement(PROJECT, run, node, state, None, Ledger(run))
    assert len(tools.calls) == 2
    assert tools.calls[1][1][-1]['content'][0]['is_error'] is True
    assert 'no edit was applied' in tools.calls[1][1][-1]['content'][0]['content']
    assert node['revision'] == 0 and not node['repair_history']
    assert not list((run / 'nodes').rglob('api-repair'))
    assert validate_code(path, BASELINE)['train_steps'] == node['plan']['train_steps']
    assert receipt['backend'] == 'api-edits'


def test_repair_restoration_contract_uses_controller_reference(archive, monkeypatch):
    run, state, _ = archive
    node = make_candidate(archive); node['revision'] = 1
    work = run / 'nodes/node-0001/work'; work.mkdir(parents=True)
    base = executor.set_steps(BASELINE.read_text(), node['plan']['train_steps'])
    (work / 'train_gpt_simple.py').write_text(unchecked_edits(base, BAD))
    restore = [{'old': '    import math\n' + HEADER,
                'new': HEADER + '\n        import math'}]
    tools = Tools([call('apply_edits', edits=restore),
                   call('finish_repair', status='repaired', note='Restore frozen text; use a local math import.')])
    monkeypatch.setattr(api_repair, 'ToolClient', lambda *args: tools)
    path, _, receipt = api_repair.implement(PROJECT, run, node, state, None, Ledger(run),
                                           repair={'error': 'frozen text mismatch'})
    request = json.loads(tools.calls[0][1][0]['content'])
    assert '+    import math' in request['frozen_contract']['diagnostic']
    assert request['frozen_contract']['editable_line_spans']
    assert validate_code(path, BASELINE)['train_steps'] == node['plan']['train_steps']
    assert receipt['backend'] == 'api-repair'
    assert read_json(run / 'nodes/node-0001/api-repair/r1/session.json')['accepted']
