import math

import pytest

from nanorsi.lean_report import evidence_reference, validate_primary
from nanorsi.protocol import RECORD_BAR, SEEDS
from nanorsi.storage import atomic_json


def candidate(n=1, loss=3.277, revision=0):
    event = dict(evaluation_id=f'eval-current-{n}', revision=revision, code_sha256='current-code',
                 train_steps=3250, n=n, completed=True, status='complete', kind='screen' if n == 1 else 'brain_requested',
                 protocol_valid=True, seeds=list(SEEDS[:n]), loss_mean=loss,
                 trials=[{'seed':s, 'loss':loss} for s in SEEDS[:n]],
                 passes_record_bar=n == 8 and loss < RECORD_BAR, was_record_at_completion=False,
                 finished_at='2026-10-14T02:00:00+00:00')
    node = dict(node_id=1, revision=revision, code_sha256='current-code', train_steps=3250,
                evaluations=[event], protocol_valid=True, status='complete', parent_ids=[0],
                operation='improve_direction')
    return node, event


def materials(root, event):
    for eid in (event['evaluation_id'], 'eval-control'):
        atomic_json(root/f'evaluations/{eid}/receipt.json', {'evaluation_id':eid})
        atomic_json(root/f'evaluations/{eid}/curve.json', [{'step':3250, 'loss':3.277}])
    for i in (0, 1):
        source = root/f'nodes/node-{i:04d}/source/train_gpt_simple.py'
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text('train_steps = 3250\nmomentum = 0.95\n')
    atomic_json(root/'nodes/node-0001/details/cpu-tests.json', [])
    return root


@pytest.mark.parametrize('field,bad', [
    ('revision',9), ('code_sha256','old-code'), ('train_steps',3200),
    ('completed',False), ('protocol_valid',False), ('n',0), ('n',9),
    ('seeds',[1]), ('loss_mean',math.nan), ('loss_mean',math.inf), ('loss_mean',3.3),
    ('trials',[]), ('trials',[{'seed':SEEDS[0], 'loss':math.nan}]),
    ('passes_record_bar',True), ('was_record_at_completion',True)])
def test_invalid_or_stale_primary_rejected(field, bad):
    node, event = candidate()
    event[field] = bad
    with pytest.raises(ValueError):validate_primary(node,event)


@pytest.mark.parametrize('ref', [
    '../secret', '/etc/passwd', 'evaluations/missing/curve.json',
    'nodes/node-0001/report.json', 'nodes/node-0001/source/train_gpt_simple.py:999',
    'evaluations/eval-control/curve.json:1', 'stream.jsonl', 'intent.json'])
def test_missing_outside_interpretation_and_invalid_line_refs_rejected(tmp_path, ref):
    _,event=candidate();root=materials(tmp_path,event)
    with pytest.raises(ValueError):evidence_reference(ref,root,1)


def test_symlink_escape_rejected_and_source_alias_canonicalized(tmp_path):
    _,event=candidate();root=materials(tmp_path/'bundle',event)
    outside=tmp_path/'outside';outside.write_text('secret')
    p=root/'evaluations/escape/curve.json';p.parent.mkdir();p.symlink_to(outside)
    with pytest.raises(ValueError):evidence_reference('evaluations/escape/curve.json',root,1)
    assert evidence_reference('train_gpt_simple.py:2',root,1)=='nodes/node-0001/source/train_gpt_simple.py:2'
