"""Evidence-only deliveries; measured facts and immutable bindings are host-owned."""
import math
from pathlib import Path
import re
import statistics

from nanorsi.protocol import RECORD_BAR, SEEDS

def validate_primary(node, event):
    if not isinstance(event, dict):
        raise ValueError('a current completed primary evaluation is required')
    for key in ('revision', 'code_sha256', 'train_steps'):
        if event.get(key) is None or event.get(key) != node.get(key):
            raise ValueError('primary evaluation has stale ' + key)
    if not any(e.get('evaluation_id') == event.get('evaluation_id') and e == event
               for e in node.get('evaluations', [])):
        raise ValueError('primary evaluation is not attached to this node')
    n = event.get('n')
    if (event.get('completed') is not True or event.get('protocol_valid') is not True
            or type(n) is not int or not 1 <= n <= 8 or event.get('seeds') != list(SEEDS[:n])):
        raise ValueError('primary evaluation must be complete, valid and canonical')
    loss = event.get('loss_mean')
    trials = event.get('trials', [])
    if (type(loss) not in (int, float) or not math.isfinite(loss)
            or len(trials) != n or [t.get('seed') for t in trials] != list(SEEDS[:n])
            or any(type(t.get('loss')) not in (int, float) or not math.isfinite(t['loss']) for t in trials)
            or not math.isclose(statistics.mean(t['loss'] for t in trials), loss, abs_tol=1e-8, rel_tol=0)):
        raise ValueError('primary evaluation has incomplete or inconsistent finite measurements')
    passes = n == 8 and loss < RECORD_BAR
    if type(event.get('passes_record_bar')) is not bool or event['passes_record_bar'] != passes:
        raise ValueError('primary evaluation has inconsistent certification gate')
    if event.get('was_record_at_completion') is True and not passes:
        raise ValueError('a nonpassing evaluation cannot be a record')


def evidence_reference(ref, root, node_id):
    """Resolve a precise path, rejecting escapes; return its canonical history name."""
    if not isinstance(ref, str) or not ref:
        raise ValueError('evidence_refs must contain nonempty paths')
    ref = ref.removeprefix('/review-evidence/')
    match = re.fullmatch(r'([^\s:]+)(?::([1-9][0-9]*))?', ref)
    if not match:
        raise ValueError('use an evidence path with an optional source line, not prose: ' + ref)
    name, line = match.groups()
    path = Path(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('evidence reference escapes the mounted materials')
    # Canonicalize sandbox convenience aliases before storing scientific references.
    if name in {'train_gpt_simple.py', 'source/train_gpt_simple.py'}:
        name = f'nodes/node-{node_id:04d}/source/train_gpt_simple.py'
    elif name.startswith('parents/'):
        name = 'nodes/' + name[len('parents/'):]
    elif name == 'cpu-tests.json':
        name = f'nodes/node-{node_id:04d}/details/cpu-tests.json'
    allowed = (re.fullmatch(r'nodes/node-\d+/source/train_gpt_simple\.py', name)
               or re.fullmatch(r'evaluations/[\w-]+/(?:receipt|curve)\.json', name)
               or re.fullmatch(r'nodes/node-\d+/details/cpu-tests\.json', name))
    if not allowed:
        raise ValueError('cite source, curve, receipt or CPU evidence, not historical interpretation: ' + name)
    root = Path(root).resolve()
    target = root/name
    if not target.resolve().is_relative_to(root) or not target.is_file():
        raise ValueError('evidence reference is missing or escapes the mounted materials: ' + name)
    if line and (target.suffix != '.py' or int(line) > len(target.read_text().splitlines())):
        raise ValueError('invalid source evidence line: ' + ref)
    return name + (':' + line if line else '')
