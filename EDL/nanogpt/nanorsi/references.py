"""Shared scientific reference spelling; callers retain purpose-specific checks."""
from pathlib import Path
import re

from nanorsi.research_views import GLOBAL_FILES
from nanorsi.storage import read_json


def reference_error(field, ref, reason):
    return ValueError(
        f'{field}: {reason}; rejected reference {ref!r}. Use a published relative path, '
        'an exact evaluation_id, or a key from this snapshot\'s meta.references; '
        'primary observations still require source/curve/receipt/CPU evidence.')


def normalize_reference(ref, history, state, *, field='ref'):
    """Resolve only explicit snapshot keys and exact IDs; never guess or search."""
    if not isinstance(ref, str) or not ref:
        raise reference_error(field, ref, 'reference must be nonempty text')
    ref = ref.removeprefix('/history/')
    aliases = read_json(Path(history) / 'meta.json', {}).get('references', {})
    if ref in aliases:
        target = aliases[ref]
        if not isinstance(target, str) or not target or target in aliases:
            raise reference_error(field, ref, 'invalid or chained meta reference')
        ref = target
    if re.fullmatch(r'eval-[\w-]+', ref):
        matches = [(node, event) for node in state.get('nodes', [])
                   for event in node.get('evaluations', []) if event.get('evaluation_id') == ref]
        if len(matches) != 1:
            raise reference_error(field, ref, 'unknown or ambiguous evaluation_id')
        # Reading historical evidence is not certifying it for current code.
        # Binding/protocol checks remain with the original purpose-specific
        # validators, identically for IDs and their explicit canonical paths.
        ref = f'evaluations/{ref}/curve.json'
    return ref


def resolve_reference(ref, history, state, *, field='ref'):
    """Return a canonical spelling and a confined existing scientific file."""
    original = ref
    ref = normalize_reference(ref, history, state, field=field)
    relative = Path(ref)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise reference_error(field, original, 'reference escapes scientific history')
    if relative.parts[0] not in {*GLOBAL_FILES, 'nodes', 'evaluations', 'source-diffs'}:
        raise reference_error(field, original, 'only published scientific history is readable')
    root = Path(history).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.suffix not in {'.py', '.json', '.jsonl', '.txt'}:
        raise reference_error(field, original, 'unknown, missing or out-of-scope scientific reference')
    return ref, path
