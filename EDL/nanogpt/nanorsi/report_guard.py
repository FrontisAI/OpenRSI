"""Bind reports to measured facts without forcing lessons or result recaps."""
import math
import re
import statistics
from datetime import datetime

from nanorsi.protocol import RECORD_BAR, SEEDS


def technical_failures(node):
    """Repair attempts and failed extra evaluations; cancellations are not faults."""
    result = [dict(f, n=1 if f.get('stage') == 'screening' else f.get('n'))
              for f in node.get('repair_history', [])]
    for event in node.get('evaluations', []):
        if event.get('kind') == 'brain_requested' and event.get('status') == 'failed':
            result.append({'at':event.get('finished_at'), 'revision':event.get('revision'),
                'stage':'evaluate_existing', 'n':event.get('n'), 'error':event.get('failure', 'evaluation failed')})
    return result


def failure_resolved(node, failure):
    """Only subsequent valid completed training resolves a technical attempt failure."""
    try:
        failed_at = datetime.fromisoformat(failure['at'].replace('Z', '+00:00'))
    except (KeyError, TypeError, ValueError):
        return False
    for event in node.get('evaluations', []):
        n = event.get('n')
        if (event.get('completed') is not True or event.get('protocol_valid') is not True
                or type(event.get('revision')) is not int or type(failure.get('revision')) is not int
                or event['revision'] < failure['revision'] or not event.get('code_sha256')
                or type(n) is not int or not 1 <= n <= 8 or event.get('seeds') != list(SEEDS[:n])
                or type(event.get('loss_mean')) not in (int, float) or not math.isfinite(event['loss_mean'])
                or (failure.get('n') is not None and n != failure['n'])):
            continue
        trials = event.get('trials', [])
        if (len(trials) != n or [t.get('seed') for t in trials] != list(SEEDS[:n])
                or any(type(t.get('loss')) not in (int, float) or not math.isfinite(t['loss']) for t in trials)
                or not math.isclose(statistics.mean(t['loss'] for t in trials), event['loss_mean'], rel_tol=0, abs_tol=1e-8)):
            continue
        if event['revision'] == node.get('revision') and event['code_sha256'] != node.get('code_sha256'):
            continue
        try:
            if datetime.fromisoformat(event['finished_at'].replace('Z', '+00:00')) > failed_at:
                return True
        except (KeyError, TypeError, ValueError):
            continue
    return False


def gate_facts(event):
    """Screen permission, eight-seed bar pass and record status are different facts."""
    if not event:
        return {}
    n, loss = event.get('n'), event.get('loss_mean')
    valid = (event.get('completed') is True and event.get('protocol_valid') is True
             and type(n) is int and 1 <= n <= 8 and event.get('seeds') == list(SEEDS[:n])
             and type(loss) in (int, float) and math.isfinite(loss))
    result = {}
    if n == 1:
        result['single_seed_below_bar'] = bool(valid and loss < RECORD_BAR)
    elif n == 8:
        result['eight_seed_passes_bar'] = bool(valid and loss < RECORD_BAR)
    if type(event.get('was_record_at_completion')) is bool:
        result['was_record_at_completion'] = event['was_record_at_completion']
    return result


def baseline_science(node):
    event = next((e for e in reversed(node.get('evaluations', []))
                  if e.get('kind') == 'baseline_calibration' and e.get('completed')), None)
    return {'method': {'family': node['method_families'][0], 'summary': node['mechanism'],
                       'tags': ['Muon', 'AdamW', 'linear_cooldown']},
            'implementation_executed': True, 'plan_alignment': 'matched', 'baseline_equivalent': True,
            'limitations': [], 'lessons': [],
            'evidence': [f"evaluations/{event['evaluation_id']}/receipt.json: baseline calibration"] if event else []}


def validate_gate_narrative(value, event):
    if not event or not event.get('completed') or type(event.get('loss_mean')) not in (int, float):
        return
    text = '\n'.join([value.get('method', {}).get('summary', ''), *value.get('limitations', []),
                      *(x.get('observation', '') + ' ' + x.get('scope', '') for x in value.get('lessons', []))])
    loss = event['loss_mean']
    for match in re.finditer(r'(3\.\d+)\s*(<=|>=|<|>|≤|≥)\s*(3\.\d+)', text):
        a, op, b = match.groups(); a, b = float(a), float(b)
        if not ((abs(a-loss)<1e-8 and abs(b-RECORD_BAR)<1e-8) or
                (abs(b-loss)<1e-8 and abs(a-RECORD_BAR)<1e-8)):
            continue
        correct = {'<': a<b, '>': a>b, '<=': a<=b, '>=': a>=b, '≤': a<=b, '≥': a>=b}[op]
        if not correct:
            raise ValueError('false primary-loss inequality against screen threshold')
    for sentence in re.split(r'(?<=[.!?])\s+|\n', text):
        for match in re.finditer(r'(3\.\d+)([^\n;]{0,220}?)\b(above|below)\b([^\n;]{0,80}?)3\.27859', sentence, re.I):
            number, between, side, _ = match.groups()
            if abs(float(number)-loss)>1e-8:
                continue
            if re.search(r'\b(?:could|might|may|would|if|hypothetical|projected|expected)\b|3\.\d+', between, re.I):
                continue  # A possible later mean or another control is not this measured loss.
            negated = bool(re.search(r'\b(?:not|never)(?:\s+strictly)?\s*$', between, re.I))
            correct = loss > RECORD_BAR if side.lower() == 'above' else loss < RECORD_BAR
            if negated:
                correct = not correct
            if not correct:
                raise ValueError('primary-loss above/below claim contradicts measured threshold relation')
    if event.get('evaluation_protocol') not in {'cumulative-canonical-seeds-v1', 'independent-canonical-seed-sets-v1'} and gate_facts(event).get('single_seed_below_bar') is True:
        wrong = r'(?:does\s+not|did\s+not|fails?\s+to|failed\s+to)\s+(?:pass|clear|meet)\s+(?:the\s+)?(?:n\s*=?\s*8\s+)?(?:screen|screening)\s+(?:gate|threshold)'
        for sentence in re.split(r'(?<=[.!?])\s+|\n', text):
            describes_current = (any(abs(float(x)-loss)<1e-8 for x in re.findall(r'3\.\d+', sentence))
                or re.search(r'\b(?:this|current|primary)\s+(?:code|candidate|screen|evaluation|result)\b', sentence, re.I))
            if describes_current and re.search(wrong, sentence, re.I):
                raise ValueError('passing n=1 screen described as screening failure; n=1 cannot certify but permits n=8 consideration')


def primary_evaluation(node, assessment_id=None):
    events = [e for e in node.get('evaluations', [])
              if e.get('revision') == node.get('revision') and
              e.get('code_sha256') == node.get('code_sha256') and
              e.get('train_steps') == node.get('train_steps')]
    if assessment_id:
        return next(e for e in events if e['evaluation_id'] == assessment_id)
    return next((e for e in reversed(events) if e.get('completed')), events[-1] if events else None)


def binding(event):
    if event is None:
        return {'evaluation_id': None, 'n': None, 'train_steps': None,
                'completed': False, 'loss_mean': None, 'passes_record_bar': False}
    return {k: event.get(k) for k in ('evaluation_id', 'n', 'train_steps', 'completed',
                                     'loss_mean', 'passes_record_bar')} | gate_facts(event)


def validate_binding(value, event, *, require_gate_fields=False, check_narrative=True):
    expected = binding(event)
    actual = value.get('evaluation_binding')
    if not isinstance(actual, dict):
        raise ValueError('evaluation_binding missing: this report must identify the current primary evaluation')
    for k, wanted in expected.items():
        if k in gate_facts(event) and k not in actual and not require_gate_fields:
            continue  # Existing immutable reports keep their original response schema.
        got = actual.get(k)
        if k == 'loss_mean' and wanted is not None:
            valid = type(got) in (int, float) and math.isfinite(got) and abs(got-wanted) <= 1e-8
        else:
            valid = got == wanted and (not isinstance(wanted, bool) or type(got) is bool)
        if not valid:
            raise ValueError('report evidence mismatch for ' + k + ': expected ' + str(wanted))
    if not check_narrative:
        return expected  # Host facts remain strict; prose is not executable state.
    validate_gate_narrative(value, event)
    if event and event.get('completed') and event.get('n') == 8 and event.get('seeds') == list(SEEDS):
        narrative = '\n'.join([value.get('method', {}).get('summary', ''),
            *value.get('limitations', []),
            *(x.get('observation', '') + ' ' + x.get('scope', '') for x in value.get('lessons', []))])
        stale = r'(no\s+(?:fresh\s+)?complete\s+(?:canonical\s+)?(?:n\s*=\s*8|eight.seed|8.seed)\s+(?:exists|result|evaluation)|single.seed evidence only)'
        if re.search(stale, narrative, re.I):
            raise ValueError('stale single-seed-only/no-eight-seed assertion despite complete canonical n=8')
        # Optional direct mean claims remain checkable; empty lessons are valid.
        claims = re.findall(r'(?mi)^(?:primary\s+(?:result|evaluation)[: ]*)?(?:n\s*=\s*8|eight.seed|8.seed)\s+mean(?:\s+loss)?\s*(?:is|was|of|=|:)?\s*(\d+\.\d+)', narrative)
        if any(abs(float(x)-event['loss_mean'])>1e-7 for x in claims):
            raise ValueError('explicit primary eight-seed mean contradicts the measured result')
    return expected
