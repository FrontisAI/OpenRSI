"""One scientific report view per source, selected from validated originals."""
import re


SCIENCE_KEYS = ('method', 'implementation_executed', 'plan_alignment',
                'baseline_equivalent', 'limitations', 'lessons', 'evidence', 'implementation_note')


def science_fields(report):
    source = report.get('science', report) or {}
    return {k: source[k] for k in SCIENCE_KEYS if k in source}


def report_results(report):
    if 'results' in report:
        return report['results']
    if 'evaluation' in report:
        return [report['evaluation']]
    return report.get('experiment', {}).get('results', [])


def result_id(result):
    if result.get('evaluation_id'):
        return result['evaluation_id']
    match = re.search(r'(?:^|/)evaluations/([^/]+)/receipt\.json$', result.get('receipt_ref', ''))
    return match.group(1) if match else None


def assemble_report(value, *, intent=None):
    """Remove duplicated controller fields; never summarize an agent's scientific prose."""
    result = {k: value[k] for k in ('node_id', 'revision', 'operation') if k in value}
    if value.get('parent_ids'):
        result['parent_ids'] = value['parent_ids']
    baseline = value.get('operation') == 'baseline'
    science = science_fields(value)
    method = dict(science.get('method', {}))
    if baseline or not method.get('tags'):
        method.pop('tags', None)
    result['method'] = method
    if science.get('implementation_note'):
        result['implementation_note'] = science['implementation_note']
    if not baseline:
        for key in ('implementation_executed', 'plan_alignment', 'baseline_equivalent'):
            if key in science:result[key] = science[key]

    measurements = []
    for event in report_results(value):
        row = {k: event[k] for k in ('train_steps', 'n', 'loss_mean', 'loss_std',
               'completed', 'protocol_valid', 'receipt_ref', 'failure', 'failure_origin',
               'evaluation_protocol', 'new_seed_count', 'reused_seed_count', 'measurement_reuse_only', 'failure_detail', 'reused_from')
               if k in event and not (event[k] is None and k in {'loss_std', 'failure', 'failure_origin'})}
        eid = result_id(event)
        if 'receipt_ref' not in row and eid:
            row['receipt_ref'] = f'evaluations/{eid}/receipt.json'
        if eid:
            row['curve_ref'] = f'evaluations/{eid}/curve.json'
        if event.get('revision') is not None and event['revision'] != value.get('revision'):
            row['revision'] = event['revision']
        if event.get('completed') is not True and event.get('status'):
            row['status'] = event['status']
        if event.get('n') == 1 and 'single_seed_below_bar' in event:
            row['single_seed_below_bar'] = event['single_seed_below_bar']
        if event.get('n') == 8:
            for key in ('eight_seed_passes_bar', 'was_record_at_completion'):
                if key in event:row[key] = event[key]
        if event.get('canonical_seed_prefix') is False:
            row['canonical_seed_prefix'] = False
        measurements.append(row)
    result['results'] = measurements
    receipts = {x['receipt_ref']: x for x in measurements if x.get('receipt_ref')}
    evidence = []
    for citation in science.get('evidence', []):
        match = re.match(r'([^\s:]+)(.*)', citation)
        path, suffix = match.groups() if match else (citation, '')
        if path in receipts:
            note = suffix.strip().lstrip(':').strip()
            # These fixed infrastructure descriptions add no scientific observation.
            if note and not (baseline and note in {'baseline calibration', 'baseline fresh single-seed receipt'}):
                notes = receipts[path].setdefault('support_notes', [])
                if note not in notes:notes.append(note)
        elif citation not in evidence:
            evidence.append(citation)
    if evidence:result['evidence'] = evidence
    lessons = science.get('lessons', [])
    if baseline and len(lessons) == 1 and lessons[0].get('observation', '').startswith('Baseline n=1 calibration at '):
        screen = next((x for x in measurements if x.get('n') == 1 and x.get('completed')), None)
        if screen and 'single_seed_below_bar' in screen:
            relation = 'passes' if screen['single_seed_below_bar'] else 'does not pass'
            lessons = [dict(lessons[0], observation=f'Baseline calibration {relation} single-seed screening.')]
    if lessons:result['lessons'] = lessons
    if science.get('limitations'):result['limitations'] = science['limitations']
    if intent and value.get('intent_ref'):
        result['intent_ref'] = value['intent_ref']
    for key in ('source_ref', 'corrected'):
        if key in value:result[key] = value[key]
    repair = value.get('execution', {}).get('repair_history', [])
    if repair:result['repair_history'] = repair
    if not measurements:
        experiment = value.get('experiment', {})
        for key in ('status', 'protocol_valid'):
            if key in experiment:result[key] = experiment[key]
    return result
