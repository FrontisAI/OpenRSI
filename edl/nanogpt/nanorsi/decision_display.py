"""Top-level selections from existing evidence; never new scientific interpretations."""
from datetime import datetime, timezone
import math
import statistics

from nanorsi.protocol import RECORD_BAR, SEEDS
from nanorsi.report_guard import gate_facts
from nanorsi.report_display import science_fields, report_results, result_id
from nanorsi.storage import canonical

COMPARISON_GROUPS = ('config_only', 'steps_only', 'mixed_or_unknown')


def comparison_rows(value):
    """Read current groups or an older immutable flat display without duplicating rows."""
    if isinstance(value.get('comparisons'), list):
        yield from value['comparisons']
    else:
        for group in COMPARISON_GROUPS:
            yield from value.get(group, [])


def _comparison_group(row, change, nodes):
    before, after = row['train_steps']['before'], row['train_steps']['after']
    if (change.get('available') is not True or type(before) is not int or type(after) is not int
            or before <= 0 or after <= 0):
        return 'mixed_or_unknown'
    # A malformed/unaccepted program is not a verified configuration comparison.
    if any(nodes.get(i, {}).get('protocol_valid') is False for i in (row['before_node'], row['after_node'])):
        return 'mixed_or_unknown'
    same = change.get('same_ast_except_train_steps')
    if before != after and same is True:
        return 'steps_only'
    if before == after and same is False:
        return 'config_only'
    # Joint changes, identical effective configuration, or unavailable AST evidence.
    return 'mixed_or_unknown'


def _comparison_completion(original, events):
    """A complete contrast becomes available when BOTH referenced evaluations finish.

    Missing matched evidence / missing dates sort last. Timestamps are sorting inputs,
    not extra top-level scientific fields. Stable sort preserves the prior tie order.
    """
    if original.get('measurement_status') != 'complete_matched_evidence_size':
        return float('inf')
    completed = []
    for key in ('before', 'after'):
        endpoint = original.get(key) or {}
        event = events.get(endpoint.get('evaluation_id'), {})
        at = event.get('finished_at')
        if not isinstance(at, str) or not at:
            return float('inf')
        try:
            date = datetime.fromisoformat(at.replace('Z', '+00:00'))
            completed.append(date.replace(tzinfo=timezone.utc).timestamp() if date.tzinfo is None else date.timestamp())
        except (ValueError, TypeError):
            return float('inf')
    return max(completed)


def select(value, keys):
    return {k: value[k] for k in keys if k in value}


def compact_meta(meta):
    if 'global' not in meta:
        return meta  # Minimal fixtures / legacy metadata without this schema.
    result = select(meta, ('objective', 'run_state', 'references', 'verification_candidates',
                           'record_contender_verification_candidates', 'screen_to_eight_offsets',
                           'offset_note', 'recent_window', 'evaluation_protocol', 'evaluation_cost'))
    result['schema_version'] = 3
    result['scope'] = 'decision display selected from existing node evidence and aggregates'
    result['current_record'] = select(meta.get('current_record', {}),
        ('node_id', 'revision', 'evaluation_id', 'train_steps', 'loss_mean', 'internally_verified', 'source'))
    result['record_timeline'] = [select(x, ('node_id', 'train_steps', 'loss_mean'))
                                 for x in meta.get('record_timeline', [])]
    # Retain measured planning statistics, not deprecated subjective alignment
    # counts. State repeated counter explanations once.
    result['global'] = select(meta['global'], ('candidate_count', 'completed_evaluations_by_n',
        'complete_eight_seed_sets', 'record_hits', 'eight_seed_nonpasses',
        'technical_failure_nodes', 'recovered_nodes', 'repair_attempts', 'unique_seed_measurements'))
    result['methods'] = {family: select(v, ('node_ids', 'candidate_count',
        'complete_eight_seed_sets', 'record_hits', 'eight_seed_nonpasses'))
                         for family, v in meta.get('methods', {}).items()}
    result['operations'] = {op: select(v, ('candidate_count', 'requests', 'requests_by_n',
        'complete_eight_seed_sets', 'record_hits', 'eight_seed_nonpasses'))
                             for op, v in meta.get('operations', {}).items()}
    result['count_note'] = 'Observed evidence-view counts, not independent samples or routing scores. Reuse-only requests are references, not new measurements. evaluate_existing counts requests; other operators count code candidates.'
    result['observed_frontiers_by_n'] = {n: [select(x,
        ('node_id', 'evaluation_id', 'train_steps', 'n', 'loss_mean')) for x in values]
        for n, values in meta.get('observed_frontiers_by_n', {}).items()}
    result['frontier_note'] = meta.get('frontier_note')
    return result


def compact_comparisons(value, nodes):
    if 'comparisons' not in value:
        return value
    groups = {key: [] for key in COMPARISON_GROUPS}
    events = {e['evaluation_id']: e for node in nodes.values() for e in node.get('evaluations', [])}
    from nanorsi.research_index import complete, current_evaluations
    for original in value['comparisons']:
        if original.get('measurement_status') != 'complete_matched_evidence_size':
            continue
        before, after = original.get('before') or {}, original.get('after') or {}
        a, b = original['before_node'], original['after_node']
        x, y = events.get(before.get('evaluation_id')), events.get(after.get('evaluation_id'))
        if (not x or not y or not complete(x) or not complete(y) or x['n'] != y['n']
                or x['n'] != original.get('n') or x['seeds'] != y['seeds']
                or any(nodes.get(i, {}).get('protocol_valid') is not True for i in (a, b))
                or any(e.get('revision') is None or not e.get('code_sha256')
                       or type(e.get('train_steps')) is not int or e['train_steps'] <= 0 for e in (x, y))
                or x not in current_evaluations(nodes.get(a, {}))
                or y not in current_evaluations(nodes.get(b, {}))):
            continue
        n = x['n']
        trials = [e.get('trials', []) for e in (x, y)]
        if any(len(ts) != n or [t.get('seed') for t in ts] != list(SEEDS[:n])
               or any(type(t.get('loss')) not in (int, float) or not math.isfinite(t['loss']) for t in ts)
               for ts in trials):
            continue
        if any(not math.isclose(statistics.mean(t['loss'] for t in ts), e['loss_mean'],
                                abs_tol=1e-8, rel_tol=0) for ts, e in zip(trials, (x, y))):
            continue
        row = {'before_node': a, 'after_node': b, 'n': n,
               'train_steps': {'before': x['train_steps'], 'after': y['train_steps']},
               'loss_mean': {'before': x['loss_mean'], 'after': y['loss_mean']},
               'delta': {'train_steps': y['train_steps']-x['train_steps'],
                         'loss_mean': round(y['loss_mean']-x['loss_mean'], 8)}}
        if n > 1:
            row['paired_delta_std'] = round(statistics.stdev(t['loss']-s['loss']
                for s, t in zip(*trials)), 8)
        change = original.get('source_change', {})
        row['evidence_refs'] = {k: v for k, v in {
            'before': f"evaluations/{x['evaluation_id']}/curve.json",
            'after': f"evaluations/{y['evaluation_id']}/curve.json",
            'code_diff': change.get('source_diff_ref')}.items() if v}
        group = _comparison_group(row, change, nodes)
        groups[group].append((_comparison_completion(original, events), row))
    return {'schema_version': 4, 'scope': 'complete matched contrasts; missing controls remain discoverable in node_index',
            'delta_convention': value.get('delta_convention'),
            'interpretation': 'config_only: same step budget with changed code; steps_only: different step budgets with identical AST except train_steps; mixed_or_unknown: joint changes, identical configuration or unavailable classification. All rows have complete valid current-code evidence, equal n and identical canonical seed sets. Groups describe code changes, not causality. AST identity is syntactic, not runtime equivalence. paired_delta_std is descriptive sample SD of seed-paired changes, not a noise bound or significance test. Display deltas are rounded to 8 decimal places; raw measurements and certification are unchanged.',
            **{key: [row for _, row in sorted(values, key=lambda item: item[0])] for key, values in groups.items()}}


def compact_failures(failures):
    # Scientific negative outcomes belong to lessons; this index is technical failures.
    result = []
    for value in failures:
        if value.get('resolved_by_later_full_training') is True:
            continue
        row = select(value, ('node_id', 'revision', 'stage'))
        error = value.get('error')
        row['error'] = error.splitlines()[0] if isinstance(error, str) and error else error
        row['evidence_ref'] = value.get('details', '') + 'evidence.json'
        result.append(row)
    return result


def compact_result(event):
    result = select(event, ('evaluation_id', 'revision', 'kind', 'n', 'status', 'completed',
        'train_steps', 'loss_mean', 'loss_std', 'protocol_valid', 'passes_record_bar',
        'was_record_at_completion', 'evidence_class', 'failure_origin',
        'single_seed_below_bar', 'eight_seed_passes_bar', 'evaluation_protocol', 'new_seed_count',
        'reused_seed_count', 'measurement_reuse_only', 'failure_detail', 'reused_from'))
    n, seeds = event.get('n'), event.get('seeds')
    canonical = type(n) is int and 1 <= n <= 8 and seeds == list(SEEDS[:n])
    if 'seeds' in event:
        result['canonical_seed_prefix'] = canonical
    loss = event.get('loss_mean')
    if 'seeds' in event and n == 1:
        result['single_seed_below_bar'] = (event.get('completed') is True and event.get('protocol_valid') is True
            and n == 1 and canonical and type(loss) in (int, float) and loss < RECORD_BAR)
    if event.get('failure'):
        result['failure'] = str(event['failure']).splitlines()[0]
    if 'seeds' in event:
        result.update(gate_facts(event))
    return result


def compact_card(report, node=None, indexed=None):
    node, indexed = node or {}, indexed or {}
    result = select(report, ('node_id', 'revision', 'parent_ids', 'operation'))
    result['schema_version'] = 'nanogpt-decision-card-v2'
    result['intent'] = select(report.get('intent', {}), ('research_question', 'target_component'))
    # Retain every original scoped lesson and limitation verbatim. No model rewriting,
    # truncation, positive-only selection, or promotion of family conclusions.
    result['science'] = select(science_fields(report), ('method', 'implementation_executed',
        'plan_alignment', 'baseline_equivalent', 'lessons', 'limitations', 'implementation_note'))
    original = report.get('experiment', {})
    evaluations = report_results(report)
    if (node.get('revision') == report.get('revision') and
            original.get('code_sha256') in (None, node.get('code_sha256'))):
        evaluations = [e for e in node.get('evaluations', [])
            if e.get('revision') == node.get('revision') and
               e.get('code_sha256') == node.get('code_sha256') and
               e.get('train_steps') == node.get('train_steps')]
    result['experiment'] = select(original, ('train_steps', 'protocol_valid', 'status', 'training_completed'))
    if 'train_steps' not in result['experiment']:
        result['experiment']['train_steps'] = node.get('train_steps', evaluations[-1].get('train_steps') if evaluations else None)
    result['experiment']['results'] = [compact_result(e) for e in evaluations]
    result['science_evaluation_ids'] = [eid for e in report_results(report) if (eid := result_id(e))]
    result['report_ref'] = f"nodes/node-{report['node_id']:04d}/report.json"
    result['assessment_refs'] = indexed.get('assessments', [])
    if indexed.get('verification'):
        result['verification'] = select(indexed['verification'],
            ('can_request_eight_seed', 'can_reduce_current_record', 'complete_eight_seed_exists', 'reason',
             'single_seed_is_admission_gate', 'incremental_evaluation', 'evaluation_cost'))
    return result


def scoped_findings(sources):
    """Keep distinct same-code findings, not a ranked or reconciled model summary.

    Exact observation/scope/evidence duplicates with the same attribution limits are
    shown once. Different evidence or limits remain distinct. References live in the
    original full report; no second detail file or copied historical report is made.
    """
    groups, seen_observations, seen_limits = [], set(), set()
    for source in sources:
        report = source['report']
        science = science_fields(report)
        limits = list(dict.fromkeys(science.get('limitations', [])))
        observations = []
        for lesson in science.get('lessons', []):
            key = canonical({'lesson': lesson, 'limitations': sorted(limits)})
            if key not in seen_observations:
                seen_observations.add(key)
                observations.append(select(lesson, ('observation', 'scope', 'observation_id')))
        # Attribution limits stay with each new finding, even when another report
        # has the same limit. A repeated limits-only group carries no new content.
        displayed_limits = limits if observations else [x for x in limits if x not in seen_limits]
        seen_limits.update(limits)
        if not observations and not displayed_limits:
            continue
        group = {'report_ref': source['report_ref']}
        ns = {e['n'] for e in report_results(report) if type(e.get('n')) is int}
        if len(ns) == 1:
            group['n'] = next(iter(ns))
        if observations:
            group['observations'] = observations
        if displayed_limits:
            group['limitations'] = displayed_limits
        groups.append(group)
    return groups


def decision_card(card, *, sources=None):
    """Scientific first read; source-bound observations, not first-item selection."""
    science = card.get('science', {})
    method = science.get('method', {})
    intent = card.get('intent', {})
    results = card.get('experiment', {}).get('results', [])
    result = select(card, ('node_id', 'revision', 'parent_ids', 'operation'))
    result['report_ref'] = card.get('science_report_ref') or card['report_ref']
    result['method_family'] = method.get('family')
    if science.get('implementation_note'):
        result['implementation_note'] = science['implementation_note']
    result['research_question'] = intent.get('research_question')
    result['target_component'] = intent.get('target_component')
    result['train_steps'] = card.get('experiment', {}).get('train_steps')
    result['measured_results'] = [select(e, ('n', 'status', 'completed', 'loss_mean'))
                                  for e in results]
    for measured, event in zip(result['measured_results'], results):
        measured.update(select(event, ('single_seed_below_bar', 'eight_seed_passes_bar', 'was_record_at_completion',
            'evaluation_protocol', 'new_seed_count', 'reused_seed_count', 'measurement_reuse_only', 'reused_from')))
        if measured.get('completed') is True:
            measured.pop('status', None)
        if measured.get('n') != 8:
            measured.pop('was_record_at_completion', None)
        if measured.get('n') == 1 and not measured.get('measurement_reuse_only'):
            for key in ('evaluation_protocol', 'new_seed_count', 'reused_seed_count'):
                measured.pop(key, None)
    if card.get('verification', {}).get('incremental_evaluation'):
        result['incremental_evaluation']=card['verification']['incremental_evaluation']
    if card.get('verification', {}).get('evaluation_cost'):
        result['evaluation_cost']=card['verification']['evaluation_cost']
    if sources is None:
        sources = [{'report_ref': result['report_ref'],
                    'report': {'science': science, 'results': results}}]
    findings = scoped_findings(sources)
    if findings:
        result['findings'] = findings
    return {k: v for k, v in result.items() if v is not None}
