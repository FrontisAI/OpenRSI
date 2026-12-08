"""Deterministic scientific projections. Originals remain in the audit archive."""
from pathlib import Path
import tempfile
import re

from nanorsi.storage import atomic_json, canonical, read_json
from nanorsi.decision_display import compact_meta, compact_comparisons, compact_failures, compact_card, comparison_rows, decision_card
from nanorsi.scientific_library import publish_packages, technical_failure
from nanorsi.direction_cards import direction_cards, DIRECTION_NOTE

HISTORY_DIRECTORY = 'search-history-v3'

# Remove bookkeeping, not measured science, source identities, or technical errors.
AUDIT_KEYS = frozenset({
    'token_usage', 'resources', 'stage_seconds', 'phase_seconds', 'reported_at',
    'started_at', 'finished_at', 'created_at', 'wall_seconds', 'gpu_hours',
    'training_seconds', 'design_seconds', 'thinking_chars', 'thinking_tokens_estimate',
    'input_tokens', 'output_tokens', 'cache_read_input_tokens',
    'cache_creation_input_tokens', 'api_calls_started', 'api_calls_finished',
    'unfinished_calls', 'reported_cost', 'reported_cost_call_count',
    'calls_missing_token_usage', 'tool_calls', 'active_seconds', 'active_search_seconds',
})


def scientific_projection(value):
    if isinstance(value, dict):
        result = {k: scientific_projection(v) for k, v in value.items()
                  if k not in AUDIT_KEYS and k not in {'sha256', 'source_hashes'}
                  and not (isinstance(k, str) and k.endswith('_sha256'))
                  and not (v is None and k in {'failure', 'existing_8_seed_result'})
                  and not (k == 'loss_std' and v is None and value.get('n') == 1)}
        if 'log_tail' in result:
            result = technical_failure(result)
        # A standalone n=1 result has no cross-set aggregation semantics. Keep its
        # execution implementation in the original receipt, not the scientific view.
        if result.get('n') == 1 and not result.get('measurement_reuse_only'):
            for key in ('evaluation_protocol', 'new_seed_count', 'reused_seed_count'):
                result.pop(key, None)
        if 'execution' in result:
            # Actual repair errors matter; time and resource accounting do not.
            repair = result['execution'].get('repair_history', result['execution'].get('repairs', []))
            failure = result['execution'].get('failure')
            result['execution'] = {'repair_history': repair} if repair else {}
            if failure:
                result['execution']['failure'] = failure
            if not result['execution']:
                result.pop('execution')
        return result
    if isinstance(value, list):
        return [scientific_projection(v) for v in value]
    return value


def card_sources(target, audit, report, node, assessment_refs):
    """Only this node and this immutable revision; never inherit ancestor lessons.

    Scientific views omit hashes; use private provenance to check code identity.
    A later empty report is a new measurement, not a retraction of earlier science.
    """
    own_ref = f"nodes/node-{report['node_id']:04d}/report.json"
    sources = []
    for ref in dict.fromkeys([own_ref, *assessment_refs]):
        path = Path(ref)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('card report reference escapes scientific history')
        value = report if ref == own_ref else read_json(target/path, {})
        if value.get('node_id') != report['node_id'] or value.get('revision') != report.get('revision'):
            continue
        if node:
            if value.get('revision') != node.get('revision'):
                continue
            raw = read_json(audit/path, {})
            identity = raw.get('experiment', {}) if ref == own_ref else raw.get('evaluation', {})
            if identity.get('code_sha256') != node.get('code_sha256') or not node.get('code_sha256'):
                continue
            if identity.get('train_steps') != node.get('train_steps'):
                continue
            if ref != own_ref:
                eid = identity.get('evaluation_id')
                if not any(e.get('evaluation_id') == eid
                           and e.get('revision') == node.get('revision')
                           and e.get('code_sha256') == node.get('code_sha256')
                           and e.get('train_steps') == node.get('train_steps')
                           for e in node.get('evaluations', [])):
                    continue
        sources.append({'report_ref': ref, 'report': value})
    return sources


def publish_search_history(run, audit, state=None):
    run, audit = Path(run), Path(audit)
    target = run / HISTORY_DIRECTORY
    target.mkdir(exist_ok=True)
    nodes = {n['node_id']: n for n in (state or {}).get('nodes', [])}
    indexed = {n['node_id']: n for n in read_json(audit / 'node_index.json', {}).get('nodes', [])}
    failures = compact_failures(scientific_projection(read_json(audit/'failure.json', [])))
    comparisons = compact_comparisons(scientific_projection(read_json(audit/'comparisons.json')), nodes)
    for name in ('meta.json', 'node_index.json', 'comparisons.json', 'failure.json', 'scientific_capabilities.json'):
        value = scientific_projection(read_json(audit / name))
        if name == 'meta.json':
            value = compact_meta(value)
            if nodes and 'methods' in value:
                value['methods'] = direction_cards(value['methods'], nodes, comparisons)
                value['direction_note'] = DIRECTION_NOTE
            references = value.setdefault('references', {})
            if failures:references['failures'] = 'failure.json'
            else:references.pop('failures', None)
        if name == 'comparisons.json':
            value = comparisons
            for row in comparison_rows(value):
                for key, ref in row.get('evidence_refs', {}).items():
                    match = re.search(r'(?:^|/)evaluations/(eval-[\w-]+)/receipt.json$', ref)
                    if match:row['evidence_refs'][key] = 'evaluations/'+match[1]+('/curve.json' if key in {'before','after'} else '/receipt.json')
        if name == 'failure.json':
            if not failures:
                (target/name).unlink(missing_ok=True)
                continue
            value = failures
        if name == 'node_index.json' and 'nodes' in value:
            for node in value['nodes']:
                node.pop('code_sha256', None)
        if name == 'scientific_capabilities.json':
            value.pop('seeds', None)
            value.pop('time_limit', None)
            value.pop('formal', None)
            value['seed_policy'] = 'fixed canonical seeds in the frozen baseline; no seed changes'
            value['memory_roles']['experience_cards.jsonl'] = 'same-code scientific findings grouped by originating report; observations/scopes and specific limitations are verbatim, exact duplicates suppressed; n is the source report evidence size when unambiguous. Historical findings remain scoped to their original evidence, not promoted to later certification or automatically reconciled. Evidence refs and full methods remain in the referenced reports; ancestor lessons are not inherited.'
            value['memory_roles']['comparisons.json'] = 'config_only, steps_only, mixed_or_unknown contrasts; drill into existing curves and source diffs'
            if failures:
                value['memory_roles']['failure.json'] = 'unresolved technical failures only, not scientific negative results; full diagnostics and resolved repair history remain in referenced node details'
            else:
                value['memory_roles'].pop('failure.json', None)
        atomic_json(target / name, value)
    publish_packages(run, audit, target, state, scientific_projection)
    for path in (audit / 'source-diffs').glob('*.json'):
        destination = target / 'source-diffs' / path.name
        destination.parent.mkdir(exist_ok=True)
        atomic_json(destination, scientific_projection(read_json(path)))
    cards = []
    for p in sorted((target / 'nodes').glob('*/report.json')):
        report = read_json(p)
        report['intent'] = read_json(target/report['intent_ref'], {}) if report.get('intent_ref') else {}
        card = compact_card(report, nodes.get(report['node_id']), indexed.get(report['node_id']))
        sources = card_sources(target, audit, report, nodes.get(report['node_id']), card['assessment_refs'])
        # Keep the convenient latest report entry point, but never replace earlier
        # findings with the latest report's empty or narrower scientific content.
        if sources:
            raw = read_json(audit/'nodes'/f"node-{report['node_id']:04d}"/'report.json', {})
            card['science_report_ref'] = sources[0]['report_ref'] if raw.get('evidence_policy') else sources[-1]['report_ref']
        cards.append(decision_card(card, sources=sources))
    # Persist with the same atomic writer used elsewhere; JSONL is not model-written.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=target, delete=False) as handle:
        handle.write(''.join(canonical(v) + '\n' for v in cards))
        temporary = Path(handle.name)
    temporary.replace(target / 'experience_cards.jsonl')
    return target
