"""Deterministic research comparisons and aggregates; never model-written cards."""
from __future__ import annotations

import ast
import difflib
import hashlib
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from nanorsi.protocol import RECORD_BAR, SEEDS, require_eight_seed_screen
from nanorsi.storage import atomic_json, digest


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def family(node):
    return (node.get('method_families') or ['unclassified'])[0]


def current_evaluations(node):
    return [e for e in node.get('evaluations', [])
            if e.get('revision') == node.get('revision')
            and e.get('code_sha256') == node.get('code_sha256')
            and e.get('train_steps') == node.get('train_steps')]


def complete(e):
    n = e.get('n')
    return (e.get('completed') is True and e.get('protocol_valid') is True
            and type(n) is int and 1 <= n <= 8 and e.get('seeds') == list(SEEDS[:n])
            and finite(e.get('loss_mean')))


def by_n(node):
    return {e['n']: e for e in current_evaluations(node) if complete(e)}


def verification_state(node, nodes, cumulative=False, independent=False):
    if independent:
        from nanorsi.evaluation_policy import cost_summary, existing_set, require_requestable
        prior = existing_set(nodes, node, 8)
        screen = by_n(node).get(1)
        source_ok = node.get('protocol_valid') is True and node['status'] in {'baseline', 'complete'}
        blocked = False
        try:
            require_requestable(nodes, node, 8)
        except ValueError:
            blocked = True
        return {'single_seed_below_bar': bool(screen and screen['loss_mean'] < RECORD_BAR),
                'single_seed_is_admission_gate': False, 'complete_eight_seed_exists': prior is not None,
                'can_request_eight_seed': source_ok and node['node_id'] != 0 and not blocked and not prior,
                'reason': ('baseline_single_seed_reference_only' if node['node_id'] == 0 else
                           'failed_or_unfinished_attempt_requires_diagnosis' if blocked else
                           'complete_eight_seed_already_exists' if prior else
                           'brain_may_request_separate_complete_set'),
                'evaluation_cost': cost_summary(nodes, node),
                'existing_eight_evaluation_id': prior[1]['evaluation_id'] if prior else None}
    if cumulative:
        from nanorsi.cumulative import cost_summary, matching
        events=[e for other in matching(nodes,node) for e in current_evaluations(other) if complete(e)]
        screen=next((e for e in reversed(events) if e['n']==1),None)
        prior=next((e for e in events if e['n']==8),None)
        blocked=any(e.get('evaluation_protocol')=='cumulative-canonical-seeds-v1'
                    and e.get('status') in {'failed','cancelled','running','pending'}
                    for other in matching(nodes,node) for e in current_evaluations(other))
        source_ok=node.get('protocol_valid') is True and node['status'] in {'baseline','complete'}
        return {'single_seed_below_bar': bool(screen and screen['loss_mean']<RECORD_BAR),
                'single_seed_is_admission_gate': False, 'complete_eight_seed_exists': prior is not None,
                'can_request_eight_seed': source_ok and node['node_id']!=0 and not blocked,
                'reason': ('failed_or_unfinished_attempt_requires_diagnosis' if blocked else
                           'reuse_existing_evidence' if prior else 'brain_may_extend_fixed_seed_prefix'),
                'incremental_evaluation': cost_summary(nodes,node),
                'existing_eight_evaluation_id':prior['evaluation_id'] if prior else None}
    try:
        screen = require_eight_seed_screen(node)
        below = True
    except ValueError:
        screen, below = None, False
    prior = next((e for other in nodes for e in other.get('evaluations', [])
                  if complete(e) and e['n'] == 8 and e.get('code_sha256') == node.get('code_sha256')), None)
    source_ok = node.get('protocol_valid') is True and node['status'] in {'baseline', 'complete'}
    baseline = node['node_id'] == 0
    reason = ('baseline_single_seed_calibration_only' if baseline else
              'complete_eight_seed_already_exists' if prior else
              'source_not_complete_protocol_valid' if not source_ok else
              'latest_same_code_single_seed_not_strictly_below_bar' if not below else
              'brain_may_consider_not_automatic')
    return {'single_seed_below_bar': below, 'complete_eight_seed_exists': prior is not None,
            'can_request_eight_seed': not baseline and below and source_ok and prior is None,
            'reason': reason, 'screen_evaluation_id': screen.get('evaluation_id') if screen else None,
            'existing_eight_evaluation_id': prior.get('evaluation_id') if prior else None}


def node_index(run, state):
    run = Path(run)
    return {'schema_version': 1, 'scope': 'navigation and factual state, not experience cards', 'nodes': [
        {'node_id': n['node_id'], 'revision': n.get('revision'), 'parent_ids': n.get('parent_ids', []),
         'operation': n.get('operation'), 'status': n['status'], 'method_family': family(n),
         'source_eligible': n.get('protocol_valid') is True and n['status'] in {'baseline', 'complete'},
         'train_steps': n.get('train_steps'), 'code_sha256': n.get('code_sha256'),
         'report': f"nodes/node-{n['node_id']:04d}/report.json" if (run / 'history/nodes' / f"node-{n['node_id']:04d}/report.json").is_file() else None,
         'assessments': [f"evaluations/{e['evaluation_id']}/report.json" for e in n.get('evaluations', [])
                         if (run / 'history/evaluations' / e['evaluation_id'] / 'report.json').is_file()],
         'evaluations': [{k: e.get(k) for k in ('evaluation_id', 'revision', 'n', 'status', 'completed', 'train_steps', 'loss_mean')}
                         for e in n.get('evaluations', [])],
         'verification': {**verification_state(n, state['nodes'], state.get('evaluation_protocol')=='cumulative-canonical-seeds-v1',
                                               state.get('evaluation_protocol')=='independent-canonical-seed-sets-v1'),
                          'can_reduce_current_record': type(n.get('train_steps')) is int and n['train_steps'] < state['record']['train_steps']}}
        for n in state['nodes']]}


def source_text(run, node):
    if not node.get('code_path') or not node.get('code_sha256'):
        return None
    root = Path(run).resolve()
    path = (root / node['code_path']).resolve()
    if not path.is_relative_to(root) or not path.is_file() or digest(path) != node['code_sha256']:
        raise RuntimeError('comparison source identity changed or escaped run')
    return path.read_text()


def budget_independent_ast(text):
    """Identity of configuration syntax except the literal budget, NOT semantic proof."""
    if text is None:
        return None
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    class RemoveSteps(ast.NodeTransformer):
        def visit_Assign(self, node):
            if any(isinstance(t, ast.Name) and t.id == 'train_steps' for t in node.targets):
                node.value = ast.Constant(value=0)
            return self.generic_visit(node)
    return hashlib.sha256(ast.dump(RemoveSteps().visit(tree), include_attributes=False).encode()).hexdigest()


def changes(run, a, b, texts):
    before, after = texts[a['node_id']], texts[b['node_id']]
    if before is None or after is None:
        return {'available': False, 'reason': 'source_not_submitted'}
    left, right = before.splitlines(), after.splitlines()
    hunks = []
    for op, i, j, k, l in difflib.SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if op != 'equal':
            hunks.append({'operation': op, 'before_start_line': i + 1, 'before_end_exclusive': j + 1,
                          'after_start_line': k + 1, 'after_end_exclusive': l + 1,
                          'before': left[i:j], 'after': right[k:l]})
    name = f"node-{a['node_id']:04d}-r{a.get('revision', 0)}--node-{b['node_id']:04d}-r{b.get('revision', 0)}.json"
    atomic_json(Path(run) / 'history/source-diffs' / name,
                {'before_sha256': a.get('code_sha256'), 'after_sha256': b.get('code_sha256'), 'hunks': hunks,
                 'scope': 'derived source evidence, not a candidate patch submission or mechanism interpretation'})
    fingerprint = budget_independent_ast(before)
    return {'available': True, 'hunk_count': len(hunks), 'source_diff_ref': 'source-diffs/' + name,
            'same_ast_except_train_steps': fingerprint is not None and fingerprint == budget_independent_ast(after),
            'mechanism_interpretation': 'consult node cards; AST equality is not runtime equivalence'}


def endpoint(node, event):
    base = ('evaluations/' + event['evaluation_id'] + '/details' if event.get('kind') == 'brain_requested'
            else f"nodes/node-{node['node_id']:04d}/details")
    return {'node_id': node['node_id'], 'revision': event.get('revision'), 'code_sha256': event.get('code_sha256'),
            'evaluation_id': event.get('evaluation_id'), 'train_steps': event.get('train_steps'),
            'n': event.get('n'), 'seeds': event.get('seeds'), 'loss_mean': event.get('loss_mean'),
            'evidence_ref': base + '/evaluations/' + event['evaluation_id'] + '/receipt.json',
            'raw_log_path_relative_to_run': event.get('log_path')}


def single_literal_signatures(text):
    """Indexed syntactic controls differing in one literal, not semantic ablations.

    Budget is matched separately. Mask only numeric/bool literals, never strings,
    names or arbitrary subtrees; broad mechanism rewrites are not close controls.
    """
    if text is None:
        return []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    budget_values = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'train_steps' for t in n.targets)}
    result = []
    for literal in ast.walk(tree):
        if (not isinstance(literal, ast.Constant) or id(literal) in budget_values
                or type(literal.value) not in (int, float, bool)):
            continue
        original = literal.value
        literal.value = '__comparison_literal_hole__'
        signature = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
        literal.value = original
        result.append((signature, (type(original).__name__, repr(original))))
    return result


def add_cross_branch_controls(nodes, texts, links, limit=2):
    """At most two latest matched one-literal controls per candidate, loss-blind.

    Index by budget, evidence size and masked AST, rather than all node pairs.
    Existing lineage links stay untouched; exact configuration repeats are excluded.
    Selection uses evaluation completion order and never measured loss or rank.
    """
    index = defaultdict(list)
    ordered = sorted((n for n in nodes if by_n(n) and n.get('protocol_valid') is True),
                     key=lambda n: (min(e.get('finished_at', '') for e in by_n(n).values()), n['node_id']))
    for node in ordered:
        bid = node['node_id']; evidence = by_n(node)
        signatures = single_literal_signatures(texts[bid])
        candidates = {}
        for size, event in evidence.items():
            for signature, value in signatures:
                key = (event['train_steps'], size, tuple(event['seeds']), signature)
                for other, old_value, finished in reversed(index[key]):
                    aid = other['node_id']
                    if (old_value != value and (aid, bid) not in links
                            and finished <= event.get('finished_at', '')
                            and aid != bid):
                        candidates[aid] = max(candidates.get(aid, ('', aid)), (finished, aid))
                        break
        for aid in sorted(candidates, key=lambda i: candidates[i], reverse=True)[:limit]:
            links[aid, bid].add('matched_budget_single_literal_control')
        for size, event in evidence.items():
            for signature, value in signatures:
                key = (event['train_steps'], size, tuple(event['seeds']), signature)
                index[key].append((node, value, event.get('finished_at', '')))


def build_comparisons(run, state):
    nodes = state['nodes']; ids = {n['node_id']: n for n in nodes}
    texts = {n['node_id']: source_text(run, n) for n in nodes}
    links = defaultdict(set)
    for b in nodes:
        if b['node_id']:
            for parent in b.get('parent_ids', []):
                links[parent, b['node_id']].add('parent')
            links[0, b['node_id']].add('baseline')
    # Consecutive budget probes of identical configuration syntax, not arbitrary all-pairs.
    last = {}
    for b in nodes:
        fingerprint = budget_independent_ast(texts[b['node_id']])
        if fingerprint and b.get('protocol_valid'):
            if fingerprint in last and ids[last[fingerprint]].get('train_steps') != b.get('train_steps'):
                links[last[fingerprint], b['node_id']].add('same_configuration_budget_probe')
            last[fingerprint] = b['node_id']
    add_cross_branch_controls(nodes, texts, links)
    rows = []
    for (aid, bid), roles in sorted(links.items()):
        a, b = ids[aid], ids[bid]; ae, be = by_n(a), by_n(b)
        source_change = changes(run, a, b, texts)
        if not ae or not be:
            rows.append({'before_node': aid, 'after_node': bid, 'relationships': sorted(roles),
                         'source_change': source_change, 'measurement_status': 'missing_complete_current_code_evidence'})
            continue
        for n in sorted(set(ae) | set(be)):
            x, y = ae.get(n), be.get(n)
            if x and y and x.get('measurement_refs') and y.get('measurement_refs'):
                left={(r['evaluation_id'],r['seed']) for r in x['measurement_refs']}
                right={(r['evaluation_id'],r['seed']) for r in y['measurement_refs']}
                if left & right:
                    continue  # Shared measurements are not an independent comparison edge.
            if x is None or y is None:
                rows.append({'before_node': aid, 'after_node': bid, 'relationships': sorted(roles), 'n': n,
                             'measurement_status': 'missing_same_n_control', 'source_change': source_change,
                             'before': endpoint(a, x) if x else None, 'after': endpoint(b, y) if y else None})
                continue
            paired = {t['seed']: t['loss'] for t in x.get('trials', []) if finite(t.get('loss'))}
            deltas = [{'seed': t['seed'], 'loss_delta': t['loss'] - paired[t['seed']]}
                      for t in y.get('trials', []) if t.get('seed') in paired and finite(t.get('loss'))]
            same_steps = x['train_steps'] == y['train_steps']
            rows.append({'before_node': aid, 'after_node': bid, 'relationships': sorted(roles), 'n': n,
                         'measurement_status': 'complete_matched_evidence_size', 'before': endpoint(a, x), 'after': endpoint(b, y),
                         'source_change': source_change,
                         'comparability': {'same_train_steps': same_steps, 'same_seeds': x['seeds'] == y['seeds'],
                                           'protocol_basis': 'both receipts valid under this run frozen protocol',
                                           'causal_mechanism_effect_established': False,
                                           'note': 'Changing train_steps also changes budget-relative schedule anchors; equal loss/step labels do not prove mechanism causality.'},
                         'delta': {'train_steps': y['train_steps'] - x['train_steps'], 'loss_mean': y['loss_mean'] - x['loss_mean']},
                         'paired_seed_deltas': deltas,
                         'paired_delta_std_descriptive': statistics.stdev(d['loss_delta'] for d in deltas) if len(deltas) > 1 else None})
    return {'schema_version': 1, 'scope': 'deterministic contrasts; no scalar gain, ranking, probability or model interpretation',
            'delta_convention': 'after minus before; fewer steps and lower loss are separate dimensions', 'comparisons': rows}


def aggregate(nodes, records):
    candidates = [n for n in nodes if n['node_id'] != 0]
    evaluations = [e for n in candidates for e in n.get('evaluations', [])]
    full = [e for e in evaluations if complete(e) and e['n'] == 8 and not e.get('measurement_reuse_only')]
    record_ids = {r['evaluation_id'] for r in records}
    repairs = [f for n in candidates for f in n.get('repair_history', [])]
    measurements={(r['evaluation_id'],r['seed']) for e in evaluations for r in e.get('measurement_refs',[])}
    return {'candidate_count': len(candidates), 'unique_seed_measurements':len(measurements),
            'status_counts': dict(Counter(n['status'] for n in candidates)),
            'alignment_counts': dict(Counter(n.get('plan_alignment', 'unknown') for n in candidates)),
            'implementation_judgment_counts': {'true': sum(n.get('implementation_executed') is True for n in candidates),
                                               'false': sum(n.get('implementation_executed') is False for n in candidates),
                                               'unknown': sum(n.get('implementation_executed') is None for n in candidates)},
            'repair_attempts': len(repairs), 'delivery_continuations': sum(len(n.get('delivery_history', [])) for n in candidates),
            'technical_failure_nodes': sum(bool(n.get('repair_history') or n.get('failure')) for n in candidates),
            'recovered_nodes': sum(bool(n.get('repair_history')) and n['status'] == 'complete' for n in candidates),
            'evaluation_status_counts': dict(Counter(e.get('status', 'unknown') for e in evaluations)),
            'completed_evaluations_by_n': dict(Counter(e['n'] for e in evaluations if complete(e))),
            'complete_eight_seed_sets': len(full), 'record_hits': sum(e.get('evaluation_id') in record_ids for e in full),
            'eight_seed_nonpasses': sum(e['loss_mean'] >= RECORD_BAR for e in full),
            'note': 'Counts describe selected experiments; no operation quota or inferred method failure.'}


def runtime_summary(run, state):
    run = Path(run); active = 0.0; start = None; records = []
    if (run / 'events.jsonl').is_file():
        import json
        for line in (run / 'events.jsonl').read_text().splitlines():
            try:
                row = json.loads(line); at = datetime.fromisoformat(row['at'])
            except (ValueError, KeyError):
                continue
            if row['event'] == 'search_started':
                start = at
            elif row['event'] in {'search_stopped', 'search_paused'} and start:
                active += max(0, (at - start).total_seconds()); start = None
            elif row['event'] == 'record_certified':
                records.append({'node_id': row['node_id'], 'train_steps': row['train_steps'], 'loss_mean': row['loss_mean'],
                                'at': row['at'], 'active_seconds': active + (max(0, (at - start).total_seconds()) if start else 0)})
    if start and state.get('updated_at'):
        active += max(0, (datetime.fromisoformat(state['updated_at']) - start).total_seconds())
    phases = defaultdict(float)
    # Subtract recorded inactive intervals when computing elapsed search time.
    exclusions = state.get('excluded_runtime_intervals', [])
    def excluded_until(end):
        cutoff = datetime.fromisoformat(end)
        return sum(max(0, (min(cutoff, datetime.fromisoformat(x['end'])) - datetime.fromisoformat(x['start'])).total_seconds()) for x in exclusions)
    if exclusions and state.get('updated_at'):
        active = max(0, active - excluded_until(state['updated_at']))
    for record in records:
        record['active_seconds'] = max(0, record['active_seconds'] - excluded_until(record['at']))
    import json
    paths = list((run / 'planning').glob('round-*/cc/stage-*/receipt.json')) + list((run / 'nodes').glob('node-*/cc/stage-*/receipt.json'))
    for p in paths:
        v = json.loads(p.read_text()); seconds = v.get('wall_seconds')
        if finite(seconds):
            phases[v['phase']] += seconds
    training = defaultdict(float)
    for node in state['nodes']:
        for e in node.get('evaluations', []):
            secs = e.get('wall_seconds')
            if not finite(secs) and e.get('started_at') and e.get('finished_at'):
                secs = max(0, (datetime.fromisoformat(e['finished_at']) - datetime.fromisoformat(e['started_at'])).total_seconds())
            if finite(secs):
                training[str(e.get('n'))] += secs
    return {'active_search_seconds': active, 'cc_phase_seconds': dict(phases), 'evaluation_wall_seconds_by_n': dict(training),
            'note': 'Active intervals exclude pauses; phase totals describe work and must not be added as a new wall clock.'}, records


def build_meta(run, state, usage, index, comparisons):
    from nanorsi.cumulative import cost_summary
    if state.get('evaluation_protocol') == 'independent-canonical-seed-sets-v1':
        from nanorsi.evaluation_policy import cost_summary
    nodes = state['nodes']; candidates = [n for n in nodes if n['node_id']]
    records = state.get('record_events', [])
    groups = defaultdict(list); ops = defaultdict(list)
    for node in nodes:
        groups[family(node)].append(node)
        if node['node_id']:
            ops[node['operation']].append(node)
    frontier = {}
    for n in range(1, 9):
        points = [(node, e) for node in nodes for e in by_n(node).values() if e['n'] == n]
        edge = [(node, e) for node, e in points if not any(
            q['train_steps'] <= e['train_steps'] and q['loss_mean'] <= e['loss_mean']
            and (q['train_steps'] < e['train_steps'] or q['loss_mean'] < e['loss_mean']) for _, q in points)]
        if points:
            frontier[str(n)] = [endpoint(node, e) for node, e in edge]
    calibration = defaultdict(list)
    for node in nodes:
        es = by_n(node)
        if 1 in es and 8 in es:
            calibration[family(node)].append(es[8]['loss_mean'] - es[1]['loss_mean'])
    observed = [r for r in comparisons['comparisons'] if r.get('comparability', {}).get('same_train_steps')]
    recent = candidates[-8:]; since = 0
    hit_nodes = {r['node_id'] for r in records}
    for node in reversed(candidates):
        if node['node_id'] in hit_nodes:
            break
        if node['status'] in {'complete', 'failed'}:
            since += 1
    runtime, timeline = runtime_summary(run, state)
    explicit = [e for node in nodes for e in node.get('evaluations', []) if e.get('kind') == 'brain_requested']
    operation_views = {op: {**aggregate(members, records),
                            'unit': 'code_candidates; evidence counts include later assessments attached to those sources'}
                       for op, members in sorted(ops.items())}
    operation_views['evaluate_existing'] = {'unit': 'evaluation_sets_without_new_code', 'requests': len(explicit),
                                            'status_counts': dict(Counter(e.get('status', 'unknown') for e in explicit)),
                                            'requests_by_n': dict(Counter(e.get('n') for e in explicit)),
                                            'completed_by_n': dict(Counter(e['n'] for e in explicit if complete(e)))}
    return {'schema_version': 2, 'scope': 'cross-experiment factual aggregates, NOT experience cards or a routing score',
            'evaluation_protocol': state.get('evaluation_protocol','independent-complete-sets'),
            'evaluation_cost': cost_summary(nodes),
            'objective': 'fewest train_steps with complete fixed n=8 mean strictly <3.27859',
            'run_state': {'status': state.get('status', 'unknown'), 'phase': state.get('phase'), 'round': state['round'],
                          'pending_nodes': [n['node_id'] for n in candidates if n['status'] not in {'complete', 'failed'}]},
            'current_record': state['record'], 'record_timeline': timeline,
            'references': {'node_index': 'node_index.json', 'comparisons': 'comparisons.json', 'cards': 'experience_cards.jsonl',
                           'failures': 'failure.json', 'policy': 'scientific_capabilities.json'},
            'global': aggregate(nodes, records),
            'methods': {f: {'node_ids': [n['node_id'] for n in members], **aggregate(members, records)} for f, members in sorted(groups.items())},
            'operations': operation_views,
            'observed_frontiers_by_n': frontier,
            'frontier_note': 'Observed non-dominated points, separated by evidence size. No noise-adjusted superiority, family-best selection or eligibility implied.',
            'verification_candidates': [v['node_id'] for v in index['nodes'] if v['verification']['can_request_eight_seed']],
            'record_contender_verification_candidates': [v['node_id'] for v in index['nodes']
                                                        if v['verification']['can_request_eight_seed'] and v['verification']['can_reduce_current_record']],
            'screen_to_eight_offsets': {f: {'paired_configurations': len(vals), 'mean_offset': statistics.mean(vals),
                                           'median_offset': statistics.median(vals), 'min_offset': min(vals), 'max_offset': max(vals)}
                                       for f, vals in sorted(calibration.items())},
            'offset_note': ('Cumulative mean includes the original first seed; these are overlapping samples, not independent replications or a universal correction.' if state.get('evaluation_protocol')=='cumulative-canonical-seeds-v1' else 'Full mean minus separate screen, same code/budget. Selected samples include seed noise and run nondeterminism; not a universal correction or pass probability.'),
            'comparison_summary': {'same_budget_matched_n_contrasts': len(observed),
                                   'observed_lower_loss': sum(r['delta']['loss_mean'] < 0 for r in observed),
                                   'observed_equal_loss': sum(r['delta']['loss_mean'] == 0 for r in observed),
                                   'observed_higher_loss': sum(r['delta']['loss_mean'] > 0 for r in observed),
                                   'missing_same_n_controls': sum(r.get('measurement_status') == 'missing_same_n_control' for r in comparisons['comparisons']),
                                   'note': 'Contrasts can share nodes/seeds and are not independent successes or causal gains.'},
            'recent_window': {'node_ids': [n['node_id'] for n in recent], 'method_counts': dict(Counter(family(n) for n in recent)),
                              'operation_counts': dict(Counter(n['operation'] for n in recent)),
                              'completed_candidates_since_last_record': since},
            'resources': {**runtime, 'tokens_by_role': {role: {k: v.get(k) for k in ('input_tokens', 'output_tokens', 'cache_read_input_tokens')}
                                                       for role, v in usage.get('by_role', {}).items()},
                          'total_output_tokens': usage.get('output_tokens'), 'ledger_path_relative_to_run': 'usage.jsonl', 'hard_budget': None}}
