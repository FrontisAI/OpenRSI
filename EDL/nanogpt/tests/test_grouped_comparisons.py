import copy

from nanorsi.decision_display import COMPARISON_GROUPS, compact_comparisons, comparison_rows
from nanorsi.protocol import SEEDS


def contrast(i, steps=(3250, 3250), same=False, available=True, n=1, status='complete_matched_evidence_size'):
    return {'before_node': 0, 'after_node': i, 'relationships': ['parent'], 'n': n,
            'measurement_status': status,
            'before': {'evaluation_id': f'b{i}', 'train_steps': steps[0],
                       'loss_mean': 3.27759, 'evidence_ref': f'evaluations/b{i}/curve.json'},
            'after': {'evaluation_id': f'a{i}', 'train_steps': steps[1],
                      'loss_mean': 3.278, 'evidence_ref': f'evaluations/a{i}/curve.json'},
            'delta': {'train_steps': steps[1] - steps[0], 'loss_mean': 0.00041},
            'comparability': {'same_train_steps': steps[0] == steps[1], 'same_seeds': True,
                              'causal_mechanism_effect_established': False},
            'paired_delta_std_descriptive': None, 'paired_seed_deltas': [{'loss_delta': 0.00041}],
            'source_change': {'available': available, 'same_ast_except_train_steps': same,
                              'source_diff_ref': f'source-diffs/0-{i}.json'}}


def project(rows, dates=None, nodes=None):
    nodes = copy.deepcopy(nodes or {})
    for row in rows:
        for side in ('before', 'after'):
            endpoint = row.get(side)
            if not endpoint:
                continue
            i = row[side + '_node']
            candidate = nodes.setdefault(i, {})
            for key, value in dict(revision=0, code_sha256=f'code-{i}',
                                   train_steps=endpoint['train_steps'], protocol_valid=True).items():
                candidate.setdefault(key, value)
            event = dict(endpoint, n=row['n'], revision=0, code_sha256=f'code-{i}',
                         completed=True, protocol_valid=True, seeds=list(SEEDS[:row['n']]),
                         trials=[{'seed':s, 'loss':endpoint['loss_mean']} for s in SEEDS[:row['n']]],
                         finished_at=(dates or {}).get(endpoint['evaluation_id']))
            candidate.setdefault('evaluations', []).append(event)
    original = {'delta_convention': 'after minus before', 'comparisons': rows}
    saved = copy.deepcopy(original)
    result = compact_comparisons(original, nodes)
    assert original == saved
    return result


def test_three_groups_are_mutually_exclusive_and_keep_only_compact_scientific_fields():
    rows = [contrast(1), contrast(2, (3250, 3225), same=True),
            contrast(3, (3250, 3225)), contrast(4, same=True), contrast(5, available=False),
            contrast(6, same=None), contrast(7)]
    rows[4]['source_change']['reason'] = 'source unavailable'
    result = project(rows, nodes={7: {'protocol_valid': False}})
    assert result['schema_version'] == 4 and 'comparisons' not in result
    assert [r['after_node'] for r in result['config_only']] == [1]
    assert [r['after_node'] for r in result['steps_only']] == [2]
    assert [r['after_node'] for r in result['mixed_or_unknown']] == [3, 4, 5, 6]
    compact = {r['after_node']: r for r in comparison_rows(result)}
    assert len(compact) == len(rows)-1
    for original in rows[:-1]:
        row = compact[original['after_node']]
        assert row == {
            'before_node': original['before_node'], 'after_node': original['after_node'],
            'n': original['n'],
            'train_steps': {k: original[k]['train_steps'] for k in ('before', 'after')},
            'loss_mean': {k: original[k]['loss_mean'] for k in ('before', 'after')},
            'delta': original['delta'],
            'evidence_refs': {'before': original['before']['evidence_ref'],
                              'after': original['after']['evidence_ref'],
                              'code_diff': original['source_change']['source_diff_ref']}}
        assert not {'reason', 'change_type', 'finished_at', 'comparison_finished_at'} & row.keys()


def test_groups_sort_by_later_endpoint_completion_not_node_order_or_child_only():
    rows = [contrast(1), contrast(2), contrast(3), contrast(4)]
    result = project(rows, {
        'b1': '2026-10-12T14:00:00Z', 'a1': '2026-10-12T10:00:00Z',
        'b2': '2026-10-12T09:00:00Z', 'a2': '2026-10-12T12:00:00Z',
        'b3': '2026-10-12T10:00:00Z', 'a3': '2026-10-12T13:00:00Z',
        'b4': '2026-10-12T10:00:00Z', 'a4': '2026-10-12T13:00:00Z'})
    assert [r['after_node'] for r in result['config_only']] == [2, 3, 4, 1]


def test_missing_matches_are_hidden_and_undated_complete_evidence_sorts_last():
    rows = [contrast(1), contrast(2, status='missing_same_n_control'), contrast(3), contrast(4)]
    rows[1]['after'] = None
    rows[1].pop('delta'); rows[1].pop('comparability')
    result = project(rows, {'b1': 'bad date', 'a1': 42,
                           'b2': '2026-10-12T07:00:00Z', 'a2': '2026-10-12T08:00:00Z',
                           'b3': '2026-10-12T10:00:00Z', 'a3': '2026-10-12T13:00:00Z'},
                     {2: {'train_steps': 3250}})
    assert [r['after_node'] for r in result['config_only']] == [3, 1, 4]


def test_completion_sorting_applies_independently_in_all_groups_and_legacy_reader_works():
    rows = [contrast(1), contrast(2, (3250, 3225), True), contrast(3, (3250, 3225)),
            contrast(4), contrast(5, (3250, 3225), True), contrast(6, (3250, 3225))]
    dates = {f'{side}{i}': f'2026-10-12T{20-i:02d}:00:00+00:00'
             for i in range(1, 7) for side in ('a', 'b')}
    result = project(rows, dates)
    assert [[r['after_node'] for r in result[g]] for g in COMPARISON_GROUPS] == [[4, 1], [5, 2], [6, 3]]
    assert list(comparison_rows({'comparisons': rows})) == rows
    assert len(list(comparison_rows(result))) == len(rows)
