import copy
import json

from nanorsi.decision_display import compact_card, compact_comparisons, compact_meta, compact_failures, comparison_rows
from nanorsi.history import publish_node, publish_history, publish_assessment
from nanorsi.research_views import snapshot_history
from nanorsi.storage import read_json, digest
from tests.test_research_memory import node, state, science


def test_scoped_negative_lessons_and_limitations_are_never_truncated_or_rewritten():
    interpretation = science()
    interpretation['lessons'] = [{'observation': 'Measured loss rose by 0.01421.',
                                  'scope': 'This configuration only; not the whole family.'}]
    interpretation['limitations'] = ['Two edits changed jointly.', 'Only one seed was measured.']
    raw = {'node_id': 9, 'revision': 0, 'parent_ids': [5], 'operation': 'improve_direction',
           'intent': {'research_question': 'Does this improve?', 'preserve': ['full protocol'],
                      'evidence_basis': ['full original rationale']},
           'science': interpretation, 'experiment': {'train_steps': 3250, 'results': []}}
    saved = copy.deepcopy(raw); card = compact_card(raw)
    assert raw == saved
    assert card['science']['lessons'] == interpretation['lessons']
    assert card['science']['limitations'] == interpretation['limitations']
    assert 'evidence_basis' not in card['intent'] and 'preserve' not in card['intent']
    assert card['report_ref'] == 'nodes/node-0009/report.json'


def test_aggregated_counts_and_evidence_uncertainty_remain_available():
    meta = {'global': {'repair_attempts': 2, 'alignment_counts': {'partial': 1}, 'note': 'repeated'},
            'methods': {'f': {'node_ids': [2, 3], 'record_hits': 1, 'note': 'repeated'}},
            'operations': {'improve_direction': {'candidate_count': 4, 'note': 'repeated', 'unit': 'code_candidates'}},
            'screen_to_eight_offsets': {'f': {'paired_configurations': 2, 'mean_offset': -0.00045}},
            'offset_note': 'Selected samples, not pass probability.', 'observed_frontiers_by_n': {}}
    result = compact_meta(meta)
    assert result['global']['repair_attempts'] == 2
    assert 'alignment_counts' not in result['global']
    assert result['methods']['f']['record_hits'] == 1
    assert result['operations']['improve_direction']['candidate_count'] == 4
    assert result['screen_to_eight_offsets'] == meta['screen_to_eight_offsets']
    assert result['offset_note'] == meta['offset_note']


def test_later_eight_seed_result_is_not_conflated_with_initial_interpretation():
    initial = {'evaluation_id': 'screen', 'n': 1, 'revision': 0, 'train_steps': 3250,
               'code_sha256': 'sha', 'completed': True, 'protocol_valid': True,
               'seeds': [12648430], 'loss_mean': 3.27759}
    full = initial | {'evaluation_id': 'full', 'n': 8, 'seeds': list(range(12648430, 12648438)),
                      'loss_mean': 3.277075, 'passes_record_bar': True}
    raw = {'node_id': 5, 'revision': 0, 'science': science(),
           'experiment': {'code_sha256': 'sha', 'train_steps': 3250, 'results': [initial]}}
    card = compact_card(raw, {'revision': 0, 'code_sha256': 'sha', 'train_steps': 3250,
                              'evaluations': [initial, full]}, {'assessments': ['evaluations/full/report.json']})
    assert card['science_evaluation_ids'] == ['screen']
    assert card['experiment']['results'][1]['loss_mean'] == 3.277075
    assert card['assessment_refs'] == ['evaluations/full/report.json']


def test_compact_contrast_keeps_delta_and_caveats_and_never_creates_missing_n_gain(tmp_path):
    value = {'delta_convention': 'after minus before', 'comparisons': [
        {'before_node': 5, 'after_node': 9, 'n': 1, 'relationships': ['parent'],
         'measurement_status': 'complete_matched_evidence_size',
         'before': {'train_steps': 3250, 'loss_mean': 3.27759, 'evidence_ref': 'a/receipt.json'},
         'after': {'train_steps': 3250, 'loss_mean': 3.2918, 'evidence_ref': 'b/receipt.json'},
         'delta': {'train_steps': 0, 'loss_mean': 0.01421},
         'comparability': {'same_train_steps': True, 'same_seeds': True, 'causal_mechanism_effect_established': False},
         'source_change': {'source_diff_ref': 'source-diffs/5-9.json', 'same_ast_except_train_steps': False},
         'paired_seed_deltas': [{'seed': 12648430, 'loss_delta': 0.01421}], 'paired_delta_std_descriptive': None},
        {'before_node': 5, 'after_node': 9, 'n': 8, 'measurement_status': 'missing_same_n_control',
         'before': {'train_steps': 3250, 'loss_mean': 3.277075}, 'after': None, 'source_change': {}}]}
    a, b = node(tmp_path, 5, 3250, loss=3.27759), node(tmp_path, 9, 3250, loss=3.2918)
    value['comparisons'][0]['before']['evaluation_id'] = a['evaluations'][0]['evaluation_id']
    value['comparisons'][0]['after']['evaluation_id'] = b['evaluations'][0]['evaluation_id']
    display = compact_comparisons(value, {5:a, 9:b})
    result = list(comparison_rows(display))
    assert result[0]['delta'] == value['comparisons'][0]['delta']
    assert 'not causality' in display['interpretation']
    assert result[0]['evidence_refs']['code_diff'] == 'source-diffs/5-9.json'
    assert len(result) == 1 and 'paired_delta_std' not in result[0]


def test_top_display_changes_leave_existing_lower_evidence_identical_and_refs_resolve(tmp_path):
    a, b = node(tmp_path, 0, n=8), node(tmp_path, 1, 3250, loss=3.277, n=8)
    s = state([a, b]); publish_node(tmp_path, a, science()); publish_node(tmp_path, b, science())
    # brain_requested evaluations have their own published assessment package.
    publish_assessment(tmp_path, a, a['evaluations'][0], science())
    publish_assessment(tmp_path, b, b['evaluations'][0], science())
    history = publish_history(tmp_path, s, {})
    before = {str(p.relative_to(history)): digest(p) for group in ('nodes', 'evaluations', 'source-diffs')
              for p in (history/group).rglob('*') if p.is_file()}
    publish_history(tmp_path, s, {})
    assert all(digest(history/name) == sha for name, sha in before.items())
    snap, _ = snapshot_history(tmp_path, history, tmp_path/'owner', 'filtered')
    for card in map(json.loads, (snap/'experience_cards.jsonl').read_text().splitlines()):
        assert (snap/card['report_ref']).is_file()
    for row in comparison_rows(read_json(snap/'comparisons.json')):
        assert all((snap/ref).is_file() for ref in row['evidence_refs'].values())
    assert not (history/'comparison-details').exists() and not (history/'meta-details').exists()


def test_technical_failure_keeps_resolution_and_references_full_evidence():
    value = {'node_id': 3, 'revision': 0, 'stage': 'design', 'error': 'missing proposal.json\nfull context',
             'resolved_by_later_full_training': True, 'details': 'nodes/node-0003/details/'}
    assert compact_failures([value]) == []
    result = compact_failures([value | {'resolved_by_later_full_training':False}])[0]
    assert result['error'] == 'missing proposal.json'
    assert 'resolved_by_later_full_training' not in result and 'scope' not in result
    assert result['evidence_ref'] == 'nodes/node-0003/details/evidence.json'
