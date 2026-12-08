import copy
import json
from pathlib import Path
import pytest
from nanorsi.protocol import SEEDS, validate_code
from nanorsi.storage import digest, read_json
from nanorsi.history import publish_history, publish_node
from nanorsi.research_index import build_comparisons, node_index, build_meta, runtime_summary
from nanorsi.research_views import snapshot_history, link
from nanorsi.search_materials import scientific_projection

BASELINE = Path(__file__).resolve().parents[1] / 'baseline/train_gpt_simple.py'

def node(run, i, steps=3290, parents=None, loss=3.277, n=1):
    directory = run / 'nodes' / f'node-{i:04d}'; directory.mkdir(parents=True)
    code = directory / 'train_gpt_simple.py'; code.write_text(BASELINE.read_text().replace('train_steps = 3290', 'train_steps = '+str(steps)))
    data = {'node_id': i, 'revision': 0, 'status': 'baseline' if i == 0 else 'complete', 'operation': 'baseline' if i == 0 else 'improve_direction',
            'parent_ids': parents if parents is not None else ([] if i == 0 else [0]), 'method_families': ['family'],
            'code_path': str(code.relative_to(run)), 'evaluations': [], **validate_code(code, BASELINE)}
    evaluation = {'evaluation_id': 'eval-'+str(i)+'-'+str(n), 'revision': 0, 'code_sha256': data['code_sha256'], 'train_steps': steps,
                  'n': n, 'kind': 'screen' if n == 1 else 'brain_requested', 'status': 'complete', 'completed': True, 'protocol_valid': True,
                  'seeds': list(SEEDS[:n]), 'loss_mean': loss, 'passes_record_bar': n == 8 and loss < 3.27859,
                  'was_record_at_completion': False, 'trials': [{'seed': s, 'loss': loss} for s in SEEDS[:n]]}
    data['evaluations'].append(evaluation)
    return data

def state(nodes):
    return {'nodes': nodes, 'status': 'stopped', 'phase': 'planning', 'round': 3, 'record': {'train_steps': 3290}, 'record_events': []}

def science():
    return {'method': {'family': 'family', 'summary': 'A node-specific interpretation.', 'tags': []},
            'implementation_executed': True, 'plan_alignment': 'matched', 'baseline_equivalent': False,
            'limitations': [], 'lessons': [], 'evidence': []}

def test_comparison_keeps_budget_loss_dimensions_and_actual_source_diff(tmp_path):
    a = node(tmp_path, 0, 3200, loss=3.27889, n=8)
    b = node(tmp_path, 1, 3215, loss=3.2783025, n=8)
    result = build_comparisons(tmp_path, state([a,b]))
    row = result['comparisons'][0]
    assert row['delta']['train_steps'] == 15
    assert row['delta']['loss_mean'] == pytest.approx(-0.0005875)
    assert row['comparability']['same_train_steps'] is False
    assert row['comparability']['causal_mechanism_effect_established'] is False
    assert row['source_change']['same_ast_except_train_steps'] is True
    diff = read_json(tmp_path / 'history' / row['source_change']['source_diff_ref'])
    assert '3215' in json.dumps(diff['hunks']) and diff['after_sha256'] == b['code_sha256']

def test_never_mix_single_seed_and_eight_mean_into_loss_gain(tmp_path):
    a = node(tmp_path, 0, 3200, n=1)
    b = node(tmp_path, 1, 3200, n=8)
    result = build_comparisons(tmp_path, state([a,b]))
    assert all(r['measurement_status'] == 'missing_same_n_control' and 'delta' not in r for r in result['comparisons'])

def test_paired_same_budget_differences_are_descriptive(tmp_path):
    a = node(tmp_path, 0, 3200, n=8)
    b = node(tmp_path, 1, 3200, loss=3.276, n=8)
    row = build_comparisons(tmp_path, state([a,b]))['comparisons'][0]
    assert row['comparability']['same_train_steps'] is True
    assert len(row['paired_seed_deltas']) == 8
    assert row['paired_delta_std_descriptive'] == 0

def test_node_index_includes_pending_and_closes_completed_eight_permission(tmp_path):
    a = node(tmp_path, 0)
    a['evaluations'].append(copy.deepcopy(a['evaluations'][0]) | {'n': 8, 'seeds': list(SEEDS), 'evaluation_id': 'full'})
    b = node(tmp_path, 1); b['status'] = 'screening'; b['evaluations'] = []
    index = node_index(tmp_path, state([a,b]))['nodes']
    assert index[0]['verification']['single_seed_below_bar'] is True
    assert index[0]['verification']['can_request_eight_seed'] is False
    assert index[1]['report'] is None and index[1]['status'] == 'screening'

def test_meta_is_aggregate_not_another_card_and_separates_evidence_sizes(tmp_path):
    a = node(tmp_path, 0, 3290, n=8)
    b = node(tmp_path, 1, 3200, loss=3.279, n=1)
    s = state([a,b]); comparisons = build_comparisons(tmp_path,s)
    meta = build_meta(tmp_path,s,{},node_index(tmp_path,s),comparisons)
    assert 'nodes' not in meta and 'lessons' not in meta and 'actual_method' not in json.dumps(meta)
    assert set(meta['observed_frontiers_by_n']) == {'1','8'}
    assert meta['global']['candidate_count'] == 1
    assert meta['resources']['hard_budget'] is None

def test_link_never_overwrites_user_file(tmp_path):
    (tmp_path/'mine').write_text('user material'); (tmp_path/'target').write_text('target')
    with pytest.raises(RuntimeError):link(tmp_path/'mine',tmp_path/'target')
    assert (tmp_path/'mine').read_text() == 'user material'

def test_exact_cards_preserved_and_future_input_snapshot_does_not_drift(tmp_path):
    a = node(tmp_path,0); s = state([a]); report = publish_node(tmp_path,a,science())
    history = publish_history(tmp_path,s,{})
    before = digest(history/'nodes/node-0000/report.json')
    snapshot, identity = snapshot_history(tmp_path,history,tmp_path/'owner','planning-0')
    frozen_meta = digest(snapshot/'meta.json')
    b = node(tmp_path,1,3200); s['nodes'].append(b); publish_node(tmp_path,b,science()); publish_history(tmp_path,s,{})
    assert digest(snapshot/'meta.json') == frozen_meta
    assert not (snapshot/'nodes/node-0001').exists()
    assert not (snapshot/'nodes/node-0000').is_symlink()
    projected = read_json(snapshot/'nodes/node-0000/report.json')
    assert projected['method']['family'] == report['science']['method']['family']
    assert projected['method']['summary'] == report['science']['method']['summary']
    assert 'intent_ref' not in projected  # No empty baseline intent lookup.
    for result, original in zip(projected['results'], report['experiment']['results']):
        for key in ('train_steps','n','loss_mean','completed','protocol_valid'):
            assert result[key] == original[key]
        assert 'code_sha256' not in result
        assert read_json(snapshot/result['receipt_ref'])['seeds'] == original['seeds']
    assert read_json(tmp_path/'history/nodes/node-0000/report.json') == report
    assert digest(history/'nodes/node-0000/report.json') == before
    card = json.loads((snapshot/'experience_cards.jsonl').read_text())
    assert 'key_lesson' not in card
    assert 'key_limitation' not in card
    assert 'findings' not in card
    assert read_json(snapshot/card['report_ref']).get('lessons', []) == report['science']['lessons']
    assert read_json(snapshot/card['report_ref']).get('limitations', []) == report['science']['limitations']
    assert read_json(snapshot/card['report_ref']) == projected
    assert read_json(tmp_path/'owner/materials/planning-0.json')['snapshot_id'] == identity

def test_actual_time_excludes_pauses_and_record_time_is_derived(tmp_path):
    events=[{'event':'search_started','at':'2026-10-10T00:00:00+00:00'},
            {'event':'search_paused','at':'2026-10-10T01:00:00+00:00'},
            {'event':'search_started','at':'2026-10-10T03:00:00+00:00'},
            {'event':'record_certified','at':'2026-10-10T04:00:00+00:00','node_id':1,'train_steps':3200,'loss_mean':3.277},
            {'event':'search_stopped','at':'2026-10-10T05:00:00+00:00'}]
    (tmp_path/'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    summary,records=runtime_summary(tmp_path,{'nodes':[]})
    assert summary['active_search_seconds'] == 10800 and records[0]['active_seconds'] == 7200
