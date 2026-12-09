import copy
import json

import pytest

from nanorsi.decision_display import comparison_rows
from nanorsi.history import publish_history, publish_node, publish_assessment
from nanorsi.protocol import SEEDS
from nanorsi.report_guard import binding, primary_evaluation, validate_binding
from nanorsi.research_views import create_runtime_layout, refresh_views, snapshot_history
from nanorsi.scientific_library import cpu_checks, technical_failure
from nanorsi.storage import atomic_json, digest, read_json
from tests.test_research_memory import node, state, science


def eight():
    return {'evaluation_id': 'eval-eight', 'n': 8, 'train_steps': 3250, 'revision': 0,
            'code_sha256': 'code', 'completed': True, 'loss_mean': 3.277075,
            'passes_record_bar': True, 'seeds': list(SEEDS)}


def valid_report():
    return science() | {'evaluation_binding': binding(eight()),
                        'lessons': [{'observation': 'n=8 mean is 3.277075 at 3250 steps.',
                                     'scope': 'This measured configuration only.'}]}


def test_report_is_bound_to_actual_evaluation_and_rejects_stale_single_seed_text():
    report = valid_report()
    assert validate_binding(report, eight()) == binding(eight())
    for field, bad in [('evaluation_id', 'old'), ('n', 1), ('train_steps', 3290),
                       ('loss_mean', 3.27759), ('passes_record_bar', False)]:
        value = copy.deepcopy(report); value['evaluation_binding'][field] = bad
        with pytest.raises(ValueError):validate_binding(value, eight())
    for text in ['Single-seed evidence only.', 'No complete canonical n=8 exists.']:
        value = copy.deepcopy(report); value['limitations'] = [text]
        with pytest.raises(ValueError, match='stale'):validate_binding(value, eight())
    with pytest.raises(ValueError, match='missing'):validate_binding(science(), eight())
    value = copy.deepcopy(report); value['lessons'][0]['observation'] = 'n=8 mean3.27759'
    with pytest.raises(ValueError):validate_binding(value, eight())


def test_primary_evaluation_selects_explicit_assessment_not_old_screen():
    full = eight(); screen = full | {'evaluation_id': 'eval-screen', 'n': 1, 'loss_mean': 3.27759}
    candidate = {'revision': 0, 'train_steps': 3250, 'code_sha256': 'code', 'evaluations': [screen, full]}
    assert primary_evaluation(candidate, 'eval-eight') is full
    assert primary_evaluation(candidate) is full


def test_cpu_math_checks_survive_but_inventory_and_training_log_do_not():
    inventory = {'command': {'command': 'ls -la /workspace && sha256sum /workspace/x'}, 'output': 'audit'}
    check = {'command': {'command': 'python3 -m py_compile /workspace/train_gpt_simple.py'}, 'output': 'OK', 'is_error': False}
    grep = {'command': {'command': 'grep -n "m_buf" /workspace/train_gpt_simple.py'}, 'output': 'meaningful code check'}
    assert cpu_checks([inventory, check, grep]) == [check, grep]
    failure = technical_failure({'stage': 'screen', 'error': 'CUDA OOM', 'log_tail': 'step:1 train_time:99ms\nCUDA error: out of memory'})
    assert failure['diagnostic'] == 'CUDA error: out of memory' and 'log_tail' not in failure


def test_middle_is_canonical_science_and_snapshot_is_complete_without_audit_manifest(tmp_path):
    a = node(tmp_path, 0); b = node(tmp_path, 1)  # identical code, one canonical source
    s = state([a,b]); publish_node(tmp_path,a,science()); publish_node(tmp_path,b,science())
    history = publish_history(tmp_path,s,{})
    for contrast in comparison_rows(read_json(history/'comparisons.json')):
        for key in ('before','after'):
            if key in contrast['evidence_refs']:
                assert contrast['evidence_refs'][key].endswith('/curve.json')
                assert (history/contrast['evidence_refs'][key]).is_file()
    sources = list((history/'nodes').glob('*/source/train_gpt_simple.py'))
    assert len(sources) == 2 and sum(not p.is_symlink() for p in sources) == 1
    assert sources[0].read_bytes() == sources[1].read_bytes()
    assert not list(history.rglob('*.log')) and not list(history.rglob('stream.jsonl'))
    assert all('code_sha256' not in n for n in read_json(history/'node_index.json')['nodes'])
    snap,_ = snapshot_history(tmp_path,history,tmp_path/'owner','test')
    assert not (snap/'manifest.json').exists()
    for event in (a['evaluations'][0], b['evaluations'][0]):
        assert read_json(snap/'evaluations'/event['evaluation_id']/'receipt.json')['loss_mean'] == event['loss_mean']
    assert all(p.exists() for p in snap.rglob('*') if p.is_symlink())
def test_latest_assessment_is_attributed_without_rewriting_original_node_report(tmp_path):
    a = node(tmp_path,0); b = node(tmp_path,1,3250)
    s = state([a,b]); publish_node(tmp_path,a,science()); publish_node(tmp_path,b,science())
    original_sha = digest(tmp_path/'history/nodes/node-0001/report.json')
    event = b['evaluations'][0] | {'evaluation_id': 'eval-verified', 'n': 8, 'seeds': list(SEEDS), 'loss_mean': 3.277075}
    b['evaluations'].append(event)
    latest = science() | {'lessons': [{'observation':'Completed eight-seed mean3.277075.', 'scope':'configuration only'}]}
    publish_assessment(tmp_path,b,event,latest)
    history = publish_history(tmp_path,s,{})
    card = [json.loads(x) for x in (history/'experience_cards.jsonl').read_text().splitlines() if json.loads(x)['node_id']==1][0]
    assert card['findings'][-1]['observations'] == latest['lessons']
    assert card['report_ref'] == 'evaluations/eval-verified/report.json'
    assert read_json(history/card['report_ref'])['lessons'] == latest['lessons']
    assert digest(tmp_path/'history/nodes/node-0001/report.json') == original_sha


def test_pending_revision_is_not_published_as_final_source_before_repair_completes(tmp_path):
    a=node(tmp_path,0); b=node(tmp_path,1,3200); s=state([a,b])
    publish_node(tmp_path,a,science())
    history=publish_history(tmp_path,s,{})
    assert not (history/'nodes/node-0001/source/train_gpt_simple.py').exists()
    code=tmp_path/b['code_path']; code.write_text(code.read_text().replace('train_steps = 3200','train_steps = 3225'))
    b.update(revision=1,train_steps=3225,code_sha256=digest(code))
    b['evaluations']=[]
    publish_node(tmp_path,b,science());publish_history(tmp_path,s,{})
    assert digest(history/'nodes/node-0001/source/train_gpt_simple.py')==b['code_sha256']


def test_planning_view_excludes_feedback_after_child_creation_and_keeps_real_report_context(tmp_path):
    public = tmp_path/'run'; public.mkdir(); run = create_runtime_layout(public)
    planner = run/'planning/round-00001/cc'
    for i, finish in enumerate(['2026-10-12T01:00:00+00:00', '2026-10-12T02:00:00+00:00']):
        call = planner/f'stage-{i:03d}-planning'
        atomic_json(call/'instruction.json', {'instruction':'actual planning'})
        atomic_json(call/'receipt.json', {'finished_at':finish})
    call = run/'nodes/node-0010/cc/stage-001-report'
    atomic_json(call/'instruction.json', {'instruction':'actual report'})
    recorded = {'purpose':'assessment', 'evaluation':binding(eight()), 'attempt':1, 'format_or_evidence_correction':True}
    atomic_json(call/'call-context.json',recorded)
    candidates = [{'node_id':i, 'created_at':at, 'evaluations':[],
                   'plan':{'research_session':{'planning_directory':str(planner)}}}
                  for i,at in [(10,'2026-10-12T01:30:00+00:00'),(11,'2026-10-12T02:30:00+00:00')]]
    refresh_views(run, {'nodes':candidates})
    assert sorted(p.name for p in (public/'node-0010/planning').iterdir()) == ['stage-000-planning']
    assert len(list((public/'node-0011/planning').iterdir())) == 2
    assert read_json(public/'node-0010/report/stage-001-report/context.json') == recorded
