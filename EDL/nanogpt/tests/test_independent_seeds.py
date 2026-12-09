import contextlib
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nanorsi.evaluation_policy import POLICY, cost_summary
from nanorsi.protocol import SEEDS, certify, validate_code
from nanorsi.runner import evaluate
from nanorsi.storage import atomic_json, read_json
from tests.oec_fixtures import archive

BASE = Path(__file__).resolve().parents[1] / 'baseline/train_gpt_simple.py'


@pytest.fixture
def harness(tmp_path, monkeypatch):
    project, run = tmp_path/'project', tmp_path/'run'
    (project/'baseline').mkdir(parents=True); run.mkdir()
    (project/'baseline/train_gpt_simple.py').write_bytes(BASE.read_bytes())
    code = run/'train_gpt_simple.py'; code.write_bytes(BASE.read_bytes())
    node = dict(node_id=1, revision=0, code_path=code.name, evaluations=[],
                status='complete', **validate_code(code, BASE))
    state = {'evaluation_protocol': POLICY, 'nodes': [node]}
    def save(): atomic_json(run/'state.json', state)
    save(); calls=[]; fault={'loss': None, 'stop': False, 'wrong_seed': False}
    monkeypatch.setattr('nanorsi.runner.Lease', lambda *_: contextlib.nullcontext())
    monkeypatch.setattr('nanorsi.runner.subprocess.run', lambda *a, **kw: SimpleNamespace(stdout=''))
    def namespace(*a, **kw):
        assert 'mounts' not in kw  # Original frozen loop, no host seed-range adapter.
        (kw['output']/'logs').mkdir()
        return []
    monkeypatch.setattr('nanorsi.runner.namespace', namespace)
    def process(argv, log, *a, **kw):
        assert argv[-2] == 'train_gpt_simple.py'
        n = int(argv[-1]); calls.append(n)
        if fault['stop']: raise KeyboardInterrupt()
        seeds=list(SEEDS[:n])
        if fault['wrong_seed']: seeds[0] += 1
        log.write_text('\n'.join(f'seed:{seed}\nstep:{node["train_steps"]}/{node["train_steps"]} val_loss:{fault["loss"] or (3.28 if n==1 else 3.277)} train_time:10.0s step_avg:1ms' for seed in seeds))
        (log.parent/'logs/native.txt').write_text('with world_size 8')
        return {'exit_code':0, 'wall_seconds':n*600}
    monkeypatch.setattr('nanorsi.runner.run_process', process)
    return project, run, node, state, save, calls, fault


def test_separate_one_three_eight_no_pooling_and_no_lucky_repeat(harness):
    p,r,node,state,save,calls,fault = harness
    events = [evaluate(p,r,node,n,'screen' if n==1 else 'brain_requested',save=save) for n in [1,3,8]]
    assert calls == [1,3,8]
    assert [e['new_seed_count'] for e in events] == [1,3,8]
    assert sum(e['wall_seconds'] for e in events) == 12*600
    assert all(e['seed_start']==0 and e['reused_seed_count']==0 for e in events)
    assert all({ref['evaluation_id'] for ref in e['measurement_refs']}=={e['evaluation_id']} for e in events)
    assert events[0]['loss_mean']>3.27859 and certify(events[-1],node['code_sha256'],3290,3300)
    assert not (r/'seed-evidence').exists()
    assert evaluate(p,r,node,8,'brain_requested',save=save) is events[-1]
    other=copy.deepcopy(node); other.update(node_id=2,revision=2,evaluations=[])
    state['nodes'].append(other); save()
    reused=evaluate(p,r,other,8,'brain_requested',save=save)
    assert reused['measurement_reuse_only'] and reused['new_seed_count']==0
    assert reused['reused_from'][0]['node_id']==1 and calls==[1,3,8]


def test_full_cost_and_no_single_seed_gate(harness):
    from nanorsi.research_index import verification_state
    p,r,node,state,save,calls,fault=harness
    evaluate(p,r,node,1,'screen',save=save)
    value=verification_state(node,state['nodes'],independent=True)
    assert value['can_request_eight_seed'] and not value['single_seed_below_bar']
    assert value['evaluation_cost']['seeds_to_run']==8
    assert value['evaluation_cost']['estimated_evaluation_minutes']==80
    assert 'incremental_evaluation' not in value
    with pytest.raises(ValueError,match='explicit brain'):
        evaluate(p,r,node,8,'screen',save=save)


@pytest.mark.parametrize('token', ['nan','NaN','Inf','-inf','1e999'])
def test_nonfinite_diagnostic_and_no_blind_retry(harness, token):
    p,r,node,state,save,calls,fault=harness; fault['loss']=token
    event=evaluate(p,r,node,1,'screen',save=save)
    assert event['status']=='failed' and event['failure_detail']['seed']==SEEDS[0]
    with pytest.raises(ValueError,match='requires diagnosis'):
        evaluate(p,r,node,3,'brain_requested',save=save)
    assert calls==[1]


def test_user_interruption_can_resume_unfinished_not_completed(harness):
    p,r,node,state,save,calls,fault=harness; fault['stop']=True
    with pytest.raises(KeyboardInterrupt):evaluate(p,r,node,1,'screen',save=save)
    assert node['evaluations'][-1]['failure_origin']=='controller_stop'
    fault['stop']=False
    assert evaluate(p,r,node,1,'screen',save=save)['completed']
    assert calls==[1,1]


def test_strict_bar_and_wrong_seed(harness):
    p,r,node,state,save,calls,fault=harness; fault['loss']='3.27859'
    event=evaluate(p,r,node,8,'brain_requested',save=save)
    assert not certify(event,node['code_sha256'],3290,3300)
    fault['wrong_seed']=True
    event=evaluate(p,r,node,3,'brain_requested',save=save)
    assert not event['completed'] and 'canonical' in event['failure']


def test_legacy_single_seed_retained_but_not_pooled(harness):
    p,r,node,state,save,calls,fault=harness
    first=evaluate(p,r,node,1,'screen',save=save)
    first['evaluation_protocol']='cumulative-canonical-seeds-v1'; save()
    assert evaluate(p,r,node,1,'screen',save=save) is first
    event=evaluate(p,r,node,8,'brain_requested',save=save)
    assert event['new_seed_count']==8 and calls==[1,8]


def test_materials_and_request_agree(archive):
    from tests.test_facts_first import normalize_archive, add_node
    from nanorsi.history import publish_history
    from nanorsi.science import publish_facts
    from nanorsi.planning_contract import validate_plans
    from nanorsi.oec_loop import briefing
    from nanorsi.oec_prompts import PLANNING, DRAFT_PLANNING, DESIGN
    run,state,_=normalize_archive(archive); state['evaluation_protocol']=POLICY
    node,_=add_node(archive,steps=3250,loss=3.29)
    event=node['evaluations'][0]
    event.update(evaluation_protocol='cumulative-canonical-seeds-v1',new_seed_count=1,reused_seed_count=0,wall_seconds=600)
    publish_facts(run,state,node); history=publish_history(run,state,{})
    for path in history.rglob('*'):
        if path.is_file() and path.suffix in {'.json','.jsonl'}:
            text=path.read_text()
            assert 'cumulative' not in text.lower(), str(path)
            assert 'incremental_evaluation' not in text, str(path)
    cap=read_json(history/'scientific_capabilities.json')
    assert not cap['single_seed_admission_gate']
    plan={'operation':'evaluate_existing','node_id':1,'n':8,'intent_text':'Measure the complete eight-seed mean to assess the recipe.'}
    assert validate_plans(run,state,[plan])[0]['n']==8
    context=briefing(history,state,checkpoint={'slot':1,'remaining':[]})
    assert context['evaluation_cost']['estimated_full_eight_minutes']==80
    for prompt in [PLANNING,DRAFT_PLANNING,DESIGN]:
        assert 'missing seeds' not in prompt and 'n=3 adds two' not in prompt
        assert 'costs 12 training trials' in prompt


def test_reserved_assessment_resumes_after_controller_stop(harness):
    from nanorsi.search import Search

    project, run, node, state, save, calls, fault = harness
    search = Search.__new__(Search)
    search.project, search.run, search.state, search.save = project, run, state, save
    registered, published = [], []
    search.register_result = lambda node, result: registered.append(result['evaluation_id'])
    search.finish_node = lambda node, assessment_id: published.append(assessment_id)
    search.event = lambda *args, **kwargs: None
    plan = {'node_id': node['node_id'], 'n': 3, 'reason': 'confirm result'}
    plan_id = 'round-00001-slot-1'
    fault['stop'] = True
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            search.existing(plan, plan_id)
    assert not published and not registered
    fault['stop'] = False
    search.existing(plan, plan_id)
    search.existing(plan, plan_id)  # resume after receipt save, before cursor advancement
    receipts = node['evaluations']
    assert [event['status'] for event in receipts] == ['cancelled', 'cancelled', 'complete']
    assert all(event['plan_id'] == plan_id for event in receipts)
    assert calls == [3, 3, 3]
    assert published == registered == [receipts[-1]['evaluation_id']] * 2
    for event in receipts:
        assert read_json(run / 'evaluations' / event['evaluation_id'] / 'receipt.json') == event
