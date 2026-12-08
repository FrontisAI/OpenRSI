"""Facts-first lifecycle, scientific retention, native tools and delivery recovery."""
import copy
import json
from pathlib import Path

import pytest

from nanorsi import executor, oec_loop
from nanorsi.client import Credentials, ToolClient
from nanorsi.errors import DeliveryError, CandidateError
from nanorsi.history import publish_history
from nanorsi.ledger import Ledger
from nanorsi.protocol import SEEDS, validate_code
from nanorsi.science import (POLICY, publish_facts, prepare_observations,
                             apply_decision_memory, pending_results)
from nanorsi.search import Search
from nanorsi.storage import atomic_json, canonical, digest, read_json
from tests.oec_fixtures import archive, BASELINE, PROJECT, ScriptedClient
from tests.test_client_recovery import Response


def native(name, args, text=''):
    return {'stop_reason':'tool_use','content':([
        {'type':'text','text':text}] if text else []) + [
        {'type':'tool_use','id':'tool-1','name':name,'input':args}]}


def plan_for(**extra):
    return {'operation':'improve_direction','primary_node':0,'train_steps':3270,
            'implementation':'reuse_recipe','intent_text':'Probe the fixed recipe; retain all methods.',**extra}


def normalize_archive(archive):
    run,state,_ = archive
    state['evidence_policy'] = POLICY
    state['nodes'][0]['evaluations'][0]['passes_record_bar'] = False
    publish_facts(run,state,state['nodes'][0])
    return run,state,publish_history(run,state,{})


def add_node(archive, node_id=1, steps=3250, loss=3.279, note=None):
    run,state,_ = normalize_archive(archive)
    node = copy.deepcopy(state['nodes'][0])
    node.update(node_id=node_id,status='complete',operation='improve_direction',parent_ids=[0],
                plan={'intent_text':'Test a shorter fixed recipe.'},code_path=f'candidate-{node_id}.py')
    code = BASELINE.read_text().replace('train_steps = 3290',f'train_steps = {steps}')
    (run/node['code_path']).write_text(code)
    node.update(validate_code(run/node['code_path'],BASELINE))
    event = node['evaluations'][0]
    event.update(evaluation_id=f'eval-node-{node_id}',train_steps=steps,code_sha256=node['code_sha256'],
        loss_mean=loss,trials=[{'seed':SEEDS[0],'loss':loss}],curve=[{'seed':SEEDS[0],'step':steps,'loss':loss}],
        kind='screen',finished_at='2026-10-18T00:00:00+00:00')
    if note:
        node['scientific_report'] = {'method':{'family':'test','summary':'Test method','tags':[]},
            'lessons':[note], 'limitations':['Joint changes do not isolate component effects.']}
    state['nodes'].append(node)
    publish_facts(run,state,node)
    return node, publish_history(run,state,{})


def test_empty_observations_do_not_hide_negative_results(archive):
    node,history = add_node(archive)
    run,state,_ = archive
    report=read_json(history/'nodes/node-0001/report.json')
    assert not report.get('lessons') and report['results'][0]['loss_mean'] == 3.279
    cards=[json.loads(x) for x in (history/'experience_cards.jsonl').read_text().splitlines()]
    assert cards[-1]['measured_results'][0]['loss_mean'] == 3.279
    assert read_json(history/'node_index.json')['nodes'][-1]['source_eligible']
    assert any(x['node_id']==1 for x in pending_results(state))
    assert read_json(history/'comparisons.json')['steps_only']


def test_observations_limits_and_old_assessments_survive_without_inheritance(archive):
    original={'observation':'This variant did not realize the intended component change.',
              'scope':'The inspected source only.',
              'evidence_refs':['nodes/node-0001/source/train_gpt_simple.py']}
    node,history=add_node(archive,note=original)
    run,state,_=archive
    # A later empty assessment must not replace original scoped science.
    node['assessment_reports']={node['evaluations'][0]['evaluation_id']:{'lessons':[], 'limitations':[]}}
    note={'node_id':1,'observation':'The last observed interval still descends.',
          'scope':'Within this run; not a prediction at a different total budget.',
          'evidence_refs':['evaluations/eval-node-1/curve.json']}
    prepared=prepare_observations(state,history,[note],'round-1')
    apply_decision_memory(run,state,prepared,pending_results(state),'round-1','A control is needed.')
    apply_decision_memory(run,state,prepared,[],'round-1','A control is needed.')
    assert len(state['scientific_observations'])==1
    history=publish_history(run,state,{})
    report=read_json(history/'nodes/node-0001/report.json')
    assert len(report['lessons'])==2 and report['lessons'][0]==original
    assert report['limitations']==['Joint changes do not isolate component effects.']
    card=[json.loads(x) for x in (history/'experience_cards.jsonl').read_text().splitlines()][-1]
    assert sum(len(f.get('observations',[])) for f in card['findings'])==2
    child=copy.deepcopy(node);child.update(node_id=2,parent_ids=[1],scientific_report={},assessment_reports={})
    child['evaluations']=[];state['nodes'].append(child)
    publish_facts(run,state,child)
    history=publish_history(run,state,{})
    assert not read_json(history/'nodes/node-0002/report.json').get('lessons')
    assert not pending_results(state)


@pytest.mark.parametrize('ref',['../state.json','/etc/passwd','evaluations/missing/curve.json','nodes/node-0000/report.json'])
def test_observation_cannot_bind_audit_missing_or_interpretation(archive,ref):
    run,state,history=normalize_archive(archive)
    with pytest.raises(ValueError):
        prepare_observations(state,history,[{'node_id':0,'observation':'Finding','scope':'Specific',
            'evidence_refs':[ref]}],'round-1')


def test_parent_only_caveat_and_correction_are_legal(archive):
    node,history=add_node(archive);run,state,_=archive
    item={'node_id':1,'observation':'The parent evidence alone does not identify this child mechanism.',
          'scope':'A limitation of the parent comparison, not a claim about child certification.',
          'evidence_refs':['nodes/node-0000/source/train_gpt_simple.py']}
    notes=prepare_observations(state,history,[item],'round-1')
    apply_decision_memory(run,state,notes,[],'round-1','')
    replacement={**item,'observation':'The parent source is a recipe reference, not a measured child control.',
                 'supersedes':[notes[0]['observation_id']]}
    notes2=prepare_observations(state,history,[replacement],'round-2')
    apply_decision_memory(run,state,notes2,[],'round-2','')
    history=publish_history(run,state,{})
    assert len(state['scientific_observations'])==2
    assert len(read_json(history/'nodes/node-0001/report.json')['lessons'])==1


@pytest.mark.parametrize('field,value', [('revision',9),('train_steps',1),('code_sha256','wrong'),
    ('seeds',[5]),('loss_mean',float('nan')),('passes_record_bar',True)])
def test_bad_current_measurements_never_publish_as_valid(archive,field,value):
    run,state,history=normalize_archive(archive)
    event=state['nodes'][0]['evaluations'][0]
    event[field]=value
    with pytest.raises(ValueError):
        search=Search.__new__(Search);search.run=run;search.state=state
        search.register_result(state['nodes'][0],event)


def test_native_commit_progress_and_resume_do_not_repeat_model_or_observations(archive):
    run,state,history=normalize_archive(archive)
    response=native('commit_decision',{'plans':[plan_for()], 'observations':[]},
                    'A preface is fine. {unclosed prose; commit the fixed recipe probe.')
    client=ScriptedClient([response])
    plans=oec_loop.plan(run,state,client,Ledger(run),1)
    assert len(client.calls)==1 and state['decision_progress'].startswith('A preface')
    assert not pending_results(state)
    again=oec_loop.plan(run,state,ScriptedClient([]),Ledger(run),1)
    assert plans==again
    assert 'api_tools' in client.calls[0][3]
    assert read_json(run/'planning/round-00001/native-session.json')['stages']['portfolio']['accepted']==plans


def test_native_curve_selection_has_no_guessed_path_or_stale_offset(archive):
    node,history=add_node(archive);run,state,_=archive
    tools=oec_loop.ResearchTools(run,state,history,{})
    assert tools.inspect('curve',evaluation_id='eval-node-1')['content'][0]['step']==3250
    assert tools.inspect('curve',evaluation_id='eval-node-1',start_step=3251)['content']==[]
    assert tools.inspect('family',family=node['method_families'][0])['nodes']
    with pytest.raises(ValueError):tools.inspect('reference',ref='../state.json')


def make_candidate(archive, implementation='edit'):
    run,state,_=normalize_archive(archive)
    plans=oec_loop.plan(run,state,ScriptedClient([native('commit_decision',{
        'plans':[plan_for(implementation=implementation)]})]),Ledger(run),1)
    node={'node_id':1,'revision':0,'parent_ids':[0],'operation':'improve_direction',
          'plan':plans[0],'status':'created','evaluations':[],'repair_history':[]}
    state['nodes'].append(node)
    return node


def test_mechanical_probe_has_zero_model_calls_and_exact_recipe(archive,monkeypatch):
    node=make_candidate(archive,'reuse_recipe');run,state,_=archive
    monkeypatch.setattr(ToolClient,'call',lambda *a,**k:pytest.fail('No model for mechanical steps'))
    path,note,receipt=executor.implement(PROJECT,run,node,state,None,Ledger(run))
    assert path.read_text()==BASELINE.read_text().replace('train_steps = 3290','train_steps = 3270')
    assert receipt['backend']=='mechanical' and receipt['wall_seconds']==0
    assert path.read_text().endswith('\n\n')


def test_code_edit_errors_keep_intent_and_avoid_cc(archive,monkeypatch):
    node=make_candidate(archive);run,state,_=archive
    method={'family':'muon_adamw_linear_cooldown','summary':'Budget control','tags':[]}
    valid={'edits':[{'old':'train_steps = 3270','new':'train_steps = 3270 # budget control'}],
           'method':method,'note':'{a plain malformed JSON-looking note'}
    replies=iter([native('apply_edits',{'edits':[{'old':'not found','new':'x'}],'method':method}),
                  native('apply_edits',valid)])
    calls=[]
    def call(*a,**kw):calls.append(copy.deepcopy(a));return next(replies)
    monkeypatch.setattr(ToolClient,'call',call)
    path,note,receipt=executor.implement(PROJECT,run,node,state,None,Ledger(run))
    assert len(calls)==2 and receipt['backend']=='api-edits'
    assert node['revision']==0 and node['repair_history']==[]
    assert note==valid['note'] and path.read_text().endswith('\n\n')
    executor.implement(PROJECT,run,node,state,None,Ledger(run))
    assert len(calls)==2


def test_edit_transaction_is_atomic_and_freeze_guard_remains(tmp_path):
    code=BASELINE.read_text()
    with pytest.raises(DeliveryError):executor.apply_edits(code,[{'old':'train_steps = 3290','new':'train_steps = 3200'},
        {'old':'missing','new':'x'}])
    with pytest.raises(DeliveryError):executor.apply_edits(code,[{'old':'dist.destroy_process_group()','new':'pass'}])
    bad=executor.apply_edits(code,[{'old':'train_steps = 3290','new':'train_steps = 3200\n    seed = 3'}])
    path=tmp_path/'candidate.py';path.write_text(bad)
    with pytest.raises(ValueError):validate_code(path,BASELINE)


def test_native_transport_keeps_thinking_signatures_and_counts_tool_only_output(tmp_path,monkeypatch):
    data=native('inspect',{'kind':'index'})
    data['content'].insert(0,{'type':'thinking','thinking':'private fixture','signature':'signed-fixture'})
    data['usage']={'input_tokens':12,'output_tokens':34}
    requests=[]
    def post(url,**kw):requests.append(kw['json']);return Response(copy.deepcopy(data))
    monkeypatch.setattr('nanorsi.client.requests.post',post)
    ledger=Ledger(tmp_path);client=ToolClient(Credentials('fake','fixture','https://example.invalid/v1'),ledger)
    response=client.call('planning','system',[],api_tools=oec_loop.TOOLS)
    messages=[{'role':'assistant','content':response['content']},{'role':'user','content':[
        {'type':'tool_result','tool_use_id':'tool-1','content':'{}'}]}]
    client.call('planning','system',messages,api_tools=oec_loop.TOOLS)
    assert requests[1]['messages'][0]['content'][0]['signature']=='signed-fixture'
    assert 'output_config' not in requests[1]
    assert ledger.summary()['output_tokens']==68 and ledger.summary()['tool_calls']==2
    rows=[json.loads(x) for x in ledger.path.read_text().splitlines()]
    metadata=[x['response_metadata'] for x in rows if x.get('response_metadata')][-1]
    assert metadata['text_chars']==0 and metadata['tool_argument_chars']==len(json.dumps({'kind':'index'}))
    assert metadata['visible_output_chars']==metadata['tool_argument_chars']
    assert metadata['tool_schema_chars']>0 and metadata['thinking_chars']==len('private fixture')


def test_truncated_complete_edit_and_bad_method_note_keep_code(archive,monkeypatch):
    node=make_candidate(archive);run,state,_=archive
    response=native('apply_edits',{'edits':[{'old':'train_steps = 3270',
        'new':'train_steps = 3270 # retained complete edit'}], 'method':'bad descriptive envelope'})
    response['stop_reason']='max_tokens'
    monkeypatch.setattr(ToolClient,'call',lambda *a,**k:response)
    path,_,receipt=executor.implement(PROJECT,run,node,state,None,Ledger(run))
    assert 'retained complete edit' in path.read_text()
    # Budget/comment-only changes inherit the parent's established method family.
    assert node['method_descriptor']['family']==state['nodes'][0]['method_families'][0]
    assert receipt['backend']=='api-edits' and node['revision']==0


def test_real_code_error_preserves_generated_artifact(archive,monkeypatch):
    node=make_candidate(archive);run,state,_=archive
    response=native('apply_edits',{'edits':[{'old':'train_steps = 3270','new':'train_steps = 3270\n    seed = 7'}]})
    monkeypatch.setattr(ToolClient,'call',lambda *a,**k:response)
    with pytest.raises(CandidateError):executor.implement(PROJECT,run,node,state,None,Ledger(run))
    assert 'seed = 7' in (run/'nodes/node-0001/work/train_gpt_simple.py').read_text()
    assert read_json(run/'nodes/node-0001/api-design/r0/native-session.json')['accepted']['code']


def test_delivery_failure_cannot_trigger_cc_or_revision(archive,monkeypatch):
    run,state,_=normalize_archive(archive)
    search=Search.__new__(Search); search.run=run;search.project=PROJECT;search.state=state
    search.ledger=Ledger(run); search.credentials=Credentials('fake','fixture','https://example.invalid/v1')
    monkeypatch.setattr(search,'save',lambda:None)
    monkeypatch.setattr(search,'design',lambda *a,**k:(_ for _ in ()).throw(DeliveryError('invalid tool argument')))
    proposal=plan_for()|{'method_families':['test']}
    with pytest.raises(DeliveryError):search.candidate(proposal,'p1')
    assert state['nodes'][-1]['revision']==0 and state['nodes'][-1]['repair_history']==[]


def test_repair_input_is_preserved_and_citable_after_success(archive):
    node,history=add_node(archive);run,state,_=archive
    search=Search.__new__(Search);search.run=run
    work=run/'nodes/node-0001/work/train_gpt_simple.py'; work.parent.mkdir(parents=True)
    defective=BASELINE.read_text().replace('train_steps = 3290','train_steps = (')
    work.write_text(defective)
    search.preserve_repair_input(node)
    work.write_text((run/node['code_path']).read_text())
    node['revision']=1;node['evaluations'][0]['revision']=1
    publish_facts(run,state,node);history=publish_history(run,state,{})
    ref='nodes/node-0001/revisions/r0/train_gpt_simple.py'
    assert (history/ref).read_text()==defective
    note={'node_id':1,'observation':'The initial submission has an incomplete budget assignment.',
          'scope':'Revision 0 only; the repaired recipe is a separate source artifact.', 'evidence_refs':[ref]}
    assert prepare_observations(state,history,[note],'round-2')[0]['evidence_bindings'][0]['revision']==0
    node['revision_sources']['0']['code_sha256']='bad'
    with pytest.raises(ValueError,match='unbound revision'):
        prepare_observations(state,history,[note],'round-2')


def test_completed_training_can_finish_without_any_model(archive,monkeypatch):
    node,history=add_node(archive,loss=3.27812);run,state,_=archive
    node['status']='reporting'
    search=Search.__new__(Search);search.run=run;search.project=PROJECT;search.state=state
    search.ledger=Ledger(run)
    monkeypatch.setattr(search,'save',lambda:None)
    monkeypatch.setattr(ToolClient,'call',lambda *a,**k:pytest.fail('No report model'))
    monkeypatch.setattr('nanorsi.search.evaluate',lambda *a,**k:pytest.fail('No retraining'))
    search.finish_node(node)
    assert node['status']=='complete'
    assert read_json(history/'node_index.json')['nodes'][-1]['source_eligible']


def test_completed_assessment_recovery_registers_record_without_retraining(archive,monkeypatch):
    node,history=add_node(archive,steps=3250,loss=3.277);run,state,_=archive
    event=copy.deepcopy(node['evaluations'][0]); event.update(evaluation_id='eval-completed-eight',
        plan_id='eight-plan',n=8,seeds=list(SEEDS),trials=[{'seed':s,'loss':3.277} for s in SEEDS],
        passes_record_bar=True)
    node['evaluations'].append(event)
    state.setdefault('record_events',[])
    search=Search.__new__(Search);search.run=run;search.project=PROJECT;search.state=state
    search.ledger=Ledger(run)
    monkeypatch.setattr(search,'save',lambda:None)
    monkeypatch.setattr('nanorsi.search.evaluate',lambda *a,**k:pytest.fail('No retraining'))
    search.existing({'node_id':1,'n':8},'eight-plan')
    search.existing({'node_id':1,'n':8},'eight-plan')
    assert state['record']['train_steps']==3250 and len(state['record_events'])==1
    event.update(completed=False,status='running')
    with pytest.raises(RuntimeError,match='unfinished evaluation'):
        search.existing({'node_id':1,'n':8},'eight-plan')


@pytest.mark.parametrize('action',['keep_remaining','cancel_remaining','replace_remaining'])
def test_feedback_native_commit_retains_tree_and_bounds(archive,action):
    run,state,_=normalize_archive(archive)
    plans=oec_loop.plan(run,state,ScriptedClient([native('commit_decision',{
        'plans':[plan_for(),plan_for(train_steps=3260)],'portfolio_reason':'Independent budget controls.'})]),Ledger(run),1)
    args={'action':action,'reason':'The first result leaves a useful control.'}
    if action=='replace_remaining':args['plans']=[plan_for(train_steps=3265)]
    answer=oec_loop.plan(run,state,ScriptedClient([native('commit_decision',args)]),Ledger(run),1,
                         checkpoint={'slot':1,'remaining':plans[1:]})
    assert answer['action']==action and len(answer['plans'])==int(action!='cancel_remaining')


def test_measurement_binding_n1_through_n8_and_strict_gate(archive):
    from nanorsi.lean_report import validate_primary
    from nanorsi.protocol import certify, require_eight_seed_screen
    run,state,_=normalize_archive(archive); node=state['nodes'][0]
    for n in range(1,9):
        event=copy.deepcopy(node['evaluations'][0]);event.update(evaluation_id=f'eval-size-{n}',n=n,
            seeds=list(SEEDS[:n]),trials=[{'seed':s,'loss':3.277} for s in SEEDS[:n]],
            loss_mean=3.277,passes_record_bar=n==8)
        node['evaluations'].append(event);validate_primary(node,event)
        assert certify(event,node['code_sha256'],3290,3300)==(n==8)
    require_eight_seed_screen(node)
    node['evaluations'].append({**node['evaluations'][1], 'loss_mean':3.27859})
    with pytest.raises(ValueError):require_eight_seed_screen(node)


def test_native_preflight_cannot_reuse_old_report_ready(tmp_path):
    from scripts.run_search import require_api_preflight
    from nanorsi.version import source_manifest
    (tmp_path/'nanorsi').mkdir();(tmp_path/'nanorsi/oec_loop.py').write_text('# fixture')
    credentials=Credentials('fake','fixture','https://example.invalid/v1')
    common={'completed':True,'configuration':credentials.public(),'harness_manifest':source_manifest(tmp_path)}
    atomic_json(tmp_path/'preflight/cc-ready.json',common)
    atomic_json(tmp_path/'preflight/lite-ready.json',{**common,'mode':'live-infrastructure-only',
        'api_tool_loop':True,'cc_fresh_report':True,'api_effort':'max'})
    with pytest.raises(SystemExit,match='native API'):require_api_preflight(tmp_path,credentials)
    atomic_json(tmp_path/'preflight/lite-ready.json',{**common,'mode':'live-native-infrastructure-only',
        'native_tool_loop':True,'exact_edit_delivery':True,'api_effort':credentials.effort})
    require_api_preflight(tmp_path,credentials)
