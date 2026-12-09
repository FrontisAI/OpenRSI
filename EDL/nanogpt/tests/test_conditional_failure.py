"""Conditional top-level failure publication preserves detailed history."""
import copy

from nanorsi.history import publish_history, publish_node
from nanorsi.report_guard import failure_resolved, technical_failures
from nanorsi.research_views import create_runtime_layout, snapshot_history
from nanorsi.storage import atomic_json, read_json, digest
from tests.test_research_memory import node, state, science


def test_none_active_resolved_and_recurring_failure_file_and_refs(tmp_path):
    public=tmp_path/'run';public.mkdir();run=create_runtime_layout(public)
    candidate=node(run,0);s=state([candidate]);publish_node(run,candidate,science())
    history=publish_history(run,s,{})
    assert not (history/'failure.json').exists() and not (public/'failure.json').is_symlink()
    assert 'failures' not in read_json(history/'meta.json')['references']
    first={'at':'2026-10-14T01:00:00+00:00','revision':0,'stage':'screening','error':'CUDA OOM'}
    candidate['repair_history']=[first]
    event=candidate['evaluations'][0];event['finished_at']='2026-10-14T00:00:00+00:00'
    publish_history(run,s,{})
    assert len(read_json(history/'failure.json'))==1 and (public/'failure.json').is_symlink()
    assert not {'scope','resolved_by_later_full_training'} & set(read_json(history/'failure.json')[0])
    assert read_json(history/'meta.json')['references']['failures']=='failure.json'
    snapshot,_=snapshot_history(run,history,run/'owner','unresolved')
    old_hash=digest(snapshot/'failure.json')
    # A subsequent complete valid repair can have high loss: technical, not scientific, resolution.
    event.update(finished_at='2026-10-14T02:00:00+00:00',loss_mean=3.4)
    event['trials'][0]['loss']=3.4
    publish_history(run,s,{})
    assert not (history/'failure.json').exists() and not (public/'failure.json').is_symlink()
    assert 'failures' not in read_json(history/'meta.json')['references']
    assert 'failure.json' not in read_json(history/'scientific_capabilities.json')['memory_roles']
    assert read_json(run/'history/failure.json')[0]['resolved_by_later_full_training'] is True
    assert digest(snapshot/'failure.json')==old_hash
    candidate['repair_history'].append(first|{'at':'2026-10-14T03:00:00+00:00','error':'CUDA error again'})
    publish_history(run,s,{})
    assert [f['error'] for f in read_json(history/'failure.json')]==['CUDA error again']
    assert read_json(history/'meta.json')['references']['failures']=='failure.json'


def test_cancelled_incomplete_invalid_and_unmatched_runs_do_not_resolve(tmp_path):
    candidate=node(tmp_path,0);event=candidate['evaluations'][0]
    event['finished_at']='2026-10-14T02:00:00+00:00'
    failure={'at':'2026-10-14T01:00:00+00:00','revision':0,'stage':'screening','n':1}
    assert failure_resolved(candidate,failure)
    for bad in [{'completed':False,'status':'cancelled'}, {'protocol_valid':False},
                {'trials':[]}, {'code_sha256':'other'}, {'seeds':[5]}, {'loss_mean':None}]:
        changed=copy.deepcopy(candidate);changed['evaluations'][0].update(bad)
        assert not failure_resolved(changed,failure)
    assert not failure_resolved(candidate,failure|{'n':8})
    assert not failure_resolved(candidate,failure|{'at':'2026-10-14T03:00:00+00:00'})


def test_failed_extra_assessment_remains_visible_until_matching_complete_evaluation(tmp_path):
    candidate=node(tmp_path,0,n=8);event=candidate['evaluations'][0]
    event.update(completed=False,status='failed',failure='GPU OOM',finished_at='2026-10-14T01:00:00+00:00')
    failures=technical_failures(candidate)
    assert len(failures)==1 and failures[0]['n']==8
    assert not failure_resolved(candidate,failures[0])
    candidate['evaluations'].append(event|{'evaluation_id':'retry','completed':True,'status':'complete',
        'finished_at':'2026-10-14T02:00:00+00:00'})
    assert failure_resolved(candidate,failures[0])
    event['status']='cancelled'
    assert technical_failures(candidate)==[]
