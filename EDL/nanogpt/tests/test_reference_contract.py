"""Object citations and checkpoint contracts preserve scientific identity checks."""
import copy

import pytest

from nanorsi import oec_loop
from nanorsi.science import prepare_observations
from tests.test_facts_first import normalize_archive
from tests.oec_fixtures import archive


def observation(ref):
    return {'node_id':0,'observation':'The measured endpoint is below the screen.',
            'scope':'This completed evaluation only.','evidence_refs':[ref]}


def test_measurement_id_and_path_bind_identically(archive):
    run,state,history=normalize_archive(archive)
    event=state['nodes'][0]['evaluations'][0]
    eid=event['evaluation_id']; path=f'evaluations/{eid}/curve.json'
    by_id=prepare_observations(state,history,[observation(eid)],'round-1')[0]
    by_path=prepare_observations(state,history,[observation(path)],'round-1')[0]
    assert by_id['evidence_refs']==[path]
    assert by_id['observation_id']==by_path['observation_id']
    assert by_id['evidence_bindings']==by_path['evidence_bindings']


@pytest.mark.parametrize('invalid',['unknown','ambiguous','stale','missing_curve'])
def test_object_ids_cannot_bypass_evidence_validation(archive,invalid):
    run,state,history=normalize_archive(archive)
    event=state['nodes'][0]['evaluations'][0];eid=event['evaluation_id']
    if invalid=='unknown':eid='eval-unknown'
    if invalid=='ambiguous':state['nodes'][0]['evaluations'].append(copy.deepcopy(event))
    if invalid=='stale':event['code_sha256']='wrong'
    if invalid=='missing_curve':(history/f'evaluations/{eid}/curve.json').unlink()
    with pytest.raises(ValueError):
        prepare_observations(state,history,[observation(eid)],'round-1')


def test_report_rejection_returns_actual_usable_citations(archive):
    run,state,history=normalize_archive(archive)
    eid=state['nodes'][0]['evaluations'][0]['evaluation_id']
    with pytest.raises(ValueError) as failure:
        prepare_observations(state,history,[observation('nodes/node-0000/report.json')],'round-1')
    assert eid in str(failure.value)
    assert 'nodes/node-0000/source/train_gpt_simple.py' in str(failure.value)
    assert prepare_observations(state,history,[observation(eid)],'round-1')


def test_stage_tools_expose_only_the_active_submission_contract():
    normal=oec_loop.tools_for_stage()[-1]['input_schema']
    feedback=oec_loop.tools_for_stage({'slot':1})[-1]['input_schema']
    assert normal['required']==['plans'] and feedback['required']==['action','reason']
    assert 'action' not in normal['properties'] and 'reason' not in normal['properties']
    assert 'portfolio_reason' not in feedback['properties']
    item=normal['properties']['observations']['items']
    assert set(item['required'])=={'node_id','observation','scope','evidence_refs'}
    assert 'evaluation_id' in item['properties']['evidence_refs']['description']
    assert 'action' not in oec_loop.TOOLS[-1]['input_schema']['properties']
