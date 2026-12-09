"""Source-attributed short cards: selection without new scientific interpretation."""
import copy
import json

import pytest

from nanorsi.decision_display import scoped_findings
from nanorsi.history import publish_assessment, publish_history, publish_node
from nanorsi.protocol import SEEDS
from nanorsi.research_views import snapshot_history
from nanorsi.search_materials import card_sources
from nanorsi.storage import atomic_json, digest, read_json
from tests.test_research_memory import node, state, science


def lesson(text, scope='This seed and matched step budget only.', evidence='evaluations/eval-1-1/curve.json'):
    return {'observation':text, 'scope':scope, 'evidence_refs':[evidence]}


def source(ref, lessons, limits=(), n=1):
    return {'report_ref':ref, 'report':{'lessons':lessons, 'limitations':list(limits), 'results':[{'n':n}]}}


def cards(history):
    return {v['node_id']:v for v in map(json.loads,(history/'experience_cards.jsonl').read_text().splitlines())}


def assessment(run, candidate, findings=None, limits=()):
    event=copy.deepcopy(candidate['evaluations'][0])
    event.update(evaluation_id='eval-eight',n=8,seeds=list(SEEDS),
                 trials=[{'seed':s,'loss':event['loss_mean']} for s in SEEDS],passes_record_bar=True)
    candidate['evaluations'].append(event)
    publish_assessment(run,candidate,event,science()|{'lessons':findings or [],'limitations':list(limits)})
    return event


def test_all_distinct_observations_and_attribution_limits_survive_without_ranking():
    observations=[lesson('The earlier curve descends faster.'),
                  lesson('The endpoint loss is higher than the matched control.'),
                  lesson('The late loss spike persists.')]
    limits=['Two components changed together.','No component removal control was run.']
    sources=[source('nodes/node-0001/report.json',observations,limits)]
    result=scoped_findings(sources)
    assert result==[{'report_ref':sources[0]['report_ref'],'n':1,
        'observations':[{k:x[k] for k in ('observation','scope')} for x in observations],
        'limitations':limits}]
    assert sources[0]['report']['lessons']==observations  # Evidence remains in the original report.


def test_exact_duplicates_only_different_scope_evidence_or_limits_remain():
    item=lesson('The late loss spike persists.')
    sources=[source('first',[item],['Joint edits.']),
             source('duplicate',[copy.deepcopy(item)],['Joint edits.']),
             source('scope',[item|{'scope':'Eight measured seeds.'}],['Joint edits.'],8),
             source('evidence',[item|{'evidence_refs':['evaluations/other/curve.json']}],['Joint edits.']),
             source('limit',[item],['A different confound.']),
             source('limit-only',[],['Joint edits.','A missing control.']),
             source('empty',[])]
    result=scoped_findings(sources)
    assert [x['report_ref'] for x in result]==['first','scope','evidence','limit','limit-only']
    assert result[-1]['limitations']==['A missing control.']
    assert all(x['limitations']==['Joint edits.'] for x in result[:3])


@pytest.mark.parametrize('new_findings',[[],[lesson('The late spike occurs in multiple seeds.',
    'This eight-seed evaluation only.','evaluations/eval-eight/curve.json')]])
def test_later_assessment_keeps_initial_findings_without_ancestor_inheritance(tmp_path,new_findings):
    parent=node(tmp_path,0);candidate=node(tmp_path,1,3250);s=state([parent,candidate])
    publish_node(tmp_path,parent,science()|{'lessons':[lesson('Parent-only observation.')]})
    original=[lesson('The endpoint is worse than its matched control.')]
    limitation='Two changes cannot be attributed separately.'
    publish_node(tmp_path,candidate,science()|{'lessons':original,'limitations':[limitation]})
    history=publish_history(tmp_path,s,{})
    report_path=history/'nodes/node-0001/report.json';before=digest(report_path)
    snapshot,_=snapshot_history(tmp_path,history,tmp_path/'owner','before-assessment')
    frozen=digest(snapshot/'experience_cards.jsonl')
    assessment(tmp_path,candidate,new_findings)
    publish_history(tmp_path,s,{})
    card=cards(history)[1]
    assert card['report_ref']=='evaluations/eval-eight/report.json'
    assert [x['n'] for x in card['measured_results']]==[1,8]
    assert card['findings'][0]=={'report_ref':'nodes/node-0001/report.json','n':1,
        'observations':[{k:original[0][k] for k in ('observation','scope')}], 'limitations':[limitation]}
    assert len(card['findings'])==1+bool(new_findings)
    if new_findings:
        assert card['findings'][1]['n']==8
        assert card['findings'][1]['observations'][0]['scope']==new_findings[0]['scope']
    assert 'Parent-only observation' not in json.dumps(card)
    assert digest(report_path)==before and digest(snapshot/'experience_cards.jsonl')==frozen
    assert read_json(report_path)['lessons']==original
    assert read_json(history/card['report_ref']).get('lessons',[])==new_findings


@pytest.mark.parametrize('bad',[{'node_id':99},{'revision':1},{'code_sha256':'other'},
                                {'train_steps':3000},{'evaluation_id':'unknown'}])
def test_stale_or_foreign_assessment_cannot_supply_findings(tmp_path,bad):
    parent=node(tmp_path,0);candidate=node(tmp_path,1);s=state([parent,candidate])
    publish_node(tmp_path,parent,science());publish_node(tmp_path,candidate,science())
    assessment(tmp_path,candidate,[lesson('Wrong source must never be selected.')])
    history=publish_history(tmp_path,s,{})
    ref='evaluations/eval-eight/report.json'
    public=read_json(history/ref);raw=read_json(tmp_path/'history'/ref)
    if 'node_id' in bad or 'revision' in bad:
        public.update(bad);atomic_json(history/ref,public)
    else:
        raw['evaluation'].update(bad);atomic_json(tmp_path/'history'/ref,raw)
    report=read_json(history/'nodes/node-0001/report.json')
    sources=card_sources(history,tmp_path/'history',report,candidate,[ref])
    assert [x['report_ref'] for x in sources]==['nodes/node-0001/report.json']


def test_no_findings_placeholder_or_cross_revision_carryover(tmp_path):
    candidate=node(tmp_path,0);s=state([candidate]);publish_node(tmp_path,candidate,science())
    history=publish_history(tmp_path,s,{})
    assert 'findings' not in cards(history)[0]
    report=read_json(history/'nodes/node-0000/report.json')
    assert card_sources(history,tmp_path/'history',report,candidate|{'revision':1},[])==[]
    with pytest.raises(ValueError,match='escapes'):
        card_sources(history,tmp_path/'history',report,candidate,['../outside'])


def test_corrected_assessment_is_selected_without_reviving_superseded_prose(tmp_path):
    candidate=node(tmp_path,0);s=state([candidate]);publish_node(tmp_path,candidate,science())
    event=assessment(tmp_path,candidate,[lesson('Superseded observation.')])
    raw=tmp_path/'history/evaluations/eval-eight/report.json';before=digest(raw)
    history=publish_history(tmp_path,s,{})
    corrected=lesson('Corrected curve observation.', 'This evaluation only.',
                     'evaluations/eval-eight/curve.json')
    atomic_json(raw.parent/'amendments/0001.json',{'evaluation_id':event['evaluation_id'],
                'science':science()|{'lessons':[corrected]}})
    publish_history(tmp_path,s,{})
    card=cards(history)[0]
    assert card['findings'][0]['observations']==[{k:corrected[k] for k in ('observation','scope')}]
    assert 'Superseded observation' not in json.dumps(card)
    assert digest(raw)==before
