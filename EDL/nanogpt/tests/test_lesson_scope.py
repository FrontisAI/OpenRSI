import copy
import pytest

from nanorsi.protocol import SEEDS
from nanorsi.report_guard import binding, validate_binding, baseline_science
from nanorsi.history import normalize_report
from nanorsi.report_display import assemble_report
from nanorsi.decision_display import compact_card, decision_card


def event(n=8):
    return {'evaluation_id':'current','revision':0,'n':n,'train_steps':3200,
        'completed':True,'protocol_valid':True,'seeds':list(SEEDS[:n]),
        'loss_mean':3.277075,'passes_record_bar':n==8,'was_record_at_completion':False}


def report(e):
    return {'evaluation_binding':binding(e),'method':{'family':'f','summary':'RMS placement changed.','tags':['Muon']},
        'implementation_executed':True,'plan_alignment':'matched','baseline_equivalent':False,
        'lessons':[],'limitations':[],'evidence':['evaluations/current/receipt.json']}


@pytest.mark.parametrize('n',[1,8])
def test_no_insight_is_a_valid_bound_report_and_does_not_create_a_short_card_lesson(n):
    e=event(n);value=report(e)
    assert validate_binding(value,e,require_gate_fields=True)==binding(e)
    science=normalize_report(value);assert science['lessons']==[]
    wrapped={'node_id':1,'revision':0,'parent_ids':[0],'operation':'improve_direction',
        'science':science,'experiment':{'results':[e|{'receipt_ref':'evaluations/current/receipt.json'}]}}
    view=assemble_report(wrapped)
    assert not view.get('lessons') and view['results'][0]['loss_mean']==e['loss_mean']
    card=decision_card(compact_card(view))
    assert 'findings' not in card


def test_new_negative_insight_need_not_restate_mean_or_be_the_first_eight_seed_result():
    e=event();value=report(e)
    value['lessons']=[{'observation':'Increasing CPU orthogonality accuracy did not produce a measurable matched-control training improvement.',
        'scope':'This iteration-count edit only; no family-wide rejection.'}]
    value['evidence'] += ['cpu-tests.json: orthogonality check','evaluations/control/curve.json']
    assert validate_binding(value,e,require_gate_fields=True)==binding(e)
    assert normalize_report(value)['lessons']==value['lessons']


def test_empty_lessons_do_not_disable_fact_gate_or_stale_evidence_validation():
    e=event();value=report(e)
    for field,bad in [('loss_mean',3.0),('n',1),('eight_seed_passes_bar',False),('was_record_at_completion',True)]:
        v=copy.deepcopy(value);v['evaluation_binding'][field]=bad
        with pytest.raises(ValueError):validate_binding(v,e,require_gate_fields=True)
    value['limitations']=['Single-seed evidence only.']
    with pytest.raises(ValueError,match='stale'):validate_binding(value,e)
    e=event(1);value=report(e);value['limitations']=['Loss 3.277075 > 3.27859.']
    with pytest.raises(ValueError):validate_binding(value,e)


def test_nonempty_lessons_require_content_scope_and_supporting_evidence():
    value=report(event());value['lessons']=[{'observation':'','scope':'This configuration.'}]
    with pytest.raises(ValueError):normalize_report(value)
    value['lessons'][0]['observation']='Joint edit worsened loss.';value['evidence']=[]
    with pytest.raises(ValueError,match='supporting evidence'):normalize_report(value)


def test_baseline_does_not_manufacture_a_result_recap_lesson():
    node={'method_families':['baseline'],'mechanism':'Muon and AdamW',
          'evaluations':[event(1)|{'kind':'baseline_calibration'}]}
    result=baseline_science(node)
    assert result['lessons']==[] and result['evidence']
