import copy

from nanorsi.report_display import assemble_report, report_results, result_id, science_fields


def original(operation='improve_direction'):
    return {'schema_version':'nanogpt-v695','node_id':1,'revision':0,
        'operation':operation,'parent_ids':[] if operation=='baseline' else [0],
        'intent_ref':'nodes/node-0001/details/intent.json',
        'science':{'method':{'family':'f','summary':'RMS placement changed.','tags':['Muon','RMS']},
            'implementation_executed':True,'plan_alignment':'matched','baseline_equivalent':False,
            'evaluation_binding':{'evaluation_id':'eval-screen','n':1,'loss_mean':3.2918},
            'lessons':[{'observation':'The joint edit worsened loss by 0.0142.',
                        'scope':'Same seed and budget; placement and renormalization cannot be isolated.'}],
            'limitations':['One seed; does not refute the whole family.'],
            'evidence':['evaluations/eval-screen/receipt.json',
                        'evaluations/eval-screen/receipt.json: first trial completed without NaN',
                        'evaluations/eval-screen/curve.json: final trajectory',
                        'nodes/node-0001/source/train_gpt_simple.py:183-198']},
        'experiment':{'train_steps':3250,'training_completed':True,'status':'complete','protocol_valid':True,
            'results':[{'evaluation_id':'eval-screen','revision':0,'kind':'screen','n':1,
                'train_steps':3250,'completed':True,'status':'complete','protocol_valid':True,
                'loss_mean':3.2918,'loss_std':None,'single_seed_below_bar':False,
                'passes_record_bar':False,'was_record_at_completion':False,
                'evidence_class':'complete_single_seed','receipt_ref':'evaluations/eval-screen/receipt.json'}]}}


def test_ordinary_report_keeps_all_science_and_each_measurement_once():
    raw=original();before=copy.deepcopy(raw)
    result=assemble_report(raw,intent={'research_question':'Does placement matter?'})
    assert raw==before
    for key in ('method','implementation_executed','plan_alignment','baseline_equivalent','lessons','limitations'):
        assert result[key]==raw['science'][key]
    assert not {'science','experiment','schema_version','evaluation_binding','training_completed'}.intersection(result)
    row=result['results'][0]
    assert row['train_steps']==3250 and row['loss_mean']==3.2918
    assert row['support_notes']==['first trial completed without NaN']
    assert not {'status','revision','evaluation_id','passes_record_bar','was_record_at_completion','evidence_class','loss_std'}.intersection(row)
    assert result['evidence']==raw['science']['evidence'][2:]
    assert result_id(row)=='eval-screen'
    assert science_fields(result)['lessons']==raw['science']['lessons']


def test_baseline_omits_inapplicable_flags_empty_intent_and_duplicate_numeric_observation():
    raw=original('baseline'); raw['science']['limitations']=[]
    raw['science']['lessons']=[{'observation':'Baseline n=1 calibration at 3290 steps measured loss 3.27699, below the 3.27859 screen threshold.',
        'scope':'This calibration seed only; no eight-seed certification.'}]
    row=raw['experiment']['results'][0];row.update(train_steps=3290,loss_mean=3.27699,single_seed_below_bar=True)
    result=assemble_report(raw,intent={})
    assert result['lessons'][0]['observation']=='Baseline calibration passes single-seed screening.'
    assert result['lessons'][0]['scope']==raw['science']['lessons'][0]['scope']
    assert not {'implementation_executed','plan_alignment','baseline_equivalent','limitations','intent_ref','parent_ids'}.intersection(result)
    assert result['results'][0]['single_seed_below_bar'] is True


def test_different_revision_budget_and_eight_seed_nonrecord_are_preserved():
    raw=original()
    raw['experiment']['results'].append({'evaluation_id':'eval-eight','receipt_ref':'evaluations/eval-eight/receipt.json',
        'revision':1,'train_steps':3200,'n':8,'loss_mean':3.277,'loss_std':0.001,
        'completed':True,'protocol_valid':True,'eight_seed_passes_bar':True,'was_record_at_completion':False})
    result=assemble_report(raw,intent={'research_question':'test'})
    eight=result['results'][1]
    assert eight['revision']==1 and eight['train_steps']==3200
    assert eight['eight_seed_passes_bar'] is True and eight['was_record_at_completion'] is False
    assert eight['loss_std']==0.001 and len(report_results(result))==2


def test_failure_state_and_diagnostic_are_not_dropped():
    raw=original();row=raw['experiment']['results'][0]
    row.update(completed=False,status='failed',failure='CUDA OOM',failure_origin='infrastructure')
    result=assemble_report(raw,intent={'research_question':'test'})
    assert result['results'][0]['status']=='failed'
    assert result['results'][0]['failure']=='CUDA OOM'
