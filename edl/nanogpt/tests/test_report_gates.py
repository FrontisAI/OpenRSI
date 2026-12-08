import copy
import pytest

from nanorsi.protocol import SEEDS, RECORD_BAR
from nanorsi.report_guard import binding, gate_facts, validate_binding
from nanorsi.history import normalize_report
from nanorsi.decision_display import decision_card
from nanorsi.search_materials import scientific_projection


def event(loss=3.27811, n=1):
    return {'evaluation_id': 'primary', 'n': n, 'train_steps': 3200,
            'completed': True, 'protocol_valid': True, 'seeds': list(SEEDS[:n]),
            'loss_mean': loss, 'passes_record_bar': n == 8 and loss < RECORD_BAR,
            'was_record_at_completion': False}


def report(e):
    return {'evaluation_binding': binding(e),
            'method': {'family': 'f', 'summary': 'RMS placement changed.', 'tags': ['Muon']},
            'implementation_executed': True, 'baseline_equivalent': False,
            'plan_alignment': 'matched', 'limitations': ['Joint edits cannot be isolated.'],
            'lessons': [{'observation': f"n={e['n']} measured loss {e['loss_mean']}.",
                         'scope': 'This tested configuration only.'}], 'evidence': ['curve.json: endpoint']}


def test_node43_screen_pass_is_not_eight_seed_certification():
    e=event(); value=report(e)
    assert gate_facts(e) == {'single_seed_below_bar': True, 'was_record_at_completion': False}
    assert e['passes_record_bar'] is False
    assert validate_binding(value,e,require_gate_fields=True) == binding(e)
    uncertain=copy.deepcopy(value)
    uncertain['limitations']=['Given screen loss 3.27811, a future eight-seed mean could land above 3.27859.']
    assert validate_binding(uncertain,e) == binding(e)
    for text in ['Loss 3.27811 > 3.27859.',
                 'Loss 3.27811 is 0.00048 above the 3.27859 bar.',
                 'Loss 3.27811 does not pass the n=8 screen gate.']:
        bad=copy.deepcopy(value); bad['lessons'][0]['observation']=text
        with pytest.raises(ValueError):validate_binding(bad,e)


def test_threshold_equality_and_complete_eight_seed_pass_do_not_imply_record():
    assert gate_facts(event(RECORD_BAR))['single_seed_below_bar'] is False
    e=event(n=8); value=report(e)
    assert gate_facts(e) == {'eight_seed_passes_bar': True, 'was_record_at_completion': False}
    assert validate_binding(value,e,require_gate_fields=True) == binding(e)
    value['evaluation_binding']['was_record_at_completion']=True
    with pytest.raises(ValueError):validate_binding(value,e,require_gate_fields=True)


@pytest.mark.parametrize('loss,side', [(3.28121, 'below'), (3.27699, 'above'), (RECORD_BAR, 'below'), (RECORD_BAR, 'above')])
@pytest.mark.parametrize('negation', ['not', 'not strictly', 'never strictly'])
def test_negated_threshold_relations(loss, side, negation):
    e = event(loss); value = report(e)
    value['limitations'] = [f'This canonical n=1 loss ({loss}) is {negation} {side} 3.27859.']
    assert validate_binding(value, e) == binding(e)


@pytest.mark.parametrize('loss,side', [(3.28121, 'above'), (3.27699, 'below')])
def test_false_negated_threshold_relations_are_still_rejected(loss, side):
    e = event(loss); value = report(e)
    value['limitations'] = [f'This loss ({loss}) is not strictly {side} 3.27859.']
    with pytest.raises(ValueError, match='threshold relation'):
        validate_binding(value, e)


def test_distinct_negative_findings_and_scopes_survive_exact_deduplication():
    value=report(event()); value['lessons'] += [value['lessons'][0].copy(),
        {'observation': 'Loss worsened by 0.0142.', 'scope': 'Same seed and budget; two edits changed jointly.'}]
    value['limitations'] *= 2;value['evidence'] *= 2
    result=normalize_report(value)
    assert len(result['lessons']) == 2 and result['lessons'][1] == value['lessons'][-1]
    assert result['limitations'] == ['Joint edits cannot be isolated.']
    assert result['evidence'] == ['curve.json: endpoint']


def test_short_card_has_scoped_lesson_and_one_current_science_reference():
    lesson={'observation':'Measured loss worsened.', 'scope':'Only this seed; joint edits.'}
    card={'node_id':9,'parent_ids':[5],'operation':'improve_direction',
          'report_ref':'nodes/node-0009/report.json',
          'science_report_ref':'evaluations/later/report.json','assessment_refs':['evaluations/later/report.json'],
          'science':{'method':{'family':'f'},'lessons':[lesson],'limitations':[]},
          'intent':{},'experiment':{'train_steps':3200,'results':[]}}
    result=decision_card(card)
    assert result['findings'][0]['observations'] == [lesson]
    assert result['findings'][0]['report_ref'] == 'evaluations/later/report.json'
    assert result['report_ref'] == 'evaluations/later/report.json'
    assert not {'interpretation_ref','science_report_ref','assessment_refs','research_question','target_component','key_limitation'}.intersection(result)
    assert all(v is not None for v in result.values())
    projected=scientific_projection({'code_sha256':'audit','source_hashes':{'0':'audit'},
        'loss_mean':3.27811,'implementation_executed':None})
    assert projected == {'loss_mean':3.27811,'implementation_executed':None}
