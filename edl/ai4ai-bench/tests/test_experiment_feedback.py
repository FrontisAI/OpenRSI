"""Retained facts and labels must not amplify interpretation or remove slots."""
from copy import deepcopy

import pytest

from rsi.cc_planning import planning_prompt
from rsi.history_library import build_meta, scientific_review_prompt
from rsi.node_reports import execution_facts
from rsi.oec.history import build_history
from rsi.oec.session import Toolbox
from rsi.tasks import get_task
from test_oec import plan, source, state
from test_search import ALL_TASKS, bare_controller
from test_prompt_contracts import planning_input


@pytest.mark.parametrize('task', ALL_TASKS)
def test_cached_budget_is_not_the_current_charge_or_official_reference(task):
    profile = get_task(task).timing_profile().payload()
    owner = {'node_id': 0, 'cached': True, 'phases': {},
             'historical_phases': {'training': {'elapsed_seconds': 439.95}},
             'timing_profile': profile, 'raw_shipped_reference': {'seconds': 3340}}
    original = deepcopy(owner)
    facts = execution_facts(owner)
    assert facts['training_seconds'] == 439.95
    assert facts['training_seconds_source'] == 'cached_training_phase'
    assert facts['configured_training']['optimization_seconds'] == profile['optimization_seconds']
    assert facts['configured_training']['training_seed'] == profile['training_seed']
    assert 'completed_units' not in facts  # Unknown counts cannot come from a reference.
    assert owner == original


def test_final_replay_time_wins_and_missing_time_is_not_zero():
    owner = {'phases': {'training': {'elapsed_seconds': 999}},
             'attempts': [{'phases': {'training': {'elapsed_seconds': 8}}},
                          {'phases': {'training': {'elapsed_seconds': 510}},
                           'runtime_receipt': {'process': {'elapsed_seconds': 500}}}]}
    assert execution_facts(owner)['training_seconds'] == 500
    owner['attempts'][-1].pop('runtime_receipt')
    assert execution_facts(owner)['training_seconds'] == 510
    missing = execution_facts({'cached': True, 'raw_shipped_reference': {'seconds': 3340}})
    assert missing['training_seconds_status'] == 'not_recorded'
    assert 'training_seconds' not in missing
    assert execution_facts({'phases': {'training': {'elapsed_seconds': 0}}})['training_seconds'] == 0


@pytest.mark.parametrize('task', ALL_TASKS)
def test_two_new_directions_keep_existing_slots_and_sources(task, tmp_path):
    box = Toolbox(build_history(state(), task, get_task(task).direction), {},
                  source, lambda node: {node, 0}, max_plan_count=2)
    first = dict(plan(), operation='new_direction', primary_node=1)
    second = dict(plan(), operation='new_direction', primary_node=0,
                  target_component='another mechanism',
                  mechanism_hypothesis='An independent signal changes learning.')
    assert [p['primary_node'] for p in box.validate([first, second])] == [1, 0]
    with pytest.raises(ValueError, match='portfolio must contain'):
        box.validate([first, second, second])
    with pytest.raises(ValueError, match='valid direction representative'):
        box.validate([dict(first, primary_node=999)])
    initial = planning_input(bare_controller(task, tmp_path))
    prompt = planning_prompt(initial, joint_drafts=False)
    assert 'At most one new_direction' not in prompt
    assert 'Highest score is a measured rank' in prompt
    review = scientific_review_prompt(task, 1, 2000)
    assert 'official reference times cannot fill them' in review


def test_interpretation_stays_node_local_but_tiny_gain_keeps_ranking():
    rows = [{'node_id': 0, 'operation': 'baseline', 'method': {'family': 'baseline'},
             'parent_ids': [], 'results': [{'score': 5.465071, 'protocol_valid': True}]},
            {'node_id': 1, 'operation': 'new_direction', 'method': {'family': 'candidate'},
             'parent_ids': [0], 'results': [{'score': 5.465895, 'protocol_valid': True,
                 'metric_variance': 0.0005, 'delta_vs_baseline': 0.000824}],
             'lessons': [{'observation': 'A concrete local observation.'}],
             'limitations': [{'observation': 'Wrong interpretation must not become global.'}]}]
    original = deepcopy(rows)
    meta = build_meta(rows, direction='max', wall_clock=123, remaining=45)
    assert meta['global']['best_node'] == 1
    assert meta['global']['best_score'] == 5.465895
    assert meta['score_history'][0]['delta_vs_baseline'] == 0.000824
    assert meta['experiment_feedback'] == [{'node_id': 1, 'operation': 'new_direction',
        'report_ref': 'nodes/node-001/report.json'}]
    assert 'Wrong interpretation' not in str(meta)
    assert rows == original
