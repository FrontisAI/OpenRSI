"""Routing flexibility preserves source integrity and initialization boundaries."""
import copy
import pytest
from tests.oec_fixtures import archive
from nanorsi.planning_contract import validate_plans, initial_drafts_remaining, commit_error_feedback


def source(state):
    node = copy.deepcopy(state['nodes'][0])
    node.update(node_id=1, parent_ids=[0], operation='draft', status='complete')
    state['nodes'].append(node)
    return node


def plan(op, **extra):
    return dict(operation=op, primary_node=1, train_steps=3290,
                implementation='edit', intent_text='Test a distinct optimizer mechanism while preserving the inherited schedule.', **extra)


@pytest.mark.parametrize('op', ['draft', 'new_direction'])
def test_nonbaseline_source_retains_operator_and_identity(archive, op):
    root, state, _ = archive
    node = source(state)
    if op == 'draft': state['initial_draft_target'] = 5
    proposal = plan(op)
    accepted = validate_plans(root, state, [proposal])[0]
    assert accepted['operation'] == op and accepted['primary_node'] == 1
    assert accepted['intent_text'] == proposal['intent_text']
    assert accepted['source_hashes'] == {'1': node['code_sha256']}
    node['status'] = 'failed'
    with pytest.raises(ValueError, match='completed'): validate_plans(root, state, [proposal])
    node['status'] = 'complete'
    node['code_sha256'] = 'stale'
    with pytest.raises(RuntimeError, match='identity'): validate_plans(root, state, [proposal])


def test_five_drafts_keep_budget_edit_and_slot_rules(archive):
    root, state, _ = archive
    node = source(state)
    state['initial_draft_target'] = 5
    assert initial_drafts_remaining(state) == 4
    for mutation in [{'train_steps':3200}, {'implementation':'reuse_recipe'}, {'operation':'new_direction'}]:
        with pytest.raises(ValueError, match='initial stage'):
            validate_plans(root, state, [{**plan('draft'), **mutation}])
    for i in range(2,5): state['nodes'].append(dict(node, node_id=i))
    assert initial_drafts_remaining(state) == 1
    with pytest.raises(ValueError, match='only 1'):
        validate_plans(root, state, [plan('draft'), {**plan('draft'), 'primary_node':0}], 'Two mechanisms')
    state['nodes'].append(dict(node, node_id=5))
    assert initial_drafts_remaining(state) == 0
    with pytest.raises(ValueError, match='drafts complete'): validate_plans(root, state, [plan('draft')])
    assert validate_plans(root, state, [plan('new_direction')])[0]['primary_node'] == 1


def test_feedback_lists_new_direction():
    assert 'new_direction' in commit_error_feedback({}, {}, ValueError('bad field'))['allowed_fields']
