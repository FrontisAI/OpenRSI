"""Planning cardinality must match execution, including cancellation feedback."""
import pytest
from nanorsi.oec_loop import tools_for_stage
from nanorsi.planning_contract import validate_plans
from tests.oec_fixtures import archive


@pytest.mark.parametrize('count', [0, 1, 2, 3, 4, 5, 6])
def test_new_portfolio_schema_matches_execution(archive, count):
    run, state, _ = archive
    schema = tools_for_stage(None)[-1]['input_schema']['properties']['plans']
    plans = [{'operation': 'improve_direction', 'primary_node': 0,
              'implementation': 'reuse_recipe', 'train_steps': 3280-i,
              'intent_text': 'Measure a fixed-recipe budget.'} for i in range(count)]
    allowed = schema['minItems'] <= count <= schema['maxItems']
    if allowed:
        assert len(validate_plans(run, state, plans, 'Each measures a different budget.')) == count
    else:
        with pytest.raises(ValueError, match='portfolio must contain 1..5 plans'):
            validate_plans(run, state, plans, 'Each measures a different budget.')


def test_feedback_still_allows_cancelling_remainder():
    schema = tools_for_stage({'slot': 1})[-1]['input_schema']
    assert 'cancel_remaining' in schema['properties']['action']['enum']
    assert 'plans' not in schema['required']
    assert schema['properties']['plans']['minItems'] == 0
