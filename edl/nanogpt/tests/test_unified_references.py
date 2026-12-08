"""One spelling contract, with unchanged scientific access and evidence roles."""
import copy

import pytest

from nanorsi.oec_loop import ResearchTools
from nanorsi.references import resolve_reference
from nanorsi.science import prepare_observations
from nanorsi.storage import atomic_json, read_json
from tests.test_facts_first import normalize_archive
from tests.oec_fixtures import archive


def test_snapshot_aliases_are_data_driven_and_returns_are_canonical(archive):
    run, state, history = normalize_archive(archive)
    tools = ResearchTools(run, state, history, {})
    for key, path in read_json(history / 'meta.json')['references'].items():
        result = tools.inspect('reference', ref=key)
        assert result == tools.inspect('reference', ref=path)
        assert result['ref'] == path
    meta = read_json(history / 'meta.json')
    meta['references']['additional_entry'] = 'node_index.json'
    atomic_json(history / 'meta.json', meta)
    assert tools.inspect('reference', ref='additional_entry')['ref'] == 'node_index.json'


def test_exact_ids_work_in_read_plan_and_observation_with_identical_binding(archive):
    run, state, history = normalize_archive(archive)
    event = state['nodes'][0]['evaluations'][0]
    eid = event['evaluation_id']; path = f'evaluations/{eid}/curve.json'
    tools = ResearchTools(run, state, history, {})
    assert tools.inspect('reference', ref=eid) == tools.inspect('reference', ref=path)
    plan = {'intent_text': 'Inspect this measured control.', 'evidence_refs': [eid, path]}
    assert tools.handoff(plan, field='plans[1]')['evidence'] == {path: (history / path).read_text()}
    observation = {'node_id': 0, 'observation': 'The measured endpoint passed screening.',
                   'scope': 'This single completed evaluation only.', 'evidence_refs': [eid]}
    by_id = prepare_observations(state, history, [observation], 'fixture')[0]
    by_path = prepare_observations(state, history, [{**observation, 'evidence_refs': [path]}], 'fixture')[0]
    assert by_id['observation_id'] == by_path['observation_id']
    assert by_id['evidence_bindings'] == by_path['evidence_bindings']


@pytest.mark.parametrize('invalid', ['eval-unknown', '../state.json', '/etc/passwd', 'state.json'])
def test_errors_locate_the_rejected_reference_without_expanding_access(archive, invalid):
    run, state, history = normalize_archive(archive)
    tools = ResearchTools(run, state, history, {})
    with pytest.raises(ValueError) as failure:
        tools.handoff({'evidence_refs': [invalid]}, field='plans[1]')
    assert 'plans[1].evidence_refs[0]' in str(failure.value)
    assert repr(invalid) in str(failure.value)
    assert 'meta.references' in str(failure.value)
    with pytest.raises(ValueError) as failure:
        prepare_observations(state, history, [{'node_id': 0, 'observation': 'Finding',
            'scope': 'This evidence only.', 'evidence_refs': [invalid]}], 'fixture')
    assert 'observations[0].evidence_refs[0]' in str(failure.value)


@pytest.mark.parametrize('invalid', ['ambiguous', 'stale', 'missing', 'nonfinite'])
def test_id_convenience_cannot_bypass_existing_binding_checks(archive, invalid):
    run, state, history = normalize_archive(archive)
    event = state['nodes'][0]['evaluations'][0]; eid = event['evaluation_id']
    if invalid == 'ambiguous':state['nodes'][0]['evaluations'].append(copy.deepcopy(event))
    if invalid == 'stale':event['revision'] = 7
    if invalid == 'missing':(history / f'evaluations/{eid}/curve.json').unlink()
    if invalid == 'nonfinite':event['loss_mean'] = float('nan')
    observation = {'node_id': 0, 'observation': 'Finding', 'scope': 'Current-code evidence only.',
                   'evidence_refs': [eid]}
    with pytest.raises(ValueError):
        prepare_observations(state, history, [observation], 'fixture')
    if invalid in {'ambiguous', 'missing'}:
        with pytest.raises(ValueError):resolve_reference(eid, history, state)
    else:
        # Reading the published historical file remains possible in BOTH forms;
        # neither spelling can bind it as a valid current-code observation.
        assert resolve_reference(eid, history, state) == resolve_reference(
            f'evaluations/{eid}/curve.json', history, state)
        with pytest.raises(ValueError):
            prepare_observations(state, history, [{**observation,
                'evidence_refs': [f'evaluations/{eid}/curve.json']}], 'fixture')


def test_aliases_cannot_escape_and_reports_are_not_promoted_to_primary_evidence(archive):
    run, state, history = normalize_archive(archive)
    meta = read_json(history / 'meta.json')
    meta['references'].update(outside='../state.json', interpretation='nodes/node-0000/report.json')
    atomic_json(history / 'meta.json', meta)
    with pytest.raises(ValueError, match='escapes'):
        resolve_reference('outside', history, state)
    observation = {'node_id': 0, 'observation': 'Finding', 'scope': 'This evidence only.',
                   'evidence_refs': ['interpretation']}
    with pytest.raises(ValueError, match='not historical interpretation'):
        prepare_observations(state, history, [observation], 'fixture')
