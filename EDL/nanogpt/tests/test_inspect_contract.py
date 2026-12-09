"""Offline native query contracts; no model, CC or GPU calls."""
import copy

import pytest

from nanorsi.oec_loop import INSPECT, ResearchTools, inspect_selectors, tools_for_stage
from nanorsi.storage import read_json
from tests.oec_fixtures import archive
from tests.test_facts_first import add_node, normalize_archive


def toolbox(archive):
    node, history = add_node(archive)
    run, state, _ = archive
    return ResearchTools(run, state, history, {}), node, history


@pytest.mark.parametrize('kind', ['node', 'intent'])
def test_batch_is_ordered_complete_and_matches_single_queries(archive, kind):
    tools, _, _ = toolbox(archive)
    batch = tools.inspect(kind, node_ids=[1, 0, 1])['items']
    assert [i['node_id'] for i in batch] == [1, 0]
    for item in batch:
        assert {k: v for k, v in item.items() if k != 'node_id'} == tools.inspect(kind, node_id=item['node_id'])
    assert tools.inspect(kind, node_id=1, node_ids=[1])['items'][0] == batch[0]


@pytest.mark.parametrize('kind', ['node', 'intent', 'comparisons'])
def test_missing_selector_is_not_reported_as_unknown_node(archive, kind):
    tools, _, _ = toolbox(archive)
    with pytest.raises(ValueError) as caught:
        tools.inspect(kind)
    error = str(caught.value)
    assert f'inspect(kind={kind}) requires node_id or node_ids' in error
    assert 'example:' in error and 'retain the scientific decision' in error
    assert 'unknown node_id' not in error
    if kind == 'comparisons':
        assert 'or family' in error


@pytest.mark.parametrize('ids', [[], [True], [1.0], ['1'], '1'])
def test_invalid_batch_is_rejected_before_any_reads(archive, ids, monkeypatch):
    tools, _, _ = toolbox(archive)
    monkeypatch.setattr(tools, 'read_object', lambda *a, **k: pytest.fail('Invalid query must not read evidence'))
    with pytest.raises(ValueError, match='nonempty list of integer'):
        tools.inspect('node', node_ids=ids)


def test_conflicting_and_unknown_ids_do_not_silently_change_selection(archive, monkeypatch):
    tools, _, _ = toolbox(archive)
    with pytest.raises(ValueError, match='conflicting selectors'):
        tools.inspect('node', node_id=0, node_ids=[1])
    monkeypatch.setattr(tools, 'read_object', lambda *a, **k: pytest.fail('Validate the complete batch before reading'))
    with pytest.raises(ValueError, match='unknown node_id'):
        tools.inspect('node', node_ids=[0, 999])


def test_singleton_alias_and_family_filters_intersect(archive):
    tools, node, history = toolbox(archive)
    family = node['method_families'][0]
    assert tools.inspect('index', node_id=1) == tools.inspect('index', node_ids=[1])
    assert [n['node_id'] for n in tools.inspect('index', node_id=1)['nodes']] == [1]
    assert tools.inspect('family', family=family, node_id=1) == tools.inspect('family', family=family, node_ids=[1])
    by_id = tools.inspect('comparisons', node_id=1)
    assert by_id == tools.inspect('comparisons', node_ids=[1])
    assert by_id == tools.inspect('comparisons', family=family, node_ids=[1])
    empty = tools.inspect('comparisons', family='nonexistent', node_ids=[1])
    for group in ('config_only', 'steps_only', 'mixed_or_unknown'):
        assert not empty[group]
    original = read_json(history / 'comparisons.json')
    for group in ('config_only', 'steps_only', 'mixed_or_unknown'):
        assert by_id[group] == [x for x in original[group] if 1 in (x['before_node'], x['after_node'])]


def test_failure_selector_and_unresolved_default(archive):
    tools, _, _ = toolbox(archive)
    assert 'unresolved' in tools.inspect('failures')
    assert tools.inspect('failures', node_ids=[1])['items'] == [
        {'node_id': 1, **tools.inspect('failures', node_id=1)}]


@pytest.mark.parametrize('args', [
    {'kind': 'curve', 'node_ids': [0], 'evaluation_id': 'eval-baseline'},
    {'kind': 'node', 'family': 'test', 'node_id': 0},
    {'kind': 'comparisons', 'evaluation_id': 'eval-baseline', 'node_id': 0},
])
def test_unused_selector_is_not_silently_ignored(archive, args):
    tools, _, _ = toolbox(archive)
    with pytest.raises(ValueError, match='does not use'):
        tools.inspect(**args)


def test_schema_and_execution_agree_about_required_and_allowed_fields():
    # JSON Schema is only a test dependency, not a new production dependency.
    jsonschema = pytest.importorskip('jsonschema')
    schema = INSPECT['input_schema']
    jsonschema.Draft202012Validator.check_schema(schema)
    valid = [
        {'kind': 'node', 'node_ids': [0, 1]}, {'kind': 'intent', 'node_id': 1},
        {'kind': 'comparisons', 'node_ids': [1]}, {'kind': 'comparisons', 'family': 'muon'},
        {'kind': 'curve', 'evaluation_id': 'eval-id'}, {'kind': 'family', 'family': 'muon'},
        {'kind': 'index'}, {'kind': 'failures'}, {'kind': 'reference', 'ref': 'meta.json'},
    ]
    for args in valid:
        jsonschema.validate(args, schema)
        inspect_selectors(args['kind'], {k: v for k, v in args.items() if k != 'kind'})
    invalid = [
        {'kind': 'node'}, {'kind': 'intent'}, {'kind': 'comparisons'},
        {'kind': 'curve'}, {'kind': 'family'}, {'kind': 'reference'},
        {'kind': 'node', 'node_ids': []},
        {'kind': 'curve', 'node_ids': [0], 'evaluation_id': 'eval-id'},
    ]
    for args in invalid:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(args, schema)
        with pytest.raises(ValueError):
            inspect_selectors(args['kind'], {k: v for k, v in args.items() if k != 'kind'})


def test_feedback_uses_same_inspect_contract_without_mutating_tools():
    before = copy.deepcopy(INSPECT)
    assert tools_for_stage()[0] == tools_for_stage({'slot': 1})[0] == before
    assert INSPECT == before


def test_evidence_and_scientific_boundaries_are_unchanged(archive):
    run, state, history = normalize_archive(archive)
    tools = ResearchTools(run, state, history, {})
    with pytest.raises(ValueError):
        tools.inspect('reference', ref='../state.json')
    with pytest.raises(ValueError, match='diagnostic_reason'):
        tools.inspect('reference', ref='evaluations/eval-baseline/receipt.json')
    assert tools.inspect('curve', evaluation_id='eval-baseline')['content']
    with pytest.raises(ValueError, match='unknown evaluation_id'):
        tools.inspect('curve', evaluation_id='missing')
