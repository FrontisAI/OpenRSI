"""Offline regressions for the real N18 handoff collision; no model or GPU."""
import copy
import os

import pytest

from nanorsi.research_views import archive_node_view, create_runtime_layout, link, refresh_views
from nanorsi.search import Search
from nanorsi.search_materials import HISTORY_DIRECTORY


def layout(tmp_path):
    public = tmp_path / 'run'
    run = create_runtime_layout(public)
    private = run / 'nodes/node-0018'
    private.mkdir(parents=True)
    (private / 'intent-error.json').write_text('old delivery')
    old = run / 'planning/round-00010'
    new = run / 'planning/round-00011'
    for directory in (old, new):
        (directory / 'handoffs').mkdir(parents=True)
        (directory / 'handoffs/portfolio-1.json').write_text(directory.name)
        (directory / 'native-session.json').write_text('{}')
    package = run / HISTORY_DIRECTORY / 'nodes/node-0018'
    package.mkdir(parents=True)
    (package / 'pending.txt').write_text('old package')
    view = public / 'node-0018'
    link(view / 'package', package)
    link(view / 'planning/handoff.json', old / 'handoffs/portfolio-1.json')
    link(view / 'planning/session.json', old / 'native-session.json')
    link(view / 'design/error.json', private / 'intent-error.json')
    (view / 'human-note.txt').write_text('preserve this note')
    proposal = {'operation': 'improve_direction', 'primary_node': 13,
                'intent_text': 'Test an optimizer mechanism.', 'research_session': {
                    'backend': 'api', 'planning_directory': str(old),
                    'handoff': str((old / 'handoffs/portfolio-1.json').relative_to(run))}}
    node = {'node_id': 18, 'plan_id': 'round-00010-slot-2', 'revision': 0,
            'plan': proposal, 'evaluations': []}
    return public, run, private, package, old, new, node


def test_returned_node_id_can_be_reused_without_stale_views(tmp_path):
    public, run, private, package, old, new, node = layout(tmp_path)
    search = Search.__new__(Search)
    search.run, search.state = run, {'nodes': [node]}
    search.event = lambda *args, **kwargs: None
    search.save = lambda: None
    search.return_intent_to_planning(node['plan'], node['plan_id'], 'No concrete edit.', [])
    archive = run / 'intent-errors/round-00010-slot-2'
    assert not (public / 'node-0018').exists()
    assert not private.exists()
    assert search.state['nodes'] == []
    assert (archive / 'public-view/planning/handoff.json').resolve() == old / 'handoffs/portfolio-1.json'
    assert (archive / 'public-view/design/error.json').read_text() == 'old delivery'
    assert (archive / 'public-view/human-note.txt').read_text() == 'preserve this note'
    (package / 'pending.txt').write_text('new package')
    assert (archive / 'public-view/package/pending.txt').read_text() == 'old package'
    reused = copy.deepcopy(node)
    reused['plan']['research_session'].update(planning_directory=str(new),
        handoff=str((new / 'handoffs/portfolio-1.json').relative_to(run)))
    refresh_views(run, {'nodes': [reused]})
    assert (public / 'node-0018/planning/handoff.json').resolve() == new / 'handoffs/portfolio-1.json'
    assert not (public / 'node-0018/planning/session.json').is_symlink()
    assert (new / 'native-session.json').is_file()


def test_refresh_prunes_raw_session_links_and_keeps_deliverables(tmp_path):
    public, run, private, _, planner, _, node = layout(tmp_path)
    view = public / 'node-0018'
    design = private / 'api-design/r0'
    stage = private / 'cc/stage-001-repair'
    design.mkdir(parents=True)
    stage.mkdir(parents=True)
    raw_links = [(view / 'planning/session.json', planner / 'native-session.json')]
    for display, target in [('session.json', 'native-session.json'), ('output.json', 'response.json'),
                            ('response-1.json', 'response-1.json')]:
        raw_links.append((view / 'design/api-r0' / display, design / target))
    raw_links.append((view / 'repair' / stage.name / 'stream.jsonl', stage / 'stream.jsonl'))
    for path, target in raw_links:
        target.write_text('private transcript')
        link(path, target)
    for target in (design / 'request.json', design / 'receipt.json', stage / 'instruction.json'):
        target.write_text('{}')
    for _ in range(2):
        refresh_views(run, {'nodes': [node]})
        for path, target in raw_links:
            assert not path.is_symlink()
            assert target.read_text() == 'private transcript'
        assert (view / 'design/api-r0/receipt.json').resolve() == design / 'receipt.json'
        assert (view / 'planning/handoff.json').is_file()
        assert (view / 'package/pending.txt').is_file()


def test_recover_already_returned_view_without_moving_current_node(tmp_path):
    public, run, private, package, old, new, node = layout(tmp_path)
    archive = run / 'intent-errors/round-00010-slot-2'
    archive.parent.mkdir()
    private.rename(archive)
    private.mkdir()
    (private / 'current-plan.json').write_text('new intent remains unchanged')
    archive_node_view(run, 18, archive)
    assert (private / 'current-plan.json').read_text() == 'new intent remains unchanged'
    assert (archive / 'public-view/design/error.json').read_text() == 'old delivery'
    archive_node_view(run, 18, archive)  # absent public view is an idempotent no-op


@pytest.mark.parametrize('key', ['code_path', 'evaluations', 'revision'])
def test_implemented_candidate_cannot_be_withdrawn(tmp_path, key):
    public, run, private, package, old, new, node = layout(tmp_path)
    node[key] = {'code_path': 'source.py', 'evaluations': [{'completed': True}], 'revision': 1}[key]
    search = Search.__new__(Search)
    search.run, search.state = run, {'nodes': [node]}
    with pytest.raises(RuntimeError, match='after implementation'):
        search.return_intent_to_planning(node['plan'], node['plan_id'], 'error', [])
    assert (public / 'node-0018/planning/handoff.json').resolve() == old / 'handoffs/portfolio-1.json'
    assert private.is_dir()


def test_unrelated_link_and_real_material_guards_remain_strict(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.write_text('a'); b.write_text('b')
    view = tmp_path / 'view'
    link(view, a)
    with pytest.raises(RuntimeError, match='unrelated material'):
        link(view, b)
    assert os.readlink(view) == 'a'
    real = tmp_path / 'real'
    real.write_text('user material')
    with pytest.raises(RuntimeError, match='real user material'):
        link(real, a)
    assert real.read_text() == 'user material'
