import copy
import json
from pathlib import Path

from nanorsi.search_materials import scientific_projection, publish_search_history, AUDIT_KEYS
from nanorsi.storage import atomic_json, digest, read_json
from nanorsi.research_views import (runtime_root, public_root, create_runtime_layout,
                                   stored_path, snapshot_history, refresh_views)


def report():
    return {'node_id': 0, 'revision': 0, 'parent_ids': [], 'operation': 'baseline',
            'science': {'method': {'family': 'f', 'summary': 'actual method', 'tags': []},
                        'lessons': [{'observation': 'measured', 'scope': 'single seed'}], 'limitations': []},
            'experiment': {'train_steps': 3290, 'protocol_valid': True,
                           'results': [{'evaluation_id': 'e0', 'n': 1, 'loss_mean': 3.27723, 'seeds': [12648430]}]},
            'execution': {'token_usage': {'input_tokens': 999}, 'stage_seconds': {'design': [5]},
                          'repair_history': [{'stage': 'design', 'error': 'missing file', 'at': 'old'}]}}


def history(root):
    root.mkdir(parents=True)
    for name in ('meta.json', 'node_index.json', 'comparisons.json'):
        atomic_json(root / name, {'resources': {'output_tokens': 999}, 'science_fact': True})
    atomic_json(root / 'failure.json', [])
    atomic_json(root / 'scientific_capabilities.json', {'memory_roles': {}})
    atomic_json(root / 'nodes/node-0000/report.json', report())
    code = root / 'nodes/node-0000/source/train_gpt_simple.py'
    code.parent.mkdir(); code.write_text('train_steps = 3290\n')
    atomic_json(root / 'nodes/node-0000/details/evidence.json',
                {'evaluations': report()['experiment']['results']})
    atomic_json(root / 'nodes/node-0000/details/phase-receipts.json', [{'wall_seconds': 3}])
    return root


def test_projection_preserves_science_and_repairs_not_resource_accounting():
    raw = report(); before = copy.deepcopy(raw); lean = scientific_projection(raw)
    assert raw == before
    assert lean['experiment'] == raw['experiment'] and lean['science'] == raw['science']
    assert lean['execution'] == {'repair_history': raw['execution']['repair_history']}
    assert 'token_usage' not in json.dumps(lean) and 'stage_seconds' not in json.dumps(lean)


def test_projection_separates_resources_from_context_and_metainfo():
    out = scientific_projection({'resources': {'input_tokens': 1}, 'record': {'train_steps': 3200, 'loss_mean': 3.277},
                                 'execution': {'repairs': [{'error': 'NaN'}], 'failure': 'NaN', 'token_usage': {}}})
    assert 'resources' not in out and out['record']['train_steps'] == 3200
    assert out['execution']['failure'] == 'NaN'


def test_projected_package_does_not_change_immutable_original(tmp_path):
    audit = history(tmp_path / 'history'); sha = digest(audit / 'nodes/node-0000/report.json')
    lean = publish_search_history(tmp_path, audit)
    assert digest(audit / 'nodes/node-0000/report.json') == sha
    card = json.loads((lean / 'experience_cards.jsonl').read_text())
    assert card['findings'][0]['observations'] == report()['science']['lessons']
    assert card['method_family'] == report()['science']['method']['family']
    projected = read_json(lean / card['report_ref'])
    assert projected['lessons'] == report()['science']['lessons']
    assert projected['method']['summary'] == report()['science']['method']['summary']
    assert projected['results'][0]['loss_mean'] == 3.27723
    receipt = read_json(lean/projected['results'][0]['receipt_ref'])
    assert receipt['seeds'] == [12648430]
    assert 'token_usage' not in (lean / 'nodes/node-0000/details/evidence.json').read_text()
    assert not (lean / 'nodes/node-0000/details/phase-receipts.json').exists()
    assert (lean / 'nodes/node-0000/source/train_gpt_simple.py').read_bytes() == (audit / 'nodes/node-0000/source/train_gpt_simple.py').read_bytes()
    publish_search_history(tmp_path, audit)


def test_runtime_resolution_keeps_public_root_clean_and_resolves_old_paths(tmp_path):
    public = tmp_path / 'run'; public.mkdir(); internal = create_runtime_layout(public)
    assert runtime_root(public) == internal and public_root(internal) == public
    path = internal / 'planning/round-00003/cc'; path.mkdir(parents=True)
    old = public / 'planning/round-00003/cc'
    assert stored_path(internal, str(old)) == path
    assert not old.exists() and list(public.iterdir()) == [internal]


def test_real_stage_view_links_exact_immutable_scientific_input(tmp_path):
    public = tmp_path / 'run'; public.mkdir(); internal = create_runtime_layout(public)
    audit = history(internal / 'history'); lean = publish_search_history(internal, audit)
    session = internal / 'planning/round-00001/cc'; session.mkdir(parents=True)
    snap, identity = snapshot_history(internal, lean, session, 'portfolio-stage-0')
    stage = session / 'stage-000-planning'; stage.mkdir()
    atomic_json(stage / 'instruction.json', {'instruction': 'Exact history input snapshot: ' + identity})
    atomic_json(stage / 'receipt.json', {'status': 'complete', 'finished_at': '2026-10-12T00:00:00+00:00'})
    (stage / 'stream.jsonl').write_text('actual conversation\n')
    state = {'nodes': [{'node_id': 0, 'created_at': '2026-10-12T00:00:01+00:00',
                        'plan': {'research_session': {'planning_directory': str(session)}}, 'evaluations': []}]}
    refresh_views(internal, state)
    displayed = public / 'node-0000/planning/stage-000-planning/history'
    assert displayed.resolve() == snap.resolve()
    assert not (displayed.parent / 'stream.jsonl').is_symlink()
    assert (stage / 'stream.jsonl').is_file()
    assert 'token_usage' not in (displayed / 'experience_cards.jsonl').read_text()
    assert (public / 'node-0000/package').resolve() == lean / 'nodes/node-0000'
    assert not (public / 'node-0000/materials').exists()
    assert not (internal / '.runtime').exists()


def test_scientific_snapshot_stays_frozen_after_later_publication(tmp_path):
    audit = history(tmp_path / 'history'); lean = publish_search_history(tmp_path, audit)
    snap, _ = snapshot_history(tmp_path, lean, tmp_path / 'owner', 'first')
    sha = digest(snap / 'meta.json')
    atomic_json(audit / 'meta.json', {'science_fact': 'next', 'resources': {'output_tokens': 1000}})
    publish_search_history(tmp_path, audit)
    assert digest(snap / 'meta.json') == sha and read_json(lean / 'meta.json')['science_fact'] == 'next'
