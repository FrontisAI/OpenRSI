"""Read-only human views and immutable history inputs; no sessions are rewritten."""
from __future__ import annotations

import hashlib
import os
import shutil
import re
from pathlib import Path

from nanorsi.storage import atomic_json, canonical, digest, read_json
from nanorsi.search_materials import HISTORY_DIRECTORY

GLOBAL_FILES = ('meta.json', 'node_index.json', 'comparisons.json', 'experience_cards.jsonl', 'failure.json', 'scientific_capabilities.json')


def runtime_root(path):
    path = Path(path).resolve()
    marker = read_json(path / '.runtime/layout.json', {})
    return path / '.runtime' if marker.get('schema_version') == 2 else path


def public_root(path):
    path = Path(path).resolve()
    marker = read_json(path / 'layout.json', {})
    return path.parent if path.name == '.runtime' and marker.get('schema_version') == 2 else path


def create_runtime_layout(public):
    public = Path(public).resolve()
    runtime = public / '.runtime'
    runtime.mkdir(parents=True, exist_ok=False)
    atomic_json(runtime / 'layout.json', {'schema_version': 2, 'public_root': str(public),
        'runtime_root': str(runtime)})
    return runtime


def stored_path(run, path):
    """Resolve old host paths without rewriting historical instructions/transcripts."""
    run, path = Path(run).resolve(), Path(path)
    if path.exists():
        return path.resolve()
    public = public_root(run)
    if public != run and path.is_absolute() and path.is_relative_to(public):
        candidate = run / path.relative_to(public)
        if candidate.exists():
            return candidate.resolve()
    return path


def link(path, target):
    path, target = Path(path), Path(target)
    if not target.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(target, path.parent)
    if path.is_symlink():
        if os.readlink(path) == relative:
            return
        raise RuntimeError('view link points to unrelated material: ' + str(path))
    if path.exists():
        raise RuntimeError('refusing to replace real user material: ' + str(path))
    temporary = path.with_name(path.name + '.view-tmp')
    if temporary.exists() or temporary.is_symlink():
        raise RuntimeError('unexpected pending view link: ' + str(temporary))
    temporary.symlink_to(relative, target_is_directory=target.is_dir())
    temporary.replace(path)


def archive_node_view(run, node_id, archive):
    """Detach a returned, unimplemented node before its numeric ID is reused.

    Keep the previous view readable, with links rebased to the archived private
    files and a snapshot of any published package. Never relax link() ownership.
    """
    run, archive = Path(run).resolve(), Path(archive).resolve()
    name = f'node-{node_id:04d}'
    view = public_root(run) / name
    if not view.exists() and not view.is_symlink():
        return
    if view.is_symlink() or not view.is_dir():
        raise RuntimeError('unexpected node view: ' + str(view))
    destination = archive / 'public-view'
    if destination.exists():
        raise RuntimeError('returned node view already archived: ' + str(destination))
    archive.mkdir(parents=True, exist_ok=True)
    private, package = run / 'nodes' / name, run / HISTORY_DIRECTORY / 'nodes' / name
    links = [(p.relative_to(view), p.resolve()) for p in view.rglob('*') if p.is_symlink()]
    if package.is_dir():
        shutil.copytree(package, archive / 'science-package', symlinks=True)
    atomic_json(archive / 'public-view-links.json',
                {str(name): str(target) for name, target in links})
    view.rename(destination)
    for name, target in links:
        if target.is_relative_to(private):
            target = archive / target.relative_to(private)
        elif target.is_relative_to(package):
            target = archive / 'science-package' / target.relative_to(package)
        path = destination / name
        path.unlink()
        path.symlink_to(os.path.relpath(target, path.parent))


def stage_view(destination, call, run=None, context=None):
    if not (call / 'instruction.json').is_file():
        return
    for name in ('instruction.json', 'receipt.json'):
        link(destination / name, call / name)
    if (call / 'call-context.json').is_file():
        link(destination / 'context.json', call / 'call-context.json')
    elif context:
        atomic_json(destination / 'context.json', context)
    instruction = read_json(call / 'instruction.json', {}).get('instruction', '')
    identity = re.search(r'Exact history input snapshot: ([0-9a-f]{64})', instruction)
    if run is not None and identity:
        internal = Path(run) if public_root(run) != Path(run).resolve() else Path(run) / '.runtime'
        link(destination / 'history', internal / 'history-snapshots' / identity[1])


def remove_session_links(view, run):
    # Older views linked directly to private transcripts. Only detach symlinks
    # with the generated display name and matching private target.
    private_nodes = run / 'nodes' / view.name
    for pattern, target_name in (
        ('planning/session.json', 'native-session.json'),
        ('design/api-r*/session.json', 'native-session.json'),
        ('design/api-r*/output.json', 'response.json'),
        ('design/api-r*/response-*.json', None),
        ('*/stage-*/stream.jsonl', 'stream.jsonl'),
    ):
        for path in view.glob(pattern):
            if not path.is_symlink():
                continue
            target = path.resolve()
            owner = run / 'planning' if path.relative_to(view).parts[0] == 'planning' else private_nodes
            if target.is_relative_to(owner.resolve()) and target.name == (target_name or path.name):
                path.unlink()


def refresh_views(run, state):
    run = Path(run); public = public_root(run)
    history = run / HISTORY_DIRECTORY
    for name in GLOBAL_FILES:
        if name == 'failure.json' and not (history/name).exists():
            view = public/name
            if view.is_symlink() and view.resolve() == (history/name).resolve():
                view.unlink()
            continue
        link(public / name, history / name)
    for node in state['nodes']:
        view = public / f"node-{node['node_id']:04d}"
        private = run / 'nodes' / f"node-{node['node_id']:04d}"
        remove_session_links(view, run)
        link(view / 'package', history / 'nodes' / f"node-{node['node_id']:04d}")
        for design in sorted((private / 'api-design').glob('r*')):
            for display, name in (('input.json', 'request.json'), ('receipt.json', 'receipt.json')):
                if (design/name).exists():
                    link(view / 'design' / ('api-' + design.name) / display, design / name)
        for call in sorted((private / 'cc').glob('stage-*')):
            parts = call.name.split('-', 2)
            if len(parts) == 3 and parts[2] in {'design', 'repair', 'report'}:
                context = None
                if parts[2] == 'report':
                    started = read_json(call / 'receipt.json', {}).get('started_at', '')
                    eligible = [e for e in node.get('evaluations', []) if e.get('finished_at', '') and e['finished_at'] <= started]
                    event = eligible[-1] if eligible else None
                    context = {'basis': 'inferred from evaluation completion before this call; not a recorded target',
                               'evaluation_id': event.get('evaluation_id') if event else None,
                               'n': event.get('n') if event else None}
                stage_view(view / parts[2] / call.name, call, run, context)
        research = node.get('plan', {}).get('research_session', {})
        planner = research.get('planning_directory')
        if planner:
            planner = stored_path(run, planner)
            if not planner.resolve().is_relative_to(run.resolve()):
                raise RuntimeError('planning view escaped run')
            if research.get('backend') == 'api':
                link(view / 'planning' / 'handoff.json', run / research['handoff'])
            for call in sorted(planner.glob('stage-*-planning')):
                finished = read_json(call / 'receipt.json', {}).get('finished_at')
                # A later portfolio feedback call cannot have been inherited by an
                # already-created child. Preserve it only on subsequent children.
                if finished and node.get('created_at') and finished <= node['created_at']:
                    stage_view(view / 'planning' / call.name, call, run)
        for evaluation in node.get('evaluations', []):
            out = view / 'evaluations' / evaluation['evaluation_id']
            directory = run / 'evaluations' / evaluation['evaluation_id']
            for name in ('receipt.json', 'stdout.log'):
                link(out / name, directory / name)
            if evaluation.get('native_log_path'):
                link(out / 'native.log', run / evaluation['native_log_path'])
            link(out / 'assessment', history / 'evaluations' / evaluation['evaluation_id'])


def snapshot_history(run, history, owner, label):
    """Freeze exact global files and the visible immutable package set for FUTURE stages."""
    run, history, owner = Path(run), Path(history), Path(owner)
    files = {name: digest(history / name) for name in GLOBAL_FILES if (history / name).is_file()}
    packages = {}
    for group in ('nodes', 'evaluations'):
        packages[group] = {str(p.relative_to(history / group)): digest(p)
                           for p in sorted((history / group).rglob('*')) if p.is_file()}
    diffs = {p.name: digest(p) for p in sorted((history / 'source-diffs').glob('*.json'))}
    identity = {'schema_version': 3, 'files': files, 'packages': packages, 'source_diffs': diffs}
    key = hashlib.sha256(canonical(identity).encode()).hexdigest()
    internal = run if public_root(run) != run.resolve() else run / '.runtime'
    target = internal / 'history-snapshots' / key
    if not target.exists():
        target.mkdir(parents=True, exist_ok=False)
        for name in files:
            shutil.copyfile(history / name, target / name)
            (target / name).chmod(0o444)
        for group, entries in packages.items():
            # Include screen receipts/curves even when there is no eight-seed report.
            # Relative aliases stay aliases, immutable files share their actual bytes.
            source = history / group
            if source.is_dir():
                shutil.copytree(source, target / group, symlinks=True, copy_function=os.link)
            else:
                (target / group).mkdir()
        (target / 'source-diffs').mkdir()
        for name in diffs:
            shutil.copyfile(history / 'source-diffs' / name, target / 'source-diffs' / name)
            (target / 'source-diffs' / name).chmod(0o444)
        atomic_json(internal / 'history-snapshot-manifests' / (key + '.json'),
                    {'snapshot_id': key, **identity, 'scope': 'content hashes of the scientific input snapshot'})
    for name, sha in files.items():
        if digest(target / name) != sha:
            raise RuntimeError('history input snapshot changed')
    for group, entries in packages.items():
        for name, sha in entries.items():
            if digest(target / group / name) != sha:
                raise RuntimeError('history package snapshot changed')
    for name, sha in diffs.items():
        if digest(target / 'source-diffs' / name) != sha:
            raise RuntimeError('history source-diff snapshot changed')
    atomic_json(owner / 'materials' / (label + '.json'), {'snapshot_id': key, 'mounted_as': '/history', 'host_path': str(target.resolve()),
                                                       'visible_packages': {g: list(entries) for g, entries in packages.items()},
                                                       'files': files, 'historical_snapshots_backfilled': False})
    return target, key
