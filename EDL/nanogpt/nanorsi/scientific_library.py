"""Canonical middle-layer evidence, with relative aliases instead of duplicate files."""
import os
import re
import shutil
from pathlib import Path

from nanorsi.storage import atomic_json, canonical, digest, read_json
from nanorsi.report_guard import baseline_science, gate_facts
from nanorsi.report_display import assemble_report


def alias(path, target):
    path, target = Path(path), Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(target, path.parent)
    if path.is_symlink():
        if os.readlink(path) != relative:
            raise RuntimeError('unrelated scientific alias: ' + str(path))
        return
    if path.exists():
        raise RuntimeError('refusing to replace scientific evidence: ' + str(path))
    path.symlink_to(relative, target_is_directory=target.is_dir())


def cpu_checks(values):
    selected = []
    for value in values:
        command = value.get('command', {}).get('command', '')
        # Preserve substantive Python/math, diffs, compilation and uncertain checks.
        commands = re.split(r'&&|;|\|\||\n|\|', command)
        names = [re.sub(r'^\s*(?:\w+=\S+\s+)*', '', x).strip().split(' ')[0] for x in commands if x.strip()]
        inventory = {'ls', 'pwd', 'stat', 'du', 'find', 'md5sum', 'sha256sum', 'wc', 'echo', 'true'}
        if names and all(n in inventory for n in names):
            continue
        if names and all(n in inventory|{'cat','head','tail'} for n in names) and re.search(r'train_gpt_simple\.py|proposal\.json',command):
            continue  # Complete source/submission readback is already available once.
        item = {k: value[k] for k in ('phase', 'command', 'is_error', 'output', 'scope') if k in value}
        if isinstance(item.get('output'), str):
            item['output'] = '\n'.join(line for line in item['output'].splitlines()
                if not re.match(r'^(?:total \d+$|[d-][rwx-]{9}\s|[0-9a-f]{32,64}\s+[*\w/])', line))
        selected.append(item)
    return selected


def scientific_intent(value):
    # Classification belongs to implemented code, not a planner's internal placeholder.
    return {k: v for k, v in (value or {}).items()
            if k not in {'source_hashes', 'research_session', 'method_families'}}


def technical_failure(value):
    """Keep the actual failure and diagnostic traceback, not a pasted training log."""
    result = {k: v for k, v in value.items() if k not in {'at', 'log_tail'}}
    lines = (value.get('log_tail') or '').splitlines()
    first = next((i for i, line in enumerate(lines) if 'Traceback (most recent call last)' in line), None)
    if first is not None:
        result['diagnostic'] = '\n'.join(lines[first:])
    else:
        errors = [line for line in lines if re.search(r'Error:|Exception:|CUDA error|NCCL.*error|out of memory|FAILED|SIG[A-Z]+', line)]
        if errors:result['diagnostic'] = '\n'.join(errors)
    return result


def citations(science, node_id=None, evaluations=None, nodes=None, parents=None):
    def prose(value):
        if isinstance(value, dict):return {k: prose(v) for k,v in value.items()}
        if isinstance(value, list):return [prose(v) for v in value]
        if isinstance(value, str):
            return re.sub(r'(?:\s+under)?\s+(?:pinned SHA|code_sha256)\s+[0-9a-f]{8,64}\b', '', value)
        return value
    science = prose(dict(science or {}))
    # JSON line offsets no longer apply after projection. Code line offsets remain valid.
    if 'evidence' in science:
        selected = []
        for original in science['evidence']:
            if re.search(r'code_sha256\s+[0-9a-f]{64}\s+pins',original):
                continue  # Identity already appears once in the measured receipt.
            text = re.sub(r'(\b[\w./-]+\.json):\d+(?:[-,]\d+)*',r'\1',original)
            text = re.sub(r',?\s*training_seconds\s+\d+(?:\.\d+)?','',text)
            text = re.sub(r',?\s*pinned SHA [0-9a-f]+','',text)
            if node_id is not None:
                text = re.sub(r'^/?(?:review-evidence/)?','',text)
                match = re.match(r'([^\s:]+)(.*)',text)
                if match:
                    path,rest = match.groups(); base = f'nodes/node-{node_id:04d}'
                    if path.startswith('workspace/') or path.startswith('/workspace/'):
                        path = base+'/source/'+path.split('/')[-1]
                    elif path.startswith('attempts/'):
                        path = base+'/revisions/'+'/'.join(path.split('/')[2:])
                    elif path in {'cpu-tests.json','intent.json'}:
                        path = base+'/details/'+path
                    elif path.startswith('parents/'):
                        parent = int(path.split('/')[1].split('-')[-1])
                        parent_events = (nodes or {}).get(parent,{}).get('evaluations',[])
                        screens = [e for e in parent_events if e.get('n')==1 and e.get('completed')]
                        if 'curve' in rest.lower() and screens:
                            path = 'evaluations/'+screens[-1]['evaluation_id']+'/curve.json'
                        else:path = 'nodes/node-%04d/'%parent+'/'.join(path.split('/')[2:])
                    elif path == 'family-profiles.json' and parents:
                        path = 'nodes/node-%04d/report.json'%parents[0]
                    elif path in {'evidence.json','details/evidence.json'}:
                        events = evaluations or []
                        explicit = next((e for e in events if e['evaluation_id'] in rest),None)
                        screen = next((e for e in reversed(events) if e.get('n')==1 and e.get('completed')),None)
                        event = explicit or screen
                        if event and re.search(r'curve|curve point',rest,re.I):
                            path = 'evaluations/'+event['evaluation_id']+'/curve.json'
                        elif event and re.search(r'loss_mean|trial|evaluation|receipt',rest,re.I):
                            path = 'evaluations/'+event['evaluation_id']+'/receipt.json'
                        else:path = base+'/details/evidence.json'
                    text=path+rest
            selected.append(text)
        science['evidence'] = list(dict.fromkeys(selected))
    if isinstance(science.get('limitations'), list):
        science['limitations'] = list(dict.fromkeys(science['limitations']))
    if isinstance(science.get('lessons'), list):
        science['lessons'] = list({canonical(x): x for x in science['lessons']}.values())
    if isinstance(science.get('method', {}).get('tags'), list):
        science['method']['tags'] = list(dict.fromkeys(science['method']['tags']))
    return science


def publish_packages(run, audit, target, state, project):
    run, audit, target = Path(run), Path(audit), Path(target)
    nodes = {n['node_id']: n for n in (state or {}).get('nodes', [])}
    packages = {int(p.name.split('-')[-1]): p for p in (audit/'nodes').glob('node-*') if (p/'report.json').is_file()}
    code_by_hash = {}
    # Existing canonical sources seed the registry on incremental publication.
    for p in sorted((target/'nodes').glob('*/source/train_gpt_simple.py')):
        if p.is_file(): code_by_hash.setdefault(digest(p), p.resolve())

    def code(source, destination):
        sha = digest(source)
        if destination.exists():
            if digest(destination) != sha: raise RuntimeError('scientific source identity changed')
            return
        if sha in code_by_hash:
            alias(destination, code_by_hash[sha])
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            code_by_hash[sha] = destination

    for i, package in sorted(packages.items()):
        code(package/'source/train_gpt_simple.py', target/'nodes'/package.name/'source/train_gpt_simple.py')
    # Do not publish a pending node's mutable revision as its immutable final source.
    # Its own stage workspace supplies current source until the node is published.
    events = {}
    for package in [*packages.values(), *(p for p in (audit/'evaluations').glob('*') if (p/'report.json').is_file())]:
        evidence = read_json(package/'details/evidence.json', {})
        for event in evidence.get('evaluations', []):events[event['evaluation_id']] = event
    for node in nodes.values():
        for event in node.get('evaluations', []):
            events[event['evaluation_id']] = event
    receipt_keys = ('evaluation_id', 'revision', 'kind', 'n', 'seeds', 'train_steps',
        'code_sha256', 'protocol_valid', 'completed', 'status', 'exit_code', 'trials',
        'loss_mean', 'loss_std', 'passes_record_bar', 'was_record_at_completion', 'failure', 'failure_origin',
        'evaluation_protocol', 'new_seed_count', 'reused_seed_count', 'measurement_reuse_only',
        'measurement_refs', 'failure_detail', 'reused_from')
    for eid, event in events.items():
        directory = target/'evaluations'/eid; directory.mkdir(parents=True, exist_ok=True)
        receipt = project({k: event[k] for k in receipt_keys if k in event})
        receipt.update(gate_facts(event))
        receipt['curve_ref'] = f'evaluations/{eid}/curve.json'
        atomic_json(directory/'receipt.json', receipt)
        atomic_json(directory/'curve.json', project(event.get('curve', [])))

    for i, package in sorted(packages.items()):
        out = target/'nodes'/package.name; details = out/'details'; details.mkdir(exist_ok=True)
        original = read_json(package/'report.json'); evidence = project(read_json(package/'details/evidence.json', {}))
        intent = scientific_intent(original.get('intent', evidence.get('original_intent')))
        atomic_json(details/'intent.json', intent)
        full = project(original); full.pop('intent', None); full['intent_ref'] = f'nodes/{package.name}/details/intent.json'
        node = nodes.get(i,{})
        full['science'] = citations(full.get('science'),i,node.get('evaluations',[]),nodes,original.get('parent_ids',[]))
        if (not original.get('evidence_policy') and full.get('operation') == 'baseline' and not full['science'].get('lessons') and node
                and any(e.get('kind') == 'baseline_calibration' and e.get('completed') for e in node.get('evaluations', []))):
            full['science']['lessons'] = baseline_science(node)['lessons']
            full['science']['limitations'] = [x for x in full['science'].get('limitations', [])
                if x != 'Single-seed calibration is not eight-seed certification or proof of every branch.']
        for result in full.get('experiment', {}).get('results', []):
            result.pop('seeds', None); result.pop('final_losses', None)
            result['receipt_ref'] = f"evaluations/{result['evaluation_id']}/receipt.json"
            result.update(gate_facts(events.get(result['evaluation_id'])))
        atomic_json(out/'report.json', assemble_report(full, intent=intent))
        evidence.pop('original_intent', None); evidence.pop('delivery_history', None)
        evidence['intent_ref'] = full['intent_ref']
        evidence['evaluations'] = [{'evaluation_id': e['evaluation_id'], 'receipt_ref': f"evaluations/{e['evaluation_id']}/receipt.json",
                                   'curve_ref': f"evaluations/{e['evaluation_id']}/curve.json"} for e in evidence.get('evaluations', [])]
        atomic_json(details/'evidence.json', evidence)
        checks = cpu_checks(read_json(package/'details/cpu-tests.json', []))
        atomic_json(details/'cpu-tests.json', checks)
        for parent in original.get('parent_ids', []):
            if parent in packages:alias(details/'parents'/f'node-{parent:04d}', target/'nodes'/f'node-{parent:04d}')
        for revision in sorted((package/'details/attempts/submissions').glob('r*')):
            version = out/'revisions'/revision.name; version.mkdir(parents=True, exist_ok=True)
            if (revision/'train_gpt_simple.py').is_file():code(revision/'train_gpt_simple.py', version/'train_gpt_simple.py')
            if (revision/'proposal.txt').is_file():shutil.copyfile(revision/'proposal.txt', version/'proposal.txt')
            if (revision/'proposal.json').is_file():atomic_json(version/'proposal.json', project(read_json(revision/'proposal.json')))
            alias(details/'attempts/submissions'/revision.name, version)
            alias(details/'attempts/snapshots'/revision.name, version)
        for event in read_json(package/'details/evidence.json', {}).get('evaluations', []):
            alias(details/'evaluations'/event['evaluation_id'], target/'evaluations'/event['evaluation_id'])
    for package in (audit/'evaluations').glob('*'):
        if not (package/'report.json').is_file():continue
        original = read_json(package/'report.json'); amendments = sorted((package/'amendments').glob('*.json'))
        full = project(original)
        if amendments:
            amendment = read_json(amendments[-1])
            if amendment['evaluation_id'] != original['evaluation']['evaluation_id']:
                raise RuntimeError('assessment correction identity mismatch')
            full['science'] = project(amendment['science'])
            full['corrected'] = True
        node = nodes.get(full['node_id'],{})
        full['science'] = citations(full.get('science'),full['node_id'],node.get('evaluations',[]),nodes,node.get('parent_ids',[]))
        full['evaluation'].pop('final_losses', None); full['evaluation'].pop('seeds', None)
        full['evaluation'].update(gate_facts(events.get(package.name)))
        full['receipt_ref'] = f'evaluations/{package.name}/receipt.json'
        full['revision'] = full['evaluation'].get('revision', node.get('revision'))
        full['operation'] = 'evaluate_existing'
        full['evaluation']['receipt_ref'] = full.pop('receipt_ref')
        atomic_json(target/'evaluations'/package.name/'report.json', assemble_report(full))
