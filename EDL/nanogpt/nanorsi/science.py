"""Facts-first evidence and optional, source-bound observations. No model calls."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from nanorsi.lean_report import evidence_reference, validate_primary
from nanorsi.storage import atomic_json, canonical, digest, now, read_json
from nanorsi.references import normalize_reference, reference_error

POLICY = 'facts-first-v1'


def family_name(value):
    """Canonical spelling only; never claim to classify arbitrary code semantics."""
    if not isinstance(value, str):
        return 'unclassified'
    name = re.sub(r'[^a-z0-9]+', '_', value.strip().lower()).strip('_')
    if not name or name.startswith(('unclassified', 'pending_', 'unknown')):
        return 'unclassified'
    return name


def method_for(node):
    """Method labels describe code, not execution proof or certified mechanisms."""
    if node.get('method_descriptor'):
        value = deepcopy(node['method_descriptor'])
        value['family'] = family_name(value.get('family'))
        return value
    old = node.get('scientific_report', {}).get('method')
    if old:
        value = deepcopy(old)
        value['family'] = family_name(value.get('family'))
        return value
    return {'family': family_name((node.get('method_families') or ['unclassified'])[0]),
            'summary': node.get('mechanism') or 'Method not yet described; inspect the source.',
            'tags': node.get('component_tags', [])}


def bound_events(node):
    return [e for e in node.get('evaluations', []) if all(
        e.get(k) == node.get(k) for k in ('revision', 'code_sha256', 'train_steps'))]


def validate_facts(run, node):
    path = (Path(run) / node['code_path']).resolve()
    if not path.is_relative_to(Path(run).resolve()) or digest(path) != node['code_sha256']:
        raise RuntimeError('source identity changed while publishing facts')
    for event in bound_events(node):
        if event.get('completed'):
            validate_primary(node, event)


def science_for(state, node):
    # Keep imported, same-code science verbatim. Never copy an ancestor's lessons.
    value = deepcopy(node.get('scientific_report') or {})
    value['method'] = method_for(node)
    for key in ('implementation_executed', 'baseline_equivalent', 'plan_alignment', 'evaluation_binding'):
        value.pop(key, None)
    value.setdefault('lessons', [])
    value.setdefault('limitations', [])
    value.setdefault('evidence', [])
    records = state.get('scientific_observations', [])
    replaced = {old for x in records for old in x.get('supersedes', [])}
    for item in records:
        if (item['observation_id'] in replaced or item['node_id'] != node['node_id']
                or item['revision'] != node['revision'] or item['code_sha256'] != node['code_sha256']):
            continue
        value['lessons'].append({k: item[k] for k in ('observation', 'scope', 'evidence_refs', 'observation_id')})
    value['lessons'] = list({canonical(x): x for x in value['lessons']}.values())
    return value


def repair_checks(run, node):
    """Only actual CPU commands/results, with their original execution scope."""
    from nanorsi.scientific_library import cpu_checks
    rows = []
    for stage in sorted((Path(run)/'nodes'/f"node-{node['node_id']:04d}"/'cc').glob('stage-*')):
        receipt = read_json(stage/'receipt.json', {})
        if receipt.get('phase') != 'repair' or not (stage/'stream.jsonl').exists():
            continue
        pending = {}
        for line in (stage/'stream.jsonl').read_text(errors='replace').splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue
            for block in item.get('message',{}).get('content',[]) or []:
                if not isinstance(block,dict):
                    continue
                if block.get('type') == 'tool_use' and block.get('name') == 'Bash':
                    pending[block['id']] = block.get('input',{})
                elif block.get('type') == 'tool_result' and block.get('tool_use_id') in pending:
                    rows.append({'phase':'repair','command':pending[block['tool_use_id']],
                        'is_error':block.get('is_error'), 'output':block.get('content'),
                        'scope':'Actual repair CPU tool result; final code-at-test identity is not independently instrumented. Not a GPU result or mechanism proof.'})
    for receipt in sorted((Path(run)/'nodes'/f"node-{node['node_id']:04d}"/'api-repair').glob('r*/call-*/receipt.json')):
        value = read_json(receipt)
        rows.append({'phase':'repair','command':{'code':(receipt.parent/'input/check.py').read_text()},
            'is_error':value['exit_code'] != 0,'output':value['output'],
            'scope':'Actual isolated CPU check of source ' + value['source_sha256'] + '; not a GPU measurement or certification.'})
    return cpu_checks(rows)


def publish_facts(run, state, node):
    """Regenerable views over immutable code/evaluations; not an LLM report gate."""
    from nanorsi.history import factual_report
    from nanorsi.scientific_library import technical_failure
    run = Path(run)
    validate_facts(run, node)
    target = run / 'history/nodes' / f"node-{node['node_id']:04d}"
    target.mkdir(parents=True, exist_ok=True)
    source = target / 'source/train_gpt_simple.py'
    if source.exists():
        if digest(source) != node['code_sha256']:
            raise RuntimeError('published source cannot change')
    else:
        source.parent.mkdir(exist_ok=True)
        shutil.copyfile(run / node['code_path'], source)
    science = science_for(state, node)
    if node.get('implementation_note') and node.get('plan',{}).get('implementation') != 'reuse_recipe':
        science['implementation_note'] = node['implementation_note']
    report = factual_report(node, science)
    report['evidence_policy'] = POLICY
    atomic_json(target / 'report.json', report)
    details = target / 'details'
    atomic_json(details / 'intent.json', report['intent'])
    atomic_json(details / 'evidence.json', {
        'node_id': node['node_id'], 'revision': node['revision'],
        'code_sha256': node['code_sha256'], 'train_steps': node.get('train_steps'),
        'status': node['status'], 'protocol_valid': node.get('protocol_valid'),
        'evaluations': node.get('evaluations', []),
        'repair_history': [technical_failure(f) for f in node.get('repair_history', [])],
        'implementation_note': node.get('implementation_note', ''),
        'note': 'Facts do not prove mechanism execution or causal explanations.'})
    # Preserve substantive repair checks without copying conversations or training logs.
    checks = node.get('cpu_checks', []) + repair_checks(run, node)
    atomic_json(details / 'cpu-tests.json', checks)
    for revision in (run/'nodes'/f"node-{node['node_id']:04d}"/'submissions').glob('r*'):
        for name in ('train_gpt_simple.py','proposal.txt','proposal.json'):
            original = revision/name
            destination = details/'attempts/submissions'/revision.name/name
            if original.is_file() and not destination.exists():
                destination.parent.mkdir(parents=True,exist_ok=True)
                os.link(original,destination)
    for event in bound_events(node):
        package = run / 'history/evaluations' / event['evaluation_id']
        from nanorsi.evidence import evaluation_brief
        atomic_json(package / 'report.json', {
            'node_id': node['node_id'], 'revision': node['revision'],
            'evaluation': evaluation_brief(event),
            'science': node.get('assessment_reports',{}).get(event['evaluation_id'], {}),
            'evidence_policy': POLICY,
            'source_ref': f"nodes/node-{node['node_id']:04d}/source/train_gpt_simple.py"})
    return report


def pending_results(state):
    delivered = set(state.get('evidence_delivered', {}))
    result = []
    for node in state['nodes']:
        for event in node.get('evaluations', []):
            if event['evaluation_id'] not in delivered and event.get('status') not in {'pending','running'}:
                result.append({'node_id': node['node_id'], 'evaluation_id': event['evaluation_id'],
                               'report_ref': f"nodes/node-{node['node_id']:04d}/report.json"})
        if node.get('status') == 'failed' and not node.get('evaluations'):
            key = f"failure-node-{node['node_id']}-r{node['revision']}"
            if key not in delivered:
                result.append({'node_id': node['node_id'], 'failure_id': key,
                               'report_ref': f"nodes/node-{node['node_id']:04d}/report.json"})
    return result


def prepare_observations(state, history, items, decision_id):
    """Check identities and paths, not the truth of natural-language explanations."""
    if items is None:
        return []
    if not isinstance(items, list):
        raise ValueError('observations must be a list, possibly empty')
    nodes = {n['node_id']: n for n in state['nodes']}
    existing = {x['observation_id']: x for x in state.get('scientific_observations', [])}
    result = []
    for item_index, item in enumerate(items):
        if not isinstance(item, dict) or type(item.get('node_id')) is not int or item['node_id'] not in nodes:
            raise ValueError('observation requires an existing node_id')
        node = nodes[item['node_id']]
        for field in ('observation', 'scope'):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError('observation and scope must be nonempty text; omit unsupported observations')
        refs = item.get('evidence_refs')
        if not isinstance(refs, list) or not refs:
            raise ValueError('an observation needs resolvable source or measured evidence')
        def reference(ref):
            ref = normalize_reference(ref, history, state)
            # Failed generated code is scientific diagnostic evidence, not a session log.
            match = re.fullmatch(r'nodes/node-(\d+)/revisions/r(\d+)/train_gpt_simple\.py(?::([1-9][0-9]*))?',ref) if isinstance(ref,str) else None
            if not match:
                try:
                    return evidence_reference(ref,history,node['node_id'])
                except ValueError as error:
                    target = node
                    report = re.fullmatch(r'nodes/node-(\d+)/report\.json',ref) if isinstance(ref,str) else None
                    if report:
                        target = nodes.get(int(report[1]),node)
                    evaluation = re.fullmatch(r'evaluations/([\w-]+)/report\.json',ref) if isinstance(ref,str) else None
                    if evaluation:
                        target = next((n for n in nodes.values() if any(e.get('evaluation_id') == evaluation[1]
                                       for e in n.get('evaluations',[]))),node)
                    choices = [e['evaluation_id'] for e in bound_events(target)
                               if (Path(history)/f"evaluations/{e['evaluation_id']}/curve.json").is_file()]
                    choices.append(f"nodes/node-{target['node_id']:04d}/source/train_gpt_simple.py")
                    raise ValueError(str(error) + '; cite an exact evaluation_id for measurements or a returned source ref. '
                                     + 'Valid references for this node: ' + json.dumps(choices)) from error
            owner = nodes.get(int(match[1]),{})
            identity = owner.get('revision_sources',{}).get(match[2],{})
            root = Path(history).resolve(); path = root/ref.split(':')[0]
            if (not path.is_file() or not path.resolve().is_relative_to(root)
                    or digest(path) != identity.get('code_sha256')
                    or (match[3] and int(match[3]) > len(path.read_text().splitlines()))):
                raise ValueError('missing or unbound revision source evidence')
            return ref
        normalized = []
        for ref_index, ref in enumerate(refs):
            try:
                normalized.append(reference(ref))
            except ValueError as error:
                raise ValueError(f'observations[{item_index}].evidence_refs[{ref_index}]: {error}') from error
        refs = list(dict.fromkeys(normalized))
        identities = []
        for ref_index, ref in enumerate(refs):
            revision_match = re.match(r'nodes/node-(\d+)/revisions/r(\d+)/',ref)
            if revision_match:
                owner = nodes[int(revision_match[1])]
                identities.append({'node_id':owner['node_id'],'revision':int(revision_match[2]),
                    'code_sha256':owner['revision_sources'][revision_match[2]]['code_sha256']})
            code_match = re.match(r'nodes/node-(\d+)/source/',ref)
            if code_match:
                owner = nodes.get(int(code_match[1]))
                if not owner or digest(Path(history)/ref.split(':')[0]) != owner.get('code_sha256'):
                    raise ValueError('stale or unbound source evidence')
                identities.append({'node_id':owner['node_id'],'revision':owner['revision'],
                                   'code_sha256':owner['code_sha256']})
            match = re.match(r'evaluations/([^/]+)/', ref)
            if match:
                found = [(n, e) for n in nodes.values() for e in n.get('evaluations', [])
                         if e['evaluation_id'] == match[1]]
                if len(found) != 1:
                    raise ValueError('ambiguous or missing evaluation identity')
                owner, event = found[0]
                try:
                    if event.get('completed'):
                        validate_primary(owner, event)
                    elif not all(event.get(k) == owner.get(k) for k in ('revision', 'code_sha256', 'train_steps')):
                        raise ValueError('stale failure evidence')
                except ValueError as error:
                    raise reference_error(f'observations[{item_index}].evidence_refs[{ref_index}]',
                                          ref, str(error)) from error
                identities.append({'evaluation_id': event['evaluation_id'], 'node_id': owner['node_id'],
                                   'revision': owner['revision'], 'code_sha256': owner['code_sha256']})
        # Parent-only caveats are legitimate. Do not lexically demand a current-node
        # citation for every sentence or guess whether prose contains a comparison.
        supersedes = item.get('supersedes', [])
        if (not isinstance(supersedes, list) or any(x not in existing or
                existing[x]['node_id'] != node['node_id'] for x in supersedes)):
            raise ValueError('supersedes must reference observations attached to this node')
        payload = {k: item[k] for k in ('node_id', 'observation', 'scope')}
        payload.update(revision=node['revision'], code_sha256=node['code_sha256'],
                       evidence_refs=refs, supersedes=supersedes)
        identity = 'obs-' + hashlib.sha256(canonical(payload).encode()).hexdigest()[:20]
        if identity in supersedes:
            raise ValueError('an observation cannot supersede itself')
        result.append({**payload, 'observation_id': identity, 'evidence_bindings': identities,
                       'origin_decision': decision_id, 'created_at': now()})
    return result


def apply_decision_memory(run, state, observations, delivered, decision_id, progress):
    """Idempotent commit. Full original observations remain in the private journal."""
    records = state.setdefault('scientific_observations', [])
    known = {x['observation_id'] for x in records}
    for item in observations:
        if item['observation_id'] not in known:
            records.append(item)
            known.add(item['observation_id'])
    for item in delivered:
        key = item.get('evaluation_id', item.get('failure_id'))
        state.setdefault('evidence_delivered', {}).setdefault(key, decision_id)
    if isinstance(progress, str) and progress.strip():
        state['decision_progress'] = progress
    atomic_json(Path(run) / 'state.json', state)
    for node in state['nodes']:
        if node.get('status') in {'baseline', 'complete', 'failed'} and node.get('code_path'):
            publish_facts(run, state, node)
