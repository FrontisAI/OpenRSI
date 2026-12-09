"""Native API OEC: directed evidence, one durable commit, no independent review."""
import copy
import json
from pathlib import Path

from nanorsi.references import resolve_reference
from nanorsi.brain import Toolbox, check_identities
from nanorsi.client import PlanningTruncatedError
from nanorsi.history import publish_history
from nanorsi.oec_prompts import PLANNING, DRAFT_PLANNING
from nanorsi.prompt_layout import planning_system, initial_message
from nanorsi.planning_contract import (MAX_PLANS, validate_plans, initial_drafts_remaining, validate_initial_stage,
                                     plan_schema, check_delivery_intent, commit_error_feedback, PlanRuleError)
from nanorsi.research_views import snapshot_history
from nanorsi.science import pending_results, prepare_observations, apply_decision_memory
from nanorsi.scientific_library import scientific_intent
from nanorsi.storage import atomic_json, canonical, digest, now, read_json


def tool(name, description, properties, required=()):
    return {'name': name, 'description': description,
            'input_schema': {'type': 'object', 'properties': properties, 'required': list(required),
                             'additionalProperties': False}}


INSPECT_REQUIRED = {
    'node': ('node_id', 'node_ids'), 'intent': ('node_id', 'node_ids'),
    'comparisons': ('node_id', 'node_ids', 'family'),
    'curve': ('evaluation_id',), 'family': ('family',), 'reference': ('ref',),
}
INSPECT_FIELDS = {
    'node': {'node_id', 'node_ids'}, 'intent': {'node_id', 'node_ids'},
    'family': {'node_id', 'node_ids', 'family'},
    'index': {'node_id', 'node_ids', 'family'},
    'comparisons': {'node_id', 'node_ids', 'family'},
    'failures': {'node_id', 'node_ids'},
    'curve': {'evaluation_id', 'seed', 'start_step', 'end_step'},
    'reference': {'ref', 'diagnostic_reason'},
}
INSPECT = tool('inspect', '''Inspect scientific objects, not raw filesystem or audit records.
node/intent require node_id or nonempty node_ids; node_ids returns items in requested order.
comparisons requires node_id, nonempty node_ids or family; no implicit whole-history query.
family requires family. curve requires evaluation_id. reference requires ref.
index and failures allow no selector. Node selectors work for node, intent, family, index,
comparisons and failures. Node and family filters intersect; node_id is the singleton alias
of node_ids. If both are supplied, node_ids must equal [node_id].''', {
    'kind': {'type': 'string', 'enum': ['node','intent','family','comparisons','curve','failures','index','reference']},
    'node_id': {'type': 'integer', 'description': 'Singleton alias of node_ids for node, intent, family, index, comparisons and failures.'},
    'node_ids': {'type': 'array', 'minItems': 1, 'items': {'type': 'integer'},
                 'description': 'Explicit node selection; node/intent/failures return items for a batch.'},
    'family': {'type': 'string', 'minLength': 1, 'description': 'Required for family; optional filter for index/comparisons.'},
    'evaluation_id': {'type': 'string', 'minLength': 1, 'description': 'Required for curve; copy an exact evaluation_id from results.'},
    'seed': {'type': 'integer'}, 'start_step': {'type': 'integer'}, 'end_step': {'type': 'integer'},
    'ref': {'type': 'string', 'minLength': 1, 'description':'Required for kind=reference; copy a returned scientific history ref.'},
    'diagnostic_reason': {'type': 'string'}}, ['kind'])
INSPECT['input_schema']['allOf'] = [
    {'if': {'properties': {'kind': {'const': kind}}, 'required': ['kind']},
     'then': {
         **({'anyOf': [{'required': [field]} for field in INSPECT_REQUIRED[kind]]}
            if kind in INSPECT_REQUIRED else {}),
         'properties': {field: False for field in INSPECT['input_schema']['properties']
                        if field != 'kind' and field not in fields},
     }}
    for kind, fields in INSPECT_FIELDS.items()
]


def inspect_selectors(kind, arguments):
    """One selector contract for native schemas, execution and actionable errors."""
    if kind not in INSPECT_FIELDS:
        raise ValueError('unknown scientific object kind')
    present = {key for key, value in arguments.items() if value is not None}
    allowed = INSPECT_FIELDS[kind]
    if present - allowed:
        raise ValueError(f'inspect(kind={kind}) does not use {sorted(present - allowed)}; select the matching kind')
    choices = INSPECT_REQUIRED.get(kind, ())
    if choices and not present.intersection(choices):
        field = 'node_ids' if 'node_ids' in choices else choices[0]
        value = [0] if field == 'node_ids' else 'copy an exact returned value'
        raise ValueError(f'inspect(kind={kind}) requires {" or ".join(choices)}; '
                         f'example: {canonical({"kind": kind, field: value})}. '
                         'Copy actual selectors from node_index/results; retain the scientific decision.')
    node_id, node_ids = arguments.get('node_id'), arguments.get('node_ids')
    if node_id is not None and type(node_id) is not int:
        raise ValueError('inspect.node_id must be an integer node ID')
    if node_ids is not None and (not isinstance(node_ids, list) or not node_ids
                                or any(type(i) is not int for i in node_ids)):
        raise ValueError('inspect.node_ids must be a nonempty list of integer node IDs')
    if node_id is not None and node_ids is not None and node_ids != [node_id]:
        raise ValueError('inspect: use node_id or node_ids, not conflicting selectors; both require node_ids=[node_id]')
    for field in ('family', 'evaluation_id', 'ref'):
        if field in present and (not isinstance(arguments[field], str) or not arguments[field].strip()):
            raise ValueError(f'inspect.{field} must be a nonempty string')
    for field in ('seed', 'start_step', 'end_step'):
        if field in present and type(arguments[field]) is not int:
            raise ValueError(f'inspect.{field} must be an integer')
    return list(dict.fromkeys(node_ids)) if node_ids is not None else ([node_id] if node_id is not None else None)


OBSERVATION = {'type':'object','properties':{
    'node_id':{'type':'integer','description':'Node to which this new observation belongs.'},
    'observation':{'type':'string'}, 'scope':{'type':'string'},
    'evidence_refs':{'type':'array','items':{'type':'string'},
        'description':'Measurements: copy exact evaluation_id values from results. Code: copy the source ref returned by read_source. Existing curve/receipt/CPU paths also work. Report paths contain interpretation and are not primary evidence.'},
    'supersedes':{'type':'array','items':{'type':'string'}}},
    'required':['node_id','observation','scope','evidence_refs'],'additionalProperties':False}
TOOLS = [INSPECT, tool('read_source', 'Read the complete immutable source of any node.',
                       {'node_id': {'type':'integer'}}, ['node_id']),
         tool('commit_decision', 'Submit 1..5 worthwhile scientific plans with intent and routing only. Capacity is not a target. A separate worker implements code; do not submit code, edits or patches. Experiments execute sequentially with feedback. Ends only this planning turn, not the search.', {
             'plans': {'type':'array', 'minItems':1, 'maxItems':MAX_PLANS, 'items': plan_schema()},
             'portfolio_reason': {'type':'string','description':'For multiple plans, briefly explain why their designs are justified without waiting for another queued result; do not fill capacity.'},
             'progress': {'type':'string','description':'Current choice, unresolved question and evidence that would change it; experimental rationale belongs in intent_text.'},
             'observations': {'type':'array', 'items': OBSERVATION}}, ['plans'])]


def tools_for_stage(checkpoint=None):
    """Expose the actual checkpoint contract rather than competing submission modes."""
    result = copy.deepcopy(TOOLS)
    if checkpoint is not None:
        commit = result[-1]
        commit['description'] = 'Review the remaining plans against the new result. Keep useful plans without reopening global planning; cancel or replace when new evidence materially changes their value or validity. A successful call finishes this checkpoint.'
        schema = commit['input_schema']
        # Feedback may cancel or shrink the remainder, never add execution slots.
        schema['properties']['plans']['minItems'] = 0
        if 'remaining' in checkpoint:
            schema['properties']['plans']['maxItems'] = len(checkpoint['remaining'])
        schema['required'] = ['action','reason']
        schema['properties'].pop('portfolio_reason')
        schema['properties']['action'] = {'type':'string','enum':['keep_remaining','cancel_remaining','replace_remaining']}
        schema['properties']['reason'] = {'type':'string','description':'Brief reason for keeping, cancelling or replacing the remaining plans.'}
        schema['properties']['plans']['description'] = 'Required only for replace_remaining; do not increase the remaining plan count.'
    return result


class ResearchTools:
    def __init__(self, root, state, history, memory):
        self.root, self.state, self.history, self.memory = Path(root), state, Path(history).resolve(), memory
        self.sources = Toolbox(root, state, {})

    def reference(self, ref, *, field='ref'):
        return resolve_reference(ref, self.history, self.state, field=field)

    def path(self, ref):
        return self.reference(ref)[1]

    def require_sources(self, plans):
        missing = []
        for plan in plans:
            if plan['operation'] == 'evaluate_existing':
                continue
            for key, sha in plan['source_hashes'].items():
                entry = self.memory.get('source_reads', {}).get(key, {})
                cursor = 0
                for start, end in sorted(entry.get('ranges', [])):
                    if start > cursor:
                        break
                    cursor = max(cursor, end)
                if entry.get('sha256') != sha or cursor != len(self.sources.source(int(key))):
                    missing.append(key)
        if missing:
            raise ValueError(f"read complete sources {sorted(set(missing))} with read_source; retain plans and prose")

    def read_object(self, ref, diagnostic_reason=None):
        ref, path = self.reference(ref, field='inspect.ref')
        if path.name == 'receipt.json' and not diagnostic_reason:
            raise ValueError('use results/curves; receipt inspection needs diagnostic_reason')
        value = read_json(path) if path.suffix == '.json' else path.read_text()
        return {'ref': ref, 'content': value}

    def inspect(self, kind, node_id=None, node_ids=None, family=None, evaluation_id=None,
                seed=None, start_step=None, end_step=None, ref=None, diagnostic_reason=None):
        ids = inspect_selectors(kind, {
            'node_id': node_id, 'node_ids': node_ids, 'family': family,
            'evaluation_id': evaluation_id, 'seed': seed, 'start_step': start_step,
            'end_step': end_step, 'ref': ref, 'diagnostic_reason': diagnostic_reason})
        if ids is not None:
            for selected_id in ids:
                self.sources.node(selected_id)
        if kind in {'node', 'intent'}:
            name = 'report.json' if kind == 'node' else 'details/intent.json'
            def item(selected_id):
                return self.read_object(f'nodes/node-{selected_id:04d}/{name}')
            if node_ids is not None:
                return {'items': [{'node_id': i, **item(i)} for i in ids]}
            return item(ids[0])
        if kind == 'curve':
            found = [e for n in self.state['nodes'] for e in n.get('evaluations', [])
                     if e['evaluation_id'] == evaluation_id]
            if len(found) != 1:
                raise ValueError('unknown evaluation_id; inspect node results')
            value = self.read_object(f'evaluations/{evaluation_id}/curve.json')
            value['content'] = [p for p in value['content'] if (seed is None or p['seed'] == seed)
                and (start_step is None or p['step'] >= start_step) and (end_step is None or p['step'] <= end_step)]
            value['scope'] = 'Within this run only; intermediate points are not endpoints of another budget.'
            return value
        if kind in {'family', 'index'}:
            index = read_json(self.history / 'node_index.json')['nodes']
            selected = [n for n in index if (family is None or n['method_family'] == family)
                        and (ids is None or n['node_id'] in ids)]
            if kind == 'index':
                return {'nodes': selected}
            if not family:
                raise ValueError('family query needs a family name')
            ids = {n['node_id'] for n in selected}
            cards = [json.loads(line) for line in (self.history / 'experience_cards.jsonl').read_text().splitlines()
                     if json.loads(line)['node_id'] in ids]
            return {'family': family, 'nodes': selected, 'cards': cards}
        if kind == 'comparisons':
            if family is not None:
                family_ids = {n['node_id'] for n in self.state['nodes'] if family in n.get('method_families', [])}
                ids = family_ids if ids is None else family_ids.intersection(ids)
            values = read_json(self.history / 'comparisons.json')
            return {k: ([row for row in v if row['before_node'] in ids or row['after_node'] in ids]
                         if k in {'config_only','steps_only','mixed_or_unknown'} else v)
                    for k, v in values.items()}
        if kind == 'failures':
            if ids is not None:
                def item(selected_id):
                    return self.read_object(f'nodes/node-{selected_id:04d}/details/evidence.json')
                if node_ids is not None:
                    return {'items': [{'node_id': i, **item(i)} for i in ids]}
                return item(ids[0])
            return {'unresolved': read_json(self.history / 'failure.json', [])}
        if kind == 'reference':
            return self.read_object(ref, diagnostic_reason)
        raise ValueError('unknown scientific object kind')

    def full_source(self, node_id):
        code = self.sources.source(node_id)
        ref = f'nodes/node-{node_id:04d}/source/train_gpt_simple.py'
        if self.path(ref).read_text() != code:
            raise RuntimeError('scientific source differs from pinned source')
        self.memory.setdefault('source_reads', {})[str(node_id)] = {
            'sha256': self.sources.node(node_id)['code_sha256'], 'ranges': [[0,len(code)]]}
        return {'node_id': node_id, 'ref': ref, 'source': code, 'complete': True}

    def handoff(self, plan, *, field='plan'):
        # Sources enter the worker once, not again inside parent cards/full reports.
        refs = list(dict.fromkeys(plan.get('evidence_refs', [])))
        evidence = {}
        for index, ref in enumerate(refs):
            name, path = self.reference(ref, field=f'{field}.evidence_refs[{index}]')
            if not name.endswith('/source/train_gpt_simple.py'):
                evidence[name] = path.read_text()
        return {'intent': scientific_intent(plan), 'evidence': evidence}


def briefing(history, state, *, checkpoint=None):
    history = Path(history)
    pending = pending_results(state)
    ids = {x['node_id'] for x in pending}
    cards = [json.loads(line) for line in (history / 'experience_cards.jsonl').read_text().splitlines()
             if json.loads(line)['node_id'] in ids]
    meta = read_json(history / 'meta.json')
    if checkpoint is not None:
        return {'new_results': cards, 'pending_evidence': pending,
                'evaluation_cost': meta.get('evaluation_cost', {}),
                'current_record': meta['current_record'],
                'feedback': {'slot': checkpoint['slot'],
                    'remaining': [scientific_intent(p) for p in checkpoint['remaining']],
                    'task': 'Review how the new evidence affects the remaining plans. Keep still-useful plans without resurveying alternatives. Cancel or replace only for a material change in validity or research value. Full scientific evidence remains available on demand.'}}
    result = {'meta': meta,
            'capabilities': read_json(history / 'scientific_capabilities.json'),
            'new_results': cards, 'pending_evidence': pending,
            'decision_progress': state.get('decision_progress', '')}
    remaining = initial_drafts_remaining(state)
    if state.get('intent_clarification'):
        result['intent_clarification'] = state['intent_clarification']
    if remaining:
        result['initialization'] = {'drafts_remaining': remaining,
                                    'train_steps': 3290, 'source_policy': 'any protocol-valid completed node'}
    return result


def recover_truncated_planning(session, stage, error):
    """One durable continuation per stage; never append the truncated response."""
    if stage.get('truncation_retries', 0) >= 1:
        return False
    stage['truncation_retries'] = 1
    stage['truncation_recovery'] = {'at': now(), 'diagnostic_ref': error.diagnostic_ref,
                                  'max_tokens': error.max_tokens}
    session['messages'].append({'role': 'user', 'content': (
        f'The previous request reached its {error.max_tokens} output-token limit without '
        'submitting a tool call. No experiment was accepted. Existing evidence and source '
        'reads remain valid; the truncated output is not an accepted decision. Avoid repeating history '
        'summaries or enumerating every alternative. Use the available evidence to choose '
        'and submit a worthwhile next decision with commit_decision under the CURRENT PHASE '
        'contract. Query only a concrete missing fact that could change the choice. You need '
        'not prove success or global optimality before measuring. No prior unsubmitted '
        'candidate is binding; this is not a format-only correction. This is the single '
        'automatic truncation retry for this planning stage; another truncation will pause.')})
    return True


def plan(root, state, client, ledger, round_id, *, checkpoint=None):
    root = Path(root)
    directory = root / 'planning' / f'round-{round_id:05d}'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'native-session.json'
    label = 'portfolio' if checkpoint is None else f"feedback-{checkpoint['slot']}"
    baseline = Toolbox(root, state, {}).source(0)
    instructions = DRAFT_PLANNING if initial_drafts_remaining(state) else PLANNING
    system = planning_system(instructions, baseline)
    session = read_json(path)
    if session is None:
        if checkpoint:
            raise RuntimeError('original planning session missing')
        session = {'system': system, 'messages': [], 'stages': {}, 'source_reads': {
            '0': {'sha256': state['nodes'][0]['code_sha256'], 'ranges': [[0,len(baseline)]]}}}
    if session['system'] != system:
        raise RuntimeError('planning prompt changed; do not mix versions')
    stage = session['stages'].get(label)
    if stage is None:
        history = publish_history(root, state, ledger.summary())
        history, identity = snapshot_history(root, history, directory, label)
        context = briefing(history, state, checkpoint=checkpoint)
        stage = {'history':str(history), 'snapshot_id':identity, 'steps':0,
                 'started_at':now(), 'delivered':context['pending_evidence']}
        session['stages'][label] = stage
        content = canonical(context) if checkpoint else initial_message(context)
        session['messages'].append({'role':'user', 'content':content})
        atomic_json(directory / (label+'-context.json'), context)
        (directory / (label+'-message.txt')).write_text(content, encoding='utf-8')
        (directory / 'system-instruction.txt').write_text(system, encoding='utf-8')
        atomic_json(path, session)
    evidence = ResearchTools(root, state, stage['history'], session)
    decision_id = f'round-{round_id:05d}/{label}'

    def recover_commit():
        accepted = stage['accepted']
        check_identities(evidence.sources, accepted['plans'] if checkpoint else accepted)
        memory = stage.get('memory', {})
        apply_decision_memory(root, state, memory.get('observations', []), stage['delivered'],
                              decision_id, memory.get('progress', ''))
        state.pop('intent_clarification', None)
        publish_history(root, state, ledger.summary())
        return accepted

    if 'accepted' in stage:
        return recover_commit()
    while stage['steps'] < 48 or 'pending' in stage:
        if (root / 'STOP').exists():
            raise KeyboardInterrupt()
        if 'pending' not in stage:
            stage['steps'] += 1
            atomic_json(path, session)
            try:
                response = client.call('planning', system, session['messages'], api_tools=tools_for_stage(checkpoint),
                                       round_id=round_id, planning_stage=label, history_snapshot=stage['snapshot_id'])
            except PlanningTruncatedError as error:
                if not recover_truncated_planning(session, stage, error):
                    raise
                atomic_json(path, session)
                continue
            content = response.get('content', [])
            session['messages'].append({'role':'assistant', 'content':content})
            # Preserve original provider blocks, including required thinking signatures.
            stage['pending'] = content
            visible = '\n'.join(x['text'] for x in content if x.get('type') == 'text')
            if visible.strip():
                session['decision_progress'] = visible
            atomic_json(path, session)
        calls = [x for x in stage['pending'] if x.get('type') == 'tool_use']
        replies, accepted = [], None
        if not calls:
            session['messages'].append({'role':'user', 'content':'Continue the current decision with a native tool; no JSON text envelope is needed.'})
        for call in calls:
            try:
                name, args = call['name'], call['input']
                if name == 'inspect':
                    result = evidence.inspect(**args)
                elif name == 'read_source':
                    result = evidence.full_source(**args)
                elif name == 'commit_decision':
                    if len(calls) != 1:
                        raise ValueError('commit alone after evidence queries have returned')
                    action = args.get('action')
                    check_delivery_intent(stage, args)
                    if checkpoint:
                        if action not in {'keep_remaining','cancel_remaining','replace_remaining'}:
                            raise ValueError('feedback needs keep_remaining/cancel_remaining/replace_remaining')
                        reason = args.get('reason', args.get('progress', session.get('decision_progress','')))
                        if not isinstance(reason,str) or not reason.strip():
                            raise ValueError('feedback needs a brief reason')
                        if action == 'keep_remaining':
                            plans = copy.deepcopy(checkpoint['remaining'])
                            validate_initial_stage(state, plans)
                            check_identities(evidence.sources, plans)
                            for p in plans:
                                for source in p['source_hashes']:
                                    evidence.sources.eligible(int(source))
                                if p['operation'] == 'evaluate_existing':
                                    validate_plans(root, state, [{k:v for k,v in p.items() if k in
                                        {'operation','node_id','n','intent_text','evidence_refs'}}])
                        elif action == 'cancel_remaining':
                            plans = []
                        else:
                            replacements = args.get('plans')
                            if isinstance(replacements, list) and len(replacements) > len(checkpoint['remaining']):
                                raise PlanRuleError('feedback cannot enlarge the remaining portfolio')
                            plans = validate_plans(root,state,replacements,reason)
                    else:
                        if action is not None:
                            raise ValueError('action applies only at a feedback checkpoint')
                        plans = validate_plans(root,state,args.get('plans'),args.get('portfolio_reason'))
                    evidence.require_sources(plans)
                    observations = prepare_observations(state, stage['history'], args.get('observations', []), decision_id)
                    for i,p in enumerate(plans):
                        if p['operation'] == 'evaluate_existing':
                            continue
                        bundle = evidence.handoff(p, field=f'plans[{i}]')
                        handoff = directory / 'handoffs' / f'{label}-{i+1}.json'
                        atomic_json(handoff,bundle)
                        p['research_session'] = {'backend':'api','handoff':str(handoff.relative_to(root)),
                            'handoff_sha256':digest(handoff),'planning_directory':str(directory),
                            'history_snapshot':stage['snapshot_id'],'history_directory':stage['history']}
                    accepted = {'action':action,'reason':reason,'plans':plans} if checkpoint else plans
                    stage['memory'] = {'observations':observations,
                        'progress':args.get('progress',session.get('decision_progress',''))}
                    result = {'accepted':True, 'plan_count':len(plans)}
                else:
                    raise ValueError('unknown tool')
                reply = {'type':'tool_result','tool_use_id':call['id'],'content':canonical(result)}
            except (ValueError,TypeError,KeyError) as error:
                feedback = (commit_error_feedback(stage, call.get('input', {}), error)
                            if call.get('name') == 'commit_decision' else
                            {'error': str(error), 'instruction': 'Correct only this request; retain the current scientific decision.'})
                reply = {'type':'tool_result','tool_use_id':call['id'],'is_error':True,
                         'content':canonical(feedback)}
            replies.append(reply)
        if replies:
            session['messages'].append({'role':'user','content':replies})
        stage.pop('pending')
        if accepted is not None:
            stage.update(accepted=accepted,finished_at=now())
        atomic_json(path,session)
        if accepted is not None:
            atomic_json(directory / (label+'.json'),accepted)
            return recover_commit()
    raise RuntimeError('planning interaction guard reached; session preserved without fallback')
