"""Exact code transactions; mechanical budget probes; native API repair for code failures."""
import re
import time
from pathlib import Path

from nanorsi.brain import Toolbox, check_identities
from nanorsi.client import ToolClient
from nanorsi.errors import DeliveryError, CandidateError, IntentError
from nanorsi.planning_contract import require_research_intent
from nanorsi.oec_loop import INSPECT, ResearchTools, tool
from nanorsi.oec_prompts import DESIGN
from nanorsi.protocol import regions, validate_code, frozen_difference
from nanorsi.research_index import budget_independent_ast
from nanorsi.scientific_library import scientific_intent
from nanorsi.science import method_for, family_name
from nanorsi.storage import atomic_json, canonical, digest, now, read_json

EDIT_TOOL = tool('apply_edits', 'Apply one atomic exact-match edit transaction to the supplied source.', {
    'edits': {'type':'array','items':{'type':'object','properties':{
        'old':{'type':'string'},'new':{'type':'string'}},'required':['old','new'],'additionalProperties':False}},
    'method': {'type':'object','properties':{'family':{'type':'string'},'summary':{'type':'string'},
        'tags':{'type':'array','items':{'type':'string'}}},'required':['family','summary','tags']},
    'note': {'type':'string'}}, ['edits','method'])

INTENT_ERROR_TOOL = tool('intent_error', 'Return an intent that specifies no implementable experimental change to planning. Do not invent a new experiment.',
                         {'reason': {'type': 'string', 'minLength': 1}}, ['reason'])


def read_handoff(run, node):
    root = Path(run).resolve()
    context = node['plan'].get('research_session', {})
    if context.get('backend') != 'api':
        raise RuntimeError("OEC node requires an accepted API plan")
    path = (root / context['handoff']).resolve()
    if not path.is_relative_to(root) or digest(path) != context.get('handoff_sha256'):
        raise RuntimeError("accepted API handoff changed or escaped run")
    bundle = read_json(path)
    if scientific_intent(bundle['intent']) != scientific_intent(node['plan']):
        raise RuntimeError("accepted intent differs from API handoff")
    # Preserve saved handoffs and hashes; filter legacy placeholders at the read boundary.
    return {**bundle, 'intent': scientific_intent(bundle['intent'])}


def set_steps(code, steps):
    if type(steps) is not int or steps <= 0:
        raise DeliveryError('train_steps must be a positive integer')
    matches = list(re.finditer(r'(?m)^(\s*train_steps\s*=\s*)(\d+)(?=\s*(?:#.*)?$)', code))
    if len(matches) != 1:
        raise DeliveryError('budget assignment is ambiguous; source preserved')
    match = matches[0]
    result = code[:match.start(2)] + str(steps) + code[match.end(2):]
    if budget_independent_ast(result) != budget_independent_ast(code):
        raise CandidateError('mechanical budget edit changed recipe syntax')
    return result


def apply_edits(code, edits, *, frozen_reference=None):
    if not isinstance(edits,list) or not edits:
        raise DeliveryError('provide at least one exact edit')
    replacements = []
    for edit in edits:
        if not isinstance(edit,dict) or not isinstance(edit.get('old'),str) or not edit['old'] or not isinstance(edit.get('new'),str):
            raise DeliveryError('each edit requires nonempty old and string new')
        if code.count(edit['old']) != 1:
            raise DeliveryError('old text must match exactly once; no edit was applied')
        start = code.index(edit['old']); end = start+len(edit['old'])
        if frozen_reference is None:
            try:
                allowed = any(a <= start and end <= b for a,b in regions(code))
            except ValueError as error:
                raise DeliveryError(str(error) + '; no edit was applied') from None
            if not allowed:
                raise DeliveryError('edit target crosses an exact frozen boundary; no edit was applied')
        replacements.append((start,end,edit['new']))
    replacements.sort()
    if any(a[1] > b[0] for a,b in zip(replacements,replacements[1:])):
        raise DeliveryError('edits overlap; submit a single combined replacement')
    result = code
    for start,end,new in reversed(replacements):
        result = result[:start]+new+result[end:]
    # Validate NEW text too: inserting before an editable marker can otherwise
    # move newly generated text into a frozen block despite a legal old target.
    reference = code if frozen_reference is None else frozen_reference
    difference = frozen_difference(result, reference)
    if difference:
        raise DeliveryError('transaction rejected; no edit was applied. ' + difference)
    return result


def method_descriptor(value):
    # Missing descriptive metadata cannot discard otherwise valid generated code.
    # Never silently claim that an edited recipe retains its parent's mechanism.
    if not isinstance(value,dict):
        value={}
    value=dict(value)
    value['family'] = family_name(value.get('family'))
    if not isinstance(value.get('summary'),str) or not value['summary'].strip():
        value['summary']='Edited recipe; inspect the source for its mechanism.'
    tags = value.get('tags',[])
    if isinstance(tags,str):tags=[tags]
    if not isinstance(tags,list):tags=[]
    tags=[x for x in tags if isinstance(x,str)]
    return {k:value[k] for k in ('family','summary')} | {'tags':list(dict.fromkeys(tags))}


def resolved_method(source, code, parent, proposed):
    # Exact recipe syntax modulo budget/comments, not heuristic numeric equivalence.
    identity = budget_independent_ast(source)
    if identity is not None and budget_independent_ast(code) == identity:
        return method_descriptor(method_for(parent))
    return method_descriptor(proposed)


def implement(project, run, node, state, credentials, ledger, *, repair=None):
    if repair:
        from nanorsi.api_repair import implement as api_repair
        return api_repair(project,run,node,state,credentials,ledger,repair=repair)
    project,run = Path(project),Path(run)
    try:
        require_research_intent(node['plan'].get('intent_text'))
    except ValueError as error:
        raise IntentError(str(error)) from error
    toolbox = Toolbox(run,state,{})
    check_identities(toolbox,[node['plan']])
    parent = toolbox.node(node['parent_ids'][0])
    source = toolbox.source(parent['node_id'])
    planned_steps = node['plan'].get('train_steps')
    base = set_steps(source,planned_steps) if planned_steps is not None else source
    directory = run/'nodes'/f"node-{node['node_id']:04d}"
    work = directory/'work'; work.mkdir(parents=True,exist_ok=True)
    output = work/'train_gpt_simple.py'
    audit = directory/'api-design'/f"r{node['revision']}"; audit.mkdir(parents=True,exist_ok=True)

    def accept(code, method, note, seconds, backend):
        # Preserve complete generated code before checking it. A real defect can be
        # repaired in place; a delivery issue never overwrites the prior candidate.
        output.write_text(code)
        node['implementation_note'] = note
        node['method_descriptor'] = method_descriptor(method)
        try:
            checked = validate_code(output,project/'baseline/train_gpt_simple.py')
            if planned_steps is not None and checked['train_steps'] != planned_steps:
                raise ValueError('candidate changed the committed step budget')
        except ValueError as error:
            raise CandidateError(str(error)) from error
        # Route-independent inheritance: API edits can also be literal-only budget probes.
        # AST identity excludes comments and the budget, not arbitrary numeric parameters.
        method = resolved_method(source, code, parent, method)
        node['method_descriptor'] = method
        (work/'proposal.json').write_text(note or method['summary'])
        atomic_json(work/'protocol.json', {'design_description':'text'})
        receipt = {'status':'accepted','backend':backend,'wall_seconds':seconds,'finished_at':now(),
                   'code_sha256':digest(output),'method':method,'note':note}
        atomic_json(audit/'receipt.json',receipt)
        return output, note or method['summary'], receipt

    if node['plan'].get('implementation') == 'reuse_recipe':
        if node['operation'] not in {'draft','improve_direction'} or planned_steps is None:
            raise DeliveryError('mechanical probes need an explicit single-source step plan')
        return accept(base,method_for(parent),'Only the literal training budget changed.',0.0,'mechanical')

    bundle = read_handoff(run,node)
    session_path = audit/'native-session.json'
    session = read_json(session_path)
    sources = {str(i):toolbox.source(i) for i in node['parent_ids']}
    sources[str(parent['node_id'])] = base
    source_methods = {str(i):method_for(toolbox.node(i)) for i in node['parent_ids']}
    known_families = sorted({method_for(n)['family'] for n in state['nodes']
                             if n.get('status') in {'baseline','complete'}
                             and method_for(n)['family'] != 'unclassified'})
    request = {'intent':bundle['intent'],'sources':sources,'source_methods':source_methods,
               'known_method_families':known_families,'evidence':bundle.get('evidence',{})}
    if session is None:
        session = {'system':DESIGN,'request':request,'messages':[{'role':'user','content':canonical(request)}],
                   'calls':0,'corrections':0,'wall_seconds':0.0}
        atomic_json(audit/'request.json',request)
    if session['system'] != DESIGN or session['request'] != request:
        raise RuntimeError('implementation source/prompt changed; do not mix delivery sessions')
    if session.get('accepted'):
        value = session['accepted']
        return accept(value['code'],value['method'],value['note'],session['wall_seconds'],'api-edits')
    evidence = ResearchTools(run,state,node['plan']['research_session']['history_directory'],{})
    client = ToolClient(credentials,ledger)
    # The old three-attempt delivery bound is retained, not expanded into an agent.
    while session['corrections'] < 3 and session['calls'] < 12 or 'pending' in session:
        if (run/'STOP').exists():
            raise KeyboardInterrupt()
        if 'pending' not in session:
            session['calls'] += 1
            atomic_json(session_path,session)
            tick = time.monotonic()
            response = client.call('design',DESIGN,session['messages'],api_tools=[EDIT_TOOL,INSPECT,INTENT_ERROR_TOOL],
                                   node_id=node['node_id'],revision=node['revision'],round_id=state['round'])
            session['wall_seconds'] += time.monotonic()-tick
            session['pending'] = response['content']
            session['messages'].append({'role':'assistant','content':response['content']})
            atomic_json(audit/f"response-{session['calls']}.json",response)
            atomic_json(session_path,session)
        calls = [x for x in session['pending'] if x.get('type') == 'tool_use']
        replies=[]
        if not calls:
            session['corrections'] += 1
            session['messages'].append({'role':'user','content':'Submit the existing intended changes via apply_edits. Retain the design; no Markdown code label is required.'})
        for call in calls:
            try:
                if call['name'] == 'inspect':
                    result = evidence.inspect(**call['input'])
                elif call['name'] == 'intent_error':
                    if len(calls) != 1 or not str(call['input'].get('reason', '')).strip():
                        raise DeliveryError('Return intent_error alone with a brief reason')
                    session['intent_error'] = call['input']['reason']
                    atomic_json(session_path, session)
                    raise IntentError(call['input']['reason'])
                elif call['name'] == 'apply_edits':
                    if len(calls) != 1:
                        raise DeliveryError('submit one atomic edit transaction after queries return')
                    args = call['input']
                    code = apply_edits(base,args.get('edits'))
                    # A malformed optional note never discards generated code.
                    note = args.get('note','')
                    note = note if isinstance(note,str) else canonical(note)
                    method = method_descriptor(args.get('method'))
                    session['accepted']={'code':code,'method':method,'note':note}
                    atomic_json(session_path,session)
                    return accept(code,method,note,session['wall_seconds'],'api-edits')
                else:
                    raise DeliveryError('use inspect or apply_edits')
                replies.append({'type':'tool_result','tool_use_id':call['id'],'content':canonical(result)})
            except (DeliveryError,TypeError,KeyError,ValueError) as error:
                if isinstance(error,CandidateError):
                    raise  # Preserve candidate; technical repair, not design regeneration.
                session['corrections'] += 1
                replies.append({'type':'tool_result','tool_use_id':call['id'],'is_error':True,
                    'content':canonical({'error':str(error),'instruction':'Retain the intended code. Correct this delivery only; do not redesign.'})})
        if replies:
            session['messages'].append({'role':'user','content':replies})
        session.pop('pending')
        atomic_json(session_path,session)
    raise DeliveryError('delivery needs attention; generated response/candidate retained, no technical repair or new revision')
