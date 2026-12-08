"""Node-local API repair: precise edits, isolated CPU checks, durable delivery."""
import time
from pathlib import Path

from nanorsi.client import ToolClient
from nanorsi.executor import apply_edits
from nanorsi.errors import DeliveryError
from nanorsi.oec_loop import tool
from nanorsi.protocol import validate_code, frozen_difference, regions
from nanorsi.references import resolve_reference
from nanorsi.sandbox import namespace, own_tree, run_process
from nanorsi.storage import atomic_json, canonical, digest, now, read_json


class RepairDeclined(Exception):
    pass


PROMPT = """Repair the supplied failed candidate, not its research plan. The controller
provides exact failed source, intent and diagnostics. Preserve frozen text and the committed
training budget. High finite loss is not a technical defect. Use apply_edits for precise
changes; the controller retains the complete file. Explain the fix briefly in plain text.
Use read_evidence only for a specific missing fact. CPU checks are optional and should
answer a concrete repair question. Prefer a minimal reproduction and targeted regression;
do not enumerate alternative research designs or prove stability over every shape and
training horizon. No GPU, dataset, network, background tasks or shell polling are available.
run_cpu_check runs Python synchronously in an isolated CPU sandbox with a 120-second
per-check safety timeout. A timeout is not evidence of numerical failure. Read the candidate
at /workspace/train_gpt_simple.py without importing its training entry point.
Once adequately supported, finish_repair(status='repaired', note=...) and let the controller
evaluate it. CPU tests do not prove training success. Record unavoidable scientific changes
in the note. If a fix requires choosing a different research intent, return status='unresolved'
with the reason, preserving the failed experiment for the brain. Do not silently redesign.
Delivery errors require only correcting the indicated tool arguments, not fresh design.
For frozen-text failures, restore the trusted frozen text exactly in one atomic edit
transaction; editable code changes may be included. Repair can restore corrupted frozen
text, never change the trusted baseline's frozen text. Imports belong inside editable
regions, e.g. inside set_hparams, not before its schedule marker or in the file preamble.
apply_edits checks frozen text directly; a numerical CPU check does not test that boundary.
"""

TOOLS = [
    tool('read_evidence', 'Read a specific immutable scientific evidence ref.',
         {'ref': {'type':'string'}, 'offset': {'type':'integer'}}, ['ref']),
    tool('apply_edits', 'Apply atomic exact-match edits to the current candidate.',
         {'edits': {'type':'array','items':{'type':'object','properties':{
             'old':{'type':'string'},'new':{'type':'string'}},'required':['old','new']}}}, ['edits']),
    tool('run_cpu_check', 'Run a targeted Python check, synchronously, CPU only.',
         {'code':{'type':'string'}}, ['code']),
    tool('finish_repair', 'Deliver repaired code or a specific unresolved failure.',
         {'status':{'type':'string','enum':['repaired','unresolved']},'note':{'type':'string'}}, ['status','note']),
]


def cpu_check(project, run, directory, code, script, node, label):
    directory.mkdir(parents=True, exist_ok=True)
    saved = read_json(directory/'receipt.json')
    if saved:
        return saved
    work = directory/'input'; work.mkdir(exist_ok=True)
    (work/'train_gpt_simple.py').write_text(code)
    (work/'check.py').write_text(script)
    own_tree(work)
    argv = namespace(project, work, writable=False)
    argv += ['/usr/bin/timeout','--kill-after=5','120','/usr/bin/python3','-u','/workspace/check.py']
    outcome = run_process(argv, directory/'output.log', run/'active.json', run/'STOP',
                          kind='api_repair_cpu', identity={'node_id':node['node_id'],
                          'revision':node['revision'],'check':label})
    result = {**outcome, 'output':(directory/'output.log').read_text(errors='replace')[-16000:],
              'evidence_ref':str((directory/'output.log').relative_to(run)),
              'source_sha256':digest(work/'train_gpt_simple.py')}
    atomic_json(directory/'receipt.json', result)
    return result


def implement(project, run, node, state, credentials, ledger, *, repair):
    project, run = Path(project), Path(run)
    directory = run/'nodes'/f"node-{node['node_id']:04d}"
    work = directory/'work'; source = work/'train_gpt_simple.py'
    audit = directory/'api-repair'/f"r{node['revision']}"; audit.mkdir(parents=True, exist_ok=True)
    path = audit/'session.json'
    session = read_json(path)
    if session is None:
        from nanorsi.scientific_library import scientific_intent
        current = source.read_text()
        reference = (project/'baseline/train_gpt_simple.py').read_text()
        try:
            spans = [{'start_line':current[:a].count('\n')+1,
                      'end_line':current[:b].count('\n')+1} for a,b in regions(current)]
        except ValueError:
            spans = []
        request = {'source':current, 'intent':scientific_intent(node['plan']), 'failure':repair,
                   'frozen_contract':{'diagnostic':frozen_difference(current, reference),
                       'editable_line_spans':spans,
                       'rule':'Final frozen text must exactly match the controller baseline. Restoration edits may target corrupted frozen text.'},
                   'failure_log_ref':'failure.log' if node.get('evaluations') and node['evaluations'][-1].get('log_path') else None,
                   'parent_source_refs':[f'nodes/node-{i:04d}/source/train_gpt_simple.py' for i in node['parent_ids']]}
        session = {'system':PROMPT,'messages':[{'role':'user','content':canonical(request)}],
                   'original':source.read_text(),'candidate':source.read_text(),'calls':0,'wall_seconds':0.0}
        atomic_json(path, session)
    if session['system'] != PROMPT:
        raise RuntimeError('repair prompt changed within a saved session')

    def deliver(value):
        if value['status'] == 'unresolved':
            raise RepairDeclined(value['note'])
        source.write_text(session['candidate'])
        (work/'proposal.json').write_text(value['note'])
        atomic_json(work/'protocol.json', {'design_description':'text'})
        receipt = {'backend':'api-repair','wall_seconds':session['wall_seconds'],
                   'finished_at':now(),'source_sha256':digest(source),'note':value['note']}
        atomic_json(audit/'receipt.json',receipt)
        return source, value['note'], receipt

    if session.get('accepted'):
        return deliver(session['accepted'])
    client = ToolClient(credentials, ledger)
    while session['calls'] < 24 or 'pending' in session:
        if (run/'STOP').exists():
            raise KeyboardInterrupt()
        if 'pending' not in session:
            tick = time.monotonic()
            response = client.call('repair',PROMPT,session['messages'],api_tools=TOOLS,
                node_id=node['node_id'],revision=node['revision'],round_id=state['round'])
            session['wall_seconds'] += time.monotonic()-tick
            session['calls'] += 1
            session['messages'].append({'role':'assistant','content':response['content']})
            session['pending'] = response['content']
            atomic_json(path,session)
        calls = [b for b in session['pending'] if b.get('type') == 'tool_use']
        replies = []
        for index, call in enumerate(calls):
            label = f"call-{session['calls']:03d}-{index}"
            saved = audit/(label+'.json')
            result = read_json(saved)
            if result is None:
                tick = time.monotonic()
                try:
                    args = call['input']; name = call['name']
                    if name == 'read_evidence':
                        if args['ref'] == 'failure.log':
                            target=(run/node['evaluations'][-1]['log_path']).resolve()
                            if not target.is_relative_to(run.resolve()):
                                raise ValueError('failure log escaped run')
                            ref='failure.log'
                        else:
                            history = Path(node['plan']['research_session']['history_directory'])
                            ref, target = resolve_reference(args['ref'],history,state,field='ref')
                        text = target.read_text(); offset = args.get('offset',0)
                        if type(offset) is not int or not 0 <= offset <= len(text):
                            raise ValueError('offset must be within the evidence text')
                        result = {'ref':ref,'text':text[offset:offset+16000],
                                  'next_offset':offset+16000 if offset+16000<len(text) else None}
                    elif name == 'apply_edits':
                        candidate = apply_edits(session['candidate'], args['edits'],
                            frozen_reference=(project/'baseline/train_gpt_simple.py').read_text())
                        check = audit/'candidate.py'; check.write_text(candidate)
                        checked = validate_code(check,project/'baseline/train_gpt_simple.py')
                        if checked['train_steps'] != node['plan'].get('train_steps', node.get('train_steps')):
                            raise ValueError('repair changed the committed training budget')
                        result = {'candidate':candidate,'message':'Edits applied; frozen regions and budget checked.'}
                    elif name == 'run_cpu_check':
                        result = cpu_check(project,run,audit/label,session['candidate'],args['code'],node,label)
                    elif name == 'finish_repair':
                        if len(calls) != 1:
                            raise ValueError('finish_repair must be submitted alone')
                        if args['status'] not in ('repaired','unresolved') or not isinstance(args['note'],str) or not args['note'].strip():
                            raise ValueError('provide repaired/unresolved and a brief nonempty note')
                        if args['status'] == 'repaired' and session['candidate'] == session['original']:
                            raise ValueError('failed code is unchanged; repair it or return unresolved')
                        result = {'accepted':args}
                    else:
                        raise ValueError('unknown repair tool')
                except (DeliveryError,ValueError,TypeError,KeyError) as error:
                    result = {'error':str(error),'instruction':'Correct this call only; retain candidate and intent.'}
                session['wall_seconds'] += time.monotonic()-tick
                atomic_json(saved,result)
            if 'candidate' in result:
                session['candidate'] = result['candidate']
            if 'accepted' in result:
                session['accepted'] = result['accepted']; atomic_json(path,session)
                return deliver(result['accepted'])
            replies.append({'type':'tool_result','tool_use_id':call['id'],
                'is_error':'error' in result,'content':canonical({k:v for k,v in result.items() if k!='candidate'})})
        session['messages'].append({'role':'user','content':replies or 'Use a repair tool; retain the current diagnosis and candidate.'})
        session.pop('pending'); atomic_json(path,session)
    raise RuntimeError('repair interaction safety limit reached; candidate and conversation retained')
