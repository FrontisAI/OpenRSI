"""Shared scientific plan validation for the native OEC planner."""
import copy
import re
from nanorsi.brain import Toolbox
from nanorsi.protocol import require_eight_seed_candidate, require_eight_seed_screen
from nanorsi.storage import canonical

MAX_PLANS = 5


class PlanRuleError(ValueError):
    """The proposed experiment is forbidden, not merely malformed."""


def eligible_source(toolbox, node_id):
    # Missing/invalid IDs are routing errors; a known but ineligible source is a
    # research execution constraint and may require a different experiment.
    toolbox.node(node_id)
    try:
        return toolbox.eligible(node_id)
    except ValueError as error:
        raise PlanRuleError(str(error)) from error

PLAN_PROPERTIES = {
    'operation': {'type': 'string', 'enum': ['draft', 'new_direction', 'improve_direction', 'crossover', 'evaluate_existing']},
    'intent_text': {'type': 'string', 'minLength': 1, 'description': 'Concrete experimental change, preserved settings and research question. Prose only; a separate code worker implements it.'},
    'evidence_refs': {'type': 'array', 'items': {'type': 'string'}},
    'primary_node': {'type': 'integer'}, 'secondary_node': {'type': 'integer'},
    'train_steps': {'type': 'integer', 'minimum': 1},
    'implementation': {'type': 'string', 'enum': ['edit', 'reuse_recipe'], 'description': 'edit delegates implementation to the code worker; reuse_recipe changes only the step literal.'},
    'node_id': {'type': 'integer'}, 'n': {'type': 'integer', 'minimum': 1, 'maximum': 8,
        'description': 'Size of a separate complete canonical seed set, starting at seed 0; earlier smaller sets do not count toward it.'},
}


def execution_fields(operation):
    return {'operation', 'intent_text', 'evidence_refs'} | (
        {'node_id', 'n'} if operation == 'evaluate_existing' else
        {'primary_node', 'secondary_node', 'train_steps', 'implementation'})


def plan_schema():
    """The same field inventory is used by tools, validation and correction feedback."""
    return {'type': 'object', 'properties': copy.deepcopy(PLAN_PROPERTIES),
            'required': ['operation', 'intent_text'], 'additionalProperties': False,
            'allOf': [
                {'if': {'properties': {'operation': {'const': op}}, 'required': ['operation']},
                 'then': {'required': ['node_id', 'n'] if op == 'evaluate_existing' else ['primary_node'],
                          'properties': {k: False for k in PLAN_PROPERTIES if k not in execution_fields(op)}}}
                for op in PLAN_PROPERTIES['operation']['enum']]}


def require_research_intent(text):
    """Reject explicit interface probes, not judge the quality of scientific prose."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Specify the experimental change and question; empty intent cannot be implemented')
    if (re.match(r'^\s*(?:schema|interface|format|tool)\s+(?:probe|test)\b', text, re.I)
            or re.fullmatch(r'\s*(?:TODO|TBD|placeholder)[.!\s]*', text, re.I)):
        raise ValueError('Interface probes and placeholder intent are not experiments. Restore the original scientific plan; do not request code generation')


def check_delivery_intent(stage, args):
    locked = stage.get('delivery_correction')
    if locked and [p.get('intent_text') for p in args.get('plans', [])] != [p['intent_text'] for p in locked['plans']]:
        raise ValueError('Delivery correction must preserve the original plan count and intent_text; use corrected_request from the previous error')


def commit_error_feedback(stage, args, error):
    semantic = any(p.get('operation') == 'evaluate_existing' and
                   any(k in p for k in ('train_steps', 'implementation', 'primary_node', 'secondary_node'))
                   for p in args.get('plans', []) if isinstance(p, dict))
    if semantic:
        stage.pop('delivery_correction', None)
        return {'error': str(error), 'error_type': 'execution_semantics_conflict',
                'original_request': copy.deepcopy(args),
                'instruction': 'evaluate_existing cannot change immutable code or train_steps. '
                'Preserve the requested experiment: for a budget change submit improve_direction, '
                'primary_node, implementation=reuse_recipe and the requested train_steps. '
                'Do not discard execution fields and measure a different budget. '
                'Alternatively explicitly choose a different legal experiment.'}
    if isinstance(error, PlanRuleError):
        stage.pop('delivery_correction', None)
        return {'error': str(error), 'error_type': 'plan_rejected',
                'instruction': 'This experiment violates a research execution rule. '
                    'The original intent is not locked: choose a different legal experiment '
                    'or a legal feedback action in this same conversation. Do not resubmit '
                    'the forbidden experiment or clone its code to bypass the rule. '
                    'Preserve still-useful plans and evidence; all source-read, slot, '
                    'screening and certification rules remain unchanged.'}
    plans = args.get('plans')
    if isinstance(plans, list) and plans:
        try:
            for p in plans:
                require_research_intent(p.get('intent_text'))
            corrected = copy.deepcopy(args)
            corrected['plans'] = [{k: v for k, v in p.items() if k in execution_fields(p.get('operation'))} for p in plans]
            stage.setdefault('delivery_correction', corrected)
        except (ValueError, AttributeError):
            pass
    result = {'error': str(error), 'error_type': 'delivery_error',
              'instruction': 'Planning submits intent and routing only. A separate code worker implements it. Remove code/edit/patch fields; do not guess another code field. Retain the original scientific intent and plan count; correct only rejected routing fields.',
              'allowed_fields': {op: sorted(execution_fields(op)) for op in PLAN_PROPERTIES['operation']['enum']}}
    if stage.get('delivery_correction'):
        result['corrected_request'] = stage['delivery_correction']
    return result


def initial_drafts_remaining(state):
    return max(0, state.get('initial_draft_target', 0) -
               sum(n.get('operation') == 'draft' for n in state['nodes']))


def validate_initial_stage(state, proposals):
    if not state.get('initial_draft_target'):
        return
    remaining = initial_drafts_remaining(state)
    if remaining:
        if len(proposals) > remaining:
            raise PlanRuleError(f'initial stage has only {remaining} draft slot(s) remaining')
        for p in proposals:
            if (p.get('operation') != 'draft'
                    or p.get('train_steps') != 3290 or p.get('implementation') != 'edit'):
                raise PlanRuleError('initial stage requires draft from an eligible completed source, train_steps=3290, implementation=edit')
    elif any(p.get('operation') == 'draft' for p in proposals):
        raise PlanRuleError('initial drafts complete; use a regular search operator')


def execution_plans(root, state, proposals, portfolio_reason):
    """Validate routing and scientific protocol, never interpret research prose."""
    if not 1 <= len(proposals) <= MAX_PLANS:
        raise ValueError(f'portfolio must contain 1..{MAX_PLANS} plans')
    if len(proposals) > 1 and (not isinstance(portfolio_reason, str) or not portfolio_reason.strip()):
        raise ValueError('multiple plans need a brief portfolio explanation')
    toolbox = Toolbox(root, state, {})
    accepted, errors = [], []
    for i, item in enumerate(proposals, 1):
        plan = dict(item)
        op = plan.get('operation')
        if op == 'evaluate_existing' and any(k in plan for k in ('train_steps','implementation','primary_node','secondary_node')):
            raise PlanRuleError('evaluate_existing is immutable; budget changes require improve_direction + reuse_recipe + train_steps')
        allowed = execution_fields(op)
        faults = []
        if set(plan) - allowed:faults.append('unknown execution fields: ' + ', '.join(sorted(set(plan)-allowed)))
        try:
            require_research_intent(plan.get('intent_text'))
        except ValueError as error:
            faults.append(str(error))
        refs = plan.get('evidence_refs', [])
        if not isinstance(refs, list) or any(not isinstance(r, str) for r in refs):faults.append('evidence_refs must be paths')
        if op not in {'draft','improve_direction','new_direction','crossover','evaluate_existing'}:faults.append('unknown operator')
        if op == 'evaluate_existing':
            if type(plan.get('n')) is not int or not 1 <= plan['n'] <= 8:faults.append('n must be integer 1..8')
        elif 'train_steps' in plan and (type(plan['train_steps']) is not int or plan['train_steps'] <= 0):faults.append('train_steps must be a positive integer')
        if op != 'evaluate_existing' and 'implementation' in plan:
            if plan['implementation'] not in {'reuse_recipe', 'edit'}:
                faults.append('implementation must be reuse_recipe or edit')
            if plan['implementation'] == 'reuse_recipe' and (op not in {'improve_direction','draft'} or 'train_steps' not in plan):
                faults.append('reuse_recipe requires an improve/draft step probe with train_steps')
        try:
            if op == 'evaluate_existing':
                sources = [eligible_source(toolbox, plan.get('node_id'))]
                if state.get('evaluation_protocol') == 'cumulative-canonical-seeds-v1':
                    from nanorsi.cumulative import require_extendable
                    try:require_extendable(state['nodes'],sources[0],plan.get('n'))
                    except ValueError as error:raise PlanRuleError(str(error)) from error
                if state.get('evaluation_protocol') == 'independent-canonical-seed-sets-v1':
                    from nanorsi.evaluation_policy import require_requestable
                    try:require_requestable(state['nodes'],sources[0],plan.get('n'))
                    except ValueError as error:raise PlanRuleError(str(error)) from error
                if plan.get('n') == 8 and state.get('evaluation_protocol') not in {'cumulative-canonical-seeds-v1', 'independent-canonical-seed-sets-v1'}:
                    try:
                        require_eight_seed_screen(sources[0])
                    except ValueError as error:
                        raise PlanRuleError(str(error)) from error
                plan['reason'] = plan.get('intent_text', '')
                if plan.get('n') == 8 and state.get('evaluation_protocol') not in {'cumulative-canonical-seeds-v1', 'independent-canonical-seed-sets-v1'} and sources[0]['train_steps'] >= state['record']['train_steps']:
                    # The same raw note must explain this evidence cost; no prose schema.
                    plan['why_not_smaller_n'] = plan.get('intent_text', '')
            else:
                sources = [eligible_source(toolbox, plan.get('primary_node'))]
                if op == 'draft' and not state.get('initial_draft_target') and len(state['nodes']) != 1:
                    raise PlanRuleError('draft only during initialization')
                if op == 'crossover':
                    sources.append(eligible_source(toolbox, plan.get('secondary_node')))
                    if sources[0]['node_id'] == sources[1]['node_id']:
                        raise PlanRuleError('crossover needs distinct sources')
                elif plan.get('secondary_node') is not None:faults.append('donor only allowed for crossover')
                plan['method_families'] = ['unclassified']
            plan['source_hashes'] = {str(n['node_id']): n['code_sha256'] for n in sources}
            for node in sources:toolbox.source(node['node_id'])
        except PlanRuleError:
            raise
        except ValueError as error:
            faults.append(str(error))
        if faults:errors.extend(f'plan {i}: {f}' for f in faults)
        accepted.append(plan)
    if errors:raise ValueError('; '.join(errors))
    if len({canonical(p) for p in accepted}) != len(accepted):raise PlanRuleError('duplicate portfolio plans')
    return accepted


def validate_plans(root, state, proposals, portfolio_reason=None):
    if not isinstance(proposals, list) or not all(isinstance(p, dict) for p in proposals):
        raise ValueError("proposals must be a list of plan objects")
    if not 1 <= len(proposals) <= MAX_PLANS:
        raise PlanRuleError(f'portfolio must contain 1..{MAX_PLANS} plans')
    validate_initial_stage(state, proposals)
    for proposal in proposals:
        if proposal.get("operation") == "evaluate_existing" and proposal.get("n") == 8 and type(proposal.get("node_id")) is int:
            try:
                require_eight_seed_candidate(proposal["node_id"])
            except ValueError as error:
                raise PlanRuleError(str(error)) from error
    normalized = []
    for proposal in proposals:
        item = dict(proposal)
        if item.get("operation") != "evaluate_existing":
            item["method_families"] = ["unclassified_pending_report"]
        normalized.append(item)
    if any('intent_text' in p for p in proposals):
        # Do not insert legacy prose fields into new executable-only plans.
        accepted = execution_plans(root, state, proposals, portfolio_reason)
    else:
        accepted = Toolbox(root, state, {}).validate(normalized, portfolio_reason)
    by_id = {n["node_id"]: n for n in state["nodes"]}

    def ancestors(node_id):
        found, pending = set(), list(by_id[node_id].get("parent_ids", []))
        while pending:
            current = pending.pop()
            if current not in found:
                found.add(current)
                pending.extend(by_id[current].get("parent_ids", []))
        return found

    for item in accepted:
        if item["operation"] == "evaluate_existing" and item["n"] == 8 and state.get('evaluation_protocol') not in {'cumulative-canonical-seeds-v1', 'independent-canonical-seed-sets-v1'}:
            sha = by_id[item["node_id"]]["code_sha256"]
            if any(e.get("completed") and e.get("n") == 8 and e.get("code_sha256") == sha
                   for node in state["nodes"] for e in node.get("evaluations", [])):
                raise PlanRuleError("same immutable code already has a complete eight-seed result in this run; no cross-node lucky reruns")
        if item["operation"] == "crossover":
            a, b = item["primary_node"], item["secondary_node"]
            if 0 in (a, b) or a in ancestors(b) or b in ancestors(a):
                raise PlanRuleError("crossover requires non-baseline non-ancestor branches")
    return accepted
