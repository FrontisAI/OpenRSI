"""Small factual direction views over existing nodes; no new model summaries."""
from nanorsi.decision_display import COMPARISON_GROUPS
from nanorsi.protocol import RECORD_BAR
from nanorsi.research_index import by_n, current_evaluations, family


RECENT_ATTEMPTS = 3
DIRECTION_NOTE = (
    'Descriptions and implementation notes are attributed worker text, not verified '
    'mechanism claims. Recent attempts include direct source/donor and result roles, '
    'ordered by latest evaluation completion; they are a display window, not the full '
    'history or a source-selection restriction. Matched deltas describe measurements, '
    'not causality. Passing eight-seed evidence is not a new global-record claim.'
)


def activity(node):
    times = [e.get('finished_at', '') for e in current_evaluations(node)]
    return max([node.get('completed_at', '') or '', *[t for t in times if t]]), node['node_id']


def measurements(node):
    if node.get('protocol_valid') is not True:
        return []
    return [{
        'evaluation_id': e['evaluation_id'], 'train_steps': e['train_steps'],
        'n': e['n'], 'loss_mean': e['loss_mean'],
        'curve_ref': f"evaluations/{e['evaluation_id']}/curve.json",
    } for _, e in sorted(by_n(node).items())]


def direction_cards(groups, nodes, comparisons):
    """Project each direction without ranking arbitrary code or inventing findings."""
    from nanorsi.science import method_for
    contrasts = [(group, row) for group in COMPARISON_GROUPS
                 for row in comparisons.get(group, [])]
    cards = {}
    for name, original in groups.items():
        members = [node for node in nodes.values() if family(node) == name]
        member_ids = {node['node_id'] for node in members}
        card = dict(original)
        described = [node for node in members if node.get('protocol_valid') is True
                     and by_n(node) and method_for(node).get('summary')]
        if described:
            exemplar = min(described, key=lambda node: node['node_id'])
            card['description'] = {'node_id': exemplar['node_id'],
                                   'text': method_for(exemplar)['summary']}
        certified = [(node, e) for node in members if node.get('protocol_valid') is True
                     for e in by_n(node).values() if e['n'] == 8 and e['loss_mean'] < RECORD_BAR]
        if certified:
            node, e = min(certified, key=lambda pair: (
                pair[1]['train_steps'], pair[1].get('finished_at', ''), pair[0]['node_id']))
            card['lowest_certified'] = {'node_id': node['node_id'],
                                       **next(v for v in measurements(node) if v['n'] == 8)}
        related = [node for node in nodes.values()
                   if (node['node_id'] in member_ids
                       or member_ids.intersection(node.get('parent_ids', [])))
                   and (by_n(node) or node.get('status') == 'failed')]
        recent = []
        for node in sorted(related, key=activity)[-RECENT_ATTEMPTS:]:
            node_id = node['node_id']
            row = {'node_id': node_id, 'parent_ids': node.get('parent_ids', []),
                   'method_family': family(node), 'status': node.get('status'),
                   'results': measurements(node),
                   'report_ref': f'nodes/node-{node_id:04d}/report.json',
                   'intent_ref': f'nodes/node-{node_id:04d}/details/intent.json'}
            latest = current_evaluations(node)
            if latest and latest[-1].get('completed') is not True:
                row['latest_evaluation_status'] = latest[-1].get('status', 'incomplete')
            note = node.get('implementation_note')
            if note and node.get('plan', {}).get('implementation') != 'reuse_recipe':
                row['implementation_note'] = note
            for result in row['results']:
                matches = [(group, c) for group, c in contrasts
                           if c['after_node'] == node_id and c['n'] == result['n']
                           and c['evidence_refs'].get('after') == result['curve_ref']]
                if not matches:
                    continue
                group, control = min(matches, key=lambda pair: (
                    pair[1]['before_node'] not in node.get('parent_ids', []),
                    pair[0] != 'config_only', pair[1]['before_node']))
                refs = control['evidence_refs']
                result['comparison'] = {
                    'group': group, 'before_node': control['before_node'],
                    'before_train_steps': control['train_steps']['before'],
                    'before_loss_mean': control['loss_mean']['before'],
                    'delta': control['delta'], 'before_curve_ref': refs['before'],
                    **({'code_diff_ref': refs['code_diff']} if refs.get('code_diff') else {}),
                }
                if (group == 'steps_only' and control['before_node'] in node.get('parent_ids', [])
                        and 'implementation_note' not in row):
                    row['code_change'] = (f"train_steps {control['train_steps']['before']} -> "
                                          f"{control['train_steps']['after']}; same AST except train_steps")
            recent.append(row)
        card['recent_attempts'] = recent
        cards[name] = card
    return cards
