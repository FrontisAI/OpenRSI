"""Independent complete evaluation sets; archived cumulative evidence stays immutable."""
import statistics

from nanorsi.protocol import SEEDS

POLICY = 'independent-canonical-seed-sets-v1'
UNGATED = {POLICY, 'cumulative-canonical-seeds-v1'}
DESCRIPTION = ('Explicit brain request only. n is the size of a separate complete set, '
               'starting at canonical seed 0 every time: 1 then 3 then 8 trains 12 trials. '
               'Do not combine earlier measurements into a new set. No single-seed loss '
               'admission gate. A record requires the complete fixed eight-seed mean '
               'strictly <3.27859 and fewer steps. No lucky repeated eight-seed sets. '
               'Baseline node 0 remains an n=1 reference.')


def matching_events(nodes, node):
    return [(other, e) for other in nodes for e in other.get('evaluations', [])
            if e.get('code_sha256') == node['code_sha256']
            and e.get('train_steps') == node['train_steps']]


def existing_set(nodes, node, n):
    for other, e in matching_events(nodes, node):
        if (e.get('completed') and e.get('protocol_valid') and e.get('n') == n
                and e.get('seeds') == list(SEEDS[:n])
                and (e.get('evaluation_protocol') == POLICY or n == 1)):
            return other, e
    return None


def require_requestable(nodes, node, n):
    if existing_set(nodes, node, n):
        return  # Reference the complete set; never repackage it as a fresh replicate.
    for _, e in matching_events(nodes, node):
        if e.get('status') in {'failed', 'pending', 'running'}:
            raise ValueError('Failed or unfinished evaluation requires diagnosis before another measurement.')
        if e.get('status') == 'cancelled' and e.get('failure_origin') != 'controller_stop':
            raise ValueError('Cancelled evaluation requires diagnosis before retry.')
        if n == 8 and e.get('completed') and e.get('n') == 8:
            raise ValueError('Complete eight-seed evidence already exists; no lucky repeat across protocols.')


def cost_summary(nodes, node=None, target=8):
    samples, seen = [], set()
    for other in nodes:
        for e in other.get('evaluations', []):
            eid = e.get('evaluation_id')
            if eid in seen:
                continue
            seen.add(eid)
            count = e.get('new_seed_count', e.get('n', 0))
            wall = e.get('wall_seconds')
            if e.get('completed') and count and type(wall) in (int, float) and wall > 0:
                samples.append(wall / count)
    per = statistics.median(samples[-20:]) if samples else None
    result = {'basis': 'median observed training time per executed seed; estimate, not a deadline',
              'policy': 'Each new n-seed request runs all n seeds; earlier smaller sets do not reduce its cost.'}
    if per is not None:
        result['estimated_minutes_per_seed'] = round(per / 60, 1)
        result['estimated_full_eight_minutes'] = round(8 * per / 60, 1)
    if node is not None:
        previous = existing_set(nodes, node, target)
        result.update(requested_n=target, seeds_to_run=0 if previous else target)
        if previous:
            result['existing_evaluation_id'] = previous[1]['evaluation_id']
        if per is not None:
            result['estimated_evaluation_minutes'] = round(result['seeds_to_run'] * per / 60, 1)
    return result
