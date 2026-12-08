"""Run-local, immutable per-seed evidence. No best-of-repeat selection."""
import statistics
from nanorsi.protocol import SEEDS

POLICY = 'cumulative-canonical-seeds-v1'


def matching(nodes, node):
    return [other for other in nodes if other.get('code_sha256') == node.get('code_sha256')
            and other.get('train_steps') == node.get('train_steps')]


def require_extendable(nodes, node, n):
    events=[e for other in matching(nodes,node) for e in other.get('evaluations',[])
            if e.get('evaluation_protocol')==POLICY and e.get('code_sha256')==node['code_sha256']
            and e.get('train_steps')==node['train_steps']]
    if any(e.get('completed') and e.get('n')==n for e in events):
        return  # An existing result can always be read, not retrained.
    if any(e.get('status') in {'failed','cancelled','pending','running'} for e in events):
        raise ValueError('This immutable recipe has a failed or unfinished seed attempt. Diagnose it or choose a changed recipe; do not repeat the seed to seek a better result.')


def cost_summary(nodes, node=None, target=8):
    """Observed incremental wall time, never an allocation score or deadline."""
    samples = []
    seen = set()
    for other in nodes:
        for e in other.get('evaluations', []):
            if e.get('evaluation_id') in seen:
                continue
            seen.add(e.get('evaluation_id'))
            count = e.get('new_seed_count', e.get('n', 0))
            wall = e.get('wall_seconds')
            if e.get('completed') and count and type(wall) in (int,float) and wall>0:
                samples.append(wall/count)
    per = statistics.median(samples[-20:]) if samples else None
    result = {'basis': 'median of last 20 completed incremental evaluations; estimate, not a deadline'}
    if per is not None:
        result['estimated_minutes_per_new_seed'] = round(per/60, 1)
    if node is not None:
        seeds = {t['seed'] for other in matching(nodes,node) for e in other.get('evaluations', [])
                 if e.get('evaluation_protocol') == POLICY and e.get('protocol_valid')
                 for t in e.get('trials', [])}
        missing = len(set(SEEDS[:target])-seeds)
        result.update(target_total=target, completed_seed_count=len(seeds), new_seed_count=missing)
        if per is not None:result['estimated_incremental_minutes']=round(missing*per/60,1)
    return result
