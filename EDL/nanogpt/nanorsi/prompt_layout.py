"""Paper-style planning layout without changing scientific content or tools."""
from copy import deepcopy

from nanorsi.storage import canonical


def planning_system(instructions, baseline):
    """Keep the complete instruction and default source in their existing role."""
    return ("OEC SYSTEM INSTRUCTION\n" + instructions
            + "\nFROZEN BASELINE SOURCE DATA\n" + baseline)


def initial_sections(context):
    """Partition, rather than summarize, the complete existing initial payload."""
    remaining = deepcopy(context)
    sections = []
    if 'capabilities' in remaining:
        sections.append(('Task and scientific contract (capabilities)',
                         remaining.pop('capabilities')))
    if 'meta' in remaining:
        meta = remaining.pop('meta')
        if isinstance(meta, dict):
            has_methods = 'methods' in meta
            methods = meta.pop('methods', None)
            sections.append(('Online search evidence (meta)', meta))
            if has_methods:
                sections.append(('Method-family direction registry (meta.methods)', methods))
        else:
            sections.append(('Online search evidence (meta)', meta))
    for key, title in (
        ('new_results', 'New experimental results (new_results)'),
        ('pending_evidence', 'Pending evidence (pending_evidence)'),
        ('decision_progress', 'Current decision progress (decision_progress)'),
    ):
        if key in remaining:
            sections.append((title, remaining.pop(key)))
    if remaining:
        sections.append(('Additional initial state', remaining))
    return sections


def initial_message(context):
    sections = ['OEC INITIAL MESSAGE']
    for title, value in initial_sections(context):
        sections.append(title + ':\n' + canonical(value))
    return '\n\n'.join(sections)
