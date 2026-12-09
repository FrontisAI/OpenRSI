"""Separate the complete existing planning instruction from its initial state."""

POLICY_START = '\nProgressively open /history/nodes/node-NNN/report.json'
PLANNING_SCOPE = '''OEC SYSTEM INSTRUCTION -- RESEARCH PLANNING
The following instruction governs RESEARCH PLANNING and its submission
corrections. Each subsequent stage follows its own stage instruction.

'''


def planning_messages(complete_prompt):
    """Split the planning prompt into its system instruction and initial message."""
    boundary = complete_prompt.index(POLICY_START)
    initial = complete_prompt[:boundary]
    policy = complete_prompt[boundary:]
    return PLANNING_SCOPE + policy, 'OEC INITIAL MESSAGE\n' + initial
