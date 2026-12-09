#!/usr/bin/env python3
"""Render the exact CC planning-system addition and initial message offline."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsi.cc_planning import planning_prompt
from rsi.planning_layout import planning_messages
from rsi.storage import read_json
from scripts.research_stage_runner import file_delivery_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial', type=Path, required=True,
                        help='Planning initial-state JSON, not a model response.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draft', action='store_true')
    args = parser.parse_args()
    complete = planning_prompt(read_json(args.initial), joint_drafts=args.draft)
    system, initial = planning_messages(complete)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'system-instruction.md').write_text(system, encoding='utf-8')
    message = file_delivery_prompt(initial, '/submission/action_plans.json')
    (args.output / 'prompt-001.md').write_text(message, encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
