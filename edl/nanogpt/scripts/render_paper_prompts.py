#!/usr/bin/env python3
"""Render the exact active planning layout without models or training."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanorsi.oec_loop import tools_for_stage
from nanorsi.oec_prompts import PLANNING, DRAFT_PLANNING
from nanorsi.prompt_layout import initial_message, planning_system
from nanorsi.storage import atomic_json, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', type=Path, required=True,
                        help='Existing portfolio-context.json; values are retained verbatim.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draft', action='store_true')
    parser.add_argument('--baseline', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'baseline/train_gpt_simple.py')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rules = DRAFT_PLANNING if args.draft else PLANNING
    (args.output / 'system-instruction.txt').write_text(
        planning_system(rules, args.baseline.read_text()), encoding='utf-8')
    (args.output / 'initial-message.txt').write_text(
        initial_message(read_json(args.context)), encoding='utf-8')
    atomic_json(args.output / 'native-tools.json', tools_for_stage())
    print(args.output)


if __name__ == '__main__':
    main()
