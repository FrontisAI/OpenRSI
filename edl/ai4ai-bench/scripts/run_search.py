#!/usr/bin/env python3
"""Run one or more AI4AI task proxy searches."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Running this file directly puts scripts/ rather than the repository root on
# sys.path. Keep the documented `python scripts/run_search.py` entry point usable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.search import add_common_args, run_selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", required=True, help="AI4AI task name; repeat to select multiple tasks")
    add_common_args(parser)
    args = parser.parse_args()
    return run_selected(args)


if __name__ == "__main__":
    sys.exit(main())
