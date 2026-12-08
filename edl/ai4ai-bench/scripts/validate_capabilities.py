#!/usr/bin/env python3
"""Validate all reviewed task-local scientific capability catalogs."""
from __future__ import annotations

import json

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.oec.capabilities import load_capability_index
from rsi.tasks import TASKS


def main() -> None:
    result = {}
    for task in sorted(TASKS):
        index = load_capability_index(task)
        result[task] = {
            "capabilities": len(index["capabilities"]),
            "index_digest": index["index_digest"],
        }
    if len(result) != 8:
        raise RuntimeError(f"expected eight reviewed capability indexes, found {len(result)}")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
