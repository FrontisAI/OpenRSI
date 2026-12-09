"""Assemble the EDL input table from locally prepared MLE-bench views."""

import argparse
import json
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.parquet as pq


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-root", type=Path, required=True,
                        help="Local validation view, with one subdirectory per task")
    parser.add_argument("--test-root", type=Path, required=True,
                        help="Local final-test view, with one subdirectory per task")
    parser.add_argument("--sandbox-validation-root", type=PurePosixPath, required=True,
                        help="Path to the same validation tasks on the evaluator")
    parser.add_argument("--task", action="append",
                        help="Include one task ID; repeat to select several (default: all 22)")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "eval.parquet")
    args = parser.parse_args()

    tasks = json.loads((DATA_DIR / "tasks.json").read_text(encoding="utf-8"))
    prompt = json.loads((DATA_DIR / "prompt.json").read_text(encoding="utf-8"))
    selected = set(args.task or [task["task_name"] for task in tasks])
    unknown = selected.difference(task["task_name"] for task in tasks)
    if unknown:
        parser.error(f"Unknown MLE-Lite task IDs: {', '.join(sorted(unknown))}")

    rows = []
    for task in tasks:
        name = task["task_name"]
        if name not in selected:
            continue
        validation = args.validation_root / name
        test = args.test_root / name
        description = (validation / "data/public/description.txt").read_text(encoding="utf-8")
        validation_preview = (validation / "info/data_description.txt").read_text(encoding="utf-8")
        test_preview = (test / "info/data_description.txt").read_text(encoding="utf-8")
        metadata = {
            **task,
            "data_dir": str(args.sandbox_validation_root / name),
            "task_description": description,
            "data_description": (
                f"validation data description:\n{validation_preview.rstrip()}\n\n"
                f"submit-test data description:\n{test_preview.rstrip()}\n"
            ),
        }
        rows.append({"prompt": prompt, "metadata": metadata})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), args.output)
    print(f"Wrote {len(rows)} task(s) to {args.output}")


if __name__ == "__main__":
    main()
