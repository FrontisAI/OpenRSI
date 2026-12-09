#!/usr/bin/env python3
"""Validate reviewed capability paths and symbols inside official task images."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.oec.capabilities import load_capability_index, validate_capability_sources


EXTRACT = r"""
import json, pathlib, sys
root = pathlib.Path('/workspace')
paths = json.loads(sys.argv[1])
files = {}
for name in paths:
    path = root / name
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(name)
    if path.stat().st_size > 1000000:
        raise RuntimeError('reviewed source is too large: ' + name)
    files[name] = path.read_text(errors='replace')
print(json.dumps(files))
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docker-runtime", required=True)
    parser.add_argument("--image-map", type=Path, required=True)
    args = parser.parse_args()
    images = json.loads(args.image_map.read_text(encoding="utf-8"))
    result = {}
    for task, image in sorted(images.items()):
        index = load_capability_index(task)
        paths = sorted({
            source["path"]
            for capability in index["capabilities"]
            for kind in ("core_sources", "supporting_sources")
            for source in capability[kind]
        })
        command = [
            args.docker_runtime, "run", "--rm", "--pull=never", "--network=none",
            "--cpus", "1", "--memory", "2g", "--pids-limit", "64",
            "--entrypoint", "python3", image, "-c", EXTRACT, json.dumps(paths),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode:
            raise RuntimeError(f"{task} source extraction failed: {completed.stderr}")
        files = json.loads(completed.stdout)

        def source(node: int, path: str) -> dict:
            if node != 0 or path not in files:
                raise ValueError(path)
            return {"code": f"# FILE {path}\n{files[path]}", "files": [{"path": path}]}

        resolved = validate_capability_sources(index, source)
        result[task] = {
            "capabilities": len(resolved["capabilities"]),
            "files": len(files),
            "index_digest": resolved["index_digest"],
            "source_digest": resolved["source_digest"],
        }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
