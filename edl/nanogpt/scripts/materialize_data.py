#!/usr/bin/env python3
"""Fetch the pinned FineWeb shards and verify their bytes before publication."""
import argparse
import concurrent.futures
import json
import sys
import tempfile
import time
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from nanorsi.data import check_shard_names, pinned_manifest, verify_shard


def fetch(root, base_url, entry):
    name = entry["name"]
    path = root / name
    try:
        verify_shard(path, entry)
    except ValueError:
        for attempt in range(3):
            with tempfile.NamedTemporaryFile(dir=root, prefix=f".{name}.", delete=False) as handle:
                part = Path(handle.name)
            try:
                with requests.get(f"{base_url}/{name}", stream=True, timeout=(30, 180)) as response:
                    response.raise_for_status()
                    with part.open("wb") as out:
                        for block in response.iter_content(8 * 1024 * 1024):
                            out.write(block)
                verify_shard(part, entry)
                part.chmod(0o444)
                part.replace(path)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(1)
            finally:
                part.unlink(missing_ok=True)
    else:
        path.chmod(0o444)
    print(json.dumps({"file": name, "tokens": entry["tokens"], "status": "hash_verified"}), flush=True)


def main():
    manifest = pinned_manifest(PROJECT)
    entries = manifest["files"]
    train = sorted((e for e in entries if e["name"].startswith("fineweb_train_")),
                   key=lambda entry: entry["name"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--train-shards", type=int, default=len(train), metavar="N",
                        help="download the first N training shards; search requires the full set")
    args = parser.parse_args()
    if not 0 <= args.train_shards <= len(train):
        parser.error(f"--train-shards must be between 0 and {len(train)}")
    selected = [e for e in entries if e["name"].startswith("fineweb_val_")] + train[:args.train_shards]
    base_url = f"{args.endpoint.rstrip('/')}/datasets/{manifest['repository']}/resolve/{manifest['revision']}"
    args.root.mkdir(parents=True, exist_ok=True)
    check_shard_names(args.root, entries)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda entry: fetch(args.root, base_url, entry), selected))


if __name__ == "__main__":
    main()
