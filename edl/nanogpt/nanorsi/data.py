"""Verify the fixed FineWeb input set used by the frozen trainer."""
import hashlib
import json
from pathlib import Path

from nanorsi.storage import digest

MANIFEST_SHA256 = "bc60c5573f0aaf54bbaab740e83690f43f7575bbb8d373c7be14c40e055bc8c3"


def pinned_manifest(project: Path) -> dict:
    path = Path(project) / "assets/manifest.json"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read pinned FineWeb manifest: {path}") from exc
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"pinned FineWeb manifest SHA-256 mismatch: {path}")
    return json.loads(raw)


def verify_shard(path: Path, entry: dict) -> None:
    if not path.is_file():
        raise ValueError(f"missing FineWeb shard: {entry['name']}")
    if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
        raise ValueError(f"FineWeb shard size or SHA-256 mismatch: {entry['name']}")


def check_shard_names(root: Path, entries: list[dict]) -> None:
    expected = {entry["name"] for entry in entries}
    visible = {p.name for pattern in ("fineweb_train_*.bin", "fineweb_val_*.bin")
               for p in root.glob(pattern)}
    extra = sorted(visible - expected)
    if extra:
        raise ValueError(f"unexpected FineWeb shards matched by the trainer: {', '.join(extra)}")


def require_data(project: Path) -> None:
    root = Path(project) / "assets/fineweb10B"
    entries = pinned_manifest(project)["files"]
    check_shard_names(root, entries)
    for entry in entries:
        verify_shard(root / entry["name"], entry)
