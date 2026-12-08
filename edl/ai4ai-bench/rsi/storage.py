"""Durable state, audit artifacts and safe candidate cleanup."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
import shutil
import tarfile
from pathlib import Path
from typing import Any


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_small(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def is_generated_artifact_path(path: str) -> bool:
    """Return whether a patch path is disposable runtime metadata."""

    normalized = path.strip().strip('"')
    if normalized.startswith(("a/", "b/")):
        normalized = normalized[2:]
    parts = Path(normalized).parts
    return (
        any(part in {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"} for part in parts)
        or normalized.endswith((".pyc", ".pyo"))
        or normalized == ".coverage"
    )


def strip_generated_diffs(patch: Path) -> list[str]:
    """Remove disposable generated-file sections from a git patch.

    Claude Code can accidentally stage Python bytecode while inspecting a
    workspace. Such a deletion is not replayable in a pristine container, so
    retain the raw worker patch separately and normalize only unambiguous
    generated metadata before proxy replay.
    """

    try:
        text = patch.read_text(encoding="utf-8")
    except (FileNotFoundError, UnicodeDecodeError):
        return []
    lines = text.splitlines(keepends=True)
    sections: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.startswith("diff --git ") and current:
            sections.append(current)
            current = []
        current.append(line)
    if current:
        sections.append(current)
    if not sections:
        return []

    kept: list[list[str]] = []
    removed: list[str] = []
    for section in sections:
        header = section[0].split()
        paths = header[2:4] if len(header) >= 4 else []
        if len(paths) == 2 and all(is_generated_artifact_path(path) for path in paths):
            path = paths[0][2:] if paths[0].startswith("a/") else paths[0]
            removed.append(path.strip('"'))
            continue
        kept.append(section)
    if removed:
        patch.write_text("".join("".join(section) for section in kept), encoding="utf-8")
    return removed


def compress_logs(source_dirs: list[Path], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, "w:gz") as archive:
        for source in source_dirs:
            if source.exists():
                archive.add(source, arcname=source.name, recursive=True)


def cleanup_heavy(node_dir: Path) -> list[dict[str, Any]]:
    """Best-effort removal of heavy paths inside exactly one candidate node.

    CPFS/NFS can temporarily retain an open, already-unlinked file as a hidden
    ``.efc_*``/``.nfs*`` entry.  Such an entry may raise ``EBUSY`` from
    :func:`shutil.rmtree` after a worker exits. Return these paths so cleanup
    can be retried when resuming the search.
    """

    heavy_names = {
        "checkpoint", "checkpoints", "images", "proxy-images", "build-cache", "tmp",
        "cache", "hf", "inductor", "triton", "torch", "prune-cache", "fast-eval-cache",
        "work", "rollouts", "hydra", "metrics", "worker-out", "proxy-out",
        "baseline-proxy-out", "training-out", "worker-logs", "proxy-logs",
        "baseline-proxy-logs", "training-logs", "evaluation-logs", "worker.log",
        "preflight-out", "preflight-logs", "preflight.log", "proxy.log",
        "baseline-proxy.log", "training.log", "evaluation.log",
    }
    warnings: list[dict[str, Any]] = []
    for child in list(node_dir.iterdir()) if node_dir.is_dir() else []:
        if child.name in {"artifacts", "logs.tar.gz", "state.json"}:
            continue
        if child.name in heavy_names or child.name.endswith("-images"):
            try:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                elif child.exists() or child.is_symlink():
                    child.unlink()
            except OSError as error:
                warnings.append(
                    {
                        "path": str(child),
                        "errno": error.errno,
                        "error": str(error),
                        "recorded_unix": time.time(),
                    }
                )
    if warnings:
        warning_path = node_dir / "artifacts" / "cleanup-warnings.json"
        previous = read_json(warning_path, default=[])
        if not isinstance(previous, list):
            previous = []
        atomic_json(warning_path, previous + warnings)
    return warnings
