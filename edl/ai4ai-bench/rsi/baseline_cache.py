"""Pure baseline-cache selection plus its small atomic persistence boundary."""

from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path
from typing import Any

from .storage import atomic_json, read_json


OVERLAY_IDENTITY_FIELDS = ("task", "solution_sha256")
SCIENTIFIC_TIMING_FIELDS = (
    "optimization_seconds",
    "training_seed",
    "evaluation_seeds",
    "execution_mode",
)


def baseline_timing_compatible(recorded: Any, requested: Any) -> bool:
    """Compare only timing fields capable of changing a completed baseline score.

    Checkpoint reserve, watchdog and admission estimates govern reliable
    lifecycle completion, not the scientific optimization or evaluation.  A
    previously valid baseline may therefore be reused when only those host
    control margins grow.
    """

    if not isinstance(recorded, dict) or not isinstance(requested, dict):
        return recorded == requested
    return all(recorded.get(key) == requested.get(key) for key in SCIENTIFIC_TIMING_FIELDS)


def _match_field(key: str, recorded: Any, requested: Any) -> bool:
    if key == "timing_profile":
        return baseline_timing_compatible(recorded, requested)
    return recorded == requested


def baseline_cache_key(
    match_fields: dict[str, Any],
    overlay_identity: dict[str, Any],
) -> str:
    """Hash the scientific baseline identity without Agent provenance."""

    key_payload = {
        **match_fields,
        "baseline_source": {
            key: overlay_identity.get(key) for key in OVERLAY_IDENTITY_FIELDS
        },
    }
    encoded = json.dumps(
        key_payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_task_cache(path: Path, task: str) -> dict[str, Any] | None:
    """Load one task's cache while preserving the original fail-closed errors."""

    catalog = read_json(path, {}) or {}
    if not isinstance(catalog, dict):
        raise RuntimeError(f"baseline cache must be a JSON object: {path}")
    tasks = catalog.get("tasks") or {}
    if not isinstance(tasks, dict):
        raise RuntimeError("baseline cache tasks must be a JSON object")
    task_cache = tasks.get(task)
    if task_cache is None:
        return None
    if not isinstance(task_cache, dict):
        raise RuntimeError(f"cached baseline for {task} must be an object")
    return task_cache


def select_cache_entry(
    task_cache: dict[str, Any],
    *,
    task: str,
    cache_key: str,
    expected: dict[str, Any],
    observed_overlay: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Select the exact key or the earliest schema-v2-compatible receipt."""

    entries_value = task_cache.get("entries")
    if isinstance(entries_value, dict):
        entry_key = cache_key
        entry = entries_value.get(cache_key)
        if entry is None:
            compatible: list[tuple[str, dict[str, Any]]] = []
            for old_key, candidate in entries_value.items():
                if not isinstance(candidate, dict):
                    continue
                if any(
                    not _match_field(key, candidate.get(key), value)
                    for key, value in expected.items()
                ):
                    continue
                candidate_overlay = candidate.get("runtime_overlay")
                if not isinstance(candidate_overlay, dict) or any(
                    candidate_overlay.get(key) != observed_overlay.get(key)
                    for key in OVERLAY_IDENTITY_FIELDS
                ):
                    continue
                compatible.append((old_key, candidate))
            if not compatible:
                return None
            compatible.sort(
                key=lambda item: (
                    float(
                        item[1].get("source_baseline_completed_unix")
                        or item[1].get("cached_unix")
                        or float("inf")
                    ),
                    item[0],
                )
            )
            entry_key, entry = compatible[0]
    else:
        entry_key = cache_key
        entry = task_cache
        if entry.get("cache_key") != cache_key:
            return None
    if not isinstance(entry, dict):
        raise RuntimeError(f"cached baseline entry for {task} must be an object")
    return entry_key, entry


def identity_mismatches(
    entry: dict[str, Any],
    *,
    entry_key: str,
    expected: dict[str, Any],
    observed_overlay: dict[str, Any],
) -> list[str]:
    """Return deterministic configuration mismatch names in original order."""

    mismatches = [
        key
        for key, value in expected.items()
        if not _match_field(key, entry.get(key), value)
    ]
    if entry.get("cache_key") != entry_key:
        mismatches.append("cache_key")
    cached_overlay = entry.get("runtime_overlay")
    if not isinstance(cached_overlay, dict) or any(
        cached_overlay.get(key) != observed_overlay.get(key)
        for key in OVERLAY_IDENTITY_FIELDS
    ):
        mismatches.append("runtime_overlay")
    return mismatches


def store_cache_entry(
    path: Path,
    *,
    task: str,
    cache_key: str,
    entry: dict[str, Any],
    schema_version: int,
) -> None:
    """Atomically store one cache entry under the existing lock protocol."""

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("a+") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            catalog = read_json(path, {}) or {}
            if not isinstance(catalog, dict):
                raise RuntimeError(f"baseline cache must be a JSON object: {path}")
            tasks = catalog.setdefault("tasks", {})
            if not isinstance(tasks, dict):
                raise RuntimeError("baseline cache tasks must be a JSON object")
            task_cache = tasks.get(task)
            if task_cache is None:
                task_cache = {"entries": {}}
                tasks[task] = task_cache
            elif not isinstance(task_cache, dict):
                raise RuntimeError(f"cached baseline for {task} must be an object")
            elif not isinstance(task_cache.get("entries"), dict):
                legacy = task_cache
                legacy_json = json.dumps(
                    legacy,
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                legacy_key = "legacy-" + hashlib.sha256(legacy_json).hexdigest()
                task_cache = {"entries": {legacy_key: legacy}}
                tasks[task] = task_cache
            task_cache["entries"][cache_key] = entry
            catalog["schema_version"] = schema_version
            atomic_json(path, catalog)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
