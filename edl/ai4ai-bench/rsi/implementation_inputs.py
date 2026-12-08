"""A single implementation plan carries research intent and launch context."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .storage import atomic_json, read_json


def implementation_plan(plan: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    # Keep scientific operation/source fields separate from execution routing.
    return {**plan, "context": dict(context)}


def write_implementation_plan(path: Path, plan: Mapping[str, Any],
                              context: Mapping[str, Any]) -> Path:
    payload = implementation_plan(plan, context)
    if read_json(path) != payload:
        atomic_json(path, payload)
    return path


def parent_material_mounts(context: Mapping[str, Any]) -> list[tuple[Path, str]]:
    """Direct parent navigation; keep legacy plans on their actual old layout."""
    parents = context.get("parents") or []
    if not any(str(parent.get("package", "")).startswith("/parents/") for parent in parents):
        return []
    history = Path(context["history_host"])
    mounts = []
    for position, parent in enumerate(parents):
        target = ("/parents/primary", "/parents/secondary")[position] if position < 2 else None
        node_id = parent.get("node_id")
        if parent.get("package") != target or type(node_id) is not int or node_id < 0:
            raise ValueError("invalid direct parent package navigation")
        source = history / "nodes" / f"node-{node_id:03d}"
        if not source.is_dir():
            raise FileNotFoundError(f"parent package is unavailable: {source}")
        mounts.append((source, target))
    failure = history / "failure.json"
    if not failure.is_file():
        raise FileNotFoundError(f"failure memory is unavailable: {failure}")
    return [*mounts, (failure, "/failure.json")]
