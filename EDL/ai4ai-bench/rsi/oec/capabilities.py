"""Reviewed scientific-capability navigation for OEC planning.

The catalog is a task-local map into learning source that the planner is already
allowed to inspect.  It is deliberately neither a method-family taxonomy nor a
whitelist of permitted research directions.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Callable


SCHEMA_VERSION = 1
CATALOG_ROOT = Path(__file__).resolve().parents[2] / "config" / "scientific_capabilities"
_BLOCKED_PARTS = {
    ".git",
    "assets",
    "eval",
    "evaluation",
    "evaluations",
    "evals",
    "harness",
    "hidden",
    "test",
    "tests",
    "zero_shot_benchmark",
}
_BLOCKED_NAMES = ("credential", "fast_eval", "final_eval", "secret")


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _safe_source_path(value: object) -> str:
    text = str(value or "").strip()
    path = PurePosixPath(text)
    if not text or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"capability source must be a safe relative path: {text!r}")
    lowered = tuple(part.lower() for part in path.parts)
    if any(part in _BLOCKED_PARTS for part in lowered):
        raise ValueError(f"capability source is outside the learning-code boundary: {text}")
    if any(word in path.name.lower() for word in _BLOCKED_NAMES):
        raise ValueError(f"capability source is an evaluator or sensitive file: {text}")
    return text


def _source_spec(value: object) -> dict:
    if not isinstance(value, dict):
        raise ValueError("capability source entries must be objects")
    unknown = set(value) - {"path", "symbols"}
    if unknown:
        raise ValueError(f"unknown capability source fields: {sorted(unknown)}")
    symbols = value.get("symbols", [])
    if not isinstance(symbols, list) or not all(isinstance(item, str) and item.strip() for item in symbols):
        raise ValueError("capability source symbols must be a list of nonempty strings")
    return {"path": _safe_source_path(value.get("path")), "symbols": list(symbols)}


def load_capability_index(task: str, root: Path | None = None) -> dict:
    path = (root or CATALOG_ROOT) / f"{task}.json"
    if not path.is_file():
        raise FileNotFoundError(f"reviewed scientific capability index is missing: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"invalid scientific capability schema in {path}")
    if raw.get("task") != task:
        raise ValueError(f"scientific capability task mismatch in {path}")
    rows = raw.get("capabilities")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"scientific capability index must be nonempty: {path}")
    capabilities = []
    identifiers: set[str] = set()
    for value in rows:
        if not isinstance(value, dict):
            raise ValueError("capability entries must be objects")
        allowed = {
            "id", "title", "summary", "scientific_role", "core_sources",
            "supporting_sources", "inspect_when",
        }
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"unknown capability fields: {sorted(unknown)}")
        identifier = str(value.get("id") or "").strip()
        if not identifier or not identifier.replace("_", "").isalnum() or identifier.lower() != identifier:
            raise ValueError(f"invalid capability id: {identifier!r}")
        if identifier in identifiers:
            raise ValueError(f"duplicate capability id: {identifier}")
        identifiers.add(identifier)
        text_fields = {}
        for field in ("title", "summary", "scientific_role"):
            text = str(value.get(field) or "").strip()
            if not text:
                raise ValueError(f"{identifier}.{field} must be nonempty")
            text_fields[field] = text
        core = value.get("core_sources")
        if not isinstance(core, list) or not core:
            raise ValueError(f"{identifier}.core_sources must be nonempty")
        supporting = value.get("supporting_sources", [])
        inspect_when = value.get("inspect_when", [])
        if not isinstance(supporting, list):
            raise ValueError(f"{identifier}.supporting_sources must be a list")
        if not isinstance(inspect_when, list) or not all(
            isinstance(item, str) and item.strip() for item in inspect_when
        ):
            raise ValueError(f"{identifier}.inspect_when must be a list of text")
        capabilities.append({
            "id": identifier,
            **text_fields,
            "core_sources": [_source_spec(item) for item in core],
            "supporting_sources": [_source_spec(item) for item in supporting],
            "inspect_when": list(inspect_when),
        })
    normalized = {
        "schema_version": SCHEMA_VERSION,
        "task": task,
        "capabilities": capabilities,
    }
    normalized["index_digest"] = hashlib.sha256(_canonical(normalized).encode()).hexdigest()
    return normalized


def compact_capability_index(index: dict) -> dict:
    """Return the high-density cards shown in the planner's initial context."""

    return {
        "schema_version": index["schema_version"],
        "task": index["task"],
        "index_digest": index["index_digest"],
        "note": (
            "Reviewed navigation, not a whitelist or evidence of effectiveness. "
            "Read the indexed sources in the node archive before relying on a listed mechanism."
        ),
        "capabilities": [
            {
                "id": row["id"],
                "title": row["title"],
                "summary": row["summary"],
                "scientific_role": row["scientific_role"],
                "inspect_when": row["inspect_when"],
            }
            for row in index["capabilities"]
        ],
    }


def _declared_symbols(text: str) -> set[str]:
    tree = ast.parse(text)
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.add(f"{node.name}.{child.name}")
    return names


def validate_capability_sources(index: dict, source: Callable[[int, str], dict]) -> dict:
    """Resolve every reviewed path against pristine reconstructed learning source."""

    resolved = copy.deepcopy(index)
    cache: dict[str, tuple[str, set[str]]] = {}
    for capability in resolved["capabilities"]:
        for kind in ("core_sources", "supporting_sources"):
            for item in capability[kind]:
                path = item["path"]
                if path not in cache:
                    bundle = source(0, path)
                    code = str(bundle.get("code") or "")
                    marker = f"# FILE {path}\n"
                    if code.startswith(marker):
                        code = code[len(marker):]
                    symbols = _declared_symbols(code) if path.endswith(".py") else set()
                    cache[path] = (code, symbols)
                code, symbols = cache[path]
                missing = sorted(set(item["symbols"]) - symbols)
                if missing:
                    raise ValueError(
                        f"scientific capability source {path} is missing symbols: {missing}"
                    )
                item["sha256"] = hashlib.sha256(code.encode()).hexdigest()
                item["characters"] = len(code)
    source_identity = sorted(
        {
            (item["path"], item["sha256"])
            for capability in resolved["capabilities"]
            for kind in ("core_sources", "supporting_sources")
            for item in capability[kind]
        }
    )
    resolved["source_digest"] = hashlib.sha256(
        _canonical(source_identity).encode()
    ).hexdigest()
    return resolved
