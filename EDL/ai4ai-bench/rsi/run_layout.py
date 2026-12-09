"""Resolve public search directories and their controller state."""

from pathlib import Path

from .storage import atomic_json


def public_root(path: Path) -> Path:
    path = Path(path)
    return path.parent if path.name == ".runtime" else path


def runtime_root(path: Path) -> Path:
    """Locate controller files for a public directory or a direct runtime path."""
    path = Path(path)
    if path.name == ".runtime":
        return path
    if (path / "state.json").is_file():
        return path
    if (path / ".runtime").is_dir():
        return path / ".runtime"
    return path


def initialize_runtime(path: Path, *, resume: bool) -> Path:
    if resume:
        root = runtime_root(path)
        if not (root / "state.json").is_file():
            raise FileNotFoundError(f"cannot resume without {root / 'state.json'}")
        return root
    path = public_root(path)
    root = path / ".runtime"
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "layout.json").is_file():
        atomic_json(root / "layout.json", {"version": 1, "public_root": str(path),
                                          "runtime": ".runtime", "origin": "new_run"})
    return root
