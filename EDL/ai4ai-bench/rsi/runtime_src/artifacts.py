"""Controller-owned artifact validation and atomic publication."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from .api import ProtocolError


def _files(path: Path) -> list[Path]:
    if path.is_symlink():
        raise ProtocolError("artifact root must not be a symlink")
    if not path.exists():
        return []
    if path.is_file():
        return [path] if path.stat().st_size else []
    rows: list[Path] = []
    for item in path.rglob("*"):
        if item.is_symlink():
            resolved = item.resolve()
            if path.resolve() not in (resolved, *resolved.parents):
                raise ProtocolError(f"artifact symlink escapes staging: {item}")
        elif item.is_file() and item.stat().st_size:
            rows.append(item)
    return rows


def validate_artifact(path: Path, kind: str) -> dict[str, object]:
    files = _files(path)
    if not files:
        raise ProtocolError("method export is missing or empty")
    names = {item.name for item in files}
    weight = any(
        item.suffix in {".bin", ".safetensors", ".ckpt", ".pt", ".pth"}
        or item.name.endswith(".index.json")
        for item in files
    )
    if kind == "diffusers" and not (
        "pytorch_lora_weights.bin" in names
        or "pytorch_lora_weights.safetensors" in names
        or "model_index.json" in names
    ):
        raise ProtocolError("DDPO export is not a Diffusers model or LoRA")
    if kind == "lightning" and not any(item.suffix == ".ckpt" for item in files):
        raise ProtocolError("DiGress export contains no Lightning .ckpt")
    if kind == "hf_model" and not ("config.json" in names and weight):
        raise ProtocolError("HF export requires config.json and model weights")
    if kind == "hf_or_adapter":
        full = "config.json" in names and weight
        adapter = "adapter_config.json" in names and any(
            item.name.startswith("adapter_model") for item in files
        )
        if not (full or adapter):
            raise ProtocolError("export is neither a complete HF model nor a PEFT adapter")
    return {
        "kind": kind,
        "file_count": len(files),
        "total_bytes": sum(item.stat().st_size for item in files),
    }


def atomic_publish(source: Path, destination: Path) -> None:
    source = source.resolve()
    if destination.exists() or destination.is_symlink():
        raise ProtocolError(f"framework publication already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.publish-{os.getpid()}")
    if temporary.exists():
        shutil.rmtree(temporary) if temporary.is_dir() else temporary.unlink()
    try:
        os.replace(source, temporary)
    except OSError:
        if source.is_dir():
            shutil.copytree(source, temporary)
        else:
            shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def publish_official_checkpoint(
    source: Path,
    output: Path,
    *,
    progress: int,
    payload: str,
) -> tuple[Path, Path]:
    """Publish one artifact in the AI4AI v1.5 checkpoint layout.

    The numbered checkpoint is the canonical copy consumed by the official
    orchestrator. ``/out/checkpoint`` remains a relative symlink for Explore
    evaluators and older controller code, so large model weights are not copied
    twice.
    """

    source = source.resolve()
    output = output.resolve()
    if progress < 1:
        raise ProtocolError("official checkpoint progress must be positive")
    payload_path = Path(payload)
    if payload_path.is_absolute() or ".." in payload_path.parts:
        raise ProtocolError("official checkpoint payload must stay below its candidate")

    alias = output / "checkpoint"
    checkpoint_root = output / "checkpoints" / f"checkpoint-{progress}"
    if alias.exists() or alias.is_symlink():
        raise ProtocolError(f"framework publication already exists: {alias}")
    if checkpoint_root.exists() or checkpoint_root.is_symlink():
        raise ProtocolError(f"official checkpoint already exists: {checkpoint_root}")

    if payload != "." and source.is_dir() and not (source / payload_path).is_file():
        raise ProtocolError(
            f"file-style checkpoint export must contain {payload!r}: {source}"
        )

    checkpoint_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint_root.with_name(
        f".{checkpoint_root.name}.publish-{os.getpid()}"
    )
    if temporary.exists() or temporary.is_symlink():
        shutil.rmtree(temporary) if temporary.is_dir() else temporary.unlink()
    try:
        if payload == ".":
            try:
                os.replace(source, temporary)
            except OSError:
                if source.is_dir():
                    shutil.copytree(source, temporary)
                else:
                    temporary.mkdir()
                    shutil.copy2(source, temporary / source.name)
        else:
            if source.is_dir():
                try:
                    os.replace(source, temporary)
                except OSError:
                    shutil.copytree(source, temporary)
            else:
                temporary.mkdir()
                target = temporary / payload_path
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.replace(source, target)
                except OSError:
                    shutil.copy2(source, target)
        os.replace(temporary, checkpoint_root)
    finally:
        if temporary.exists() or temporary.is_symlink():
            shutil.rmtree(temporary) if temporary.is_dir() else temporary.unlink()

    concrete = checkpoint_root if payload == "." else checkpoint_root / payload_path
    if not concrete.exists():
        raise ProtocolError(f"official checkpoint payload was not published: {concrete}")
    temporary_alias = alias.with_name(f".{alias.name}.publish-{os.getpid()}")
    temporary_alias.symlink_to(os.path.relpath(concrete, alias.parent))
    os.replace(temporary_alias, alias)
    return checkpoint_root, concrete
