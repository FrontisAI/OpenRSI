"""Build a read-only evidence bundle for one implementation review.

Source reconstruction never imports the candidate. Official proxy results are
included only when explicitly requested; hidden Formal data never is. Logs remain readable text;
there is no task-specific parser between native diagnostics and the reviewer.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from .oec.sources import ImageSources
from .storage import atomic_json, read_json, sha256_file


SECRET_KEY = re.compile(
    r"password|passwd|secret|credential|private_key|api_key|authorization|"
    r"^(?:token|hf_token|anthropic_auth_token)$|(?:access|auth|bearer)_token", re.I,
)
SECRET_ASSIGNMENT = re.compile(
    r"(?im)((?:[A-Z_]{0,64}(?:API_KEY|AUTH_TOKEN|PASSWORD|SECRET|PRIVATE_KEY)|"
    r"Authorization)\s*[:=]\s*)([^\s,;]+)",
)
MAX_TEXT_BYTES = 8 * 1024 * 1024
MAX_DIAGNOSTIC_BYTES = 32 * 1024 * 1024
MAX_DIAGNOSTIC_FILES = 128
DIAGNOSTIC_SUFFIXES = {".json", ".jsonl", ".log"}
PRIVATE_OUTPUT_DIRECTORIES = {
    ".cache", ".claude", "agent", "agents", "cache", "claude-home",
    "evaluation", "export", "exports", "hf-cache", "huggingface", "models",
    "sessions", "staging", "tmp", "wandb",
}
MODEL_METADATA_FILES = {
    "adapter_config.json", "config.json", "generation_config.json",
    "model.safetensors.index.json", "pytorch_model.bin.index.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
}
PRIVATE_OUTPUT_NAME = re.compile(
    r"(?:^|[._-])(?:agent|auth|credentials?|password|secrets?|session)(?:[._-]|$)",
    re.I,
)


def redact_text(text: str) -> str:
    for key, value in os.environ.items():
        if SECRET_KEY.search(key) and len(value) >= 8:
            text = text.replace(value, "[REDACTED]")
    text = SECRET_ASSIGNMENT.sub(r"\1[REDACTED]", text)
    return re.sub(r"\bsk-[A-Za-z0-9_-]{20,}\b", "[REDACTED]", text)


def sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): sanitize(v) for k, v in value.items()
                if not SECRET_KEY.search(str(k))}
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    return redact_text(value) if isinstance(value, str) else value


def _text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(redact_text(content), encoding="utf-8")


def _diagnostic_files(root: Path):
    """Visit only native training text, never symlinks, weights or Agent state."""
    if not root.is_dir() or root.is_symlink():
        return
    for directory, folders, files in os.walk(root, followlinks=False):
        folders[:] = sorted(
            name for name in folders
            if name not in PRIVATE_OUTPUT_DIRECTORIES
            and not name.lower().startswith("checkpoint")
            and not PRIVATE_OUTPUT_NAME.search(name)
            and not (Path(directory) / name).is_symlink()
        )
        for name in sorted(files):
            path = Path(directory) / name
            if (path.suffix in DIAGNOSTIC_SUFFIXES
                    and name not in MODEL_METADATA_FILES
                    and not PRIVATE_OUTPUT_NAME.search(name)
                    and not SECRET_KEY.search(name)
                    and not path.is_symlink() and path.is_file()):
                yield path


def preserve_training_diagnostics(out: Path, destination: Path) -> None:
    """Retain small native diagnostics before training-out is cleaned.

    The files are evidence for on-demand reads, not extra prompt text. Bounds and
    malformed/partial records are reported explicitly instead of disappearing.
    """
    native = out / "method-work" / "native-run"
    candidates = [(path, Path("native-run") / path.relative_to(native))
                  for path in _diagnostic_files(native)]
    candidates.extend((out / name, Path("training-output") / name)
                      for name in ("train_summary.json", "summary.json", "training_metadata.json")
                      if (out / name).is_file() and not (out / name).is_symlink())
    _preserve_diagnostic_files(candidates, destination)


def _preserve_diagnostic_files(candidates: list[tuple[Path, Path]], destination: Path) -> None:
    if not candidates:
        return
    records, omitted = [], []
    retained_bytes = 0
    for source, relative in candidates:
        name = str(relative)
        try:
            size = source.stat().st_size
            if size > MAX_TEXT_BYTES:
                omitted.append({"path": name, "reason": "diagnostic exceeds 8 MiB"})
                continue
            if len(records) >= MAX_DIAGNOSTIC_FILES or retained_bytes + size > MAX_DIAGNOSTIC_BYTES:
                omitted.append({"path": name, "reason": "diagnostic bundle size/file limit"})
                continue
            content = source.read_text(encoding="utf-8", errors="replace")
            target = destination / relative
            if source.suffix == ".json":
                atomic_json(target, sanitize(json.loads(content)))
            elif source.suffix == ".jsonl":
                lines = []
                for number, line in enumerate(content.splitlines(), 1):
                    if not line.strip():
                        continue
                    try:
                        lines.append(json.dumps(sanitize(json.loads(line)), ensure_ascii=False))
                    except (ValueError, RecursionError):
                        omitted.append({"path": name, "line": number,
                                        "reason": "incomplete or malformed diagnostic record"})
                _text(target, "".join(line + "\n" for line in lines))
            else:
                _text(target, content)
            retained_bytes += target.stat().st_size
            records.append({"path": name, "bytes": target.stat().st_size,
                            "sha256": sha256_file(target)})
        except (OSError, ValueError, RecursionError) as error:
            omitted.append({"path": name, "reason": f"diagnostic unreadable: {type(error).__name__}"})
    atomic_json(destination / "index.json", {
        "files": records, "omissions": omitted,
        "description": "Native training summaries and per-unit observations; process-reported evidence.",
    })


def _attach_training_diagnostics(small: Path, destination: Path) -> str | None:
    saved = small / "diagnostics"
    target = destination / "diagnostics"
    if saved.is_dir():
        shutil.copytree(saved, target, dirs_exist_ok=True)
    else:
        # Older attempts already retained summaries under baseline-native. They
        # remain useful even though their raw training output has been deleted.
        legacy = small / "baseline-native"
        candidates = [(path, Path("native-run") / path.relative_to(legacy))
                      for path in _diagnostic_files(legacy)]
        candidates.extend((small / name, Path("training-output") / name)
                          for name in ("train_summary.json", "summary.json", "training_metadata.json")
                          if (small / name).is_file() and not (small / name).is_symlink())
        _preserve_diagnostic_files(candidates, target)
    return str(target / "index.json") if (target / "index.json").is_file() else None


def materialize_source(source: Mapping[str, Any], destination: Path,
                       cache: Path) -> list[str]:
    stored = read_json(cache, {}) or {}
    files = stored.get("files")
    if not isinstance(files, dict):
        # Also supports source fixtures; production ImageSources writes its cache.
        files = {}
        for section in str(source.get("code") or "").split("# FILE ")[1:]:
            name, _, content = section.partition("\n")
            files[name] = content
    written = []
    for name, content in sorted(files.items()):
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or not isinstance(content, str):
            raise ValueError("invalid reconstructed review source path")
        _text(destination / str(relative), content)
        written.append(str(relative))
    return written


def _archive_logs(archive: Path, destination: Path) -> list[dict[str, Any]]:
    """Read selected text members, never extract arbitrary archives or sessions."""
    omitted = []
    if not archive.is_file():
        return omitted
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle.getmembers():
            relative = PurePosixPath(member.name)
            if (not member.isfile() or relative.is_absolute() or ".." in relative.parts
                    or not member.name.startswith(("training", "preflight"))
                    or relative.suffix not in {".log", ".json", ".txt"}):
                continue
            if member.size > MAX_TEXT_BYTES:
                omitted.append({"path": member.name, "reason": "log exceeds 8 MiB; receipt tails retained"})
                continue
            stream = handle.extractfile(member)
            if stream is not None:
                _text(destination / str(relative), stream.read().decode("utf-8", "replace"))
    return omitted


def _write_receipt(destination: Path, receipt: Mapping[str, Any]) -> None:
    atomic_json(destination / "runtime.json", sanitize(receipt))
    process = receipt.get("process") or {}
    if not isinstance(process, Mapping):
        return
    if isinstance(process.get("log_tail"), str):
        _text(destination / "logs/process-tail.log", process["log_tail"])
    for name, content in (process.get("diagnostic_log_tails") or {}).items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("invalid diagnostic log path")
        if isinstance(content, str):
            _text(destination / "logs/native" / str(relative), content)


def build_review_evidence(controller: Any, state: dict[str, Any], node: dict[str, Any],
                          artifacts: Path, facts: Mapping[str, Any], deadline: float,
                          family_profiles: list[dict[str, Any]], *, include_proxy: bool = False) -> Path:
    root = artifacts / "review-evidence"
    if root.exists():
        raise ValueError("review evidence already exists; use a fresh review output directory")
    root.mkdir(parents=True)
    cache_root = artifacts / "implementation-review-source"
    sources = ImageSources(controller, state, cache_root, deadline)
    node_id = int(node["node_id"])
    source = sources(node_id)
    files = materialize_source(source, root / "source", cache_root / f"node-{node_id:03d}.json")
    atomic_json(root / "intent/proposal.json", sanitize(node.get("proposal") or {}))
    atomic_json(root / "intent/research-plan.json", sanitize(node.get("action_plan") or {}))
    atomic_json(root / "execution-facts.json", sanitize(facts))
    if include_proxy:
        atomic_json(root / "proxy-evaluation.json", sanitize(node.get("evaluation") or node.get("payload") or {}))
        from .report_contract import evaluation_binding
        atomic_json(root / "evaluation-binding.json", evaluation_binding(node))
    atomic_json(root / "references/families.json", sanitize(family_profiles))
    atomic_json(root / "references/artifact-contract.json", {
        "description": controller.artifact_evaluation_contract(),
    })
    parents = []
    for parent_id in node.get("parent_ids") or []:
        parent_id = int(parent_id)
        parent_source = sources(parent_id)
        relative = f"references/parent-{parent_id:03d}"
        materialize_source(parent_source, root / relative / "source",
                           cache_root / f"node-{parent_id:03d}.json")
        owner = controller.owner_for_node(state, parent_id)
        from .report_contract import without_judgments
        atomic_json(root / relative / "method.json", sanitize(without_judgments({
            "node_id": parent_id,
            "proposal": owner.get("proposal"),
            "implementation_review": owner.get("implementation_review"),
        })))
        if include_proxy:
            from .node_reports import execution_facts
            atomic_json(root / relative / "evaluation.json", sanitize(owner.get("evaluation") or owner.get("payload") or {}))
            atomic_json(root / relative / "execution.json", sanitize(execution_facts(owner)))
        parents.append({"node_id": parent_id, "path": relative})
    node_directory = Path(node.get("method_patch_path") or artifacts / "method.patch").parent.parent
    attempts = []
    original_attempts = sorted((node_directory / "attempts").glob("attempt-*"))
    # Do not read any Agent conversations, workspace sessions, weights or caches.
    for attempt in original_attempts:
        destination = root / "attempts" / attempt.name
        small = attempt / "artifacts"
        runtime = read_json(small / "rsi_runtime_receipt.json", {}) or {}
        _write_receipt(destination, runtime)
        diagnostics = _attach_training_diagnostics(small, destination)
        allowed = (
            "training_completion.json", "training_metrics.json", "runtime-deadline.json",
            "preflight.json", "failure.json", "repair_report.json", "repair-request.json",
        )
        for name in allowed:
            if (small / name).is_file():
                atomic_json(destination / name, sanitize(read_json(small / name)))
        for name in ("repair_test.sh", "method.patch"):
            if (small / name).is_file():
                _text(destination / name, (small / name).read_text(errors="replace"))
        phases = read_json(small / "phases.json", {}) or {}
        atomic_json(destination / "phases.json", sanitize({
            key: phases[key] for key in ("preflight", "training", "evaluation") if key in phases
        }))
        # Include proxy evidence only when requested by the review stage.
        proxy = read_json(small / "proxy.json", {}) or {}
        if include_proxy:
            atomic_json(destination / "proxy.json", sanitize(proxy))
        if not include_proxy:
            atomic_json(destination / "evaluation-status.json", sanitize({
                "valid_count": proxy.get("valid_count"),
                "expected_count": proxy.get("expected_count"),
                "runs": [{"index": run.get("index"), "valid": run.get("valid"),
                          "errors": run.get("errors") or []} for run in proxy.get("runs") or []],
            }))
        omissions = _archive_logs(attempt / "execution-logs.tar.gz", destination / "logs/archive")
        attempts.append({"attempt": attempt.name, "path": f"attempts/{attempt.name}",
                         **({"diagnostics": f"attempts/{attempt.name}/diagnostics/index.json"}
                            if diagnostics else {}),
                         "omissions": omissions})
    if not attempts:
        from .runtime_observations import latest_runtime_receipt
        _write_receipt(root / "attempts/final", latest_runtime_receipt(node))
        attempts.append({"attempt": "final", "path": "attempts/final", "omissions": []})
    atomic_json(root / "index.json", {
        "task": controller.spec.name, "node_id": node_id,
        "source": "source", "source_files": files,
        "intent": "intent", "execution_facts": "execution-facts.json",
        **({"proxy_evaluation": "proxy-evaluation.json", "evaluation_binding": "evaluation-binding.json"} if include_proxy else {}),
        "attempts": attempts, "final_attempt": attempts[-1]["attempt"],
        "parents": parents, "family_profiles": "references/families.json",
        "limitations": ["Native logs are process-reported evidence; cross-check with final source.",
                        "No weights or hidden evaluation data are exposed.",
                        "Missing logs/checkpoint comparisons mean unknown, not proven unchanged."],
    })
    manifest = [{"path": str(path.relative_to(root)), "sha256": sha256_file(path)}
                for path in sorted(root.rglob("*")) if path.is_file()]
    atomic_json(artifacts / "review-evidence-manifest.json", manifest)
    return root
