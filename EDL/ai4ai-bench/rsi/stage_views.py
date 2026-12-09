"""Display the prompts, evidence and submitted artifacts for each search stage."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import uuid

from .review_evidence import redact_text, sanitize
from .storage import atomic_json, read_json
from .run_layout import public_root, runtime_root


GLOBAL_FILES = ("scientific_capabilities.json", "failure.json",
                "experience_cards.jsonl", "meta.json")
OUTPUT_FILES = ("proposal.json", "submit.json", "candidate.patch", "repair_test.sh",
                "repair_report.json", "lifecycle.json")


def link(path: Path, target: Path) -> bool:
    """Atomically manage links, refusing to replace an unrelated real file."""
    if not target.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(target, path.parent)
    if path.is_symlink() and os.readlink(path) == relative:
        return True
    if path.exists() and not path.is_symlink():
        raise FileExistsError(f"stage view refuses to replace existing material: {path}")
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
    temporary.symlink_to(relative, target_is_directory=target.is_dir())
    os.replace(temporary, path)
    return True


def outputs(source: Path, destination: Path) -> bool:
    """Retain only explicit scientific submissions, never homes, sessions or models."""
    found = False
    for name in OUTPUT_FILES:
        original = source / name
        if not original.is_file():
            continue
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / name
        if original.suffix == ".json":
            record = read_json(original)
            if record is None:  # The Agent may still be writing this submission.
                continue
            content = json.dumps(sanitize(record), ensure_ascii=False, indent=2) + "\n"
        else:
            content = redact_text(original.read_text(errors="replace"))
        if not target.is_file() or target.read_text() != content:
            temporary = target.with_name(f".{name}-{uuid.uuid4().hex}.tmp")
            temporary.write_text(content, encoding="utf-8")
            os.replace(temporary, target)
        found = True
    return found


def stage(path: Path, *, prompt: Path, history: Path | None, evidence: Path | None = None,
          evidence_mount: str = "/evidence", workspace: Path | None = None,
          workspace_kind: str = "scientific_source_snapshot", output: Path | None = None,
          failed_run: Path | None = None, input_files: dict[str, Path] | None = None,
          submission: Path | None = None) -> bool:
    if not prompt.is_file():
        return False  # No invented future phase or substitute prompt.
    path.mkdir(parents=True, exist_ok=True)
    link(path / "prompt.md", prompt)
    mounts = []
    if submission and link(path / "submission", submission):
        mounts.append({"path": "/submission", "view": "submission/", "access": "writable",
                       "kind": "actual_submission_bind_mount"})
    if history and link(path / "history", history):
        mounts.append({"path": "/history", "view": "history/", "access": "read_only",
                       "kind": "live_bind_mount"})
    if evidence and link(path / "evidence", evidence):
        mounts.append({"path": evidence_mount, "view": "evidence/", "access": "read_only",
                       "kind": "actual_evidence_directory"})
    for name, source in (input_files or {}).items():
        if not link(path / name, source):
            continue
        mounts.append({"path": f"/{name}", "view": name, "access": "read_only",
                       "kind": "actual_read_only_bind_mount"})
    if workspace and link(path / "workspace", workspace):
        mounts.append({"path": "/workspace", "view": "workspace/",
                       "access": "read_only" if evidence_mount == "/review-evidence" else "writable",
                       "kind": workspace_kind})
        link(path / "workspace_snapshot.json", workspace.parent / "stage-source-snapshot.json")
    if failed_run and link(path / "failed-run", failed_run):
        # The actual mount is larger: only its scientific evidence is displayed.
        mounts.append({"path": "/failed-run", "view": "failed-run/", "access": "read_only",
                       "kind": "scientific_evidence_subset",
                       "omitted": "weights, caches, credentials and private agent sessions"})
    if output and outputs(output, path / "out"):
        mounts.append({"path": "/out", "view": "out/", "access": "writable",
                       "kind": "allowlisted_submission_snapshot"})
    payload = {"prompt": "prompt.md", "materials": mounts,
               "scope": "Research-visible materials only; not a full container or conversation export."}
    if read_json(path / "sandbox.json", {}) != payload:
        atomic_json(path / "sandbox.json", payload)
    return True


def remove_managed_link(path: Path, *originals: Path) -> None:
    """Remove only our obsolete view alias, never its backing material."""
    if path.is_symlink() and any(path.resolve() == original.resolve() for original in originals):
        path.unlink()


def implementation_view_inputs(runtime: Path) -> tuple[dict[str, Path], bool]:
    """Display the launch layout actually used, never a cosmetic merged copy."""
    artifacts = runtime / "artifacts"
    plan = artifacts / "action_plan.json"
    payload = read_json(plan, {}) or {}
    legacy = not isinstance(payload.get("context"), dict)
    if legacy:
        return {}, True
    files = {}
    if plan.is_file():
        files["action_plan.json"] = plan
    capabilities = artifacts / "scientific_capabilities.json"
    if capabilities.is_file():
        files["scientific_capabilities.json"] = capabilities
    from .implementation_inputs import parent_material_mounts
    files.update({target.lstrip("/"): source for source, target in parent_material_mounts(payload["context"])})
    return files, legacy


def review_uses_history(runtime: Path) -> bool:
    """Use the actual launch receipt, not the currently installed runner version."""
    launch = read_json(runtime / "artifacts/review-agent/control/stage.json", {}) or {}
    return launch.get("stage") != "review" or "/history" in launch.get("roots", [])


def refresh_stage_views(run_root: Path, state: dict, *, nodes_dir: Path | None = None) -> None:
    """Cheap idempotent presentation refresh: no Docker, model calls or state mutation."""
    run_root = public_root(Path(run_root))
    private = runtime_root(run_root)
    history = private / "history"
    nodes_dir = nodes_dir or private / "nodes"
    run_root.mkdir(parents=True, exist_ok=True)
    with (private / ".stage-views.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        for name in GLOBAL_FILES:
            link(run_root / name, history / name)
        for owner in state.get("nodes", []):
            name = f"node-{int(owner['node_id']):03d}"
            view, runtime = run_root / name, nodes_dir / name
            planning = (owner.get("research_session") or {}).get("planning_root")
            if planning:
                planning = Path(planning)
                prompt = planning / "prompt-001.md"
                if not prompt.is_file():
                    prompt = planning / "instruction.md"
                if stage(view / "planning", prompt=prompt, history=history,
                         submission=planning / "cc-session/submission/planning"):
                    link(view / "planning/system-instruction.md", planning / "system-instruction.md")
                    remove_managed_link(view / "planning/action_plan.json", runtime / "artifacts/action_plan.json",
                                        run_root / "nodes" / name / "artifacts/action_plan.json")
                    # Immutable copies of every injected planning prompt, if available.
                    for prompt in sorted(planning.glob("prompt-*.md")):
                        link(view / "planning" / "prompts" / prompt.name, prompt)
            workspace = runtime / "artifacts" / "stage-source"
            input_files, legacy_inputs = implementation_view_inputs(runtime)
            if not legacy_inputs:
                remove_managed_link(view / "implement/evidence", runtime / "evidence",
                                    run_root / "nodes" / name / "evidence")
            stage(view / "implement", prompt=runtime / "instruction.md", history=history,
                  evidence=runtime / "evidence" if legacy_inputs else None,
                  input_files=input_files, workspace=workspace,
                  output=runtime / "worker-out")
            for attempt in owner.get("attempts", []):
                if not attempt.get("repair_session"):
                    continue
                attempt_root = Path(attempt["root"])
                number = int(attempt["attempt"])
                prompt = attempt_root / "artifacts/repair-instruction.md"
                # Legacy runs kept only the latest repair prompt; don't attribute it
                # to every attempt. Use it solely for the last matching repair.
                if not prompt.is_file():
                    candidate = runtime / "worker-logs/agent/repair-instruction.md"
                    if candidate.is_file() and f"This is attempt {number} " in candidate.read_text():
                        prompt = candidate
                failed = next((a for a in owner.get("attempts", [])
                               if int(a["attempt"]) == number - 1), {})
                failed_public = runtime / "artifacts/review-evidence/attempts" / f"attempt-{number-1:03d}"
                if not failed_public.exists() and failed.get("root"):
                    failed_public = Path(failed["root"]) / "artifacts"
                repair_view = view / "repair" / f"attempt-{number:03d}"
                stage(repair_view, prompt=prompt, history=history,
                      evidence=attempt_root / "repair-evidence",
                      workspace=attempt_root / "artifacts/stage-source",
                      output=attempt_root / "repair-out", failed_run=failed_public)
            review = runtime / "artifacts/review-evidence"
            review_history = history if review_uses_history(runtime) else None
            if review_history is None:
                remove_managed_link(view / "summary/history", history, run_root / "history")
            stage(view / "summary", prompt=runtime / "artifacts/implementation-review-prompt.md",
                  history=review_history, evidence=review, evidence_mount="/review-evidence",
                  workspace=review / "source", workspace_kind="actual_read_only_bind_mount",
                  submission=runtime / "artifacts/review-agent/submission/review")
            package = history / "nodes" / name
            if (package / "report.json").is_file():
                # A failed design may have a controller report but no review stage.
                if (view / "summary").is_dir():
                    link(view / "summary/report.json", package / "report.json")
                link(view / "package", package)
        # Baseline was cached/trained, not a fabricated agent conversation.
        baseline = history / "nodes/node-000"
        if baseline.is_dir():
            link(run_root / "node-000/package", baseline)
