"""Run-level identity: no silent resume across planning policies or source edits."""
from pathlib import Path
import shutil

from nanorsi.storage import atomic_json, digest

HARNESS_VERSION = "oec-api-v6.9.6-lite-balanced-batch5-max-independent-v1"


def source_manifest(project):
    project = Path(project)
    paths = list((project / "nanorsi").glob("*.py"))
    paths += [project / "scripts" / name for name in (
        "run_search.py", "launch.py", "resume.py", "lite_native_smoke.py",
        "gpu_smoke.py", "gpu_stop_smoke.py", "materialize_data.py",
    )]
    paths += [project / "baseline/train_gpt_simple.py", project / "runtime/inner.py", project / "assets/manifest.json"]
    return {str(p.relative_to(project)): digest(p) for p in sorted(paths) if p.is_file()}


def snapshot_harness(project, run, manifest):
    target = Path(run) / "harness-source"
    for name in manifest:
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(project) / name, path)
        if digest(path) != manifest[name]:
            raise RuntimeError("harness changed during snapshot creation; launch refused")
        path.chmod(0o444)
    atomic_json(target / "manifest.json", {"harness_version": HARNESS_VERSION, "files": manifest})
