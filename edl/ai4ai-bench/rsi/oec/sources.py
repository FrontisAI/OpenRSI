"""Reconstruct read-only learning source inside the selected official image.

No GPU, assets, credentials, historical workspaces or evaluator data are mounted.
Only source text is returned; candidates are never imported/executed here.
"""
from __future__ import annotations
import hashlib
import json
import subprocess
from pathlib import Path
from ..storage import atomic_json, read_json, sha256_file

EXTRACT = r'''
import json, pathlib, subprocess
root = pathlib.Path('/workspace')
for patch in ('/input/runtime.patch', '/input/method.patch'):
    if pathlib.Path(patch).is_file():
        result = subprocess.run(['git', '-c', 'safe.directory=/workspace', 'apply', patch], cwd=root, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
blocked = {'eval','evaluation','evaluations','tests','test','hidden','assets','.git','__pycache__','_rsi_runtime'}
allowed = {'.py','.sh','.yaml','.yml','.toml'}
files = {}
for path in root.rglob('*'):
    rel = path.relative_to(root)
    candidate_text = rel.parts[0] == 'rsi_method' and path.suffix in {'.json','.txt','.md','.cfg','.ini'}
    if (not path.is_file() or path.is_symlink() or (path.suffix not in allowed and not candidate_text)
        or any(p.lower() in blocked for p in rel.parts)
        or any(word in path.name.lower() for word in ('fast_eval','final_eval','secret','credential'))):
        continue
    if path.stat().st_size > 1000000:
        if rel.parts[0] == 'rsi_method':
            raise RuntimeError('candidate file too large to inspect: '+str(rel))
        continue
    files[str(rel)] = path.read_text(errors='replace')
print(json.dumps(files))
'''


class ImageSources:
    def __init__(self, controller, state, root: Path, deadline):
        self.controller, self.state, self.root, self.deadline = controller, state, root, deadline

    def __call__(self, node_id, path=None):
        import time
        c = self.controller
        owner = c.owner_for_node(self.state, node_id)
        patch = owner.get("method_patch_path") if node_id else None
        if node_id and not patch:
            raise ValueError("source node has no validated method patch")
        identity = dict(image=c.image, overlay=c.runtime_overlay.identity(),
                        method_sha256=sha256_file(Path(patch)) if patch else None)
        cache = self.root / f"node-{node_id:03d}.json"
        stored = read_json(cache)
        if stored and stored.get("identity") != identity:
            raise ValueError("reconstructed source identity changed")
        if not stored:
            import uuid
            name = "rsi-oec-source-" + uuid.uuid4().hex[:12]
            command = [c.docker_runtime, "run", "--rm", "--pull=never", "--name", name,
                       "--network=none", "--cpus", "1", "--memory", "2g", "--pids-limit", "64",
                       "--workdir", "/workspace", "--entrypoint", "python3",
                       "--mount", f"type=bind,src={c.runtime_overlay.path},dst=/input/runtime.patch,readonly"]
            if patch:
                command += ["--mount", f"type=bind,src={Path(patch).resolve()},dst=/input/method.patch,readonly"]
            command += [c.image, "-c", EXTRACT]
            seconds = self.deadline-time.time()
            if seconds <= 0:
                raise TimeoutError("source reconstruction deadline")
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=seconds)
            finally:
                # Killing the Docker client does not kill its container.
                subprocess.run([c.docker_runtime, "rm", "-f", name], capture_output=True, timeout=15)
            if result.returncode:
                self.root.mkdir(parents=True, exist_ok=True)
                (self.root / f"node-{node_id:03d}-reconstruction.log").write_text(result.stderr)
                raise RuntimeError("official image source reconstruction failed; inspect reconstruction.log")
            stored = dict(identity=identity, files=json.loads(result.stdout))
            atomic_json(cache, stored)
        files = stored["files"]
        if path is not None:
            if path not in files:
                raise ValueError("source path must be present in the read-only navigation")
            selected = [path]
        elif node_id == 0:
            # Include native algorithm entry files (e.g. soup.py / prune.py),
            # not just a launcher or the empty editable scaffold.
            selected = sorted(name for name in files if "/" not in name and name.endswith((".py", ".sh")))
            if not selected:
                raise ValueError("official learning entry missing; refuse to return empty baseline plugin")
        else:
            selected = sorted(name for name in files if name.startswith("rsi_method/") and not name.endswith("/rsi_api.py"))
            if "rsi_method/method.py" not in selected:
                raise ValueError("reconstructed candidate method missing")
        manifest = [{"path": name, "sha256": hashlib.sha256(files[name].encode()).hexdigest(),
                     "characters": len(files[name])} for name in selected]
        return dict(code="\n".join(f"# FILE {name}\n{files[name]}" for name in selected),
                    files=manifest, navigation=sorted(files))
