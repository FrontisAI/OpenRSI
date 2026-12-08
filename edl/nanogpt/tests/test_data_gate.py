import hashlib
import json
import sys
from pathlib import Path

import pytest

from nanorsi import data
from nanorsi.version import source_manifest
from scripts import materialize_data

PROJECT = Path(__file__).resolve().parents[1]


def test_release_manifest_is_pinned_and_snapshotted():
    manifest = data.pinned_manifest(PROJECT)
    names = {e["name"] for e in manifest["files"]}
    assert names == {"fineweb_val_000000.bin", *(f"fineweb_train_{i:06d}.bin" for i in range(1, 41))}
    files = source_manifest(PROJECT)
    assert files["assets/manifest.json"] == data.MANIFEST_SHA256
    assert {"nanorsi/data.py", "scripts/materialize_data.py"} <= files.keys()


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    root = tmp_path / "assets/fineweb10B"
    root.mkdir(parents=True)
    entries = []
    for name in ("fineweb_val_000000.bin", "fineweb_train_000001.bin", "fineweb_train_000002.bin"):
        content = name.encode()
        (root / name).write_bytes(content)
        entries.append(dict(name=name, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content), tokens=1))
    path = root.parent / "manifest.json"
    path.write_text(json.dumps(dict(repository="org/data", revision="pinned", files=entries)))
    monkeypatch.setattr(data, "MANIFEST_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(materialize_data, "PROJECT", tmp_path)
    return tmp_path, root, path


def test_gate_rejects_corruption_extra_missing_and_replaced_manifest(dataset):
    project, root, manifest = dataset
    data.require_data(project)
    extra = root / "fineweb_train_stale.bin"
    extra.touch()
    with pytest.raises(ValueError, match=extra.name):
        data.require_data(project)
    extra.unlink()
    shard = root / "fineweb_train_000002.bin"
    shard.write_bytes(b"x" * shard.stat().st_size)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        data.require_data(project)
    shard.unlink()
    with pytest.raises(ValueError, match="missing FineWeb shard"):
        data.require_data(project)
    manifest.write_text('{"files":[]}')
    with pytest.raises(ValueError, match="manifest SHA-256 mismatch"):
        data.require_data(project)


def test_materialization_uses_pinned_hash_and_preserves_manifest(dataset, monkeypatch):
    project, root, manifest = dataset
    original = manifest.read_bytes()
    target = root / "fineweb_train_000001.bin"
    target.write_bytes(b"previous")
    (root / "fineweb_train_000002.bin").unlink()
    content = b"invalid download"
    urls = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, _):
            yield content

    def download(url, **kwargs):
        urls.append(url)
        return Response()

    monkeypatch.setattr(materialize_data.requests, "get", download)
    monkeypatch.setattr(sys, "argv", ["materialize_data.py", "--root", str(root), "--train-shards", "1"])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        materialize_data.main()
    assert target.read_bytes() == b"previous"
    assert not list(root.glob(".*.bin.*"))
    content = target.name.encode()
    materialize_data.main()
    assert target.read_bytes() == content
    assert urls == [f"https://huggingface.co/datasets/org/data/resolve/pinned/{target.name}"] * 2
    assert manifest.read_bytes() == original
    with pytest.raises(ValueError, match="missing FineWeb shard"):
        data.require_data(project)


def test_controller_checks_shards_before_starting(dataset, monkeypatch):
    from scripts import run_search

    project, root, _ = dataset
    (root / "fineweb_val_000000.bin").unlink()
    monkeypatch.setattr(run_search, "__file__", str(project / "scripts/run_search.py"))
    monkeypatch.setattr(run_search, "require_gpu_preflight", lambda *_: None)
    monkeypatch.setattr(run_search, "require_api_preflight", lambda *_: None)
    monkeypatch.setattr(run_search.Credentials, "load", lambda *_: object())
    monkeypatch.setattr(run_search, "Search", lambda *_: pytest.fail("controller started with missing data"))
    monkeypatch.setattr(sys, "argv", ["run_search.py", "run", "--run", str(project / "run")])
    with pytest.raises(ValueError, match="missing FineWeb shard"):
        run_search.main()
