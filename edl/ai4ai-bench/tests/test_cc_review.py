from __future__ import annotations

import io
import json
import tarfile
from types import SimpleNamespace

import pytest

from rsi.review_evidence import build_review_evidence, materialize_source, sanitize
from scripts.research_stage_runner import session_metrics


def test_evidence_keeps_native_text_and_all_attempts_without_sessions_scores_or_secrets(tmp_path, monkeypatch):
    import rsi.review_evidence as module
    node_root = tmp_path / "node-006"
    patch = node_root / "artifacts/method.patch"
    patch.parent.mkdir(parents=True)
    patch.write_text("+candidate")
    native = "recovery summary steps=1 accepted=False restored=True\nnon-finite loss at step 1\n"
    for i in (1, 2):
        attempt = node_root / "attempts" / f"attempt-{i:03d}"
        artifacts = attempt / "artifacts"
        artifacts.mkdir(parents=True)
        (artifacts / "rsi_runtime_receipt.json").write_text(json.dumps({
            "process": {"method_environment": {"RECOVERY_LR": "4e-4", "ANTHROPIC_API_KEY": "secret-value"},
                        "log_tail": native, "diagnostic_log_tails": {"stdout.log": native}}
        }))
        (artifacts / "proxy.json").write_text(json.dumps({
            "score": 12345.6789, "valid_count": 1,
            "runs": [{"metric": 12345.6789, "valid": True, "errors": []}]
        }))
        with tarfile.open(attempt / "execution-logs.tar.gz", "w:gz") as archive:
            for name, text in (("training.log", native), ("worker.log", "private-conversation"),
                               ("../escape.log", "unsafe")):
                member = tarfile.TarInfo(name)
                data = text.encode(); member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    class Sources:
        def __init__(self, *_args): pass
        def __call__(self, _id):
            return {"code": "# FILE rsi_method/method.py\npass\n# FILE owl/lib/prune_all.py\ndef prune(): pass\n"}
    monkeypatch.setattr(module, "ImageSources", Sources)
    output = tmp_path / "isolated-review"
    output.mkdir()
    controller = SimpleNamespace(spec=SimpleNamespace(name="owl_wanda_opt6p7b_70pct"),
                                 artifact_evaluation_contract=lambda: "official loader")
    root = build_review_evidence(controller, {}, {"node_id": 6, "method_patch_path": str(patch)},
                                 output, {}, 0, [])
    index = json.loads((root / "index.json").read_text())
    assert index["final_attempt"] == "attempt-002"
    assert len(index["attempts"]) == 2
    text = "\n".join(p.read_text() for p in root.rglob("*") if p.is_file())
    assert "accepted=False restored=True" in text and "non-finite loss at step 1" in text
    assert "RECOVERY_LR" in text
    assert "secret-value" not in text and "ANTHROPIC_API_KEY" not in text
    assert "private-conversation" not in text and "12345.6789" not in text
    assert not (tmp_path / "escape.log").exists()
    assert (root / "source/owl/lib/prune_all.py").is_file()


def test_source_path_traversal_rejected(tmp_path):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"files": {"../escape.py": "pass"}}))
    with pytest.raises(ValueError, match="source path"):
        materialize_source({}, tmp_path / "source", cache)


def test_read_terminal_json_and_record_tool_metrics(tmp_path):
    path = tmp_path / "session.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in [
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "/review-evidence/index.json"}}]}},
        {"type": "result", "is_error": False, "result": '{"implementation_executed": true}', "num_turns": 3},
    ]))
    assert session_metrics(path)["tool_call_count"] == 1
    assert session_metrics(path)["num_turns"] == 3


def test_secrets_redacted_without_removing_token_counters(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "credential-that-must-not-leak")
    data = sanitize({"HF_TOKEN": "hidden", "tokens": 8192,
                     "log": "key credential-that-must-not-leak accepted=False"})
    assert "HF_TOKEN" not in data and data["tokens"] == 8192
    assert "credential-that-must-not-leak" not in data["log"]
