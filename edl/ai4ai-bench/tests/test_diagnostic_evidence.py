"""Native observations must survive cleanup, review and the next-node archive."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsi import history_library, review_evidence
from rsi.review_evidence import build_review_evidence, preserve_training_diagnostics
from rsi.search import SearchController
from rsi.storage import cleanup_heavy
from test_search import ALL_TASKS


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def fake_sources(monkeypatch):
    class Sources:
        def __init__(self, *_args):
            pass

        def __call__(self, _node):
            return {"code": "# FILE rsi_method/candidate_solution/algorithm.py\npass\n"}

    monkeypatch.setattr(review_evidence, "ImageSources", Sources)


@pytest.mark.parametrize("task", ALL_TASKS)
def test_native_diagnostics_survive_cleanup_review_and_next_node_package(tmp_path, monkeypatch, task):
    fake_sources(monkeypatch)
    node_root = tmp_path / "nodes/node-001"
    patch = node_root / "artifacts/method.patch"
    patch.parent.mkdir(parents=True)
    patch.write_text("+candidate")
    attempt = node_root / "attempts/attempt-001"
    out = attempt / "training-out"
    native = out / "method-work/native-run"
    summary = {"anchoring_diagnostics": {
        "chosen_nll_start": {"mean_nll_per_token": 0.8144545336309034},
        "chosen_nll_end": {"mean_nll_per_token": 0.9575220257818832},
    }}
    write_json(native / "train_summary.json", summary)
    (native / "pathwise_metrics.jsonl").write_text('{"epoch": 1, "reward": 6.3}\n')
    # Unlike a tail-only receipt, the retained log must include the early run.
    log = "FIRST_EPOCH_DIAGNOSTIC\n" + "x" * (70 * 1024) + "\nLAST_EPOCH\n"
    (native / "train.log").write_text(log)
    SearchController.preserve_receipts(attempt, out, {})
    cleanup_heavy(attempt)
    assert not out.exists()

    controller = SimpleNamespace(
        nodes_dir=tmp_path / "nodes", spec=SimpleNamespace(name=task),
        artifact_evaluation_contract=lambda: "official loader",
    )
    node = {"node_id": 1, "method_patch_path": str(patch)}
    review = build_review_evidence(controller, {}, node, patch.parent, {}, 0, [], include_proxy=True)
    diagnostic_root = review / "attempts/attempt-001/diagnostics"
    assert json.loads((diagnostic_root / "native-run/train_summary.json").read_text()) == summary
    assert (diagnostic_root / "native-run/train.log").read_text() == log
    assert json.loads((diagnostic_root / "native-run/pathwise_metrics.jsonl").read_text())["epoch"] == 1
    index = json.loads((review / "index.json").read_text())
    assert index["attempts"][0]["diagnostics"] == "attempts/attempt-001/diagnostics/index.json"

    details = tmp_path / "history/nodes/node-001/details"
    history_library._package_details(controller, node, details)
    carried = details / "attempts/attempt-001/diagnostics/native-run/train_summary.json"
    assert json.loads(carried.read_text()) == summary
    assert (details / "attempts/attempt-001/diagnostics/native-run/train.log").read_text() == log


def test_legacy_preserved_summary_is_available_to_review(tmp_path, monkeypatch):
    fake_sources(monkeypatch)
    node_root = tmp_path / "nodes/node-001"
    patch = node_root / "artifacts/method.patch"
    patch.parent.mkdir(parents=True)
    patch.write_text("+candidate")
    small = node_root / "attempts/attempt-001/artifacts"
    write_json(small / "baseline-native/train_summary.json", {"pairs_kept": 20525})
    controller = SimpleNamespace(spec=SimpleNamespace(name="dpo_preference_alignment"),
                                 artifact_evaluation_contract=lambda: "official loader")
    review = build_review_evidence(controller, {}, {"node_id": 1, "method_patch_path": str(patch)},
                                   patch.parent, {}, 0, [])
    kept = review / "attempts/attempt-001/diagnostics/native-run/train_summary.json"
    assert json.loads(kept.read_text())["pairs_kept"] == 20525


def test_collection_excludes_weights_sessions_caches_and_symlinks(tmp_path):
    out = tmp_path / "out"
    native = out / "method-work/native-run"
    for name in ["checkpoints/checkpoint-1/trainer_state.json", "wandb/config.json",
                 "sessions/session.jsonl", "tmp/agent.log", "adapter_config.json",
                 "api_key.json", "tokenizer.json", "cache/metrics.json"]:
        write_json(native / name, {"private": "MUST_NOT_COPY"})
    write_json(native / "diagnostics/tokens.json", {"tokens": 8192})
    outside = tmp_path / "outside"
    write_json(outside / "summary.json", {"private": "MUST_NOT_COPY"})
    (native / "linked").symlink_to(outside, target_is_directory=True)
    (native / "linked-summary.json").symlink_to(outside / "summary.json")
    destination = tmp_path / "saved"
    preserve_training_diagnostics(out, destination)
    text = "\n".join(p.read_text() for p in destination.rglob("*") if p.is_file())
    assert "MUST_NOT_COPY" not in text
    assert json.loads((destination / "native-run/diagnostics/tokens.json").read_text())["tokens"] == 8192


def test_numerical_diagnostics_survive_redaction_without_fabrication(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-secret-credential")
    out = tmp_path / "out"
    summary = out / "method-work/native-run/train_summary.json"
    write_json(summary, {"tokens": 8192, "mean_nll": 0.9575220257818832,
                         "loss": float("nan"), "api_key": "fixture-secret-credential",
                         "message": "fixture-secret-credential"})
    destination = tmp_path / "saved"
    preserve_training_diagnostics(out, destination)
    data = json.loads((destination / "native-run/train_summary.json").read_text())
    assert data["tokens"] == 8192 and data["mean_nll"] == 0.9575220257818832
    assert math.isnan(data["loss"])
    assert "api_key" not in data and data["message"] == "[REDACTED]"


def test_partial_jsonl_and_oversized_files_have_explicit_omissions(tmp_path, monkeypatch):
    monkeypatch.setattr(review_evidence, "MAX_TEXT_BYTES", 100)
    out = tmp_path / "out"
    native = out / "method-work/native-run"
    native.mkdir(parents=True)
    (native / "progress.jsonl").write_text('{"step": 1}\n{"step":\n')
    (native / "large.log").write_text("x" * 101)
    (native / "bad.json").write_text("not json")
    destination = tmp_path / "saved"
    preserve_training_diagnostics(out, destination)
    assert json.loads((destination / "native-run/progress.jsonl").read_text()) == {"step": 1}
    omissions = json.loads((destination / "index.json").read_text())["omissions"]
    assert {item["path"] for item in omissions} == {
        "native-run/progress.jsonl", "native-run/large.log", "native-run/bad.json",
    }


def test_review_prompt_directs_reader_to_measured_diagnostics():
    prompt = history_library.scientific_review_prompt("dpo_preference_alignment", 1, 9999999999)
    assert "diagnostics/index.json" in prompt
    assert "before treating a measured diagnostic as unavailable" in prompt
