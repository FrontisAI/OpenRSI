import copy
from pathlib import Path

import pytest

from nanorsi.protocol import SEEDS, automatic_verification, certify, parse_log, validate_code

BASELINE = Path(__file__).resolve().parents[1] / "baseline/train_gpt_simple.py"


def candidate(tmp_path, change=lambda s: s):
    path = tmp_path / "train_gpt_simple.py"
    path.write_text(change(BASELINE.read_text()))
    return path


def log(n=8, steps=3200, loss=3.277):
    return "\n".join(f"seed:{seed}\nstep:0/{steps} val_loss:9.00000 train_time:0.01s step_avg:nanms\nstep:{steps}/{steps} val_loss:{loss:.5f} train_time:10.0s step_avg:3.00ms" for seed in SEEDS[:n])


def test_full_baseline_valid(tmp_path):
    assert validate_code(candidate(tmp_path), BASELINE)["train_steps"] == 3290


def test_steps_edit_valid(tmp_path):
    path = candidate(tmp_path, lambda s: s.replace("train_steps = 3290", "train_steps = 3200"))
    assert validate_code(path, BASELINE)["train_steps"] == 3200


@pytest.mark.parametrize("old,new", [("batch_size = 8 * 64 * 1024", "batch_size = 4 * 64 * 1024"), ("seed = 0xC0FFEE + trial_idx", "seed = 42"), ("model.compile(dynamic=False)", "# model.compile(dynamic=False)"), ("val_tokens = 20 * 524288", "val_tokens = 524288")])
def test_frozen_rejected(tmp_path, old, new):
    with pytest.raises(ValueError):
        validate_code(candidate(tmp_path, lambda s: s.replace(old, new)), BASELINE)


@pytest.mark.parametrize("injection", ["torch.manual_seed(9)", "val_inputs.zero_()", "model.forward(None)", "F.cross_entropy = lambda *a: 0", "print('seed:42')"])
def test_hidden_protocol_edits_rejected(tmp_path, injection):
    with pytest.raises(ValueError):
        validate_code(candidate(tmp_path, lambda s: s.replace("train_steps = 3290", "train_steps = 3200\n    " + injection)), BASELINE)


def test_full_fixed_seed_set():
    result = parse_log(log(), 3200, 8)
    assert result["passes_record_bar"]
    assert len(result["trials"]) == 8


@pytest.mark.parametrize("text,n", [(log(7), 8), (log().replace(str(SEEDS[3]), str(SEEDS[2])), 8), (log().replace("/3200", "/3199"), 8), (log() + f"\nstep:3200/3200 val_loss:3.27700 train_time:10.0s step_avg:3.00ms", 8)])
def test_invalid_sets(text, n):
    with pytest.raises(ValueError):
        parse_log(text, 3200, n)


def test_partial_seeds_are_evidence_not_record():
    result = parse_log(log(3), 3200, 3)
    assert result["completed"] and result["loss_std"] == 0
    assert not result["passes_record_bar"]
    assert parse_log(log(1), 3200, 1)["loss_std"] is None


def test_record_hash_steps_protocol_and_strict_bars():
    result = parse_log(log(), 3200, 8) | {"code_sha256": "abc", "train_steps": 3200, "protocol_valid": True}
    assert certify(result, "abc", 3200, 3290)
    assert not certify(result, "xyz", 3200, 3290)
    assert not certify(result, "abc", 3200, 3200)
    assert not certify(result | {"protocol_valid": False}, "abc", 3200, 3290)
    assert not parse_log(log(loss=3.27859), 3200, 8)["passes_record_bar"]


def test_auto_gate_uses_strict_record_threshold_and_fewer_steps():
    node = {"train_steps": 3200}
    assert not automatic_verification(node, parse_log(log(1, loss=3.27858), 3200, 1), 3290)
    for loss in (3.27859, 3.279, 3.27945, 3.28):
        assert not automatic_verification(node, parse_log(log(1, loss=loss), 3200, 1), 3290)
    assert not automatic_verification(node, parse_log(log(3), 3200, 3), 3290)
    result = parse_log(log(1, loss=3.277), 3200, 1)
    assert not automatic_verification(node, result, 3200)
    assert not automatic_verification(node, result | {"completed": False}, 3290)


def test_public_protocol_uses_same_strict_threshold():
    from nanorsi.history import capabilities
    from nanorsi.protocol import RECORD_BAR, SCREEN_BAR
    from nanorsi.oec_prompts import RULES as COMMON
    assert SCREEN_BAR == RECORD_BAR == 3.27859
    assert capabilities()["screen_bar"] == RECORD_BAR
    assert capabilities()["automatic_verification"] is False
    assert "<3.27859" in capabilities()["eight_seed_policy"]
    assert "There is NO automatic n=8" in COMMON
    assert "loss<3.28 automatically" not in COMMON
