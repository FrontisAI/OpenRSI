from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.method_design_runner import STOP_HOOK_CONTAINER_PATH, _settings
from scripts.submission_stop_hook import stop_decision


def write_valid_submission(out_dir: Path) -> None:
    patch = out_dir / "candidate.patch"
    patch.write_bytes(b"diff --git a/rsi_method/method.py b/rsi_method/method.py\n")
    (out_dir / "submit.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "receipt_type": "submission",
                "origin": "agent_explicit",
                "patch_bytes": patch.stat().st_size,
                "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
            }
        )
    )


def write_valid_proposal(out_dir: Path) -> None:
    (out_dir / "proposal.json").write_text(
        json.dumps(
            {
                "hypothesis": "A concrete scientific hypothesis.",
                "mechanism": "A concrete mechanism.",
                "changed_components": ["rsi_method/method.py"],
                "change_categories": ["algorithm"],
                "run_params": {},
            }
        )
    )


def write_valid_repair_materials(out_dir: Path) -> None:
    (out_dir / "repair_test.sh").write_text("#!/usr/bin/env bash\nexit 0\n")
    (out_dir / "repair_report.json").write_text(
        json.dumps(
            {
                "hypothesis": "The implementation has a specific defect.",
                "test_command": "bash /out/repair_test.sh",
                "observed_before": "The test failed before the fix.",
                "observed_after": "The test passed after the fix.",
                "passed": True,
            }
        )
    )


def test_settings_register_submission_stop_hook() -> None:
    stop = _settings()["hooks"]["Stop"][0]["hooks"][0]
    assert stop == {
        "type": "command",
        "command": f"python3 {STOP_HOOK_CONTAINER_PATH}",
    }


def test_missing_submission_blocks_stop_before_deadline(tmp_path: Path) -> None:
    decision = stop_decision(
        {"hook_event_name": "Stop", "stop_hook_active": False},
        out_dir=tmp_path,
        deadline={"hard_deadline_unix": 200.0},
        now=100.0,
    )
    assert decision["decision"] == "block"
    assert "submit.json is missing" in decision["reason"]


def test_submission_without_proposal_blocks_method_stop(tmp_path: Path) -> None:
    write_valid_submission(tmp_path)
    decision = stop_decision(
        {"hook_event_name": "Stop", "stop_hook_active": False},
        out_dir=tmp_path,
        deadline={"hard_deadline_unix": 200.0},
        now=100.0,
    )
    assert decision["decision"] == "block"
    assert "proposal.json is missing" in decision["reason"]


def test_valid_method_materials_allow_stop(tmp_path: Path) -> None:
    write_valid_submission(tmp_path)
    write_valid_proposal(tmp_path)
    assert stop_decision(
        {"hook_event_name": "Stop", "stop_hook_active": False},
        out_dir=tmp_path,
        deadline={"hard_deadline_unix": 200.0},
        now=100.0,
    ) == {}


def test_repair_requires_repair_materials_not_proposal(tmp_path: Path) -> None:
    write_valid_submission(tmp_path)
    decision = stop_decision(
        {"hook_event_name": "Stop", "stop_hook_active": False},
        out_dir=tmp_path,
        deadline={"hard_deadline_unix": 200.0},
        contract="repair",
        now=100.0,
    )
    assert decision["decision"] == "block"
    assert "repair_test.sh is missing or empty" in decision["reason"]

    write_valid_repair_materials(tmp_path)
    assert stop_decision(
        {"hook_event_name": "Stop", "stop_hook_active": True},
        out_dir=tmp_path,
        deadline={"hard_deadline_unix": 200.0},
        contract="repair",
        now=100.0,
    ) == {}


def test_deadline_allows_stop_without_submission(tmp_path: Path) -> None:
    assert stop_decision(
        {"hook_event_name": "Stop", "stop_hook_active": True},
        out_dir=tmp_path,
        deadline={"hard_deadline_unix": 100.0},
        now=100.0,
    ) == {}
