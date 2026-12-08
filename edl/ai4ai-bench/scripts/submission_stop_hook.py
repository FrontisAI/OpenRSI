#!/usr/bin/env python3
"""Prevent a method-design Agent from stopping before explicit submission."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


RECEIPT_SCHEMA_VERSION = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def submission_error(out_dir: Path) -> str | None:
    receipt_path = out_dir / "submit.json"
    patch_path = out_dir / "candidate.patch"
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "submit.json is missing"
    except (OSError, ValueError, TypeError):
        return "submit.json is unreadable or invalid"
    if not isinstance(receipt, dict):
        return "submit.json is not an object"
    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return "submit.json has the wrong schema version"
    if receipt.get("receipt_type") != "submission":
        return "submit.json is not a submission receipt"
    if receipt.get("origin") != "agent_explicit":
        return "submit.json has the wrong origin"
    if not patch_path.is_file():
        return "candidate.patch is missing"
    if receipt.get("patch_bytes") != patch_path.stat().st_size:
        return "submit.json does not match candidate.patch size"
    if receipt.get("patch_sha256") != _sha256(patch_path):
        return "submit.json does not match candidate.patch hash"
    return None


def proposal_error(out_dir: Path) -> str | None:
    path = out_dir / "proposal.json"
    try:
        proposal = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "proposal.json is missing"
    except (OSError, ValueError, TypeError):
        return "proposal.json is unreadable or invalid"
    if not isinstance(proposal, dict):
        return "proposal.json is not an object"
    for key in ("hypothesis", "mechanism"):
        value = proposal.get(key)
        if not isinstance(value, str) or not value.strip():
            return f"proposal.{key} must be a non-empty string"
    for key in ("changed_components", "change_categories"):
        value = proposal.get(key)
        if not isinstance(value, list) or not value:
            return f"proposal.{key} must be a non-empty array"
    if not isinstance(proposal.get("run_params"), dict):
        return "proposal.run_params must be an object"
    return None


def repair_materials_error(out_dir: Path) -> str | None:
    test_path = out_dir / "repair_test.sh"
    report_path = out_dir / "repair_report.json"
    if not test_path.is_file() or test_path.stat().st_size == 0:
        return "repair_test.sh is missing or empty"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "repair_report.json is missing"
    except (OSError, ValueError, TypeError):
        return "repair_report.json is unreadable or invalid"
    if not isinstance(report, dict):
        return "repair_report.json is not an object"
    for key in ("hypothesis", "test_command", "observed_before", "observed_after"):
        value = report.get(key)
        if not isinstance(value, str) or not value.strip():
            return f"repair_report.{key} must be a non-empty string"
    if report.get("passed") is not True:
        return "repair_report.passed must be true"
    return None


def stop_decision(
    incoming: dict[str, Any],
    *,
    out_dir: Path,
    deadline: dict[str, Any],
    contract: str = "method",
    now: float | None = None,
) -> dict[str, str]:
    current = time.time() if now is None else now
    hard_deadline = float(
        deadline.get("hard_deadline_unix", deadline.get("deadline_unix", current))
    )
    if current >= hard_deadline:
        return {}
    error = submission_error(out_dir)
    if error is None:
        error = (
            repair_materials_error(out_dir)
            if contract == "repair"
            else proposal_error(out_dir)
        )
    if error is None:
        return {}
    remaining = max(0, int(hard_deadline - current))
    return {
        "decision": "block",
        "reason": (
            "The RSI node is not complete because its required submission materials are "
            f"incomplete or invalid ({error}). {remaining}s remain before the hard deadline. Continue the "
            "same task now using tools; do not respond with a plan or summary. Finish the "
            "implementation and checks, then run /opt/harness/submit.sh exactly once."
        ),
    }


def main() -> int:
    try:
        incoming = json.load(sys.stdin)
        deadline_path = Path(
            os.environ.get("RSI_AGENT_DEADLINE_FILE", "/logs/deadline.json")
        )
        deadline = json.loads(deadline_path.read_text(encoding="utf-8"))
        out_dir = Path(os.environ.get("OUT_DIR", "/out"))
        payload = stop_decision(
            incoming,
            out_dir=out_dir,
            deadline=deadline,
            contract=os.environ.get("RSI_AGENT_STOP_CONTRACT", "method"),
        )
    except Exception:
        # A gate that cannot establish the remaining deadline must not trap the Agent.
        payload = {}
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
