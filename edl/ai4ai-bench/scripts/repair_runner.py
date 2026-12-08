#!/usr/bin/env python3
"""Run an AI4AI Agent repair with its failed attempt mounted read-only.

The official orchestrator remains untouched.  This narrow adapter consumes the
SuperRSI-only ``--repair-context`` argument, imports the task's official runner, and
adds exactly one immutable bind mount to the container it constructs.
"""

from __future__ import annotations

import sys
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

try:  # Module import in tests versus direct script execution in production.
    from scripts.method_design_runner import require_evidence_context, time_aware_run_agent
except ModuleNotFoundError:
    from method_design_runner import require_evidence_context, time_aware_run_agent


def consume_option(name: str) -> str:
    try:
        index = sys.argv.index(name)
    except ValueError as error:
        raise SystemExit(f"required option is missing: {name}") from error
    if index + 1 >= len(sys.argv):
        raise SystemExit(f"required value is missing after {name}")
    value = sys.argv[index + 1]
    del sys.argv[index : index + 2]
    return value


class RepairInstructionAgentSpec:
    """Delegate an Agent spec while preserving the repair prompt on resume."""

    def __init__(self, delegate: Any, repair_instruction: str) -> None:
        if not repair_instruction.strip():
            raise ValueError("repair instruction must be non-empty")
        self._delegate = delegate
        self._repair_instruction = repair_instruction

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)

    def resume_command(
        self,
        session_id: str,
        model: str,
        output_path: str,
        _generic_prompt: str,
    ) -> str:
        return self._delegate.resume_command(
            session_id,
            model,
            output_path,
            (_generic_prompt if _generic_prompt.startswith('STAGE: SUBMISSION CORRECTION.')
             else self._repair_instruction),
        )


def repair_aware_run_agent(original_run_agent: Any) -> Any:
    """Wrap the official Agent entry point for one repair-runner process."""

    def run_agent(
        spec: Any,
        container: str,
        *,
        instruction: str,
        **kwargs: Any,
    ) -> int:
        repair_spec = RepairInstructionAgentSpec(spec, instruction)
        return int(
            original_run_agent(
                repair_spec,
                container,
                instruction=instruction,
                **kwargs,
            )
        )

    return run_agent


def main() -> int:
    failed_attempt = Path(consume_option("--repair-context")).resolve()
    if not failed_attempt.is_dir():
        raise SystemExit(f"repair context is not a directory: {failed_attempt}")
    evidence = Path(consume_option("--evidence-context")).resolve()
    require_evidence_context(evidence)
    history = Path(json.loads((evidence / "context.json").read_text())["history_host"])

    task_dir = Path(consume_option("--task")).resolve()
    if not task_dir.is_dir():
        raise SystemExit(f"task is not a directory: {task_dir}")
    # Put the official option back before handing control to runner.main().
    sys.argv.extend(["--task", str(task_dir)])

    ai4ai_root = task_dir.parents[1]
    orchestrator_root = ai4ai_root / "orchestrator"
    if not (orchestrator_root / "runner.py").is_file():
        raise SystemExit(f"official runner is missing below {ai4ai_root}")
    sys.path.insert(0, str(orchestrator_root))

    import container as official_container
    import runner as official_runner

    original_build = official_runner.build
    official_runner.agent.run_agent = time_aware_run_agent(
        repair_aware_run_agent(official_runner.agent.run_agent),
        workspace_prep=False,
    )

    def build_with_failed_run(*args: Any, **kwargs: Any) -> Any:
        spec = original_build(*args, **kwargs)
        if any(mount.target == "/failed-run" for mount in spec.mounts):
            raise RuntimeError("official container already defines /failed-run")
        if any(mount.target == "/evidence" for mount in spec.mounts):
            raise RuntimeError("official container already defines /evidence")
        failed_mount = official_container.Mount(
            failed_attempt,
            "/failed-run",
            read_only=True,
        )
        evidence_mount = official_container.Mount(
            evidence,
            "/evidence",
            read_only=True,
        )
        history_mount = official_container.Mount(history, "/history", read_only=True)
        return replace(spec, mounts=(*spec.mounts, failed_mount, evidence_mount, history_mount))

    official_runner.build = build_with_failed_run
    return int(official_runner.main())


if __name__ == "__main__":
    raise SystemExit(main())
