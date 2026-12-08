#!/usr/bin/env python3
"""Run an official AI4AI Explore worker with an explicit live-time hook.

The official command is generated with ``--bare``, but that option disables every hook,
including hooks supplied through ``--settings``. This adapter removes ``--bare``, disables
ordinary user/project/local setting sources, and passes one controller-owned settings file
explicitly. The settings and hook live below ``/logs``, outside the candidate workspace and
therefore outside ``method.patch``.
"""

from __future__ import annotations

import base64
import json
import shutil
import shlex
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


# Direct script execution adds scripts/, not the repository, to the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


HOOK_CONTAINER_PATH = "/logs/agent/rsi_remaining_time_hook.py"
STOP_HOOK_CONTAINER_PATH = "/logs/agent/rsi_submission_stop_hook.py"
SETTINGS_CONTAINER_PATH = "/logs/agent/rsi_time_settings.json"


def force_option(name: str, value: str) -> None:
    """Replace one required CLI option without changing the official runner parser."""

    try:
        index = sys.argv.index(name)
    except ValueError as error:
        raise SystemExit(f"required option is missing: {name}") from error
    if index + 1 >= len(sys.argv):
        raise SystemExit(f"required value is missing after {name}")
    sys.argv[index + 1] = value


def cpu_only_container_argv(original_argv: Any) -> Any:
    """Make empty-gpu ContainerSpecs omit Docker's GPU request entirely.

    The official container type always emits ``--gpus`` because every benchmark
    phase needs an accelerator. Method design is different: it only edits files and
    performs CPU import/syntax checks. This wrapper is installed only in this
    adapter process, so training, evaluation and Formal keep the official GPU path.
    """

    def argv(spec: Any, *args: Any, **kwargs: Any) -> list[str]:
        command = list(original_argv(spec, *args, **kwargs))
        if spec.gpu_devices:
            return command
        try:
            gpu_index = command.index("--gpus")
        except ValueError as error:
            raise RuntimeError("official container argv no longer contains --gpus") from error
        del command[gpu_index : gpu_index + 2]
        for index in range(len(command) - 1):
            if command[index] == "--env" and command[index + 1].startswith(
                "CUDA_VISIBLE_DEVICES="
            ):
                del command[index : index + 2]
                break
        else:
            raise RuntimeError(
                "official container argv no longer contains CUDA_VISIBLE_DEVICES"
            )
        return command

    return argv


def cpu_only_occupancy_evidence(
    _devices: tuple[int, ...], *, mode: str, stage: str
) -> dict[str, Any]:
    """Record why the design-only process intentionally skipped GPU probes."""

    return {
        "mode": mode,
        "stage": stage,
        "status": "not_applicable",
        "devices": [],
        "problems": [],
        "reason": "method design container is CPU-only",
    }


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


def require_evidence_context(evidence: Path) -> Path:
    """Validate the directory evidence used for Formal design and Repair."""

    context = evidence / "context.json"
    if not context.is_file():
        raise SystemExit(f"evidence context is incomplete: {evidence}")
    return context


def implementation_input_mounts(inputs: Path) -> tuple[dict[str, Any], list[tuple[Path, str]]]:
    """Expose the plan, capability index, selected parents and failure memory."""
    plan = inputs / "action_plan.json"
    capabilities = inputs / "scientific_capabilities.json"
    if not plan.is_file() or not capabilities.is_file():
        raise SystemExit(f"implementation inputs are incomplete: {inputs}")
    payload = json.loads(plan.read_text())
    context = payload.get("context")
    if not isinstance(context, dict) or not isinstance(context.get("history_host"), str):
        raise SystemExit(f"implementation plan context is incomplete: {plan}")
    from rsi.implementation_inputs import parent_material_mounts
    return context, [(plan, "/action_plan.json"),
                     (capabilities, "/scientific_capabilities.json"),
                     *parent_material_mounts(context)]


def _settings() -> dict[str, Any]:
    time_handler = {
        "type": "command",
        "command": f"python3 {HOOK_CONTAINER_PATH}",
    }
    stop_handler = {
        "type": "command",
        "command": f"python3 {STOP_HOOK_CONTAINER_PATH}",
    }
    return {
        "hooks": {
            "PostToolUse": [{"hooks": [time_handler]}],
            "PostToolUseFailure": [{"hooks": [time_handler]}],
            "Stop": [{"hooks": [stop_handler]}],
        }
    }


def _decode_command(data: bytes, destination: str, mode: str) -> str:
    encoded = base64.b64encode(data).decode("ascii")
    return (
        f"printf %s {shlex.quote(encoded)} | base64 -d > {shlex.quote(destination)}\n"
        f"chmod {mode} {shlex.quote(destination)}"
    )


def _with_explicit_settings(command: str) -> str:
    marker = "--bare "
    if command.count(marker) != 1:
        raise RuntimeError("Claude command does not contain exactly one --bare option")
    return command.replace(
        marker,
        (
            f"--settings {shlex.quote(SETTINGS_CONTAINER_PATH)} "
            "--setting-sources '' --include-hook-events "
        ),
        1,
    )


class TimeAwareAgentSpec:
    """Delegate a Claude spec while explicitly installing the RSI clock hook."""

    def __init__(self, delegate: Any, *, workspace_prep: bool,
                 research_session: dict[str, Any] | None = None) -> None:
        self._delegate = delegate
        self._workspace_prep = workspace_prep
        self._research_session = research_session or {}
        self._workspace_prepared = False
        self.submission_correction = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)

    def environment(self, api_key: str, proxy_url: str) -> dict[str, str]:
        environment = dict(self._delegate.environment(api_key, proxy_url))
        # Claude Code refuses non-interactive bypass mode for uid 0 unless the
        # caller explicitly declares that an outer sandbox is already enforcing
        # the security boundary. Method-design agents run inside the official
        # Docker container with controlled mounts and allowlisted egress.
        environment["IS_SANDBOX"] = "1"
        provider_host = (
            urlsplit(str(getattr(self._delegate, "base_url", ""))).hostname or ""
        ).lower()
        if provider_host != "api.anthropic.com":
            # Anthropic-compatible gateways commonly reject Anthropic's
            # cache_control extension. This omits only that request annotation.
            environment["DISABLE_PROMPT_CACHING"] = "1"
        environment["RSI_AGENT_STOP_CONTRACT"] = (
            "method" if self._workspace_prep else "repair"
        )
        return environment

    def setup_command(self) -> str:
        hook_source = Path(__file__).with_name("remaining_time_hook.py").read_bytes()
        stop_hook_source = Path(__file__).with_name(
            "submission_stop_hook.py"
        ).read_bytes()
        settings = (json.dumps(_settings(), sort_keys=True) + "\n").encode("utf-8")
        commands = [
            self._delegate.setup_command(),
            _decode_command(hook_source, HOOK_CONTAINER_PATH, "500"),
            _decode_command(stop_hook_source, STOP_HOOK_CONTAINER_PATH, "500"),
            _decode_command(settings, SETTINGS_CONTAINER_PATH, "400"),
        ]
        if self._workspace_prep and not self._workspace_prepared:
            commands.append("bash /rsi-prep/workspace-prep.sh")
            self._workspace_prepared = True
        return "\n".join(commands)

    def run_command(self, *args: Any, **kwargs: Any) -> str:
        if self._research_session:
            instruction, model = args[:2]
            output = kwargs.get("output_path", args[2] if len(args) > 2 else "/logs/agent/attempt-001.jsonl")
            command = self._delegate.resume_command(
                self._research_session["session_id"], model, output, instruction,
            )
            if self._research_session.get("fork"):
                child = kwargs.get("session_id", args[3] if len(args) > 3 else None)
                if not child:
                    raise RuntimeError("parallel research branch has no allocated conversation ID")
                command = command.replace(" -p ", f" --fork-session --session-id {shlex.quote(child)} -p ", 1)
            return _with_explicit_settings(command)
        return _with_explicit_settings(self._delegate.run_command(*args, **kwargs))

    def new_session_id(self) -> str:
        if self._research_session and not self._research_session.get("fork"):
            return self._research_session["session_id"]
        return self._delegate.new_session_id()

    def resume_command(self, *args: Any, **kwargs: Any) -> str:
        if self.submission_correction:
            args = (*args[:3], self.submission_correction)
        return _with_explicit_settings(self._delegate.resume_command(*args, **kwargs))


def submission_output_dir(container: str, *, runtime: str) -> Path:
    """Resolve /out from this running container, independent of log layout."""
    result = subprocess.run(
        [*shlex.split(runtime), 'inspect', '--format', '{{json .Mounts}}', container],
        check=True, capture_output=True, text=True, timeout=15,
    )
    matches = [mount for mount in json.loads(result.stdout)
               if mount.get('Destination') == '/out' and mount.get('Source')]
    if len(matches) != 1:
        raise RuntimeError('agent container must have exactly one /out mount')
    return Path(matches[0]['Source'])


def correct_missing_submission(original_run_agent, spec, container, kwargs, *, workspace_prep):
    """One same-session delivery correction; official continuity checks still apply."""
    from scripts.submission_stop_hook import submission_error, proposal_error, repair_materials_error
    from rsi.storage import atomic_json, read_json
    import agent as official_agent

    logs = Path(kwargs['agent_log_dir'])
    runtime = kwargs.get('runtime', official_agent.DEFAULT_RUNTIME)
    out = submission_output_dir(container, runtime=runtime)
    deadline = kwargs.get('deadline_unix')
    marker = logs / 'submission-correction.json'
    state_path = logs / official_agent.AGENT_STATE
    saved = read_json(state_path, {})
    try:
        proposal = read_json(out / 'proposal.json', {})
    except (ValueError, OSError):
        proposal = {}
    # A declared infeasible experiment is an intentional outcome, not missing work.
    if workspace_prep and isinstance(proposal, dict) and proposal.get('infeasible_reason'):
        return None
    error = submission_error(out) or (proposal_error(out) if workspace_prep else repair_materials_error(out))
    attempts = saved.get('attempts') or []
    if (not error or not deadline or time.time() >= deadline or marker.exists()
            or saved.get('status') != 'completed' or not saved.get('session_id') or not attempts):
        return None
    max_attempts = kwargs.get('max_attempts', 0)
    if max_attempts and len(attempts) >= max_attempts:
        return None
    latest = attempts[-1]
    # Reuse the official checkpoint/restore path instead of reopening a workspace.
    fingerprint = official_agent._workspace_fingerprint(container, runtime=runtime)
    if not fingerprint or fingerprint != latest.get('workspace_sha256'):
        return None
    checkpoint = official_agent._checkpoint_workspace(container, len(attempts), runtime=runtime)
    if not checkpoint:
        return None
    latest['workspace_checkpoint'], latest['workspace_checkpoint_sha256'] = checkpoint
    atomic_json(state_path, saved)
    prompt = ('STAGE: SUBMISSION CORRECTION. Required delivery is incomplete: ' + error
              + '. Continue this same workspace and session using tools. Complete only the missing '
              'materials in /out, then run /opt/harness/submit.sh. Do not restart the research '
              'or repeat its analysis. The original deadline remains unchanged.')
    atomic_json(marker, {'session_id': saved['session_id'], 'error': error,
                         'deadline_unix': deadline, 'instruction': prompt})
    spec.submission_correction = prompt
    # Official re-entry restores a snapshot into a fresh workspace. Here the same
    # live workspace already contains it: avoid applying its full patch twice.
    # Both this check and the official post-restore fingerprint must still match.
    restore = official_agent._restore_workspace_checkpoint
    def restore_if_needed(target, path, *, runtime):
        if (target == container and path == checkpoint[0]
                and official_agent._workspace_fingerprint(target, runtime=runtime) == fingerprint):
            return True
        return restore(target, path, runtime=runtime)
    official_agent._restore_workspace_checkpoint = restore_if_needed
    try:
        return int(original_run_agent(spec, container, instruction=prompt, **kwargs))
    finally:
        official_agent._restore_workspace_checkpoint = restore


def checkpoint_completed_workspace(container, kwargs):
    """Persist the final conversation workspace, not an earlier frozen submission."""
    from rsi.storage import atomic_json, read_json
    import agent as official_agent

    logs = Path(kwargs['agent_log_dir'])
    state_path = logs / official_agent.AGENT_STATE
    saved = read_json(state_path, {})
    attempts = saved.get('attempts') or []
    if saved.get('status') != 'completed' or not attempts:
        return
    latest = attempts[-1]
    runtime = kwargs.get('runtime', official_agent.DEFAULT_RUNTIME)
    expected = latest.get('workspace_sha256')
    if not expected or official_agent._workspace_fingerprint(container, runtime=runtime) != expected:
        raise RuntimeError('completed Agent workspace changed before checkpoint capture')
    checkpoint = official_agent._checkpoint_workspace(container, len(attempts), runtime=runtime)
    if not checkpoint:
        raise RuntimeError('could not checkpoint completed Agent workspace')
    if official_agent._workspace_fingerprint(container, runtime=runtime) != expected:
        raise RuntimeError('completed Agent workspace changed during checkpoint capture')
    latest['workspace_checkpoint'], latest['workspace_checkpoint_sha256'] = checkpoint
    latest['workspace_checkpoint_source'] = 'completed_workspace'
    atomic_json(state_path, saved)


def time_aware_run_agent(original_run_agent: Any, *, workspace_prep: bool,
                         research_session: dict[str, Any] | None = None) -> Any:
    """Wrap one official Agent entry point without changing the official package."""

    def run_agent(
        spec: Any,
        container: str,
        *,
        instruction: str,
        **kwargs: Any,
    ) -> int:
        timed_spec = (
            TimeAwareAgentSpec(spec, workspace_prep=workspace_prep, research_session=research_session)
            if spec.name == "claude"
            else spec
        )
        status = int(
            original_run_agent(
                timed_spec,
                container,
                instruction=instruction,
                **kwargs,
            )
        )
        if status == 0 and spec.name == 'claude':
            corrected = correct_missing_submission(original_run_agent, timed_spec, container,
                                                   kwargs, workspace_prep=workspace_prep)
            if corrected is not None:
                status = corrected
            if status == 0:
                checkpoint_completed_workspace(container, kwargs)
        return status

    return run_agent


def main() -> int:
    if "--implementation-inputs" in sys.argv:
        inputs = Path(consume_option("--implementation-inputs")).resolve()
        context, input_mounts = implementation_input_mounts(inputs)
    else:
        # Formal design reads its evidence from a directory mount.
        evidence = Path(consume_option("--evidence-context")).resolve()
        require_evidence_context(evidence)
        context = json.loads((evidence / "context.json").read_text())
        input_mounts = [(evidence, "/evidence")]
    history = Path(context["history_host"])
    research_session = context.get("research_session")
    if research_session:
        logs = Path(sys.argv[sys.argv.index("--logs") + 1])
        home = logs / "agent" / "claude-home"
        if not home.exists():
            shutil.copytree(Path(research_session["home"]), home)
    workspace_prep = Path(consume_option("--workspace-prep-context")).resolve()
    if not (workspace_prep / "workspace-prep.sh").is_file():
        raise SystemExit(f"workspace preparation is incomplete: {workspace_prep}")
    try:
        task_index = sys.argv.index("--task")
        task_dir = Path(sys.argv[task_index + 1]).resolve()
    except (ValueError, IndexError) as error:
        raise SystemExit("required option is missing: --task") from error
    if not task_dir.is_dir():
        raise SystemExit(f"task is not a directory: {task_dir}")

    ai4ai_root = task_dir.parents[1]
    orchestrator_root = ai4ai_root / "orchestrator"
    if not (orchestrator_root / "runner.py").is_file():
        raise SystemExit(f"official runner is missing below {ai4ai_root}")
    sys.path.insert(0, str(orchestrator_root))

    import container as official_container
    import runner as official_runner

    # Agent design does not execute candidate training or evaluation. Do not let
    # two parallel design sessions reserve the task GPU or reject one another.
    # This is deliberately process-local: every later replay still uses the
    # unmodified official runner and its fail-closed GPU checks.
    force_option("--hardware-check", "off")
    official_container.ContainerSpec.argv = cpu_only_container_argv(
        official_container.ContainerSpec.argv
    )
    official_runner.gpu_occupancy_evidence = cpu_only_occupancy_evidence
    official_runner.require_runnable_kernels = lambda *_args, **_kwargs: None

    official_runner.agent.run_agent = time_aware_run_agent(
        official_runner.agent.run_agent,
        workspace_prep=True,
        research_session=research_session,
    )
    original_build = official_runner.build

    def build_with_evidence(*args: Any, **kwargs: Any) -> Any:
        kwargs["gpus"] = ()
        spec = original_build(*args, **kwargs)
        for _, target in input_mounts:
            if any(mount.target == target for mount in spec.mounts):
                raise RuntimeError(f"official container already defines {target}")
        if any(mount.target == "/rsi-prep" for mount in spec.mounts):
            raise RuntimeError("official container already defines /rsi-prep")
        evidence_mounts = tuple(official_container.Mount(source, target, read_only=True)
                                for source, target in input_mounts)
        prep_mount = official_container.Mount(
            workspace_prep,
            "/rsi-prep",
            read_only=True,
        )
        history_mount = official_container.Mount(history, "/history", read_only=True)
        return replace(spec, mounts=(*spec.mounts, *evidence_mounts, prep_mount, history_mount))

    official_runner.build = build_with_evidence
    return int(official_runner.main())


if __name__ == "__main__":
    raise SystemExit(main())
