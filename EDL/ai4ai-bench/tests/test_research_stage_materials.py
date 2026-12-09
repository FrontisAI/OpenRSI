"""Review scope is self-contained; planning still sees the global library."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import subprocess

import pytest

from scripts import research_stage_runner as runner
from scripts.research_stage_hook import check_tool
from rsi.history_library import scientific_review_prompt


def test_stage_specific_materials_and_read_permissions(tmp_path):
    history, evidence = tmp_path / "history", tmp_path / "evidence"
    (evidence / "source").mkdir(parents=True)
    roots, mounts = runner.stage_materials("planning", history, None)
    assert roots == ["/history"] and mounts == [(history, "/history", True)]
    roots, mounts = runner.stage_materials("review", history, evidence)
    assert roots == ["/review-evidence", "/workspace"]
    assert mounts == [(evidence, "/review-evidence", True),
                      (evidence / "source", "/workspace", True)]
    assert check_tool({"tool_name": "Read", "tool_input": {"file_path": "/history/meta.json"}}, roots)
    assert check_tool({"tool_name": "Read", "tool_input": {
        "file_path": "/review-evidence/references/families.json"}}, roots) is None
    assert "global history is not mounted" in scientific_review_prompt("task", 1, 1000)
    with pytest.raises(ValueError, match="review requires"):
        runner.stage_materials("review", history, None)


@pytest.mark.parametrize("stage", ["planning", "review"])
@pytest.mark.parametrize("exit_mode", ["normal", "nonzero", "timeout", "corrected"])
def test_actual_runner_uses_same_scope_in_docker_and_hook(tmp_path, monkeypatch, stage, exit_mode):
    # No actual credential, API request, model, network or Docker call in this test.
    monkeypatch.setattr(sys, "path", list(sys.path))
    evidence = tmp_path / "evidence"
    (evidence / "source").mkdir(parents=True)
    instruction = tmp_path / "prompt.md"
    instruction.write_text("read only")
    output = tmp_path / "output"
    spec = SimpleNamespace(api_key=lambda: "test-only", outbound_targets=lambda: [],
                           environment=lambda *_: {}, binary=Path("/test/cc"),
                           container_binary="/cc", setup_command=lambda: "true")
    monkeypatch.setitem(sys.modules, "agent", SimpleNamespace(resolve=lambda *_: spec))
    # dataclasses.replace normally updates the official AgentSpec.
    monkeypatch.setattr(runner, "replace", lambda value, **kwargs: value)
    proxy = SimpleNamespace(start=lambda: "test-only", stop=lambda: None)
    monkeypatch.setitem(sys.modules, "egress", SimpleNamespace(
        create_network=lambda *_a, **_k: "test-only", EgressProxy=lambda **_: proxy,
        remove_network=lambda *_a, **_k: None))
    commands = []
    deliveries = []
    def run(command, **kwargs):
        commands.append(command)
        if 'exec' in command and '-p' in command:
            payload = ({'proposals': [{'operation': 'draft', 'primary_node': 0}]}
                       if stage == 'planning' else {'evaluation_id': 'eval-fixture',
                       'method': {'family': 'test', 'summary': 'Fixture mechanism.'}})
            filename = 'action_plans.json' if stage == 'planning' else 'report.json'
            path = output / 'submission' / stage / filename
            if exit_mode == 'corrected' and deliveries:
                assert path.read_text() == '{incomplete'
                assert '--resume' in command
                assert command[command.index('--resume') + 1] == deliveries[0]
            session_flag = '--resume' if '--resume' in command else '--session-id'
            deliveries.append(command[command.index(session_flag) + 1])
            path.write_text('{incomplete' if exit_mode == 'corrected' and len(deliveries) == 1
                            else json.dumps(payload))
            if exit_mode == 'timeout':
                raise subprocess.TimeoutExpired(command, 60)
            if exit_mode == 'nonzero':
                return SimpleNamespace(returncode=7, stderr=b'')
        return SimpleNamespace(returncode=0, stderr=b"")
    monkeypatch.setattr(runner.subprocess, "run", run)
    (evidence / "evaluation-binding.json").write_text(json.dumps({"evaluation_id": "eval-fixture"}))
    monkeypatch.setattr(runner, "session_metrics", lambda _: {})
    args = ["runner", "--stage", stage, "--ai4ai-root", str(tmp_path),
            "--history", str(tmp_path / "history"), "--output", str(output),
            "--instruction", str(instruction), "--image", "test-image", "--model", "test-model",
            "--deadline-unix", str(time.time() + 60)]
    if stage == "review":
        args += ["--evidence", str(evidence)]
    monkeypatch.setattr(sys, "argv", args)
    assert runner.main() == 0
    timing = json.loads((output / 'timing.json').read_text())
    assert timing['exit_code'] == {'nonzero': 7, 'timeout': 124}.get(exit_mode, 0)
    assert timing['timed_out'] == (exit_mode == 'timeout')
    assert len(deliveries) == (2 if exit_mode == 'corrected' else 1)
    assert (output / 'result.json').is_file()
    if exit_mode == 'timeout':
        assert any('kill' in command for command in commands)
    command = next(command for command in commands if "--detach" in command)
    mounts = [command[i + 1] for i, arg in enumerate(command) if arg == "--mount"]
    control = json.loads((output / "control/stage.json").read_text())
    assert any('dst=/submission' in mount and not mount.endswith(',readonly') for mount in mounts)
    assert control['submission'] == ('/submission/action_plans.json' if stage == 'planning'
                                     else '/submission/report.json')
    assert 'Stop' in json.loads((output / 'control/settings.json').read_text())['hooks']
    if stage == "review":
        assert all("dst=/history" not in mount for mount in mounts)
        assert control["roots"] == ["/review-evidence", "/workspace"]
        assert f"type=bind,src={evidence},dst=/review-evidence,readonly" in mounts
    else:
        assert any("dst=/history,readonly" in mount for mount in mounts)
        assert control["roots"] == ["/history"]
