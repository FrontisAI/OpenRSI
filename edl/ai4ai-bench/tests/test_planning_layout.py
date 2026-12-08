"""All original text survives the role split; stage-scoped system stays additive."""
from types import SimpleNamespace
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from rsi.cc_planning import planning_prompt, run_cc_planning
from rsi.planning_layout import PLANNING_SCOPE, planning_messages
from rsi.stage_views import GLOBAL_FILES, refresh_stage_views
from rsi.storage import atomic_json
from scripts.research_stage_runner import file_delivery_prompt, planning_system_flags


def text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def fixture(tmp_path):
    for name in GLOBAL_FILES:
        text(tmp_path / 'history' / name, '{}')
    runtime = tmp_path / 'nodes/node-001'
    planning = tmp_path / 'planning/draft-001'
    return runtime, planning, {'nodes': [{'node_id': 1, 'status': 'running', 'attempts': [],
                                        'research_session': {'planning_root': str(planning)}}]}

TASKS = ['ddpo_sd15_aesthetic', 'digress_qm9_graph_diffusion',
         'dpo_preference_alignment', 'model_soup_clip_imagenetv2',
         'opd_math_1p5b', 'openunlearning_tofu_npo_llama3p2_1b',
         'owl_wanda_opt6p7b_70pct', 'ultrafeedback_bt_rm_rewardbench']


def initial(task, count=2):
    return {'task': task, 'metric': 'original metric', 'direction': 'lower is better',
            'target_deadline_unix': 900, 'hard_deadline_unix': 1800,
            'total_remaining_seconds': 9000, 'gpu': '0', 'timing': {'original': 42},
            'task_description': 'Original task scientific goal.',
            'artifact_evaluation_contract': 'Original artifact and data boundary.',
            'portfolio_request': {'min_plan_count': 1, 'max_plan_count': count}}


@pytest.mark.parametrize('task', TASKS)
@pytest.mark.parametrize('joint,count', [(False, 2), (True, 2), (True, 3)])
def test_every_original_character_survives_for_all_tasks(task, joint, count):
    original = planning_prompt(initial(task, count), joint_drafts=joint)
    system, user = planning_messages(original)
    assert user.removeprefix('OEC INITIAL MESSAGE\n') + system.removeprefix(PLANNING_SCOPE) == original
    assert 'governs RESEARCH PLANNING' in system
    assert 'Each subsequent stage follows its own stage instruction.' in system
    assert 'Target deadline' in user and 'Original task scientific goal.' in user
    assert 'Read /history/meta.json' in user
    assert 'Progressively open /history/nodes/' in system
    assert 'Write JSON' in system and '/submission/action_plans.json' in system


def test_append_system_never_replaces_cc_or_leaks_into_review(tmp_path):
    path = text(tmp_path / 'system.md', 'phase-scoped OEC policy')
    assert planning_system_flags('planning', path) == ['--append-system-prompt', path.read_text()]
    assert planning_system_flags('review', None) == []
    with pytest.raises(ValueError, match='only valid'):
        planning_system_flags('review', path)


def test_system_and_initial_views_match_injected_materials(tmp_path):
    _, planning, state = fixture(tmp_path)
    system, user = planning_messages(planning_prompt(initial(TASKS[0]), joint_drafts=False))
    text(planning / 'system-instruction.md', system)
    text(planning / 'prompt-001.md', user)
    refresh_stage_views(tmp_path, state)
    assert (tmp_path / 'node-001/planning/system-instruction.md').read_text() == system
    assert (tmp_path / 'node-001/planning/prompt.md').read_text() == user


def test_controller_correction_keeps_system_file_and_same_session(tmp_path, monkeypatch):
    import rsi.cc_planning as module

    init = initial(TASKS[0])
    class FakeToolbox:
        def __init__(self, history, memory, *args, **kwargs): self.memory = memory
        def reserve(self, proposals):
            if proposals == ['invalid']: raise ValueError('repair delivery field only')
            self.memory['reservation'] = proposals
            return {'accepted': True}

    calls = []
    def runner(command, **kwargs):
        system_path = command[command.index('--planning-system') + 1]
        prompt_path = command[command.index('--instruction') + 1]
        calls.append((command, system_path, prompt_path))
        output = tmp_path / 'cc-session'
        output.mkdir(exist_ok=True)
        atomic_json(output / 'result.json', {'proposals': ['invalid' if len(calls) == 1 else 'valid']})
        atomic_json(output / 'session-state.json', {'session_id': 'same-session'})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module, 'publish_history', lambda *a: None)
    monkeypatch.setattr(module, 'Toolbox', FakeToolbox)
    monkeypatch.setattr(module.subprocess, 'run', runner)
    controller = SimpleNamespace(_planning_state={}, ai4ai_root=tmp_path, run_root=tmp_path,
                                 image='image', model='model', effort='max', docker_runtime='docker')
    result = run_cc_planning(controller=controller, root=tmp_path, session={}, history={},
                             initial=init, source=None, ancestor=None, deadline=time.time()+60,
                             checkpoint=lambda t: None)
    assert result == ['valid'] and len(calls) == 2
    assert calls[0][1] == calls[1][1]
    assert (tmp_path / 'prompt-001.md').read_text().startswith('OEC INITIAL MESSAGE')
    assert 'correction' in (tmp_path / 'prompt-002.md').read_text()
    assert json.loads((tmp_path / 'cc-session/session-state.json').read_text())['session_id'] == 'same-session'


@pytest.mark.parametrize("draft", [False, True])
def test_offline_export_matches_injected_planning_messages(tmp_path, draft):
    state = initial(TASKS[0])
    path = tmp_path / "input.json"
    atomic_json(path, state)
    output = tmp_path / "prompts"
    script = Path(__file__).resolve().parents[1] / "scripts/render_paper_prompts.py"
    command = [sys.executable, str(script), "--initial", str(path), "--output", str(output)]
    subprocess.run(command + (["--draft"] if draft else []), cwd=tmp_path, check=True)
    system, message = planning_messages(planning_prompt(state, joint_drafts=draft))
    assert {p.name: p.read_text() for p in output.iterdir()} == {
        "system-instruction.md": system,
        "prompt-001.md": file_delivery_prompt(message, "/submission/action_plans.json"),
    }
