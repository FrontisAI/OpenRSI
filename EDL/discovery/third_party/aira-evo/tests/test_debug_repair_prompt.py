"""Exercise real debug_op input construction without calling a model."""

from types import SimpleNamespace
from pathlib import Path

from omegaconf import OmegaConf
import pytest

from dojo.core.solvers.operators.debug import debug_op
from dojo.core.solvers.llm_helpers.prompt_template import JinjaPrompt
from dojo.config_dataclasses.solver.evo import EvolutionarySolverConfig


def rendered_debug_input(*, gate=None, repair=None, status="code_execution_error", error="NameError: missing label", real_dataclass=False, feedback=None):
    config_values = {
        "available_packages": [], "execution_timeout": 7200, "step_limit": 100,
        "operators": {},
        "data_preview": False, "experience": {"enabled": False},
        "debug_gate": gate or {}, "repair_prompt": repair or {},
    }
    cfg = EvolutionarySolverConfig(**config_values) if real_dataclass else OmegaConf.create(config_values)
    node = SimpleNamespace(
        code="fit()", term_out=[error],
        metric=SimpleNamespace(info={"status": status, "status_code": 200, "clear_run_log": error}),
    )
    return debug_op(
        lambda *, query_data: query_data, cfg, None, {}, "test task",
        SimpleNamespace(nodes=[]), node, 2, 10000,
        repair_feedback=feedback,
    )


def test_shadow_gate_alone_does_not_change_real_debug_input():
    baseline = rendered_debug_input()
    shadow = rendered_debug_input(gate={"enabled": True, "mode": "shadow"})
    assert shadow == baseline


def test_repair_prompt_is_enabled_without_debug_gate():
    data = rendered_debug_input(repair={"enabled": True})
    assert "Make the smallest contract-preserving fix; do not optimize after the fix." in data["memory_guidance"]
    assert "V15 minimal repair policy" in data["memory_guidance"]


def test_network_timeout_gets_network_repair_not_compute_reduction():
    data = rendered_debug_input(
        repair={"enabled": True},
        error="requests.exceptions.ReadTimeout: download weights timed out",
    )
    guidance = data["memory_guidance"]
    assert "network_error" in guidance
    assert "not evidence that training needs less compute" in guidance
    assert "must explicitly reduce compute" not in guidance


def test_training_timeout_and_oom_require_resource_reduction():
    for status, error in [
        ("timeout", "Training execution timed out after 7200 seconds"),
        ("code_execution_error", "torch.OutOfMemoryError: CUDA out of memory"),
    ]:
        data = rendered_debug_input(repair={"enabled": True}, status=status, error=error)
        assert "must explicitly reduce compute or memory" in data["memory_guidance"]


def test_code_error_with_heartbeat_is_not_told_to_reduce_compute():
    data = rendered_debug_input(
        repair={"enabled": True},
        error="[HB] This is Heart Beat to avoid no_change_timeout bug of AIO Sandbox.[HB]\nNameError: missing label",
    )
    assert "name_error" in data["memory_guidance"]
    assert "must explicitly reduce compute" not in data["memory_guidance"]


def rendered_final_prompt(template_name, **kwargs):
    prompt_dir = Path(__file__).resolve().parents[1] / "src/dojo/configs/solver/operators/mlebench/aira_operators"
    config = OmegaConf.load(prompt_dir / template_name)["debug"]
    data = rendered_debug_input(**kwargs)
    return "\n".join(
        JinjaPrompt(config[key]).format(**data)
        for key in ("system_message_prompt_template", "init_user_message_prompt_template")
    )


@pytest.mark.parametrize("template_name", ["debug.yaml", "debug_experience.yaml"])
def test_final_render_without_repair_has_no_static_v14_repair_policy(template_name):
    prompt = rendered_final_prompt(template_name, gate={"enabled": True, "mode": "shadow"})
    assert "smallest contract-preserving fix" not in prompt
    assert "Do not add an optimization after the fix" not in prompt
    assert "Do not switch algorithm families" not in prompt
    assert "reduce compute first" not in prompt
    assert "explicitly reduce compute before rerunning" not in prompt


@pytest.mark.parametrize("template_name", ["debug.yaml", "debug_experience.yaml"])
def test_final_render_injects_repair_even_without_available_memory(template_name):
    prompt = rendered_final_prompt(template_name, repair={"enabled": True})
    assert "V15 minimal repair policy" in prompt
    assert "Make the smallest contract-preserving fix; do not optimize after the fix." in prompt


@pytest.mark.parametrize("template_name", ["debug.yaml", "debug_experience.yaml"])
def test_final_render_network_error_is_never_forced_to_reduce_compute(template_name):
    prompt = rendered_final_prompt(
        template_name, repair={"enabled": True},
        error="requests.exceptions.ReadTimeout: download weights timed out",
    )
    assert "network_error" in prompt
    assert "not evidence that training needs less compute" in prompt
    assert "must explicitly reduce compute" not in prompt
    assert "reduce compute first" not in prompt
    assert "explicitly reduce compute before rerunning" not in prompt


@pytest.mark.parametrize("template_name", ["debug.yaml", "debug_experience.yaml"])
def test_final_render_confirmed_training_timeout_gets_resource_guidance(template_name):
    prompt = rendered_final_prompt(
        template_name, repair={"enabled": True}, status="timeout",
        error="Training execution timed out after 7200 seconds",
    )
    assert "must explicitly reduce compute or memory" in prompt


@pytest.mark.parametrize("template_name", ["debug.yaml", "debug_experience.yaml"])
@pytest.mark.parametrize(
    ("status", "error", "expected_guidance"),
    [
        ("code_execution_error", "NameError: missing label", "Terminal failure classification: name_error."),
        ("code_execution_error", "requests.exceptions.ReadTimeout: download weights timed out", "not evidence that training needs less compute"),
        ("timeout", "Training execution timed out after 7200 seconds", "must explicitly reduce compute or memory"),
    ],
)
def test_formal_solver_dataclass_injects_policy_into_final_prompt(template_name, status, error, expected_guidance):
    prompt = rendered_final_prompt(
        template_name, real_dataclass=True, repair={"enabled": True},
        gate={"enabled": True, "mode": "shadow"}, status=status, error=error,
    )
    assert "V15 minimal repair policy" in prompt
    assert expected_guidance in prompt
    if status == "code_execution_error":
        assert "must explicitly reduce compute" not in prompt


def test_formal_dataclass_repair_disabled_matches_dictconfig_even_with_shadow_gate():
    kwargs = {"repair": {"enabled": False}, "gate": {"enabled": True, "mode": "shadow"}}
    assert rendered_debug_input(real_dataclass=True, **kwargs) == rendered_debug_input(**kwargs)


def test_formal_dataclass_policy_matches_dictconfig_input_exactly():
    kwargs = {"repair": {"enabled": True}, "gate": {"enabled": True, "mode": "shadow"}}
    assert rendered_debug_input(real_dataclass=True, **kwargs) == rendered_debug_input(**kwargs)


@pytest.mark.parametrize("template_name", ["debug.yaml", "debug_experience.yaml"])
def test_actual_dataclass_feedback_and_contract_policy_reach_final_prompt(template_name):
    prompt = rendered_final_prompt(
        template_name, real_dataclass=True,
        repair={"enabled": True, "contract_check": True},
        feedback="V15 repair preflight feedback: preserve learning_rate.",
    )
    assert "V15 repair preflight feedback: preserve learning_rate." in prompt
    assert "similarly named functions may have different signatures" in prompt
    assert "do not silently reduce folds or change the split" in prompt
