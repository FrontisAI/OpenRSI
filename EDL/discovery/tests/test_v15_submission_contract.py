"""Submission safety is generated-code guidance, never hidden-score selection."""

import importlib.util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "v15_submission_task", REPO_ROOT / "third_party/aira-evo/examples/mle_bench/base_task.py",
)
base_task = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(base_task)


def task_with_contract(enabled=False):
    return base_task.SandboxMLEBenchTask({
        "data_dir": "/tmp/mlebench/validation/sample-task", "submit_dir": "test",
        "higher_is_better": True, "public_user_prompt": "Write submission.csv.",
        "submission_contract_guidance": enabled,
    })


def test_contract_guidance_is_opt_in_and_preserves_existing_task_prompt():
    task = task_with_contract()
    _, info = task.prepare()
    assert info["public_user_prompt"] == "Write submission.csv."


def test_enabled_contract_covers_visible_labels_before_expensive_training():
    _, info = task_with_contract(True).prepare()
    prompt = info["public_user_prompt"]
    assert prompt.startswith("Write submission.csv.")
    assert "visible labeled training data" in prompt
    assert "evaluation labels must be a subset of the fit labels" in prompt
    assert "rare classes" in prompt
    assert "classes_" in prompt
    assert "before expensive feature extraction or model training" in prompt
    assert "Do not use hidden labels or hidden evaluation scores" in prompt
    assert "Do not silently discard validation rows/classes" in prompt


def test_contract_prepare_is_idempotent_and_does_not_rewrite_submission_code():
    task = task_with_contract(True)
    _, first = task.prepare()
    _, second = task.prepare()
    assert first == second
    code = "model.fit(X_train, y_train)\n"
    assert task.build_submit_code(code) == code
    assert task.public_user_prompt == "Write submission.csv."
