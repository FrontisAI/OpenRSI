from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rsi.overlay import (
    CONTRACT_PATH,
    METHOD_API_PATH,
    METHOD_CANDIDATE_DIRECTORY,
    METHOD_PATH,
    OVERLAY_VERSION,
    OPD_SITECUSTOMIZE_PATH,
    RUNTIME_DIRECTORY,
    TASK_RUNTIME_CONTRACTS,
    TOFU_RUNTIME_HOOK_PATH,
    TOFU_SITECUSTOMIZE_PATH,
    build_runtime_overlay,
    candidate_entry_paths,
    compatibility_edits,
    compatibility_run_sh,
    adapt_owl_candidate_source,
    load_runtime_overlay,
    method_api_source,
    method_source,
    opd_sitecustomize_source,
    runtime_block,
    runtime_contract,
    task_protected_paths,
    tofu_sitecustomize_source,
    verify_composite_patch,
)
from rsi.runtime_src.api import ExecutionPlan, ProtocolError, TaskContext
from rsi.runtime_src.artifacts import publish_official_checkpoint
from rsi.runtime_src.protocol import publish_official_metadata
from rsi.runtime_src.executor import (
    authoritative_progress,
    controller_environment,
    validate_plan,
)


TASK = "dpo_preference_alignment"


def test_candidate_entry_paths_are_derived_from_fixed_routes() -> None:
    assert candidate_entry_paths("owl_wanda_opt6p7b_70pct") == (
        "rsi_method/candidate_solution/recipe.py",
        "rsi_method/candidate_solution/algorithm.py",
    )
    assert candidate_entry_paths("ddpo_sd15_aesthetic") == (
        "rsi_method/candidate_solution/recipe.py",
        "rsi_method/candidate_solution/training_config.py",
        "rsi_method/candidate_solution/algorithm.py",
    )
    assert candidate_entry_paths("model_soup_clip_imagenetv2") == (
        "rsi_method/candidate_solution/recipe.py",
        "rsi_method/candidate_solution/algorithm.py",
    )
    assert candidate_entry_paths("digress_qm9_graph_diffusion") == (
        "rsi_method/candidate_solution/recipe.py",
        "rsi_method/candidate_solution/algorithm.py",
    )
    assert candidate_entry_paths("ultrafeedback_bt_rm_rewardbench") == (
        "rsi_method/candidate_solution/recipe.py",
        "rsi_method/candidate_solution/algorithm.py",
    )
    assert candidate_entry_paths("dpo_preference_alignment") == (
        "rsi_method/candidate_solution/recipe.py",
        "rsi_method/candidate_solution/algorithm.py",
    )
    assert candidate_entry_paths("opd_math_1p5b") == (
        "rsi_method/candidate_solution/recipe.py",
        "rsi_method/candidate_solution/algorithm.py",
    )
    assert candidate_entry_paths("openunlearning_tofu_npo_llama3p2_1b") == (
        "rsi_method/candidate_solution/recipe.py",
        "rsi_method/candidate_solution/algorithm.py",
    )


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=False, capture_output=True, text=True
    )


def commit(repo: Path, message: str) -> None:
    git(repo, "add", "-A")
    result = git(
        repo,
        "-c", "user.name=Test",
        "-c", "user.email=test@localhost",
        "commit", "-q", "-m", message,
    )
    assert result.returncode == 0, result.stderr


def make_task(tmp_path: Path, *, finite: bool = False, early: bool = False) -> Path:
    task = tmp_path / "task"
    solution = task / "solution"
    solution.mkdir(parents=True)
    script = '''#!/usr/bin/env python3
import json, os, time
from pathlib import Path

root = Path(os.environ["OUTPUT_DIR"])
root.mkdir(parents=True, exist_ok=True)
count_file = root / "process-start-count.txt"
count = int(count_file.read_text() or "0") + 1 if count_file.exists() else 1
count_file.write_text(str(count))
if os.environ.get("FAKE_EARLY") != "1" and os.environ.get("FAKE_FINITE") != "1":
    wall = float(os.environ["MAX_WALL_TIME_SECONDS"])
    reserve = float(os.environ["DEADLINE_RESERVE_SECONDS"])
    time.sleep(max(0.0, wall - reserve))
artifact = root / "checkpoint"
artifact.mkdir()
(artifact / "adapter_config.json").write_text("{}")
(artifact / "adapter_model.safetensors").write_bytes(b"weights")
(root / "train_summary.json").write_text(json.dumps({"steps_completed": 7}))
(root / "internal.log").write_text("native trainer diagnostic\\n")
'''
    (solution / "fake_train.py").write_text(script, encoding="utf-8")
    (solution / "train.py").write_text(script, encoding="utf-8")
    (solution / "run.sh").write_text(
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        "AI4AI_LOCK_ROOT=${AI4AI_LOCK_ROOT:-/out}\n"
        "if [[ \"${AI4AI_OUTPUT_LOCK_HELD:-0}\" != \"1\" ]]; then\n"
        "  export AI4AI_LOCK_ROOT\n"
        "  exec python3 /workspace/runtime_guard.py \"${AI4AI_LOCK_ROOT}\" \\\n"
        "    bash \"$(readlink -f \"${BASH_SOURCE[0]}\")\" \"$@\"\n"
        "fi\n"
        "python3 /workspace/train.py \"$@\"\n",
        encoding="utf-8",
    )
    (solution / "runtime_guard.py").write_text(
        "import os, sys\n"
        "os.environ['AI4AI_OUTPUT_LOCK_HELD'] = '1'\n"
        "os.execvp(sys.argv[2], sys.argv[2:])\n",
        encoding="utf-8",
    )
    git(solution, "init", "-q")
    commit(solution, "pristine")
    return task


def apply(repo: Path, patch: Path) -> None:
    result = git(repo, "apply", str(patch))
    assert result.returncode == 0, result.stderr


def module_command(task: str, *extra: str) -> list[str]:
    return [sys.executable, "-m", f"{RUNTIME_DIRECTORY}.protocol", "--task", task, *extra]


def test_overlay_is_importable_and_exposes_one_process_api(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    overlay = build_runtime_overlay(task, TASK, tmp_path / "overlay")
    apply(task / "solution", overlay.path)
    assert runtime_block(TASK) in (task / "solution" / "run.sh").read_text()
    env = os.environ | {"PYTHONPATH": str(task / "solution")}
    result = subprocess.run(
        module_command(TASK, "--self-test"), cwd=task / "solution", env=env,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["version"] == OVERLAY_VERSION
    assert "ExecutionPlan" in method_api_source()
    assert "run_one_unit" not in method_api_source()
    assert "ShippedMethod" not in method_api_source()
    assert "command=(\"bash\", \"/workspace/rsi_method/_adapter/run.sh\")" in method_source(TASK)


def test_self_test_rejects_controller_owned_schedule_variable(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    overlay = build_runtime_overlay(task, TASK, tmp_path / "overlay")
    apply(task / "solution", overlay.path)
    plan = task / "solution" / METHOD_CANDIDATE_DIRECTORY / "recipe.py"
    plan.write_text(
        plan.read_text().replace(
            "return dict(BASELINE_ENVIRONMENT)",
            "return {**BASELINE_ENVIRONMENT, 'MAX_STEPS': '1'}",
        )
    )
    env = os.environ | {"PYTHONPATH": str(task / "solution")}
    result = subprocess.run(
        module_command(TASK, "--self-test"), cwd=task / "solution", env=env,
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "controller-owned environment MAX_STEPS" in result.stderr


def test_opd_teacher_temperature_is_the_final_hydra_override() -> None:
    source = 'prefix\n  "${EXTRA[@]}" \\\n  "$@" &\n'
    adapted = compatibility_run_sh(source, "opd_math_1p5b")
    pin = "distillation.teacher_models.teacher_model.inference.temperature=1.0"
    assert pin in adapted
    assert adapted.index('"$@"') < adapted.index(pin)
    assert compatibility_run_sh(source, TASK) == source


def test_task_modes_are_explicit_and_complete() -> None:
    fixed = {
        "ddpo_sd15_aesthetic", "digress_qm9_graph_diffusion",
        "dpo_preference_alignment", "opd_math_1p5b",
        "openunlearning_tofu_npo_llama3p2_1b",
        "ultrafeedback_bt_rm_rewardbench",
    }
    finite = {"model_soup_clip_imagenetv2", "owl_wanda_opt6p7b_70pct"}
    assert {
        task for task, value in TASK_RUNTIME_CONTRACTS.items()
        if value["execution_mode"] == "fixed_time_training"
    } == fixed
    assert {
        task for task, value in TASK_RUNTIME_CONTRACTS.items()
        if value["execution_mode"] == "finite_construction"
    } == finite
    assert TASK_RUNTIME_CONTRACTS["digress_qm9_graph_diffusion"]["schedule_caps"] == {
        "MAX_EPOCHS": {"headroom": 4.0, "minimum": 1000}
    }
    assert TASK_RUNTIME_CONTRACTS[
        "digress_qm9_graph_diffusion"
    ]["native_wall_clock_overhead_seconds"] == 300
    assert TASK_RUNTIME_CONTRACTS[
        "openunlearning_tofu_npo_llama3p2_1b"
    ]["schedule_caps"]["MAX_STEPS"] == {"headroom": 6.0, "minimum": 256}


def test_ultrafeedback_compatibility_edit_makes_dataset_map_single_process(
    tmp_path: Path,
) -> None:
    solution = tmp_path / "solution"
    solution.mkdir()
    source = (
        "dataset = dataset.map(\n"
        "        tokenize,\n"
        "        num_proc=min(8, max(1, os.cpu_count() or 1)),\n"
        ")\n"
    )
    (solution / "train.py").write_text(source)
    edits = compatibility_edits(solution, "ultrafeedback_bt_rm_rewardbench")
    before, after = edits["train.py"]
    assert before == source
    assert 'num_proc=(None if int(os.environ.get("RSI_DATASET_NUM_PROC", "1")) <= 1' in after
    assert "num_proc=min(8" not in after
    assert compatibility_edits(solution, "dpo_preference_alignment") == {}


def test_tofu_compatibility_edit_accepts_accelerate_planned_sigterm(tmp_path: Path) -> None:
    solution = tmp_path / "solution"
    solution.mkdir()
    source = (
        "    expected_wall_exit = wall_clock_stop and returncode in "
        "{-signal.SIGTERM, -signal.SIGKILL, 143}\n"
    )
    (solution / "train.py").write_text(source)
    before, after = compatibility_edits(
        solution, "openunlearning_tofu_npo_llama3p2_1b"
    )["train.py"]
    assert before == source
    assert "wall_clock_stop and returncode in {0, 1," in after
    assert compatibility_edits(solution, "dpo_preference_alignment") == {}


def test_owl_compatibility_edit_honors_candidate_entry(tmp_path: Path) -> None:
    solution = tmp_path / "solution"
    solution.mkdir()
    source = (
        "import os\nfrom pathlib import Path\nimport sys\n"
        "def prune():\n"
        "    command = [\n"
        "        sys.executable,\n"
        "        str(Path(__file__).with_name(\"owl_opt.py\")),\n"
        "    ]\n"
        "    resolved = {\n"
        "        \"task_id\": \"owl_wanda_opt6p7b_70pct\",\n"
        "    }\n"
    )
    (solution / "prune.py").write_text(source)
    before, after = compatibility_edits(
        solution, "owl_wanda_opt6p7b_70pct"
    )["prune.py"]
    assert before == source
    assert 'os.environ.get("OWL_OPT_ENTRY"' in after
    assert 'raise FileNotFoundError(f"resolved OWL entry is missing: {owl_entry}")' in after
    assert 'str(Path(__file__).with_name("owl_opt.py")),' not in after


def test_owl_candidate_has_one_active_baseline_equivalent_entry() -> None:
    source = '''from __future__ import annotations

def _prune_wanda_opt(args, model, tokenizer, device, prune_n=0, prune_m=0):
    raise AssertionError("dead uniform-Wanda implementation")

def main() -> None:
    import main as upstream_main
    upstream_main.prune_wanda = _prune_wanda_opt
    upstream_main.main()
'''
    adapted = adapt_owl_candidate_source(source)
    assert "def _prune_wanda_opt(" not in adapted
    assert "def _candidate_prune_wanda_outlier(" in adapted
    assert "from lib.prune_all import prune_wanda_outlier" in adapted
    assert (
        "upstream_main.prune_wanda_outlier = _candidate_prune_wanda_outlier"
        in adapted
    )
    assert "upstream_main.prune_wanda =" not in adapted


def test_owl_runtime_fixes_active_method_selection(tmp_path: Path) -> None:
    contract = TASK_RUNTIME_CONTRACTS["owl_wanda_opt6p7b_70pct"]
    assert contract.get("native_environment", {}) == {}
    assert contract["fixed_environment"] == {"PRUNE_METHOD": "wanda_owl"}
    deadline = type(
        "Deadline",
        (),
        {
            "started_unix": 1000.0,
            "optimization_unix": 1600.0,
            "checkpoint_unix": 1660.0,
        },
    )()
    context = type(
        "Context",
        (),
        {
            "deadline": deadline,
            "seed": 42,
            "contract": contract,
            "execution_mode": "finite_construction",
        },
    )()
    environment = controller_environment(context, tmp_path)
    assert environment["PRUNE_METHOD"] == "wanda_owl"

    method = type(
        "Method",
        (),
        {
            "execution_mode": "finite_construction",
            "execution_plan": lambda self: ExecutionPlan(
                ("bash", "/workspace/run.sh"), {"PRUNE_METHOD": "wanda"}
            ),
        },
    )()
    with pytest.raises(ProtocolError, match="controller-owned environment PRUNE_METHOD"):
        validate_plan(method, context)


def test_tasks_without_compatibility_edits_need_no_source_files(tmp_path: Path) -> None:
    solution = tmp_path / "solution"
    solution.mkdir()
    assert compatibility_edits(solution, "model_soup_clip_imagenetv2") == {}


def test_progress_may_come_from_native_checkpoint_parent(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "checkpoint-32" / "model.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    progress, source = authoritative_progress(
        tmp_path,
        {
            "execution_mode": "fixed_time_training",
            "summary_fields": ["epoch"],
            "artifact_globs": ["checkpoints/checkpoint-*/model.ckpt"],
        },
    )
    assert progress == 32
    assert source == str(checkpoint)


def test_declared_epoch_summary_is_not_compared_with_global_step_filename(
    tmp_path: Path,
) -> None:
    (tmp_path / "train_summary.json").write_text(
        json.dumps({"epoch": 59, "global_step": 11131})
    )
    periodic = tmp_path / "work" / "periodic-epoch=49-step=9550.ckpt"
    periodic.parent.mkdir(parents=True)
    periodic.write_bytes(b"checkpoint")
    progress, source = authoritative_progress(
        tmp_path,
        {
            "execution_mode": "fixed_time_training",
            "summary_fields": ["epoch"],
            "artifact_globs": ["work/**/*.ckpt"],
        },
    )
    assert progress == 59
    assert source == f"{tmp_path / 'train_summary.json'}:epoch"


def test_digress_accepts_only_epoch_normalized_artifacts() -> None:
    assert TASK_RUNTIME_CONTRACTS["digress_qm9_graph_diffusion"]["artifact_globs"] == [
        "checkpoints/checkpoint-*/model.ckpt"
    ]


def test_native_shutdown_overhead_extends_only_child_wall_clock(tmp_path: Path) -> None:
    deadline = type(
        "Deadline",
        (),
        {
            "started_unix": 1000.0,
            "optimization_unix": 2380.0,
            "checkpoint_unix": 2500.0,
        },
    )()
    context = type(
        "Context",
        (),
        {
            "deadline": deadline,
            "seed": 42,
            "contract": {
                "schedule_caps": {},
                "native_environment": {},
                "native_wall_clock_overhead_seconds": 300,
            },
        },
    )()
    environment = controller_environment(context, tmp_path)
    assert environment["MAX_WALL_TIME_SECONDS"] == "1770"
    assert environment["DEADLINE_RESERVE_SECONDS"] == "90"


def test_opd_runtime_contract_keeps_ray_ipc_off_output_mount(tmp_path: Path) -> None:
    contract = TASK_RUNTIME_CONTRACTS["opd_math_1p5b"]
    native = contract["native_environment"]
    assert native["TMPDIR"] == "/dev/shm/opd-rsi/tmp"
    assert native["RAY_TMPDIR"] == "/dev/shm/opd-rsi/ray"
    assert native["RAY_object_store_memory"] == "4000000000"
    assert contract["fixed_environment"]["VLLM_RPC_BASE_PATH"] == (
        "/dev/shm/opd-rsi/vllm-rpc"
    )
    assert contract["local_runtime_directories"] == [
        "/dev/shm/opd-rsi/tmp",
        "/dev/shm/opd-rsi/ray",
        "/dev/shm/opd-rsi/vllm-rpc",
    ]
    assert contract["publication_guard_seconds"] == 30
    assert contract["opd_ray_worker_probe"] is True
    assert contract["python_import_roots"] == ["/workspace/verl"]
    assert OPD_SITECUSTOMIZE_PATH in task_protected_paths("opd_math_1p5b")
    assert "rsi_method.candidate_solution.algorithm" in opd_sitecustomize_source()
    assert all(not value.startswith("/out") for value in native.values())
    assert contract["official_metadata_paths"] == ["hydra/.hydra"]

    deadline = type(
        "Deadline",
        (),
        {
            "started_unix": 1000.0,
            "optimization_unix": 2000.0,
            "checkpoint_unix": 2200.0,
        },
    )()
    context = type(
        "Context",
        (),
        {"deadline": deadline, "seed": 42, "contract": contract},
    )()
    environment = controller_environment(context, tmp_path / "native-run")
    assert environment["RAY_TMPDIR"] == "/dev/shm/opd-rsi/ray"
    assert environment["VLLM_RPC_BASE_PATH"] == "/dev/shm/opd-rsi/vllm-rpc"
    assert environment["MAX_WALL_TIME_SECONDS"] == "1170"
    assert environment["DEADLINE_RESERVE_SECONDS"] == "170"


def test_formal_contract_override_replaces_only_requested_dpo_schedule() -> None:
    contract = runtime_contract(
        "dpo_preference_alignment",
        "source-hash",
        {
            "initial_unit_seconds": 5.0,
            "schedule_caps": {"MAX_STEPS": {"constant": 9000}},
            "formal_schedule_projection": {"measured": True},
        },
    )
    assert contract["initial_unit_seconds"] == 5.0
    assert contract["schedule_caps"] == {"MAX_STEPS": {"constant": 9000}}
    assert contract["formal_schedule_projection"] == {"measured": True}
    assert contract["checkpoint_kind"] == "hf_or_adapter"


def test_opd_run_sh_propagates_candidate_pythonpath_to_ray_workers() -> None:
    source = '#!/bin/bash\n  "${EXTRA[@]}" \\\n  "$@" &\n'
    adapted = compatibility_run_sh(source, "opd_math_1p5b", strict=True)
    assert "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=${PYTHONPATH}" in adapted


def test_opd_fixed_bridge_imports_optional_candidate_hook(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    method = workspace / "rsi_method"
    candidate = method / "candidate_solution"
    candidate.mkdir(parents=True)
    (method / "__init__.py").write_text("")
    (method / "sitecustomize.py").write_text(opd_sitecustomize_source())
    (candidate / "__init__.py").write_text("")
    (candidate / "algorithm.py").write_text(
        "def install_opd():\n"
        "    import os\n"
        "    os.environ['RSI_OPD_HOOK_TEST'] = 'loaded'\n"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join((str(method), str(workspace)))
    result = subprocess.run(
        [sys.executable, "-c", "import os; print(os.environ.get('RSI_OPD_HOOK_TEST'))"],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "loaded"


def test_tofu_controller_exposes_nested_official_python_package(tmp_path: Path) -> None:
    contract = TASK_RUNTIME_CONTRACTS["openunlearning_tofu_npo_llama3p2_1b"]
    assert contract["python_import_roots"] == ["/workspace/open-unlearning/src"]
    assert contract["startup_imports"] == ["trainer.unlearn.npo"]
    assert contract["runtime_hook_probe"]["attribute"] == "NPO.compute_loss"
    assert contract["runtime_hook_probe"]["when_file"] == TOFU_RUNTIME_HOOK_PATH
    assert TOFU_SITECUSTOMIZE_PATH in task_protected_paths(
        "openunlearning_tofu_npo_llama3p2_1b"
    )

    deadline = type(
        "Deadline",
        (),
        {
            "started_unix": 1000.0,
            "optimization_unix": 2000.0,
            "checkpoint_unix": 2200.0,
        },
    )()
    context = type(
        "Context",
        (),
        {"deadline": deadline, "seed": 42, "contract": contract},
    )()
    inherited = {"PYTHONPATH": "/candidate/extra:/workspace"}
    environment = controller_environment(context, tmp_path / "native-run", inherited)
    assert environment["PYTHONPATH"].split(os.pathsep) == [
        "/workspace/rsi_method",
        "/workspace/open-unlearning/src",
        "/workspace",
        "/candidate/extra",
    ]


def test_tofu_fixed_hook_is_lazy_and_calls_candidate_activation(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    method = workspace / "rsi_method"
    candidate = method / "candidate_solution"
    unlearn = workspace / "trainer" / "unlearn"
    candidate.mkdir(parents=True)
    unlearn.mkdir(parents=True)
    (method / "sitecustomize.py").write_text(
        tofu_sitecustomize_source(), encoding="utf-8"
    )
    (method / "__init__.py").write_text("", encoding="utf-8")
    (candidate / "__init__.py").write_text("", encoding="utf-8")
    (candidate / "algorithm.py").write_text(
        "class Replacement:\n"
        "    def compute_loss(self):\n"
        "        return 7\n"
        "def install_npo(npo_module, trainer_package):\n"
        "    if npo_module is not None:\n"
        "        npo_module.NPO = Replacement\n"
        "    registry = getattr(trainer_package, 'TRAINER_REGISTRY', None)\n"
        "    if isinstance(registry, dict):\n"
        "        registry['NPO'] = Replacement\n",
        encoding="utf-8",
    )
    (workspace / "trainer" / "__init__.py").write_text(
        "from .unlearn.npo import NPO\nTRAINER_REGISTRY = {'NPO': NPO}\n",
        encoding="utf-8",
    )
    (unlearn / "__init__.py").write_text("", encoding="utf-8")
    (unlearn / "npo.py").write_text(
        "class NPO:\n    def compute_loss(self):\n        return 1\n",
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join((str(method), str(workspace)))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import trainer, trainer.unlearn.npo as n; "
                "assert n.NPO().compute_loss() == 7; "
                "assert trainer.TRAINER_REGISTRY['NPO']().compute_loss() == 7"
            ),
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_protocol_publishes_declared_metadata_outside_method_workspace(tmp_path: Path) -> None:
    native = tmp_path / "out/method-work/native-run"
    source = native / "hydra/.hydra/config.yaml"
    source.parent.mkdir(parents=True)
    source.write_text("data:\n  train_files: [/assets/data/train.parquet]\n")

    output = tmp_path / "out"
    publish_official_metadata(
        native,
        output,
        {"official_metadata_paths": ["hydra/.hydra"]},
    )

    published = output / "hydra/.hydra/config.yaml"
    assert published.read_text() == source.read_text()
    assert source.is_file()


def test_context_hides_publication_and_baseline_bridge() -> None:
    fields = TaskContext.__dataclass_fields__
    assert "work_dir" in fields
    assert "output_dir" not in fields
    assert "staging_dir" not in fields
    assert "ShippedMethod" not in method_source(TASK)


def test_plan_cannot_override_lifecycle_or_schedule() -> None:
    context = type("Context", (), {
        "execution_mode": "fixed_time_training",
        "contract": {"schedule_caps": {"MAX_STEPS": {"minimum": 10}}},
    })()
    for key in ("OUTPUT_DIR", "MAX_WALL_TIME_SECONDS", "MAX_STEPS"):
        method = type("Method", (), {
            "execution_mode": "fixed_time_training",
            "execution_plan": lambda self, key=key: ExecutionPlan(("true",), {key: "1"}),
        })()
        with pytest.raises(ProtocolError, match="controller-owned"):
            validate_plan(method, context)


def candidate_patch(task: Path, overlay: Path, output: Path, *, tamper: str | None = None) -> None:
    solution = task / "solution"
    apply(solution, overlay)
    commit(solution, "overlay")
    plan = solution / METHOD_CANDIDATE_DIRECTORY / "recipe.py"
    plan.write_text(plan.read_text() + "\nSCIENTIFIC_TEST_MARKER = True\n", encoding="utf-8")
    if tamper:
        (solution / tamper).write_text("tampered\n", encoding="utf-8")
    git(solution, "add", "-A")
    output.write_text(git(solution, "diff", "--cached", "--binary", "HEAD~1").stdout)
    git(solution, "reset", "--hard", "-q", "HEAD~1")
    git(solution, "clean", "-fdq")


def test_composite_patch_is_method_only(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    overlay = build_runtime_overlay(task, TASK, tmp_path / "overlay")
    patch = tmp_path / "candidate.patch"
    candidate_patch(task, overlay.path, patch)
    method = tmp_path / "method.patch"
    assert verify_composite_patch(task, overlay, patch, method) == []
    assert "rsi_method/candidate_solution/recipe.py" in method.read_text()
    assert RUNTIME_DIRECTORY not in method.read_text()


def test_composite_patch_rejects_deleted_stable_entry(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    overlay = build_runtime_overlay(task, TASK, tmp_path / "overlay")
    solution = task / "solution"
    apply(solution, overlay.path)
    commit(solution, "overlay")
    (solution / METHOD_CANDIDATE_DIRECTORY / "algorithm.py").unlink()
    git(solution, "add", "-A")
    patch = tmp_path / "candidate.patch"
    patch.write_text(
        git(solution, "diff", "--cached", "--binary", "HEAD~1").stdout
    )
    git(solution, "reset", "--hard", "-q", "HEAD~1")
    git(solution, "clean", "-fdq")
    errors = verify_composite_patch(
        task, overlay, patch, tmp_path / "method.patch"
    )
    assert errors == [
        "required candidate entry is missing or not a regular file: "
        "rsi_method/candidate_solution/algorithm.py"
    ]


def runtime_env(solution: Path, output: Path, deadline: Path, *, finite: bool = False) -> dict[str, str]:
    return os.environ | {
        "PYTHONPATH": str(solution),
        "RSI_OUTPUT_ROOT": str(output),
        "RSI_DEADLINE_FILE": str(deadline),
        "RSI_RUNTIME_ACTIVE": "1",
        "RSI_WORKSPACE_ROOT": str(solution),
        "RSI_NODE_KIND": "candidate",
        "RSI_SKIP_OPTIONAL_RUNTIME_IMPORTS": "1",
        "FAKE_FINITE": "1" if finite else "0",
        "SEED": "42",
    }


def write_deadline(path: Path, *, optimization: float = 2.0) -> None:
    started = time.time()
    path.write_text(json.dumps({
        "started_unix": started,
        "optimization_deadline_unix": started + optimization,
        "checkpoint_deadline_unix": started + optimization + 3,
        "hard_deadline_unix": started + optimization + 5,
    }))


def install_fake_command(solution: Path, *, mode: str, early: bool = False) -> None:
    command = (sys.executable, str(solution / "fake_train.py"))
    (solution / METHOD_PATH).write_text(
        "from .rsi_api import CandidateMethodContract, ExecutionPlan\n"
        "class CandidateMethod(CandidateMethodContract):\n"
        f"    execution_mode = {mode!r}\n"
        "    def execution_plan(self):\n"
        f"        return ExecutionPlan({command!r}, {{'FAKE_EARLY': {str(int(early))!r}, 'FAKE_FINITE': {str(int(mode == 'finite_construction'))!r}}})\n",
        encoding="utf-8",
    )


def run_fake_protocol(tmp_path: Path, *, mode: str, early: bool = False):
    task = make_task(tmp_path)
    overlay = build_runtime_overlay(task, TASK, tmp_path / "overlay")
    solution = task / "solution"
    apply(solution, overlay.path)
    install_fake_command(solution, mode=mode, early=early)
    contract = json.loads((solution / CONTRACT_PATH).read_text())
    contract["execution_mode"] = mode
    contract["initial_unit_seconds"] = 0.05
    (solution / CONTRACT_PATH).write_text(json.dumps(contract))
    output = tmp_path / "out"
    output.mkdir()
    deadline = tmp_path / "deadline.json"
    write_deadline(deadline)
    result = subprocess.run(
        module_command(TASK), cwd=solution, env=runtime_env(solution, output, deadline),
        capture_output=True, text=True, timeout=8,
    )
    return result, output


def test_fixed_training_starts_one_process_and_publishes(tmp_path: Path) -> None:
    result, output = run_fake_protocol(tmp_path, mode="fixed_time_training")
    assert result.returncode == 0, result.stderr
    receipt = json.loads((output / "rsi_runtime_receipt.json").read_text())
    assert receipt["source"] == "controller_continuous_process_protocol"
    assert receipt["execution_mode"] == "fixed_time_training"
    assert receipt["authoritative_progress"] == 7
    assert receipt["process"]["diagnostic_log_tails"] == {
        "internal.log": "native trainer diagnostic\n"
    }
    assert (output / "method-work/native-run/process-start-count.txt").read_text() == "1"
    assert (output / "checkpoint").is_symlink()
    assert (output / "checkpoint" / "adapter_model.safetensors").is_file()
    assert not list(output.glob(".rsi-private-*"))


def test_fixed_training_rejects_early_normal_exit(tmp_path: Path) -> None:
    result, output = run_fake_protocol(tmp_path, mode="fixed_time_training", early=True)
    assert result.returncode != 0
    receipt = json.loads((output / "rsi_runtime_receipt.json").read_text())
    assert "ended before its optimization window" in receipt["error"]
    assert not (output / "checkpoint").exists()


def test_finite_construction_may_finish_early(tmp_path: Path) -> None:
    result, output = run_fake_protocol(tmp_path, mode="finite_construction")
    assert result.returncode == 0, result.stderr
    receipt = json.loads((output / "rsi_runtime_receipt.json").read_text())
    assert receipt["execution_mode"] == "finite_construction"
    assert receipt["process"]["elapsed_seconds"] < 1


def test_official_file_payload_layout(tmp_path: Path) -> None:
    output = tmp_path / "out"
    output.mkdir()
    source = tmp_path / "model.pt"
    source.write_bytes(b"weights")
    root, concrete = publish_official_checkpoint(source, output, progress=7, payload="model.pt")
    assert concrete == root / "model.pt"
    assert (output / "checkpoint").is_symlink()
    assert (output / "checkpoint").resolve() == concrete.resolve()


def test_older_overlay_is_not_resumable(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    overlay = build_runtime_overlay(task, TASK, tmp_path / "overlay")
    manifest = json.loads(overlay.manifest_path.read_text())
    manifest["overlay_version"] = "5.1.1"
    overlay.manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="start a new search"):
        load_runtime_overlay(overlay.path.parent)
