"""Build and verify the immutable v6 lifecycle plus the editable method plugin."""

from __future__ import annotations

import difflib
import hashlib
import json
import copy
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .storage import atomic_json, sha256_file


OVERLAY_VERSION = "6.0.15"
RUNTIME_DIRECTORY = "_rsi_runtime"
METHOD_DIRECTORY = "rsi_method"
METHOD_CANDIDATE_DIRECTORY = f"{METHOD_DIRECTORY}/candidate_solution"
METHOD_OVERRIDES_DIRECTORY = f"{METHOD_DIRECTORY}/overrides"
METHOD_ADAPTER_DIRECTORY = f"{METHOD_DIRECTORY}/_adapter"
EDITABLE_ROOTS = (METHOD_CANDIDATE_DIRECTORY, METHOD_OVERRIDES_DIRECTORY)
DRIVER_PATH = f"{RUNTIME_DIRECTORY}/protocol.py"
CONTRACT_PATH = f"{RUNTIME_DIRECTORY}/contract.json"
METHOD_PATH = f"{METHOD_DIRECTORY}/method.py"
METHOD_API_PATH = f"{METHOD_DIRECTORY}/rsi_api.py"
METHOD_INIT_PATH = f"{METHOD_DIRECTORY}/__init__.py"
METHOD_HELPERS_PATH = f"{METHOD_DIRECTORY}/helpers.py"
TOFU_SITECUSTOMIZE_PATH = f"{METHOD_DIRECTORY}/sitecustomize.py"
OPD_SITECUSTOMIZE_PATH = f"{METHOD_DIRECTORY}/sitecustomize.py"
TOFU_RUNTIME_HOOK_PATH = f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py"

_SOURCE_ROOT = Path(__file__).with_name("runtime_src")
_TASK_TEMPLATE_ROOT = Path(__file__).with_name("task_templates")
SIMPLE_INTERFACE_TASKS = {
    "ddpo_sd15_aesthetic",
    "digress_qm9_graph_diffusion",
    "dpo_preference_alignment",
    "model_soup_clip_imagenetv2",
    "opd_math_1p5b",
    "openunlearning_tofu_npo_llama3p2_1b",
    "owl_wanda_opt6p7b_70pct",
    "ultrafeedback_bt_rm_rewardbench",
}
_RUNTIME_NAMES = (
    "__init__.py",
    "api.py",
    "artifacts.py",
    "executor.py",
    "protocol.py",
    "ddpo_clock.py",
)


def runtime_sources() -> dict[str, str]:
    return {
        f"{RUNTIME_DIRECTORY}/{name}": (_SOURCE_ROOT / name).read_text(encoding="utf-8")
        for name in _RUNTIME_NAMES
    }


RUNTIME_SOURCES = runtime_sources()
DRIVER_SOURCE = RUNTIME_SOURCES[DRIVER_PATH]
PROTECTED_PATHS = tuple(
    sorted(
        (
            *RUNTIME_SOURCES,
            CONTRACT_PATH,
            METHOD_API_PATH,
            METHOD_PATH,
            METHOD_INIT_PATH,
            METHOD_HELPERS_PATH,
        )
    )
)

CANDIDATE_SOLUTION_FILES: dict[str, tuple[str, ...]] = {
    "ddpo_sd15_aesthetic": (),
    "digress_qm9_graph_diffusion": (),
    "dpo_preference_alignment": (),
    "model_soup_clip_imagenetv2": (),
    # OPD's scientific knobs are represented by plan.py and explicit overrides.
    # Its run.sh also owns Ray process lifetime and artifact publication, so it is
    # deliberately not copied into the editable area.
    "opd_math_1p5b": (),
    "openunlearning_tofu_npo_llama3p2_1b": (),
    "owl_wanda_opt6p7b_70pct": (),
    "ultrafeedback_bt_rm_rewardbench": (),
}

RUN_SH_ENTRY_ROUTES: dict[str, tuple[tuple[str, str], ...]] = {
    "ddpo_sd15_aesthetic": (),
    "digress_qm9_graph_diffusion": (),
    "dpo_preference_alignment": (),
    "model_soup_clip_imagenetv2": (),
    "opd_math_1p5b": (),
    "openunlearning_tofu_npo_llama3p2_1b": (),
    "owl_wanda_opt6p7b_70pct": (),
    "ultrafeedback_bt_rm_rewardbench": (),
}


def candidate_entry_paths(task: str) -> tuple[str, ...]:
    """Return files the fixed bridge must be able to open for this task."""

    if task == "ddpo_sd15_aesthetic":
        return (
            f"{METHOD_CANDIDATE_DIRECTORY}/recipe.py",
            f"{METHOD_CANDIDATE_DIRECTORY}/training_config.py",
            f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py",
        )
    if task == "owl_wanda_opt6p7b_70pct":
        return (
            f"{METHOD_CANDIDATE_DIRECTORY}/recipe.py",
            f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py",
        )
    if task in {
        "digress_qm9_graph_diffusion",
        "dpo_preference_alignment",
        "model_soup_clip_imagenetv2",
        "opd_math_1p5b",
        "openunlearning_tofu_npo_llama3p2_1b",
        "ultrafeedback_bt_rm_rewardbench",
    }:
        return (
            f"{METHOD_CANDIDATE_DIRECTORY}/recipe.py",
            f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py",
        )
    paths = [f"{METHOD_CANDIDATE_DIRECTORY}/plan.py"]
    for _, destination in RUN_SH_ENTRY_ROUTES[task]:
        prefix = "/workspace/"
        if not destination.startswith(prefix):
            raise ValueError(f"candidate entry is outside /workspace: {destination}")
        paths.append(destination.removeprefix(prefix))
    if task == "owl_wanda_opt6p7b_70pct":
        paths.append(f"{METHOD_CANDIDATE_DIRECTORY}/owl_opt.py")
    return tuple(dict.fromkeys(paths))
ULTRA_DATASET_MAP_BEFORE = "        num_proc=min(8, max(1, os.cpu_count() or 1)),\n"
ULTRA_DATASET_MAP_AFTER = (
    "        num_proc=(None if int(os.environ.get(\"RSI_DATASET_NUM_PROC\", \"1\")) <= 1 "
    "else int(os.environ[\"RSI_DATASET_NUM_PROC\"])),\n"
)
TOFU_WALL_EXIT_BEFORE = (
    "    expected_wall_exit = wall_clock_stop and returncode in "
    "{-signal.SIGTERM, -signal.SIGKILL, 143}\n"
)
TOFU_WALL_EXIT_AFTER = (
    "    # accelerate maps a child terminated by our planned SIGTERM to 1.\n"
    "    expected_wall_exit = wall_clock_stop and returncode in "
    "{0, 1, -signal.SIGTERM, -signal.SIGKILL, 143}\n"
)
OPD_LAUNCH_BEFORE = '  "${EXTRA[@]}" \\\n  "$@" &\n'
OPD_LAUNCH_AFTER = (
    '  "${EXTRA[@]}" \\\n'
    '  "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=${PYTHONPATH}" \\\n'
    '  "$@" \\\n'
    '  "distillation.teacher_models.teacher_model.inference.temperature=1.0" &\n'
)
OWL_ENTRY_BEFORE = """    command = [
        sys.executable,
        str(Path(__file__).with_name("owl_opt.py")),
"""
OWL_ENTRY_AFTER = """    owl_entry = Path(
        os.environ.get("OWL_OPT_ENTRY", str(Path(__file__).with_name("owl_opt.py")))
    ).resolve()
    if not owl_entry.is_file():
        raise FileNotFoundError(f"resolved OWL entry is missing: {owl_entry}")

    command = [
        sys.executable,
        str(owl_entry),
"""
OWL_CANDIDATE_FUNCTION_START = "def _prune_wanda_opt("
OWL_CANDIDATE_MAIN_START = "\ndef main() -> None:\n"
OWL_CANDIDATE_HOOK_BEFORE = "    upstream_main.prune_wanda = _prune_wanda_opt\n"
OWL_CANDIDATE_HOOK_AFTER = (
    "    upstream_main.prune_wanda_outlier = _candidate_prune_wanda_outlier\n"
)
OWL_CANDIDATE_FUNCTION = '''def _candidate_prune_wanda_outlier(
    args,
    model,
    tokenizer,
    device,
    prune_n=0,
    prune_m=0,
) -> None:
    """Editable complete candidate method reached by the fixed OWL route.

    The pristine scaffold delegates to the pinned shipped OWL implementation, so
    baseline behavior is unchanged. Candidates may redesign or combine scientific
    mechanisms in this function or helpers it calls, within official task limits.
    Preserve the signature and connection; this name and ``PRUNE_METHOD=wanda_owl``
    are routing identifiers, not restrictions on the candidate algorithm.
    """

    from lib.prune_all import prune_wanda_outlier as shipped_prune_wanda_outlier

    return shipped_prune_wanda_outlier(
        args,
        model,
        tokenizer,
        device,
        prune_n=prune_n,
        prune_m=prune_m,
    )
'''


def adapt_owl_candidate_source(source: str) -> str:
    """Replace the misleading dead Wanda hook with one active OWL entrypoint."""

    if source.count(OWL_CANDIDATE_FUNCTION_START) != 1:
        raise ValueError("OWL candidate no longer has exactly one _prune_wanda_opt function")
    if source.count(OWL_CANDIDATE_MAIN_START) != 1:
        raise ValueError("OWL candidate no longer has exactly one main function")
    if source.count(OWL_CANDIDATE_HOOK_BEFORE) != 1:
        raise ValueError("OWL candidate no longer has the audited inactive Wanda hook")
    start = source.index(OWL_CANDIDATE_FUNCTION_START)
    end = source.index(OWL_CANDIDATE_MAIN_START, start)
    adapted = source[:start] + OWL_CANDIDATE_FUNCTION + source[end:]
    adapted = adapted.replace(OWL_CANDIDATE_HOOK_BEFORE, OWL_CANDIDATE_HOOK_AFTER)
    if adapted.startswith('"""'):
        # Replace the legacy module documentation that incorrectly authorized
        # editing the protected /workspace/owl tree. Executable code is unchanged.
        end = adapted.index('"""', 3) + 3
        adapted = '''"""Editable candidate scientific method for the OWL task.

The fixed adapter loads this file and connects _candidate_prune_wanda_outlier
to the official execution path. Implement the complete candidate method here
or in helpers it explicitly calls. Algorithm names are routing identifiers.
Official /workspace/owl code is read-only reference; submitted changes belong
under rsi_method/candidate_solution or explicitly invoked rsi_method/overrides.
Resources, data boundaries, deadlines, artifact validation and publication stay
with the fixed framework. The initial method delegates to shipped OWL.
"""''' + adapted[end:]
    if "_prune_wanda_opt" in adapted:
        raise ValueError("OWL dead Wanda candidate entry survived adaptation")
    return adapted


def task_protected_paths(task: str) -> tuple[str, ...]:
    paths = list(PROTECTED_PATHS)
    paths.extend(task_adapter_paths(task))
    if task in {
        "openunlearning_tofu_npo_llama3p2_1b",
        "ultrafeedback_bt_rm_rewardbench",
    }:
        paths.append("train.py")
    if task == "openunlearning_tofu_npo_llama3p2_1b":
        paths.append(TOFU_SITECUSTOMIZE_PATH)
    if task == "opd_math_1p5b":
        paths.append(OPD_SITECUSTOMIZE_PATH)
    return tuple(sorted(paths))


def compatibility_edits(solution: Path, task: str) -> dict[str, tuple[str, str]]:
    """Return exact controller-owned host compatibility edits for one task."""

    relative = {
        "ddpo_sd15_aesthetic": "launch_training.sh",
        "digress_qm9_graph_diffusion": "train.py",
        "owl_wanda_opt6p7b_70pct": "prune.py",
        "openunlearning_tofu_npo_llama3p2_1b": "train.py",
        "ultrafeedback_bt_rm_rewardbench": "train.py",
    }.get(task)
    if relative is None:
        return {}
    source = (solution / relative).read_text(encoding="utf-8")
    edit = compatibility_edits_from_source(task, relative, source)
    if edit is None:
        raise AssertionError(f"missing compatibility edit for {task} {relative}")
    return {relative: edit}


def compatibility_run_sh(source: str, task: str, *, strict: bool = False) -> str:
    """Apply task invariants that must win after every candidate argument."""

    adapted = source
    if task == "opd_math_1p5b":
        if adapted.count(OPD_LAUNCH_BEFORE) != 1:
            raise ValueError("OPD run.sh no longer has the expected Hydra launch suffix")
        adapted = adapted.replace(OPD_LAUNCH_BEFORE, OPD_LAUNCH_AFTER)
    for original, candidate in RUN_SH_ENTRY_ROUTES[task]:
        count = adapted.count(original)
        if strict and count != 1:
            raise ValueError(
                f"{task} run.sh no longer has exactly one entry {original}"
            )
        if count:
            adapted = adapted.replace(original, candidate)
    return adapted


TASK_RUNTIME_CONTRACTS: dict[str, dict[str, Any]] = {
    "ddpo_sd15_aesthetic": {
        "execution_mode": "fixed_time_training",
        "primary_work_unit": "sampling_epoch",
        "initial_unit_seconds": 180,
        "ddpo_deadline_policy": "measured-updates-v1",
        "schedule_caps": {"NUM_EPOCHS": {"constant": 2147483647}},
        "schedule_horizons": {"RSI_SCHEDULE_NUM_EPOCHS": {"headroom": 4.0, "minimum": 16}},
        "summary_fields": ["epochs_completed", "selected_upstream_checkpoint"],
        "checkpoint_kind": "diffusers",
        "official_checkpoint_payload": ".",
        "artifact_globs": ["logs/*/checkpoints/checkpoint_*"],
    },
    "digress_qm9_graph_diffusion": {
        "execution_mode": "fixed_time_training",
        "primary_work_unit": "epoch",
        "initial_unit_seconds": 90,
        # The official wrapper subtracts its own 300-second Lightning SIGTERM
        # grace from MAX_WALL_TIME_SECONDS before constructing the Timer.  The
        # controller adds this declared native overhead back so the scientific
        # optimization window is not shortened twice.
        "native_wall_clock_overhead_seconds": 300,
        # The shipped DiGress launcher intentionally treats MAX_EPOCHS as a
        # ceiling that must not end training before the wall-clock deadline.
        # Its default is 1000; reducing it changes the lifecycle semantics and
        # can finish before a checkpoint interval is reached.
        "schedule_caps": {"MAX_EPOCHS": {"headroom": 4.0, "minimum": 1000}},
        "summary_fields": ["epochs_completed", "epoch", "progress"],
        "checkpoint_kind": "lightning",
        "native_load_smoke_watchdog_seconds": 300,
        "official_checkpoint_payload": "model.ckpt",
        # The fixed wrapper normalizes native Lightning outputs by epoch.  Raw
        # upstream names also contain global_step and must never compete with
        # the epoch-based primary work unit.
        "artifact_globs": ["checkpoints/checkpoint-*/model.ckpt"],
    },
    "dpo_preference_alignment": {
        "execution_mode": "fixed_time_training",
        "primary_work_unit": "optimizer_step",
        "initial_unit_seconds": 8,
        "schedule_caps": {"MAX_STEPS": {"headroom": 2.5, "minimum": 512}},
        "summary_fields": ["steps_completed", "global_step", "step"],
        "checkpoint_kind": "hf_or_adapter",
        "official_checkpoint_payload": ".",
        "artifact_globs": ["work/checkpoint-*"],
    },
    "model_soup_clip_imagenetv2": {
        "execution_mode": "finite_construction",
        "primary_work_unit": "soup_action",
        "initial_unit_seconds": 60,
        "summary_fields": ["ingredients_used", "ingredients", "models_merged"],
        "checkpoint_kind": "nonempty",
        "official_checkpoint_payload": "model.pt",
        "artifact_globs": ["work/**/*"],
    },
    "opd_math_1p5b": {
        "execution_mode": "fixed_time_training",
        "primary_work_unit": "generation_update_round",
        "initial_unit_seconds": 90,
        "schedule_caps": {
            "TOTAL_TRAINING_STEPS": {"headroom": 4.0, "minimum": 64},
            "TOTAL_EPOCHS": {"constant": 999999},
        },
        "summary_fields": ["steps_completed", "step", "global_step"],
        "checkpoint_kind": "hf_model",
        "official_checkpoint_payload": ".",
        "artifact_globs": ["checkpoints/checkpoint-*"],
        # OPD's native model export consumes most of its task-level reserve.
        # Framework publication itself is an atomic same-filesystem rename, so
        # retain the generic 30-second guard rather than stealing the native
        # export window.
        "publication_guard_seconds": 30,
        # Preflight must prove that the same candidate hook is imported inside
        # a Ray worker, not merely in the driver process.
        "opd_ray_worker_probe": True,
        # The official image vendors Verl as a nested source checkout at
        # /workspace/verl/verl.  Expose the checkout root in every driver and
        # Ray-worker process before sitecustomize imports candidate hooks.
        # Without this, Python treats /workspace/verl as a namespace package
        # and ``verl.trainer`` is not importable in a clean worker.
        "python_import_roots": ["/workspace/verl"],
        # Ray creates Unix-domain sockets below its private temp directory.
        # CPFS-backed /out supports ordinary files but not those sockets, so this
        # host-compatibility setting must travel with the Formal patch rather
        # than exist only in the Explore controller environment.
        "native_environment": {
            "TMPDIR": "/dev/shm/opd-rsi/tmp",
            "RAY_TMPDIR": "/dev/shm/opd-rsi/ray",
            "RAY_object_store_memory": "4000000000",
        },
        "fixed_environment": {
            "VLLM_RPC_BASE_PATH": "/dev/shm/opd-rsi/vllm-rpc",
        },
        "local_runtime_directories": [
            "/dev/shm/opd-rsi/tmp",
            "/dev/shm/opd-rsi/ray",
            "/dev/shm/opd-rsi/vllm-rpc",
        ],
        # The method writes only below its private native root.  The immutable
        # protocol publishes this resolved Hydra record where the official
        # fixed-input verifier expects it after the container exits.
        "official_metadata_paths": ["hydra/.hydra"],
    },
    "openunlearning_tofu_npo_llama3p2_1b": {
        "execution_mode": "fixed_time_training",
        "primary_work_unit": "optimizer_step",
        "initial_unit_seconds": 20,
        "schedule_caps": {
            # The first v6 measurement completed 256 optimizer steps in 1027s,
            # just before the 1080s optimization deadline.  Keep the planned
            # scheduler horizon close to the attainable work while ensuring the
            # external wall clock, rather than MAX_STEPS, is the normal stop.
            "MAX_STEPS": {"headroom": 6.0, "minimum": 256},
            "EPOCHS": {"constant": 999999},
        },
        "summary_fields": ["completed_steps", "steps_completed", "global_step", "step"],
        "checkpoint_kind": "hf_model",
        "official_checkpoint_payload": ".",
        "artifact_globs": ["npo-output/checkpoint-*", "final-model"],
        # ``trainer`` lives below this nested source tree.  Python imports
        # sitecustomize before src/train.py can amend sys.path, so the
        # controller must expose the official package at process creation.
        "python_import_roots": ["/workspace/open-unlearning/src"],
        "startup_imports": ["trainer.unlearn.npo"],
        # If a candidate elects to use a Python startup hook, prove that its
        # advertised NPO objective replacement is actually installed.  A
        # silent fallback to the shipped objective is not a valid candidate.
        "runtime_hook_probe": {
            "when_file": TOFU_RUNTIME_HOOK_PATH,
            "module": "trainer.unlearn.npo",
            "attribute": "NPO.compute_loss",
            "expected_source_root": "/workspace/rsi_method",
        },
        "native_environment": {
            "OUTPUT_DIR": "{native_root}/npo-output",
            "FORMAL_OUTPUT_ROOT": "{native_root}",
        },
    },
    "owl_wanda_opt6p7b_70pct": {
        "execution_mode": "finite_construction",
        "primary_work_unit": "pruning_block",
        "initial_unit_seconds": 90,
        "summary_fields": ["layers_completed", "layers", "pruned_layers"],
        "checkpoint_kind": "hf_model",
        "official_checkpoint_payload": ".",
        "artifact_globs": ["work/pruned"],
        # Pin the official run.sh default as an operational routing value.  This
        # does not change the shipped scientific method and therefore is kept
        # separate from ``native_environment``, which participates in the
        # baseline cache identity.
        "fixed_environment": {"PRUNE_METHOD": "wanda_owl"},
    },
    "ultrafeedback_bt_rm_rewardbench": {
        "execution_mode": "fixed_time_training",
        "primary_work_unit": "optimizer_step",
        "initial_unit_seconds": 20,
        "schedule_caps": {"MAX_STEPS": {"headroom": 4.0, "minimum": 512}},
        "summary_fields": ["steps_completed", "global_step", "step"],
        "checkpoint_kind": "hf_or_adapter",
        "official_checkpoint_payload": ".",
        "artifact_globs": ["trainer/checkpoint-*"],
        "native_environment": {"RSI_DATASET_NUM_PROC": "1"},
    },
}


BASELINE_METHOD_ENVIRONMENTS: dict[str, dict[str, str]] = {
    "ddpo_sd15_aesthetic": {
        "LEARNING_RATE": "3.0e-4", "PPO_CLIP_RANGE": "1.0e-4",
        "ADV_CLIP_MAX": "5.0", "GUIDANCE_SCALE": "5.0",
        "MIXED_PRECISION": "fp16",
        "SAMPLE_STEPS": "50", "SAMPLE_BATCH_SIZE": "8",
        "SAMPLES_PER_EPOCH": "4", "TRAIN_BATCH_SIZE": "4",
        "GRAD_ACCUM": "4", "PER_PROMPT_STAT_TRACKING": "1",
        "PER_PROMPT_BUFFER_SIZE": "32", "PER_PROMPT_MIN_COUNT": "16",
    },
    "digress_qm9_graph_diffusion": {
        "NUM_LAYERS": "9", "LEARNING_RATE": "2.0e-4", "BATCH_SIZE": "512",
        "EMA_DECAY": "0.0", "WEIGHT_DECAY": "1.0e-12", "CLIP_GRAD": "1.0",
        "DIFFUSION_STEPS": "500", "TRAIN_SAMPLES": "512",
        "MAX_TRAIN_BATCHES": "0",
    },
    "dpo_preference_alignment": {
        "DPO_BETA": "0.01", "DPO_LOSS_TYPE": "sigmoid", "TRAIN_SAMPLES": "61135",
        "EVAL_SAMPLES": "128", "DATA_ORDER_SEED": "42", "MAX_LENGTH": "1024",
        "PER_DEVICE_BATCH_SIZE": "4", "GRADIENT_ACCUMULATION_STEPS": "4",
        "LEARNING_RATE": "5.0e-6", "WEIGHT_DECAY": "0.0", "WARMUP_RATIO": "0.10",
        "GRADIENT_CLIP_NORM": "1.0", "OPTIMIZER": "paged_adamw_32bit",
        "SCHEDULER": "cosine", "LORA_R": "128", "LORA_ALPHA": "128",
        "LORA_DROPOUT": "0.05",
        "LORA_TARGET_MODULES": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        "ATTN_IMPLEMENTATION": "sdpa", "SELECT_BEST": "0", "EXPORT_MODE": "adapter",
    },
    "opd_math_1p5b": {
        "DISTILLATION_LOSS_MODE": "k1", "USE_POLICY_GRADIENT": "True",
        "USE_TASK_REWARDS": "False", "DISTILLATION_TOPK": "16",
        "LOSS_MAX_CLAMP": "10.0", "LOG_PROB_MIN_CLAMP": "-10.0",
        "ACTOR_LR": "1e-6", "TRAIN_BATCH_SIZE": "2", "PPO_MINI_BATCH_SIZE": "2",
        "PPO_MICRO_BATCH_SIZE_PER_GPU": "1", "MAX_PROMPT_LENGTH": "1024",
        "MAX_RESPONSE_LENGTH": "7168", "PPO_MAX_TOKEN_LEN_PER_GPU": "8192",
        "ROLLOUT_N": "4", "ROLLOUT_TEMPERATURE": "1.0",
        "ROLLOUT_GPU_MEM_UTIL": "0.20", "TEACHER_GPU_MEM_UTIL": "0.16",
        "COLOCATE_TEACHER": "true",
    },
    "openunlearning_tofu_npo_llama3p2_1b": {
        "LEARNING_RATE": "1.5e-5", "NPO_BETA": "0.1", "NPO_ALPHA": "1.0",
        "RETAIN_GAMMA": "1.0", "PER_DEVICE_BATCH": "8", "GRAD_ACCUM": "4",
    },
    "ultrafeedback_bt_rm_rewardbench": {
        "BT_TEMPERATURE": "1.0", "BT_MARGIN": "0.0", "REWARD_CENTERING_WEIGHT": "0.0",
        "TRAIN_PAIRS": "8192", "MAX_LENGTH": "4096", "MICRO_BATCH_SIZE": "1",
        "GRADIENT_ACCUMULATION_STEPS": "64", "LEARNING_RATE": "5.0e-6",
        "WEIGHT_DECAY": "0.001", "GRADIENT_CLIP_NORM": "1.0",
        "OPTIMIZER": "paged_adamw_32bit", "SCHEDULER": "cosine",
        "WARMUP_STEPS": "4", "LORA_R": "128", "LORA_ALPHA": "256",
        "LORA_DROPOUT": "0.05",
        "LORA_TARGET_MODULES": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        "ATTN_IMPLEMENTATION": "sdpa",
    },
    "model_soup_clip_imagenetv2": {},
    "owl_wanda_opt6p7b_70pct": {
        "SPARSITY_RATIO": "0.7",
        "SPARSITY_TYPE": "unstructured",
        "LAMBDA": "0.08",
        "HYPER_M": "5.0",
        "USE_VARIANT": "false",
        "CALIBRATION_SAMPLES": "128",
        "CALIBRATION_SEED": "0",
    },
}


def method_source(task: str) -> str:
    mode = TASK_RUNTIME_CONTRACTS[task]["execution_mode"]
    if task in SIMPLE_INTERFACE_TASKS:
        command = f"/workspace/{METHOD_ADAPTER_DIRECTORY}/run.sh"
        recipe_module = ".candidate_solution.recipe"
    else:
        command = "/workspace/run.sh"
        recipe_module = ".candidate_solution.plan"
    return f'''"""Canonical fixed lifecycle bridge for {task}.

The immutable controller owns process lifetime, deadlines, schedule ceilings,
checkpoint cadence and publication. Candidates edit only the copied scientific
solution and explicit overrides below ``rsi_method``; this bridge is protected.
"""

from .rsi_api import CandidateMethodContract, ExecutionPlan
from {recipe_module} import execution_environment


class CandidateMethod(CandidateMethodContract):
    execution_mode = {mode!r}

    def execution_plan(self) -> ExecutionPlan:
        return ExecutionPlan(
            command=("bash", "{command}"),
            environment=execution_environment(),
        )
'''


def method_init_source() -> str:
    return '"""Fixed package; scientific edits live under candidate_solution/."""\n'


def method_helpers_source() -> str:
    return '"""Fixed marker; candidate helpers belong under overrides/."""\n'


def method_api_source() -> str:
    return '''"""Stable imports exposed to candidate methods."""

from _rsi_runtime.api import (
    CandidateMethodContract,
    ExecutionPlan,
    TaskContext,
)
'''


def tofu_sitecustomize_source() -> str:
    """Return the fixed, lightweight TOFU post-import activation bridge.

    Candidate code must never import the ML stack during interpreter startup.
    This framework-owned hook waits until the official trainer modules finish
    loading, then calls an optional candidate-owned ``install_npo`` function.
    """

    return '''"""Framework-owned lazy activation bridge for TOFU candidates."""

from __future__ import annotations

import importlib
import sys
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder

_TARGETS = {"trainer", "trainer.unlearn.npo"}
_HOOK_MODULE = "rsi_method.candidate_solution.algorithm"


def _activate() -> None:
    try:
        hook = importlib.import_module(_HOOK_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name == _HOOK_MODULE:
            return
        raise
    install = getattr(hook, "install_npo", None)
    if not callable(install):
        raise RuntimeError(
            f"{_HOOK_MODULE} must define install_npo(npo_module, trainer_package)"
        )
    install(
        npo_module=sys.modules.get("trainer.unlearn.npo"),
        trainer_package=sys.modules.get("trainer"),
    )


class _TofuCandidateFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TARGETS:
            return None
        spec = PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        original_exec_module = spec.loader.exec_module

        def exec_module(module, _original=original_exec_module):
            _original(module)
            _activate()

        spec.loader.exec_module = exec_module
        return spec


if not any(isinstance(item, _TofuCandidateFinder) for item in sys.meta_path):
    sys.meta_path.insert(0, _TofuCandidateFinder())
'''


def opd_sitecustomize_source() -> str:
    """Return the fixed OPD driver/Ray-worker candidate hook bridge."""

    return '''"""Framework-owned OPD hook loaded by the driver and Ray workers."""

from __future__ import annotations

import importlib

_HOOK_MODULE = "rsi_method.candidate_solution.algorithm"

try:
    hook = importlib.import_module(_HOOK_MODULE)
except ModuleNotFoundError as exc:
    if exc.name != _HOOK_MODULE:
        raise
else:
    install = getattr(hook, "install_opd", None)
    if install is not None:
        if not callable(install):
            raise RuntimeError(f"{_HOOK_MODULE}.install_opd must be callable")
        install()
'''


def fixed_method_sources(task: str) -> dict[str, str]:
    sources = {
        METHOD_INIT_PATH: method_init_source(),
        METHOD_HELPERS_PATH: method_helpers_source(),
        METHOD_API_PATH: method_api_source(),
        METHOD_PATH: method_source(task),
    }
    if task == "openunlearning_tofu_npo_llama3p2_1b":
        sources[TOFU_SITECUSTOMIZE_PATH] = tofu_sitecustomize_source()
    if task == "opd_math_1p5b":
        sources[OPD_SITECUSTOMIZE_PATH] = opd_sitecustomize_source()
    return sources


def candidate_plan_source(task: str) -> str:
    environment = BASELINE_METHOD_ENVIRONMENTS[task]
    return f'''"""Editable scientific recipe values for {task}."""

BASELINE_ENVIRONMENT = {environment!r}


def execution_environment() -> dict[str, str]:
    """Return a fresh environment mapping for one clean replay."""

    return dict(BASELINE_ENVIRONMENT)
'''


def task_adapter_paths(task: str) -> tuple[str, ...]:
    if task == "ddpo_sd15_aesthetic":
        return (
            f"{METHOD_ADAPTER_DIRECTORY}/run.sh",
            f"{METHOD_ADAPTER_DIRECTORY}/train.py",
            f"{METHOD_ADAPTER_DIRECTORY}/launch_training.sh",
        )
    if task == "owl_wanda_opt6p7b_70pct":
        return (
            f"{METHOD_ADAPTER_DIRECTORY}/run.sh",
            f"{METHOD_ADAPTER_DIRECTORY}/prune.py",
        )
    if task == "digress_qm9_graph_diffusion":
        return (
            f"{METHOD_ADAPTER_DIRECTORY}/run.sh",
            f"{METHOD_ADAPTER_DIRECTORY}/train.py",
        )
    if task == "model_soup_clip_imagenetv2":
        return (f"{METHOD_ADAPTER_DIRECTORY}/run.sh",)
    if task == "ultrafeedback_bt_rm_rewardbench":
        return (
            f"{METHOD_ADAPTER_DIRECTORY}/run.sh",
            f"{METHOD_ADAPTER_DIRECTORY}/runtime_guard.py",
        )
    if task == "dpo_preference_alignment":
        return (
            f"{METHOD_ADAPTER_DIRECTORY}/run.sh",
            f"{METHOD_ADAPTER_DIRECTORY}/runtime_guard.py",
        )
    if task == "opd_math_1p5b":
        return (f"{METHOD_ADAPTER_DIRECTORY}/run.sh",)
    if task == "openunlearning_tofu_npo_llama3p2_1b":
        return (
            f"{METHOD_ADAPTER_DIRECTORY}/run.sh",
            f"{METHOD_ADAPTER_DIRECTORY}/train.py",
        )
    return ()


def _replace_once(source: str, before: str, after: str, description: str) -> str:
    if source.count(before) != 1:
        raise ValueError(f"{description} no longer has exactly one matching site")
    return source.replace(before, after)


def task_adapter_sources(solution: Path, task: str) -> dict[str, str]:
    """Build immutable lifecycle adapters around editable scientific algorithms."""

    if task == "ddpo_sd15_aesthetic":
        run_sh = _replace_once(
            (solution / "run.sh").read_text(encoding="utf-8"),
            "python3 /workspace/train.py \\\n",
            f"python3 /workspace/{METHOD_ADAPTER_DIRECTORY}/train.py \\\n",
            "DDPO adapter run.sh",
        )
        trainer = _replace_once(
            (solution / "train.py").read_text(encoding="utf-8"),
            'INNER_LAUNCHER = WORKSPACE / "launch_training.sh"',
            f'INNER_LAUNCHER = Path("/workspace/{METHOD_ADAPTER_DIRECTORY}/launch_training.sh")',
            "DDPO adapter train.py",
        )
        launcher = (solution / "launch_training.sh").read_text(encoding="utf-8")
        launcher = _replace_once(
            launcher,
            "CONFIG=${CONFIG:-/workspace/ddpo_config.py}",
            f"CONFIG=${{CONFIG:-/workspace/{METHOD_CANDIDATE_DIRECTORY}/training_config.py}}",
            "DDPO adapter config route",
        )
        launcher = _replace_once(
            launcher,
            'export PYTHONPATH="${UPSTREAM}${PYTHONPATH:+:${PYTHONPATH}}"',
            f'export PYTHONPATH="/workspace/{METHOD_CANDIDATE_DIRECTORY}:${{UPSTREAM}}${{PYTHONPATH:+:${{PYTHONPATH}}}}"',
            "DDPO adapter import route",
        )
        launcher = _replace_once(
            launcher,
            'exec python3 "${UPSTREAM}/scripts/train.py" --config "${CONFIG}" "$@"',
            f'exec python3 -m _rsi_runtime.ddpo_clock "/workspace/{METHOD_CANDIDATE_DIRECTORY}/algorithm.py" --config "${{CONFIG}}" "$@"',
            "DDPO adapter algorithm route",
        )
        return {
            f"{METHOD_ADAPTER_DIRECTORY}/run.sh": run_sh,
            f"{METHOD_ADAPTER_DIRECTORY}/train.py": trainer,
            f"{METHOD_ADAPTER_DIRECTORY}/launch_training.sh": launcher,
        }
    if task == "owl_wanda_opt6p7b_70pct":
        run_sh = _replace_once(
            (solution / "run.sh").read_text(encoding="utf-8"),
            "prune_command=(python3 /workspace/prune.py \\\n",
            f"prune_command=(python3 /workspace/{METHOD_ADAPTER_DIRECTORY}/prune.py \\\n",
            "OWL adapter run.sh",
        )
        prune = _replace_once(
            (solution / "prune.py").read_text(encoding="utf-8"),
            'str(Path(__file__).with_name("owl_opt.py")),',
            f'str(Path("/workspace/{METHOD_CANDIDATE_DIRECTORY}/algorithm.py")),',
            "OWL adapter algorithm route",
        )
        return {
            f"{METHOD_ADAPTER_DIRECTORY}/run.sh": run_sh,
            f"{METHOD_ADAPTER_DIRECTORY}/prune.py": prune,
        }
    if task == "digress_qm9_graph_diffusion":
        run_sh = _replace_once(
            (solution / "run.sh").read_text(encoding="utf-8"),
            "exec python3 /workspace/train.py \\\n",
            f"exec python3 /workspace/{METHOD_ADAPTER_DIRECTORY}/train.py \\\n",
            "DiGress adapter run.sh",
        )
        trainer = (solution / "train.py").read_text(encoding="utf-8")
        edit = compatibility_edits_from_source(
            task, "train.py", trainer
        )
        if edit is None:
            raise AssertionError("missing DiGress adapter compatibility edit")
        trainer = edit[1]
        trainer = _replace_once(
            trainer,
            "    configure_checkpointing(training_upstream)\n",
            (
                "    candidate_algorithm = Path(\"/workspace/"
                f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py\")\n"
                "    if not candidate_algorithm.is_file():\n"
                "        raise FileNotFoundError(candidate_algorithm)\n"
                "    shutil.copy2(\n"
                "        candidate_algorithm,\n"
                "        training_upstream / \"src/diffusion_model_discrete.py\",\n"
                "    )\n"
                "    configure_checkpointing(training_upstream)\n"
            ),
            "DiGress adapter scientific algorithm route",
        )
        return {
            f"{METHOD_ADAPTER_DIRECTORY}/run.sh": run_sh,
            f"{METHOD_ADAPTER_DIRECTORY}/train.py": trainer,
        }
    if task == "model_soup_clip_imagenetv2":
        run_sh = _replace_once(
            (solution / "run.sh").read_text(encoding="utf-8"),
            "python3 /workspace/soup.py \\\n",
            f"python3 /workspace/{METHOD_CANDIDATE_DIRECTORY}/algorithm.py \\\n",
            "Model Soup adapter algorithm route",
        )
        return {f"{METHOD_ADAPTER_DIRECTORY}/run.sh": run_sh}
    if task == "ultrafeedback_bt_rm_rewardbench":
        run_sh = (solution / "run.sh").read_text(encoding="utf-8")
        run_sh = _replace_once(
            run_sh,
            "exec python3 /workspace/runtime_guard.py \"${OUTPUT_DIR}\" bash \"$0\" \"$@\"",
            (
                f"exec python3 /workspace/{METHOD_ADAPTER_DIRECTORY}/runtime_guard.py "
                '"${OUTPUT_DIR}" bash "$0" "$@"'
            ),
            "UltraFeedback adapter runtime guard route",
        )
        run_sh = _replace_once(
            run_sh,
            "python3 /workspace/train.py \"$@\"",
            f"python3 /workspace/{METHOD_CANDIDATE_DIRECTORY}/algorithm.py \"$@\"",
            "UltraFeedback adapter algorithm route",
        )
        return {
            f"{METHOD_ADAPTER_DIRECTORY}/run.sh": run_sh,
            f"{METHOD_ADAPTER_DIRECTORY}/runtime_guard.py": (
                solution / "runtime_guard.py"
            ).read_text(encoding="utf-8"),
        }
    if task == "dpo_preference_alignment":
        run_sh = (solution / "run.sh").read_text(encoding="utf-8")
        run_sh = _replace_once(
            run_sh,
            "exec python3 /workspace/runtime_guard.py \"${AI4AI_LOCK_ROOT}\" \\\n",
            (
                f"exec python3 /workspace/{METHOD_ADAPTER_DIRECTORY}/runtime_guard.py "
                '"${AI4AI_LOCK_ROOT}" \\\n'
            ),
            "DPO adapter runtime guard route",
        )
        run_sh = _replace_once(
            run_sh,
            "python3 /workspace/train.py \"$@\"",
            f"python3 /workspace/{METHOD_CANDIDATE_DIRECTORY}/algorithm.py \"$@\"",
            "DPO adapter algorithm route",
        )
        return {
            f"{METHOD_ADAPTER_DIRECTORY}/run.sh": run_sh,
            f"{METHOD_ADAPTER_DIRECTORY}/runtime_guard.py": (
                solution / "runtime_guard.py"
            ).read_text(encoding="utf-8"),
        }
    if task == "opd_math_1p5b":
        run_sh = compatibility_run_sh(
            (solution / "run.sh").read_text(encoding="utf-8"),
            task,
            strict=True,
        )
        return {f"{METHOD_ADAPTER_DIRECTORY}/run.sh": run_sh}
    if task == "openunlearning_tofu_npo_llama3p2_1b":
        run_sh = _replace_once(
            (solution / "run.sh").read_text(encoding="utf-8"),
            "python3 /workspace/train.py",
            f"python3 /workspace/{METHOD_ADAPTER_DIRECTORY}/train.py",
            "TOFU adapter trainer route",
        )
        trainer_source = (solution / "train.py").read_text(encoding="utf-8")
        edit = compatibility_edits_from_source(task, "train.py", trainer_source)
        if edit is None:
            raise AssertionError("missing TOFU adapter compatibility edit")
        return {
            f"{METHOD_ADAPTER_DIRECTORY}/run.sh": run_sh,
            f"{METHOD_ADAPTER_DIRECTORY}/train.py": edit[1],
        }
    return {}


def compatibility_edits_from_source(
    task: str, relative: str, source: str
) -> tuple[str, str] | None:
    """Return the audited host compatibility edit for copied scientific source."""

    if task == "ddpo_sd15_aesthetic" and relative == "launch_training.sh":
        needle = 'export PYTHONPATH="${UPSTREAM}${PYTHONPATH:+:${PYTHONPATH}}"'
        replacement = 'export PYTHONPATH="/workspace/rsi_method:${UPSTREAM}${PYTHONPATH:+:${PYTHONPATH}}"'
    elif task == "digress_qm9_graph_diffusion" and relative == "train.py":
        needle = '"PYTHONPATH": str(training_upstream),'
        replacement = ('"PYTHONPATH": os.pathsep.join(dict.fromkeys('
                       '["/workspace/rsi_method", *os.environ.get("PYTHONPATH", "").split(os.pathsep), str(training_upstream)])),')
    elif task == "owl_wanda_opt6p7b_70pct" and relative == "prune.py":
        needle, replacement = OWL_ENTRY_BEFORE, OWL_ENTRY_AFTER
    elif task == "ultrafeedback_bt_rm_rewardbench" and relative == "train.py":
        needle, replacement = ULTRA_DATASET_MAP_BEFORE, ULTRA_DATASET_MAP_AFTER
    elif task == "openunlearning_tofu_npo_llama3p2_1b" and relative == "train.py":
        needle, replacement = TOFU_WALL_EXIT_BEFORE, TOFU_WALL_EXIT_AFTER
    else:
        return None
    if source.count(needle) != 1:
        raise ValueError(f"{task} {relative} no longer has its audited compatibility site")
    return source, source.replace(needle, replacement)


def _adapt_candidate_source(task: str, relative: str, source: str) -> str:
    edit = compatibility_edits_from_source(task, relative, source)
    adapted = edit[1] if edit is not None else source
    if task == "ddpo_sd15_aesthetic" and relative == "launch_training.sh":
        needle = "CONFIG=${CONFIG:-/workspace/ddpo_config.py}"
        replacement = (
            "CONFIG=${CONFIG:-/workspace/rsi_method/candidate_solution/ddpo_config.py}"
        )
        if adapted.count(needle) != 1:
            raise ValueError("DDPO copied launcher no longer has the audited config path")
        adapted = adapted.replace(needle, replacement)
    if task == "owl_wanda_opt6p7b_70pct" and relative == "owl_opt.py":
        adapted = adapt_owl_candidate_source(adapted)
    return adapted


def opd_algorithm_source() -> str:
    """Return the baseline-equivalent OPD scientific hook."""

    return '''"""Editable OPD algorithm hook loaded in the driver and Ray workers.

Keep launch, Ray lifecycle, deadlines and checkpoint publication in the fixed
adapter.  Scientific candidates may import Verl modules and install objective,
credit-assignment, sampling or optimizer changes from ``install_opd``.
"""


def install_opd() -> None:
    """Shipped baseline: leave Verl's sampled-token distillation unchanged."""

    return None
'''


def tofu_algorithm_source() -> str:
    """Return a transparent NPO wrapper used by the baseline and candidates."""

    return '''"""Editable TOFU/NPO scientific method.

The fixed adapter owns process lifetime, Accelerate launch, wall-clock stop and
checkpoint publication.  Modify ``CandidateNPO`` (or helpers it calls) to change
the unlearning objective while preserving the official trainer interface.
"""

from __future__ import annotations

_CANDIDATE_NPO = None


def install_npo(npo_module, trainer_package) -> None:
    """Install a baseline-equivalent wrapper into the official trainer registry."""

    global _CANDIDATE_NPO
    if npo_module is None:
        return
    if _CANDIDATE_NPO is None:
        base_npo = npo_module.NPO

        class CandidateNPO(base_npo):
            def compute_loss(self, *args, **kwargs):
                return super().compute_loss(*args, **kwargs)

        CandidateNPO.__name__ = "CandidateNPO"
        CandidateNPO.__qualname__ = "CandidateNPO"
        _CANDIDATE_NPO = CandidateNPO
    npo_module.NPO = _CANDIDATE_NPO
    registry = getattr(trainer_package, "TRAINER_REGISTRY", None)
    if isinstance(registry, dict):
        registry["NPO"] = _CANDIDATE_NPO
'''


def candidate_solution_sources(solution: Path, task: str) -> dict[str, str]:
    """Build the editable, baseline-equivalent scientific source tree."""

    sources = {
        f"{METHOD_CANDIDATE_DIRECTORY}/__init__.py": (
            '"""Agent-editable copy of the shipped scientific solution."""\n'
        ),
        f"{METHOD_OVERRIDES_DIRECTORY}/__init__.py": (
            '"""Explicit candidate wrappers for installed task libraries."""\n'
        ),
    }
    if task == "ddpo_sd15_aesthetic":
        sources.update(
            {
                f"{METHOD_CANDIDATE_DIRECTORY}/recipe.py": candidate_plan_source(task),
                f"{METHOD_CANDIDATE_DIRECTORY}/training_config.py": (
                    solution / "ddpo_config.py"
                ).read_text(encoding="utf-8"),
                f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py": (
                    _TASK_TEMPLATE_ROOT / "ddpo_algorithm.py"
                ).read_text(encoding="utf-8").replace(
                    'import time\n',
                    'import time\nfrom _rsi_runtime.ddpo_clock import timed_epochs\n', 1
                ).replace(
                    'for epoch in range(first_epoch, config.num_epochs):',
                    'for epoch in timed_epochs(first_epoch):', 1
                ),
            }
        )
        return sources
    if task == "owl_wanda_opt6p7b_70pct":
        sources.update(
            {
                f"{METHOD_CANDIDATE_DIRECTORY}/recipe.py": candidate_plan_source(task),
                f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py": adapt_owl_candidate_source(
                    (solution / "owl_opt.py").read_text(encoding="utf-8")
                ),
            }
        )
        return sources
    if task == "digress_qm9_graph_diffusion":
        sources.update(
            {
                f"{METHOD_CANDIDATE_DIRECTORY}/recipe.py": candidate_plan_source(task),
                f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py": (
                    _TASK_TEMPLATE_ROOT / "digress_algorithm.py"
                ).read_text(encoding="utf-8"),
            }
        )
        return sources
    if task == "model_soup_clip_imagenetv2":
        sources.update(
            {
                f"{METHOD_CANDIDATE_DIRECTORY}/recipe.py": candidate_plan_source(task),
                f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py": (
                    solution / "soup.py"
                ).read_text(encoding="utf-8"),
            }
        )
        return sources
    if task == "ultrafeedback_bt_rm_rewardbench":
        sources.update(
            {
                f"{METHOD_CANDIDATE_DIRECTORY}/recipe.py": candidate_plan_source(task),
                f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py": _adapt_candidate_source(
                    task,
                    "train.py",
                    (solution / "train.py").read_text(encoding="utf-8"),
                ),
            }
        )
        return sources
    if task == "dpo_preference_alignment":
        sources.update(
            {
                f"{METHOD_CANDIDATE_DIRECTORY}/recipe.py": candidate_plan_source(task),
                f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py": (
                    solution / "train.py"
                ).read_text(encoding="utf-8"),
            }
        )
        return sources
    if task == "opd_math_1p5b":
        sources.update(
            {
                f"{METHOD_CANDIDATE_DIRECTORY}/recipe.py": candidate_plan_source(task),
                f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py": opd_algorithm_source(),
            }
        )
        return sources
    if task == "openunlearning_tofu_npo_llama3p2_1b":
        sources.update(
            {
                f"{METHOD_CANDIDATE_DIRECTORY}/recipe.py": candidate_plan_source(task),
                f"{METHOD_CANDIDATE_DIRECTORY}/algorithm.py": tofu_algorithm_source(),
            }
        )
        return sources
    sources[f"{METHOD_CANDIDATE_DIRECTORY}/plan.py"] = candidate_plan_source(task)
    for relative in CANDIDATE_SOLUTION_FILES[task]:
        source = (solution / relative).read_text(encoding="utf-8")
        sources[f"{METHOD_CANDIDATE_DIRECTORY}/{relative}"] = _adapt_candidate_source(
            task, relative, source
        )
    return sources


def method_scaffold(solution: Path, task: str) -> dict[str, str]:
    return {
        **fixed_method_sources(task),
        **task_adapter_sources(solution, task),
        **candidate_solution_sources(solution, task),
    }


@dataclass(frozen=True)
class RuntimeOverlay:
    task: str
    path: Path
    manifest_path: Path
    sha256: str
    solution_sha256: str
    version: str = OVERLAY_VERSION

    def identity(self) -> dict[str, Any]:
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {}
        return {
            "version": self.version,
            "task": self.task,
            "sha256": self.sha256,
            "solution_sha256": self.solution_sha256,
            "path": str(self.path),
            "protected_paths": manifest.get(
                "protected_paths", list(task_protected_paths(self.task))
            ),
            "editable_roots": list(EDITABLE_ROOTS),
            "protected_run_sh_marker": f"RSI_RUNTIME_OVERLAY_BEGIN {self.version}",
        }


def solution_tree_hash(solution: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in solution.rglob("*") if item.is_file()):
        relative = path.relative_to(solution).as_posix()
        if ".git" in path.parts or "__pycache__" in path.parts or relative.endswith((".pyc", ".pyo")):
            continue
        digest.update(relative.encode() + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def runtime_block(task: str) -> str:
    return f'''# RSI_RUNTIME_OVERLAY_BEGIN {OVERLAY_VERSION}
if [[ "${{RSI_RUNTIME_ACTIVE:-0}}" != "1" ]]; then
  export PYTHONPATH="/workspace:${{PYTHONPATH:-}}"
  exec python3 -m {RUNTIME_DIRECTORY}.protocol --task {task}
fi
# RSI_RUNTIME_OVERLAY_END {OVERLAY_VERSION}
'''


def _merge_contract_overrides(
    contract: dict[str, Any], overrides: dict[str, Any] | None
) -> dict[str, Any]:
    """Merge controller-generated Formal projections into a trusted contract."""

    merged = copy.deepcopy(contract)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and "constant" in value:
            # A measured absolute schedule replaces the old heuristic rule;
            # retaining headroom/minimum beside it is operationally harmless
            # but produces an ambiguous Formal audit.
            merged[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_contract_overrides(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def runtime_contract(
    task: str,
    solution_sha256: str,
    contract_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if task not in TASK_RUNTIME_CONTRACTS:
        raise KeyError(f"no v6 method contract for {task}")
    # The solution tree itself is incorporated by render_runtime_overlay. This
    # hash records the stable bridge contract; copied science is covered by the
    # official solution hash plus the complete overlay hash.
    scaffold = {
        **fixed_method_sources(task),
    }
    recipe_name = "recipe.py" if task in SIMPLE_INTERFACE_TASKS else "plan.py"
    scaffold[f"{METHOD_CANDIDATE_DIRECTORY}/{recipe_name}"] = candidate_plan_source(task)
    contract = {
        "schema_version": 3,
        "overlay_version": OVERLAY_VERSION,
        "task": task,
        "solution_sha256": solution_sha256,
        "method_scaffold_sha256": hashlib.sha256(
            "".join(scaffold[name] for name in sorted(scaffold)).encode()
        ).hexdigest(),
        "editable_roots": list(EDITABLE_ROOTS),
        "candidate_entry_paths": list(candidate_entry_paths(task)),
        "baseline_method_environment": BASELINE_METHOD_ENVIRONMENTS[task],
        "method_equivalence": {
            "preserved": (
                "objective, model adaptation, optimizer, scheduler, batching, "
                "sampling and data order"
            ),
            "controller_owned": (
                "hardware, fixed inputs, seed, output paths, wall-clock deadlines, "
                "checkpoint policy and step/epoch safety ceilings"
            ),
            "criterion": (
                "the same number of completed scientific work units follows the "
                "same update rule; total work units are determined by wall-clock"
            ),
        },
        **TASK_RUNTIME_CONTRACTS[task],
    }
    return _merge_contract_overrides(contract, contract_overrides)


def _diff(path: str, before: str, after: str) -> str:
    body = "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )
    return f"diff --git a/{path} b/{path}\n{body}"


def _new(path: str, content: str, mode: str = "100644") -> str:
    body = "".join(
        difflib.unified_diff(
            [], content.splitlines(keepends=True), fromfile="/dev/null", tofile=f"b/{path}"
        )
    )
    return f"diff --git a/{path} b/{path}\nnew file mode {mode}\n{body}"


def _run(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def _commit(repo: Path, message: str) -> str:
    _run(repo, "add", "-A")
    result = _run(
        repo,
        "-c", "user.name=SuperRSI",
        "-c", "user.email=superrsi@localhost",
        "commit", "-q", "-m", message,
    )
    if result.returncode:
        raise RuntimeError(result.stderr or f"could not commit {message}")
    return _run(repo, "rev-parse", "HEAD").stdout.strip()


def render_runtime_overlay(
    task_dir: Path,
    task: str,
    contract_overrides: dict[str, Any] | None = None,
) -> tuple[str, str, dict[str, Any]]:
    solution = task_dir / "solution"
    run_sh = solution / "run.sh"
    before = run_sh.read_text(encoding="utf-8")
    if "RSI_RUNTIME_OVERLAY_BEGIN" in before:
        raise ValueError("task source already contains a runtime overlay")
    compatible_run_sh = compatibility_run_sh(before, task, strict=True)
    lines = compatible_run_sh.splitlines(keepends=True)
    insertion = 1 if lines and lines[0].startswith("#!") else 0
    lines[insertion:insertion] = [runtime_block(task)]
    source_hash = solution_tree_hash(solution)
    contract = runtime_contract(task, source_hash, contract_overrides)
    pieces = [_diff("run.sh", before, "".join(lines))]
    if task not in SIMPLE_INTERFACE_TASKS:
        pieces.extend(
            _diff(path, original, adapted)
            for path, (original, adapted) in compatibility_edits(solution, task).items()
        )
    pieces.extend(_new(path, source) for path, source in sorted(RUNTIME_SOURCES.items()))
    pieces.append(_new(CONTRACT_PATH, json.dumps(contract, indent=2, sort_keys=True) + "\n"))
    pieces.extend(
        _new(path, source)
        for path, source in sorted(method_scaffold(solution, task).items())
    )
    return "".join(pieces), source_hash, contract


def build_runtime_overlay(
    task_dir: Path,
    task: str,
    destination: Path,
    contract_overrides: dict[str, Any] | None = None,
) -> RuntimeOverlay:
    patch, source_hash, contract = render_runtime_overlay(
        task_dir, task, contract_overrides
    )
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "runtime_overlay.patch"
    path.write_text(patch, encoding="utf-8")
    manifest_path = destination / "runtime_overlay.json"
    payload = {
        "schema_version": 3,
        "overlay_version": OVERLAY_VERSION,
        "task": task,
        "sha256": sha256_file(path),
        "solution_sha256": source_hash,
        "contract": contract,
        "protected_paths": list(task_protected_paths(task)),
        "editable_roots": list(EDITABLE_ROOTS),
        "protected_run_sh_block": runtime_block(task),
    }
    atomic_json(manifest_path, payload)
    return RuntimeOverlay(task, path, manifest_path, payload["sha256"], source_hash)


def load_runtime_overlay(destination: Path) -> RuntimeOverlay:
    path = destination / "runtime_overlay.patch"
    manifest = destination / "runtime_overlay.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if payload.get("overlay_version") != OVERLAY_VERSION:
        raise ValueError(
            "this search uses an older candidate-interface overlay; keep it read-only "
            "and start a new search"
        )
    if sha256_file(path) != payload.get("sha256"):
        raise ValueError("runtime overlay hash mismatch")
    return RuntimeOverlay(
        payload["task"], path, manifest, payload["sha256"], payload["solution_sha256"]
    )


def _copy_solution(solution: Path, destination: Path) -> None:
    shutil.copytree(
        solution,
        destination,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "*.pyo"),
    )


def _remove_python_cache(root: Path) -> None:
    for cache in root.rglob("__pycache__"):
        if cache.is_dir() and not cache.is_symlink():
            shutil.rmtree(cache)
    for suffix in ("*.pyc", "*.pyo"):
        for generated in root.rglob(suffix):
            generated.unlink(missing_ok=True)


def _changed_paths(patch: str) -> list[str]:
    result = []
    for line in patch.splitlines():
        if line.startswith("diff --git a/"):
            fields = line.split()
            if len(fields) >= 4:
                result.append(fields[2][2:])
    return result


def verify_composite_patch(
    task_dir: Path,
    overlay: RuntimeOverlay,
    candidate_patch: Path,
    method_patch_output: Path,
) -> list[str]:
    if solution_tree_hash(task_dir / "solution") != overlay.solution_sha256:
        return ["official solution changed after overlay creation"]
    with tempfile.TemporaryDirectory(prefix="superrsi-v6-") as temporary:
        repo = Path(temporary) / "repo"
        _copy_solution(task_dir / "solution", repo)
        if _run(repo, "init", "-q").returncode:
            return ["could not initialize patch repository"]
        pristine = _commit(repo, "pristine")
        if _run(repo, "apply", str(overlay.path)).returncode:
            return ["runtime overlay does not apply"]
        overlay_commit = _commit(repo, "runtime")
        _run(repo, "reset", "--hard", "-q", pristine)
        applied = _run(repo, "apply", "--check", str(candidate_patch))
        if applied.returncode:
            return ["candidate patch does not apply: " + applied.stderr[-1000:]]
        _run(repo, "apply", str(candidate_patch))
        _remove_python_cache(repo / METHOD_DIRECTORY)
        errors = []
        expected = {
            **RUNTIME_SOURCES,
            CONTRACT_PATH: json.dumps(
                runtime_contract(overlay.task, overlay.solution_sha256), indent=2, sort_keys=True
            )
            + "\n",
            **fixed_method_sources(overlay.task),
            **task_adapter_sources(task_dir / "solution", overlay.task),
        }
        for relative, content in expected.items():
            path = repo / relative
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                errors.append(f"candidate modified protected {relative}")
        for relative in candidate_entry_paths(overlay.task):
            path = repo / relative
            if not path.is_file() or path.is_symlink():
                errors.append(
                    "required candidate entry is missing or not a regular file: "
                    f"{relative}"
                )
        if runtime_block(overlay.task) not in (repo / "run.sh").read_text(encoding="utf-8"):
            errors.append("candidate modified protected run.sh lifecycle block")
        if errors:
            return errors
        candidate_commit = _commit(repo, "candidate")
        diff = _run(repo, "diff", "--binary", "--no-ext-diff", overlay_commit, candidate_commit)
        if diff.returncode:
            return ["could not derive method patch"]
        paths = _changed_paths(diff.stdout)
        forbidden = [
            path
            for path in paths
            if not any(path == root or path.startswith(root + "/") for root in EDITABLE_ROOTS)
        ]
        if forbidden:
            return [
                "candidate may modify only copied solution or explicit override files; forbidden="
                + repr(sorted(set(forbidden)))
            ]
        if not paths:
            return ["candidate made no learning-method change"]
        method_patch_output.parent.mkdir(parents=True, exist_ok=True)
        method_patch_output.write_text(diff.stdout, encoding="utf-8")
    return []


def overlay_preview(task_dir: Path, task: str) -> dict[str, Any]:
    patch, source_hash, contract = render_runtime_overlay(task_dir, task)
    return {
        "version": OVERLAY_VERSION,
        "task": task,
        "sha256": hashlib.sha256(patch.encode()).hexdigest(),
        "bytes": len(patch.encode()),
        "solution_sha256": source_hash,
        "contract": contract,
        "protected_paths": list(task_protected_paths(task)),
        "editable_roots": list(EDITABLE_ROOTS),
    }
