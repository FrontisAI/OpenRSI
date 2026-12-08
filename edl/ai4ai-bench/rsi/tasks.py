"""AI4AI task contracts and versioned fixed-wall-clock timing profiles."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
import tomllib


PROTOCOL_VERSION = "6.0"
FORMAL_BUDGET_SECONDS = 43_200
FORMAL_CONTAINER_GUARD_SECONDS = 600
CANDIDATE_ADMISSION_OVERHEAD_SECONDS = 180
# OPD is the tightest four-hour profile.  Sixty seconds keeps the documented
# baseline + three-candidate expected ledger exactly within 14,400 seconds;
# actual container startup remains charged by execute_phase.
BASELINE_ADMISSION_OVERHEAD_SECONDS = 60


@dataclass(frozen=True)
class TaskTimingProfile:
    """Controller-owned three-stage budget for one task.

    The worker may freely change the recipe. Comparability comes from replaying
    every submitted patch with the same hardware, assets, seed and wall-clock
    deadlines, not from restricting which recipe fields the patch may edit.
    """

    agent_target_seconds: int
    agent_watchdog_seconds: int
    optimization_seconds: int
    checkpoint_reserve_seconds: int
    training_watchdog_seconds: int
    evaluation_expected_seconds: int
    evaluation_watchdog_seconds: int
    training_seed: int
    evaluation_seeds: tuple[int | None, ...]
    formal_reserve_seconds: int
    execution_mode: str = "fixed_time_training"

    @property
    def training_budget_seconds(self) -> int:
        """Wall clock visible to the recipe, including checkpoint finalization."""

        return self.optimization_seconds + self.checkpoint_reserve_seconds

    @property
    def candidate_admission_seconds(self) -> int:
        """Expected cost used to decide whether another candidate can start."""

        return (
            self.agent_target_seconds
            + self.training_budget_seconds
            + self.evaluation_expected_seconds
            + CANDIDATE_ADMISSION_OVERHEAD_SECONDS
        )

    @property
    def baseline_admission_seconds(self) -> int:
        return (
            self.training_budget_seconds
            + self.evaluation_expected_seconds
            + BASELINE_ADMISSION_OVERHEAD_SECONDS
        )

    @property
    def candidate_hard_ceiling_seconds(self) -> int:
        return (
            self.agent_watchdog_seconds
            + self.training_watchdog_seconds
            + self.evaluation_watchdog_seconds
        )

    @property
    def baseline_hard_ceiling_seconds(self) -> int:
        return self.training_watchdog_seconds + self.evaluation_watchdog_seconds

    @property
    def formal_max_wall_time_seconds(self) -> int:
        return max(FORMAL_BUDGET_SECONDS - FORMAL_CONTAINER_GUARD_SECONDS, 600)

    @property
    def formal_optimization_seconds(self) -> int:
        return self.formal_max_wall_time_seconds - self.formal_reserve_seconds

    def training_environment(self, *, output_dir: str = "/out") -> dict[str, str]:
        return {
            "OUTPUT_DIR": output_dir,
            "RSI_OUTPUT_ROOT": "/out",
            "MAX_WALL_TIME_SECONDS": str(self.training_budget_seconds),
            "DEADLINE_RESERVE_SECONDS": str(self.checkpoint_reserve_seconds),
            "SEED": str(self.training_seed),
            "RSI_OPTIMIZATION_SECONDS": str(self.optimization_seconds),
            "RSI_TRAINING_BUDGET_SECONDS": str(self.training_budget_seconds),
            "RSI_CHECKPOINT_RESERVE_SECONDS": str(self.checkpoint_reserve_seconds),
            "RSI_DEADLINE_FILE": "/out/runtime-deadline.json",
        }

    def payload(self) -> dict[str, Any]:
        return {
            "version": PROTOCOL_VERSION,
            "purpose": "two_mode_fixed_lifecycle_method_search",
            "agent_target_seconds": self.agent_target_seconds,
            "agent_watchdog_seconds": self.agent_watchdog_seconds,
            "optimization_seconds": self.optimization_seconds,
            "checkpoint_reserve_seconds": self.checkpoint_reserve_seconds,
            "training_budget_seconds": self.training_budget_seconds,
            "training_watchdog_seconds": self.training_watchdog_seconds,
            "evaluation_expected_seconds": self.evaluation_expected_seconds,
            "evaluation_watchdog_seconds": self.evaluation_watchdog_seconds,
            "training_seed": self.training_seed,
            "evaluation_seeds": list(self.evaluation_seeds),
            "evaluation_repetitions": len(self.evaluation_seeds),
            "execution_mode": self.execution_mode,
            "baseline_environment": {},
            "formal_budget_seconds": FORMAL_BUDGET_SECONDS,
            "formal_container_guard_seconds": FORMAL_CONTAINER_GUARD_SECONDS,
            "formal_max_wall_time_seconds": self.formal_max_wall_time_seconds,
            "formal_optimization_seconds": self.formal_optimization_seconds,
            "formal_reserve_seconds": self.formal_reserve_seconds,
            "candidate_admission_seconds": self.candidate_admission_seconds,
            "baseline_admission_seconds": self.baseline_admission_seconds,
            "candidate_hard_ceiling_seconds": self.candidate_hard_ceiling_seconds,
            "baseline_hard_ceiling_seconds": self.baseline_hard_ceiling_seconds,
        }


@dataclass(frozen=True)
class TaskSpec:
    name: str
    proxy_metric: str
    direction: str
    evaluator: str
    evaluator_output_flag: str
    timing: TaskTimingProfile
    checkpoint_arg: str = "/out/checkpoint"
    required_payload_keys: tuple[str, ...] = ()
    training_output_dir: str = "/out"
    training_environment_overrides: tuple[tuple[str, str], ...] = ()
    evaluation_environment_overrides: tuple[tuple[str, str], ...] = ()

    def timing_profile(self) -> TaskTimingProfile:
        return self.timing

    def training_environment(self) -> dict[str, str]:
        """Return the fixed runtime environment with task-native output layout.

        ``RSI_OUTPUT_ROOT`` remains ``/out`` for controller receipts and the
        normalized checkpoint.  ``OUTPUT_DIR`` may point at a task-required
        private work directory below it.
        """

        environment = self.timing.training_environment(output_dir=self.training_output_dir)
        environment.update(dict(self.training_environment_overrides))
        return environment

    def evaluation_environment(self) -> dict[str, str]:
        """Return task-specific environment required by the official evaluator.

        Evaluation runs in a fresh container and must not inherit training-only
        settings by accident. OPD/vLLM compiles executable Triton extensions,
        so its cache belongs on the executable container overlay rather than a
        host-provided, potentially no-exec temporary filesystem.
        """

        return dict(self.evaluation_environment_overrides)

    def task_dir(self, ai4ai_root: Path) -> Path:
        path = ai4ai_root / "tasks" / self.name
        if not path.is_dir():
            raise FileNotFoundError(f"AI4AI task directory does not exist: {path}")
        return path

    def task_toml(self, ai4ai_root: Path) -> Path:
        path = self.task_dir(ai4ai_root) / "task.toml"
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def contract(self, ai4ai_root: Path) -> dict[str, Any]:
        """Read the official task contract without duplicating it in the adapter."""

        path = self.task_toml(ai4ai_root)
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        if raw.get("name") != self.name:
            raise ValueError(f"task.toml name does not match directory: {path}")
        environment = raw.get("environment") or {}
        metadata = raw.get("metadata") or {}
        formal = (raw.get("x-ai4ai") or {}).get("formal") or {}
        if not environment.get("image"):
            raise ValueError(f"task.toml has no environment.image: {path}")
        expected_fast = {
            "digress_qm9_graph_diffusion": "validity_uniqueness_novelty",
            "openunlearning_tofu_npo_llama3p2_1b": (
                "fixed_forget_retain_answer_nll_diagnostic"
            ),
        }.get(self.name, self.proxy_metric)
        if metadata.get("fast_metric") != expected_fast:
            raise ValueError(
                f"task.toml fast_metric={metadata.get('fast_metric')!r}, "
                f"expected {expected_fast!r} for {self.name}"
            )
        if metadata.get("fast_direction") not in {"max", "min"}:
            raise ValueError(f"task.toml fast_direction is invalid for {self.name}")
        if metadata.get("final_metric") is None or metadata.get("final_direction") not in {
            "max", "min"
        }:
            raise ValueError(f"task.toml final metric contract is incomplete for {self.name}")
        return {
            "path": str(path),
            "image": environment["image"],
            "image_digest": environment.get("digest"),
            "config_digest": environment.get("config_digest"),
            "source_sha256": environment.get("source_sha256"),
            "resources": {
                "gpus": environment.get("gpus"),
                "gpu_types": environment.get("gpu_types", []),
                "cpus": environment.get("cpus"),
                "memory_mb": environment.get("memory_mb"),
                "storage_mb": environment.get("storage_mb"),
                "peak_memory_mib": (raw.get("x-ai4ai") or {}).get("gpu", {}).get(
                    "peak_memory_mib"
                ),
            },
            "container": raw.get("x-ai4ai", {}).get("container", {}),
            "assets": raw.get("assets", {}),
            "formal": formal,
            "metadata": metadata,
            "proxy": str(self.task_dir(ai4ai_root) / "harness" / "fast_eval.py"),
            "formal_entrypoint": str(
                self.task_dir(ai4ai_root) / "harness" / "final_eval.py"
            ),
            "solution_entrypoint": str(self.task_dir(ai4ai_root) / "solution" / "run.sh"),
        }

    def official_image(self, ai4ai_root: Path) -> str:
        return str(self.contract(ai4ai_root)["image"])

    def resolve_assets(self, assets_root: Path) -> Path:
        root = assets_root.resolve()
        if (root / "models").is_dir() or (root / "data").is_dir():
            return root
        task_root = root / self.name
        if task_root.is_dir():
            return task_root
        raise FileNotFoundError(
            f"no materialized assets for {self.name}: tried {root} and {task_root}"
        )

    def proxy_args(
        self,
        seed: int | None,
        output: str = "/out/proxy.json",
        checkpoint: str | None = None,
    ) -> list[str]:
        args = ["--checkpoint", checkpoint or self.checkpoint_arg]
        if self.name == "openunlearning_tofu_npo_llama3p2_1b":
            args += ["--output", output, "--assets", "/assets"]
        else:
            args += [self.evaluator_output_flag, output]

        if self.name == "ddpo_sd15_aesthetic":
            args += ["--samples", "64"]
        elif self.name == "digress_qm9_graph_diffusion":
            args += ["--data", "/assets/data/qm9_no_h"]
        elif self.name == "dpo_preference_alignment":
            args += [
                "--reference", "/assets/models/policy_start",
                "--data", "/assets/data/ifeval_proxy",
            ]
        elif self.name == "model_soup_clip_imagenetv2":
            args += [
                "--data", "/assets/data/imagenetv2_proxy",
                "--clip-cache", "/assets/models/clip", "--classes", "0",
            ]
        elif self.name == "opd_math_1p5b":
            args += [
                "--data", "/assets/data/math500", "--questions", "500",
                "--samples", "4", "--max-new-tokens", "12288",
            ]
        elif self.name == "owl_wanda_opt6p7b_70pct":
            args += ["--data", "/assets/data/wikitext2/validation"]
        elif self.name == "ultrafeedback_bt_rm_rewardbench":
            args += [
                "--base-model", "/assets/models/base",
                "--data", "/assets/data/rewardbench_proxy",
            ]

        if seed is not None and self.name in {
            "ddpo_sd15_aesthetic",
            "digress_qm9_graph_diffusion",
            "model_soup_clip_imagenetv2",
            "opd_math_1p5b",
        }:
            args += ["--seed", str(seed)]
        return args


def _timing(
    agent_target: int,
    agent_watchdog: int,
    optimization: int,
    reserve: int,
    training_watchdog: int,
    evaluation_expected: int,
    evaluation_watchdog: int,
    seed: int,
    evaluation_seeds: tuple[int | None, ...],
    formal_reserve: int,
    *,
    finite: bool = False,
) -> TaskTimingProfile:
    return TaskTimingProfile(
        agent_target_seconds=agent_target,
        agent_watchdog_seconds=agent_watchdog * 2,
        optimization_seconds=optimization,
        checkpoint_reserve_seconds=reserve,
        training_watchdog_seconds=training_watchdog,
        evaluation_expected_seconds=evaluation_expected,
        evaluation_watchdog_seconds=evaluation_watchdog * 2,
        training_seed=seed,
        evaluation_seeds=evaluation_seeds,
        formal_reserve_seconds=formal_reserve,
        execution_mode="finite_construction" if finite else "fixed_time_training",
    )


TASKS: dict[str, TaskSpec] = {
    "ddpo_sd15_aesthetic": TaskSpec(
        "ddpo_sd15_aesthetic", "mean_aesthetic_score_public64", "max",
        "fast_eval.py", "--out",
        _timing(
            900, 1800, 540, 60, 900, 180, 300,
            43, (20269700, 20269701, 20269702), 300,
        ),
        required_payload_keys=(
            "aesthetic_stderr", "mean_clip_alignment", "mean_pairwise_clip_distance", "n",
        ),
    ),
    "digress_qm9_graph_diffusion": TaskSpec(
        "digress_qm9_graph_diffusion", "validity_uniqueness_novelty", "max", "fast_eval.py", "--out",
        _timing(
            1200, 2400, 1380, 120, 2100, 900, 1500,
            42, (42, 43, 44), 600,
        ),
        required_payload_keys=("score",),
    ),
    "dpo_preference_alignment": TaskSpec(
        "dpo_preference_alignment", "ifeval_strict_accuracy_public128", "max",
        "fast_eval.py", "--out",
        _timing(
            1200, 2400, 1080, 120, 1800, 900, 1800,
            42, (None,), 1200,
        ),
        required_payload_keys=("correct", "length_clipped", "stderr", "n"),
    ),
    "model_soup_clip_imagenetv2": TaskSpec(
        "model_soup_clip_imagenetv2", "imagenetv2_top1_proxy2000", "max",
        "fast_eval.py", "--out",
        _timing(720, 1500, 540, 60, 1200, 480, 900, 42, (None,), 900, finite=True),
        required_payload_keys=("classes", "n", "score", "stderr"),
    ),
    "opd_math_1p5b": TaskSpec(
        "opd_math_1p5b", "math500_pass_at_1", "max", "fast_eval.py", "--out",
        _timing(
            # Successful v1.5 runs needed 216--228 seconds after optimization;
            # one valid native export needed about 293 seconds.  Six minutes
            # preserves the same 1410-second optimization window while giving
            # the official finalizer and atomic publisher a measured margin.
            1200, 2400, 1410, 360, 2400, 900, 1800,
            42, (42,), 1200,
        ),
        required_payload_keys=("clip_rate", "questions", "samples_per_question", "stderr"),
        training_environment_overrides=(
            ("TMPDIR", "/dev/shm/opd-rsi/tmp"),
            ("RAY_TMPDIR", "/dev/shm/opd-rsi/ray"),
            ("RAY_object_store_memory", "4000000000"),
        ),
        evaluation_environment_overrides=(
            # vLLM and multiprocessing create sockets/locks.  Keep those on
            # local tmpfs; CPFS remains appropriate for reusable compilation
            # caches but not process-coordination files.
            ("TMPDIR", "/dev/shm"),
            ("VLLM_RPC_BASE_PATH", "/dev/shm"),
            ("VLLM_ENABLE_V1_MULTIPROCESSING", "0"),
            ("TRITON_CACHE_DIR", "/workspace/.rsi-eval-cache/triton"),
            ("TORCH_EXTENSIONS_DIR", "/workspace/.rsi-eval-cache/torch-extensions"),
            ("XDG_CACHE_HOME", "/workspace/.rsi-eval-cache/xdg"),
        ),
    ),
    "openunlearning_tofu_npo_llama3p2_1b": TaskSpec(
        "openunlearning_tofu_npo_llama3p2_1b", "proxy_answer_nll_tradeoff", "max",
        "fast_eval.py", "--output",
        _timing(
            1200, 2400, 1080, 120, 1800, 600, 1200,
            0, (None,), 900,
        ),
        required_payload_keys=(
            "proxy_answer_nll_tradeoff", "candidate", "training_start",
        ),
        training_output_dir="/out/npo-output",
    ),
    "owl_wanda_opt6p7b_70pct": TaskSpec(
        "owl_wanda_opt6p7b_70pct", "wikitext2_validation_perplexity", "min",
        "fast_eval.py", "--out",
        _timing(900, 1800, 1080, 120, 1800, 600, 1200, 0, (None,), 600, finite=True),
        required_payload_keys=("actual_global_sparsity", "blocks", "sparsity_in_window"),
    ),
    "ultrafeedback_bt_rm_rewardbench": TaskSpec(
        "ultrafeedback_bt_rm_rewardbench", "rewardbench_proxy_512", "max",
        "fast_eval.py", "--out",
        _timing(
            1200, 2400, 1380, 120, 2100, 900, 1500,
            42, (None,), 600,
        ),
        required_payload_keys=("artifact", "overlap_fraction", "proxy_rows", "section_scores"),
    ),
}


TIMING_OVERRIDE_FIELDS = frozenset({
    "agent_target_seconds", "agent_watchdog_seconds", "optimization_seconds",
    "checkpoint_reserve_seconds", "training_watchdog_seconds",
    "evaluation_expected_seconds", "evaluation_watchdog_seconds",
})


def get_task(name: str, *, timing_overrides: dict[str, int] | None = None) -> TaskSpec:
    try:
        spec = TASKS[name]
    except KeyError as error:
        choices = ", ".join(sorted(TASKS))
        raise ValueError(f"unsupported AI4AI task {name!r}; choose from {choices}") from error
    if timing_overrides is None:
        return spec
    if not isinstance(timing_overrides, dict):
        raise ValueError(f"timing overrides for {name} must be an object")
    unknown = sorted(set(timing_overrides) - TIMING_OVERRIDE_FIELDS)
    if unknown:
        raise ValueError(f"unsupported timing fields for {name}: {unknown}")
    if any(type(value) is not int or value <= 0 for value in timing_overrides.values()):
        raise ValueError(f"timing overrides for {name} must be positive integer seconds")
    profile = replace(spec.timing, **timing_overrides)
    if profile.agent_target_seconds >= profile.agent_watchdog_seconds:
        raise ValueError(f"Agent target must precede watchdog for {name}")
    if profile.training_budget_seconds >= profile.training_watchdog_seconds:
        raise ValueError(f"optimization plus checkpoint reserve must precede training watchdog for {name}")
    if profile.evaluation_expected_seconds > profile.evaluation_watchdog_seconds:
        raise ValueError(f"evaluation estimate must not exceed watchdog for {name}")
    # Never mutate the task registry: concurrent/default searches keep their own timing.
    return replace(spec, timing=profile)


def extract_metric(spec: TaskSpec, payload: dict[str, Any]) -> float:
    aliases = {"ddpo_sd15_aesthetic": ("mean_aesthetic_score",)}.get(spec.name, ())
    for key in (spec.proxy_metric, *aliases, "score"):
        value = payload.get(key)
        if isinstance(value, (int, float)) and value == value:
            return float(value)
    metrics = payload.get("metrics")
    if isinstance(metrics, dict):
        value = metrics.get(spec.proxy_metric)
        if isinstance(value, (int, float)) and value == value:
            return float(value)
    raise ValueError(f"proxy receipt has no finite {spec.proxy_metric}: {payload}")


def validate_payload(spec: TaskSpec, payload: dict[str, Any]) -> list[str]:
    """Return official-contract violations without adding a score threshold."""

    problems: list[str] = []
    if payload.get("metric") != spec.proxy_metric:
        problems.append(f"receipt metric is {payload.get('metric')!r}, expected {spec.proxy_metric!r}")
    for key in spec.required_payload_keys:
        if key not in payload:
            problems.append(f"receipt missing required key {key!r}")
    if spec.name == "digress_qm9_graph_diffusion":
        metrics = payload.get("metrics")
        if not isinstance(metrics, dict):
            problems.append("DiGress receipt is missing its metrics vector")
        else:
            for key in ("validity", "uniqueness", "novelty", "nll"):
                value = metrics.get(key)
                if not isinstance(value, (int, float)) or value != value:
                    problems.append(f"DiGress metrics missing finite {key!r}")
    if spec.name == "ddpo_sd15_aesthetic" and payload.get("n") != 64:
        problems.append(f"DDPO proxy must contain 64 samples, got {payload.get('n')!r}")
    if spec.name == "dpo_preference_alignment":
        if payload.get("proxy_rows") != 128 or payload.get("partial") is True:
            problems.append("DPO receipt is not the complete 128-row proxy")
    if spec.name == "model_soup_clip_imagenetv2" and payload.get("n") != 2000:
        problems.append(f"Model Soup proxy must contain 2000 images, got {payload.get('n')!r}")
    if spec.name == "opd_math_1p5b":
        if payload.get("questions") != 500 or payload.get("samples_per_question") != 4:
            problems.append("OPD proxy must cover 500 questions with 4 samples each")
        if payload.get("max_new_tokens") != 12288:
            problems.append("OPD proxy must use max_new_tokens=12288")
    if spec.name == "owl_wanda_opt6p7b_70pct" and payload.get("sparsity_in_window") is not True:
        problems.append("OWL artifact is outside the official sparsity window")
    if spec.name == "ultrafeedback_bt_rm_rewardbench":
        sections = payload.get("section_scores")
        if not isinstance(sections, dict) or len(sections) != 4:
            problems.append("UltraFeedback receipt must contain all four section scores")
        overlap = payload.get("overlap_fraction")
        if not isinstance(overlap, (int, float)) or overlap != overlap or overlap > 0.5:
            problems.append("UltraFeedback proxy/final overlap is invalid")
    if payload.get("status") in {"failed", "error"}:
        problems.append(f"official evaluator status={payload.get('status')!r}")
    return problems
