"""Deterministic Experience V1 records for AI4AI search nodes.

The implementation intentionally contains no model calls.  Cards, the strategy
board, and operator-specific memory are reproducible projections of controller
state and immutable node artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from typing import Any, Mapping


EXPERIENCE_POLICY_VERSION = "superml-v1-ai4ai-3"

ERROR_TYPES = (
    "agent_timeout",
    "submission_missing",
    "design_infeasible",
    "design_failed",
    "patch_apply_failed",
    "preflight_failed",
    "training_timeout",
    "training_failed",
    "checkpoint_invalid",
    "framework_log_collection_race",
    "evaluation_timeout",
    "evaluation_failed",
    "repair_failed",
    "implementation_not_executed",
    "implementation_review_failed",
    "unknown_failure",
)


# A baseline has two identities.  ``shipped_baseline`` is its immutable tree
# role; the profile below is the scientific method that the shipped code
# actually implements.  Keeping these separate lets OEC retain a stable root
# while comparing later implementations against a meaningful method family.
BASELINE_METHOD_PROFILES: dict[str, dict[str, Any]] = {
    "ddpo_sd15_aesthetic": {
        "family": "on_policy_ddpo",
        "tags": ["lora", "ppo_clipped_update", "aesthetic_reward"],
        "summary": "On-policy DDPO with LoRA, aesthetic reward, and PPO-style clipped updates.",
        "evidence": ["solution/train.py: ddpo_lora_ppo and PPO update", "solution/ddpo_config.py: LoRA policy"],
    },
    "digress_qm9_graph_diffusion": {
        "family": "discrete_graph_diffusion",
        "tags": ["graph_transformer", "discrete_transition", "molecule_generation"],
        "summary": "Discrete graph diffusion with a graph transformer for QM9 molecule generation.",
        "evidence": ["solution/train.py: discrete graph diffusion and graph transformer", "solution/run.sh: diffusion configuration"],
    },
    "dpo_preference_alignment": {
        "family": "reference_based_pairwise_dpo",
        "tags": ["frozen_reference", "sigmoid_loss", "lora"],
        "summary": "Reference-based pairwise DPO with sigmoid loss and a LoRA policy.",
        "evidence": ["solution/train.py: sigmoid DPO loss and frozen reference", "solution/train.py: LoRA adapter"],
    },
    "model_soup_clip_imagenetv2": {
        "family": "uniform_weight_average_soup",
        "tags": ["all_ingredients", "convex_combination", "no_selection"],
        "summary": "Uniformly averages all supplied ingredient checkpoints without ingredient selection.",
        "evidence": ["solution/soup.py: SELECTION_RULE=uniform", "solution/soup.py: equal weighting of all ingredients"],
    },
    "opd_math_1p5b": {
        "family": "sampled_token_on_policy_distillation",
        "tags": ["k1_loss", "teacher_topk", "policy_gradient"],
        "summary": "Sampled-token on-policy distillation using a top-k teacher target and policy-gradient term.",
        "evidence": ["solution/train.py: sampled_token_on_policy_distillation", "solution/train.py: k1 loss and teacher top-k"],
    },
    "openunlearning_tofu_npo_llama3p2_1b": {
        "family": "npo_with_retain_nll",
        "tags": ["reference_based_npo", "retain_nll", "forget_retain_tradeoff"],
        "summary": "Reference-based NPO forget loss combined with a retain-set NLL anchor.",
        "evidence": ["solution/train.py: NPO forget objective", "solution/train.py: retain NLL anchor"],
    },
    "owl_wanda_opt6p7b_70pct": {
        "family": "activation_aware_owl_wanda",
        "tags": ["activation_scaling", "layerwise_allocation", "no_finetuning"],
        "summary": "OWL layerwise sparsity allocation with activation-aware Wanda pruning and no finetuning.",
        "evidence": ["solution/prune.py: activation-aware Wanda metric", "solution/owl_opt.py: OWL sparsity allocation"],
    },
    "ultrafeedback_bt_rm_rewardbench": {
        "family": "bradley_terry_pairwise_reward_model",
        "tags": ["scalar_reward_head", "lora", "pairwise_preference"],
        "summary": "LoRA reward model with a scalar head trained by Bradley-Terry pairwise preference loss.",
        "evidence": ["solution/train.py: Bradley-Terry pairwise loss", "solution/train.py: scalar reward head and LoRA"],
    },
}


def baseline_method_profile(task: str) -> dict[str, Any]:
    """Return a copy of the audited scientific identity of one shipped method."""

    if task not in BASELINE_METHOD_PROFILES:
        raise KeyError(f"baseline method profile is missing for task {task!r}")
    profile = BASELINE_METHOD_PROFILES[task]
    return {
        "schema_version": 1,
        "node_role": "shipped_baseline",
        "task": task,
        "family": str(profile["family"]),
        "tags": list(profile["tags"]),
        "summary": str(profile["summary"]),
        "evidence": list(profile["evidence"]),
    }


METHOD_FAMILY_PRIORITY = (
    "objective",
    "sampling_data",
    "optimizer_update",
    "schedule",
    "batch_efficiency",
    "regularization_capacity",
    "ensemble_search",
    "pruning_sparsity",
    "unlearning_retention",
    "evaluation_alignment",
    "runtime_artifact",
)

METHOD_FAMILY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "objective": (
        "objective", "loss", "reward", "kl", "kullback", "dpo", "npo", "ppo",
        "policy gradient", "cross entropy", "contrastive", "preference",
    ),
    "sampling_data": (
        "sampling", "sampler", "sample", "dataset", "data loader", "dataloader",
        "prompt", "curriculum", "augmentation", "negative mining", "replay buffer",
    ),
    "optimizer_update": (
        "optimizer", "learning rate", "learning_rate", "gradient", "momentum",
        "adam", "weight decay", "beta1", "beta2", "clip_grad", "update rule",
    ),
    "schedule": (
        "scheduler", "schedule", "warmup", "cosine", "anneal", "timestep",
        "epoch", "max_steps", "max_epochs", "deadline fraction",
    ),
    "batch_efficiency": (
        "batch", "accumulation", "cache", "throughput", "mixed precision",
        "gradient checkpoint", "flash attention", "precompute", "vectorize",
    ),
    "regularization_capacity": (
        "regularization", "dropout", "lora", "adapter", "rank", "capacity",
        "architecture", "layer", "ema", "exponential moving average",
    ),
    "ensemble_search": (
        "ensemble", "model soup", "soup", "blend", "affine", "coefficient",
        "weight space", "greedy soup", "averaging",
    ),
    "pruning_sparsity": (
        "prune", "pruning", "sparse", "sparsity", "wanda", "mask", "saliency",
    ),
    "unlearning_retention": (
        "unlearn", "forget", "retain", "retention", "extraction", "model utility",
        "tofu", "negative preference",
    ),
    "evaluation_alignment": (
        "proxy", "evaluation", "evaluator", "validation", "inference", "grader",
        "alignment", "checkpoint selection", "metric",
    ),
    "runtime_artifact": (
        "checkpoint", "export", "serialization", "artifact", "runtime", "resume",
        "load_state_dict", "save_pretrained",
    ),
}

# Each entry maps a method family to phrases used to classify a task-local mechanism.
TASK_METHOD_FAMILY_RULES: dict[
    str, tuple[tuple[str, tuple[str, ...]], ...]
] = {
    "ddpo_sd15_aesthetic": (
        ("reward_advantage_estimation", ("per-prompt", "per_prompt", "advantage", "reward normalization", "reward shaping", "stat tracker", "stat_tracking")),
        ("sampler_trajectory", ("ddim", "sample_steps", "sampling steps", "guidance_scale", "guidance scale", "eta=", "trajectory noise", "inference steps")),
        ("ppo_update_rule", ("ppo clip", "clip_range", "clip range", "trust region", "num_inner_epochs", "inner epochs", "importance ratio", "policy gradient")),
        ("workload_cadence", ("samples_per_epoch", "sample_batch_size", "timestep_fraction", "epoch cadence", "update cycles", "work unit", "throughput ladder")),
        ("optimizer_schedule", ("learning rate", "learning_rate", "warmup", "cosine", "lr anneal", "lr schedule")),
        ("model_capacity", ("lora rank", "lora_r", "adapter rank", "rank-", "capacity change")),
        ("checkpoint_selection", ("champion", "challenger", "best checkpoint", "checkpoint selection", "weight averaging", "ema")),
    ),
    "digress_qm9_graph_diffusion": (
        ("diffusion_objective_sampling", ("diffusion timestep", "timestep sampling", "importance sampling", "diffusion_steps", "diffusion steps", "noise schedule", "elbo", "transition")),
        ("weight_averaging", ("exponential moving average", "ema", "averaged weights", "shadow weights")),
        ("optimizer_choice", ("nadam", "amsgrad", "optimizer choice", "replace adamw", "switch from adamw")),
        ("learning_rate_schedule", ("learning rate", "learning-rate", "warmup", "cosine", "lr schedule")),
        ("training_throughput", ("validation cadence", "skip validation", "sampling interval", "pre-batched", "prebatched", "batch 1024", "throughput", "wandb")),
        ("model_architecture", ("graphtransformer", "architecture", "layers", "hidden", "capacity")),
        ("generation_sampling", ("molecular sampling", "sample generation", "validity", "uniqueness", "novelty")),
        ("checkpoint_selection", ("best checkpoint", "checkpoint selection", "lightning checkpoint", "export")),
    ),
    "dpo_preference_alignment": (
        ("preference_objective", ("sigmoid_norm", "loss_type", "ipo", "rpo", "sft anchor", "chosen-nll", "chosen nll", "preference loss", "dpo beta")),
        ("reference_computation", ("precompute_ref_log_probs", "precompute ref", "reference forward", "frozen reference")),
        ("sequence_data_policy", ("max_length", "max length", "truncation", "tokenized length", "data curation", "dataset filter")),
        ("batch_update_cadence", ("gradient_accumulation", "gradient accumulation", "pairs/step", "pairs per", "optimizer steps", "effective batch")),
        ("optimizer_schedule", ("learning rate", "learning_rate", "warmup", "cosine", "lr schedule")),
        ("adapter_capacity", ("lora rank", "lora_r", "adapter rank", "alpha/r")),
    ),
    "model_soup_clip_imagenetv2": (
        ("ingredient_selection", ("greedy soup", "ingredient selection", "rank ingredients", "best single", "subset", "keep it only")),
        ("coefficient_optimization", ("coordinate ascent", "coordinate refinement", "coefficient", "simplex", "line search", "weight-space", "weight vector")),
        ("surrogate_objective", ("cross entropy", "ce-fit", "margin surrogate", "differentiable", "hard-label", "hard label")),
        ("representation_caching", ("logit cache", "cached logits", "feature cache", "cached features", "one forward pass per ingredient")),
        ("robust_selection", ("split-half", "bootstrap", "confirmation", "statistical", "variance", "noise-aware")),
        ("affine_extrapolation", ("affine hull", "negative weights", "sum(w)=1", "extrapolation")),
        ("artifact_construction", ("state dict construction", "state_dict construction", "model merge", "streaming merge")),
    ),
    "opd_math_1p5b": (
        ("distillation_objective", ("forward_kl_topk", "reverse-kl", "reverse kl", "teacher kl", "distillation loss", "loss_mode", "k1")),
        ("outcome_reward_gating", ("correctness reward", "reward-gated", "rule reward", "grpo", "ground truth", "outcome signal")),
        ("teacher_trace_rejection", ("teacher trace", "rejection fine", "rejection sampling", "rest", "expert trace", "accepted solutions")),
        ("rollout_sampling", ("rollout temperature", "top_p", "responses per prompt", "student rollouts", "generation_update_round")),
        ("teacher_support_coverage", ("top-k", "topk", "teacher tokens", "target support", "probability mass")),
        ("batch_update_cadence", ("ppo_epochs", "optimizer steps", "effective batch", "gradient accumulation", "micro batch")),
        ("optimizer_schedule", ("actor_lr", "learning rate", "warmup", "cosine", "lr schedule")),
    ),
    "openunlearning_tofu_npo_llama3p2_1b": (
        ("forget_objective", ("simnpo", "reference-free", "forget loss", "gradient ascent", "hinge loss", "npo gate", "forget gradient")),
        ("retention_anchor", ("retain kl", "retain nll", "retain-nll", "kl anchor", "anchor model", "utility retention", "retain term")),
        ("tradeoff_control", ("npo_beta", "npo_alpha", "npo_gamma", "retain_gamma", "alpha=", "beta=", "gamma=", "objective rebalance", "force-balance", "tradeoff")),
        ("target_data_construction", ("refusal", "forget prompt", "answer span", "span", "retain90", "forget10")),
        ("gradient_interference", ("gradient surgery", "project gradient", "orthogonal", "pcgrad", "gradient conflict")),
        ("parameter_localization", ("layer selection", "selective layer", "lora", "adapter", "parameter subset")),
    ),
    "owl_wanda_opt6p7b_70pct": (
        ("second_order_pruning", ("sparsegpt", "hessian", "cholesky", "error compensation", "percdamp")),
        ("activation_aware_pruning", ("wanda", "activation-aware", "activation aware", "scaler_row", "saliency")),
        ("sparsity_allocation", ("sparsity allocation", "layer allocation", "global quota", "uniform 70", "outlier ratio", "sensitivity pass")),
        ("calibration_estimation", ("calibration", "c4 windows", "calibration_samples", "gram h", "forward hooks")),
        ("weight_reconstruction", ("least-squares", "least squares", "reconstruction", "refit", "surviving weights", "cg")),
        ("post_prune_recovery", ("fine-tune", "finetune", "knowledge distillation", "distillation", "frozen-mask", "recovery training")),
        ("execution_efficiency", ("one decoder layer per unit", "layer-wise", "layerwise", "cache", "offload", "memory")),
    ),
    "ultrafeedback_bt_rm_rewardbench": (
        ("pairwise_objective", ("bradley-terry", "bradley terry", "bt_margin", "pairwise loss", "margin")),
        ("reward_scale_calibration", ("reward_standardize", "reward centering", "reward_centering", "whiten", "reward scale")),
        ("data_pair_weighting", ("refusal", "pair transform", "filter", "reweight", "hard pair", "section")),
        ("batch_update_cadence", ("gradient_accumulation", "gradient accumulation", "optimizer steps", "effective batch", "micro_batch")),
        ("weight_averaging", ("polyak", "weight-ema", "weight ema", "ema")),
        ("adapter_capacity", ("lora rank", "lora_r", "adapter rank", "capacity change")),
    ),
}


def finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def direction_aligned(value: Any, direction: str) -> float | None:
    number = finite_float(value)
    if number is None:
        return None
    return number if direction == "max" else -number


def positive_delta(child: Any, parent: Any, direction: str) -> float | None:
    child_value = direction_aligned(child, direction)
    parent_value = direction_aligned(parent, direction)
    if child_value is None or parent_value is None:
        return None
    return child_value - parent_value


def _compact_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _proposal_text(proposal: Mapping[str, Any] | None, patch_text: str) -> str:
    proposal = proposal or {}
    fields: list[str] = []
    for key in ("hypothesis", "mechanism"):
        fields.append(_compact_text(proposal.get(key)))
    for key in ("change_categories", "changed_components"):
        value = proposal.get(key)
        if isinstance(value, (list, tuple)):
            fields.extend(_compact_text(item) for item in value)
    run_params = proposal.get("run_params")
    if isinstance(run_params, Mapping):
        fields.append(json.dumps(run_params, sort_keys=True, ensure_ascii=False))
    fields.append(patch_text)
    return "\n".join(fields).lower()


def _classification_sources(
    proposal: Mapping[str, Any] | None, patch_text: str
) -> tuple[tuple[str, str, float], ...]:
    """Return weighted, deterministic evidence sources for family detection."""

    proposal = proposal or {}

    def joined(key: str) -> str:
        value = proposal.get(key)
        if isinstance(value, (list, tuple)):
            return "\n".join(_compact_text(item) for item in value).lower()
        if isinstance(value, Mapping):
            return json.dumps(value, sort_keys=True, ensure_ascii=False).lower()
        return _compact_text(value).lower()

    # Explicit change declarations dominate prose.  The hypothesis often
    # discusses rejected ancestors, while a cumulative patch necessarily
    # contains inherited baseline/runtime vocabulary, so those sources receive
    # only weak influence.
    return (
        ("changed_components", joined("changed_components"), 8.0),
        ("change_categories", joined("change_categories"), 6.0),
        ("mechanism", joined("mechanism"), 3.0),
        ("run_params", joined("run_params"), 2.0),
        ("hypothesis", joined("hypothesis"), 0.25),
        ("patch", patch_text.lower(), 0.05),
    )


def detect_method_profile(
    proposal: Mapping[str, Any] | None,
    patch_text: str,
    *,
    task: str | None = None,
    baseline: bool = False,
) -> dict[str, Any]:
    """Classify a node into one task-local family plus cross-task tags."""

    if baseline:
        profile = (
            baseline_method_profile(str(task))
            if str(task or "") in BASELINE_METHOD_PROFILES
            else {
                "family": "shipped_baseline",
                "tags": [],
                "evidence": [],
            }
        )
        return {
            "family": profile["family"],
            "tags": profile["tags"],
            "matched_phrases": profile["evidence"],
            "family_candidates": [
                {
                    "family": profile["family"],
                    "score": None,
                    "matched_phrases": profile["evidence"],
                }
            ],
        }

    full_text = _proposal_text(proposal, "")
    if not full_text.strip():
        full_text = patch_text.lower()
    tags = [
        family
        for family in METHOD_FAMILY_PRIORITY
        if any(keyword in full_text for keyword in METHOD_FAMILY_KEYWORDS[family])
    ]
    rules = TASK_METHOD_FAMILY_RULES.get(str(task or ""), ())
    ranked: list[tuple[float, int, str, tuple[str, ...]]] = []
    for priority, (family, keywords) in enumerate(rules):
        score = 0.0
        matches: set[str] = set()
        for _source_name, source_text, source_weight in _classification_sources(
            proposal, patch_text
        ):
            if not source_text:
                continue
            for keyword in keywords:
                if keyword in source_text:
                    # Longer phrases carry slightly more evidence than a lone
                    # generic token such as "alpha" or "optimizer".
                    score += source_weight * (1.0 + 0.1 * min(keyword.count(" "), 3))
                    matches.add(keyword)
        if score > 0:
            ranked.append((score, -priority, family, tuple(sorted(matches))))
    ranked.sort(reverse=True)
    if ranked:
        _score, _priority, family, matches = ranked[0]
    else:
        family = (
            "other_method"
            if rules
            else ("+".join(tags[:3]) if tags else "unknown")
        )
        matches = ()
    return {
        "family": family,
        "tags": tags,
        "matched_phrases": list(matches),
        "family_candidates": [
            {
                "family": candidate_family,
                "score": candidate_score,
                "matched_phrases": list(candidate_matches),
            }
            for candidate_score, _candidate_priority, candidate_family, candidate_matches in ranked[:3]
        ],
    }


def normalize_error_type(owner: Mapping[str, Any]) -> str | None:
    """Classify a failed controller record using the search error vocabulary."""

    if owner.get("valid") is True:
        return None
    attempts = owner.get("attempts") or []
    latest = attempts[-1] if isinstance(attempts, list) and attempts else {}
    failure_stage = str(
        latest.get("failure_stage") or owner.get("failure_stage") or ""
    ).lower()
    phase_map = {}
    if isinstance(latest, Mapping):
        phase_map.update(latest.get("phases") or {})
    phase_map.update(owner.get("phases") or {})
    error_parts = [failure_stage]
    error_parts.extend(str(value) for value in (latest if latest else owner).get("errors") or [])
    # Never classify a new failure from a repair report quoting an older one.
    current = latest if latest else owner
    error_parts.extend(str(value) for key, value in (current.get("diagnostics") or {}).items()
                       if failure_stage and failure_stage in key and "repair" not in key)
    error_text = " ".join(error_parts).lower()

    def timed_out(name: str) -> bool:
        phase = phase_map.get(name) or {}
        return bool(phase.get("timed_out")) or "timeout" in str(phase.get("exit_reason", "")).lower()

    if timed_out("agent") or ("agent" in failure_stage and "timeout" in error_text):
        return "agent_timeout"
    if any(token in error_text for token in ("did not submit", "submission missing", "proposal.json is missing")):
        return "submission_missing"
    if failure_stage == "agent_design":
        if (owner.get("proposal") or {}).get("infeasible_reason"):
            return "design_infeasible"
        return "design_failed"
    if failure_stage == "implementation_review":
        if owner.get("implementation_executed") is False:
            return "implementation_not_executed"
        return "implementation_review_failed"
    if "repair" in failure_stage:
        return "repair_failed"
    if not failure_stage and "patch" in error_text and any(token in error_text for token in ("apply", "conflict", "does not apply")):
        return "patch_apply_failed"
    if "preflight" in failure_stage or (not failure_stage and "preflight" in error_text):
        return "preflight_failed"
    if (
        "filenotfounderror" in error_text
        and "_rsi_runtime/executor.py" in error_text
        and "rglob" in error_text
    ):
        return "framework_log_collection_race"

    checkpoint_error = "checkpoint" in error_text and any(
        token in error_text
        for token in ("invalid", "missing", "not found", "load", "incompatible", "no frozen")
    )
    if "training" in failure_stage:
        if timed_out("training") or "timeout" in error_text:
            return "training_timeout"
        # A crashed trainer naturally produces no checkpoint. That consequence
        # must not replace the actual execution failure with checkpoint_invalid.
        if "task process exited with code" in error_text:
            return "training_failed"
        if checkpoint_error:
            return "checkpoint_invalid"
        return "training_failed"
    if "evaluation" in failure_stage:
        if timed_out("evaluation") or "timeout" in error_text:
            return "evaluation_timeout"
        if checkpoint_error:
            return "checkpoint_invalid"
        return "evaluation_failed"
    if checkpoint_error:
        return "checkpoint_invalid"
    if "train" in error_text:
        return "training_failed"
    if timed_out("evaluation"):
        return "evaluation_timeout"
    if "evaluator" in error_text or "evaluation" in error_text:
        return "evaluation_failed"
    if "repair" in error_text:
        return "repair_failed"
    return "unknown_failure"


def attempt_failures(owner: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Keep recovered failures too; phase-local evidence has precedence."""
    result = []
    attempts = owner.get("attempts") or []
    for index, attempt in enumerate(attempts):
        if not attempt.get("failure_stage") and not attempt.get("errors"):
            continue
        result.append({
            "attempt_id": attempt.get("attempt_id", index + 1),
            "failure_stage": attempt.get("failure_stage"),
            "error_type": normalize_error_type(dict(attempt, valid=False, attempts=[])),
            "errors": list(attempt.get("errors") or []),
            "diagnostics": {key: value for key, value in (attempt.get("diagnostics") or {}).items()
                            if str(attempt.get("failure_stage") or "__none__") in key and "repair" not in key},
            "exception_source": phase_exception(attempt),
            "recovered": bool(owner.get("valid")) or any(a.get("valid") for a in attempts[index+1:]),
            "repair_attempt_id": attempts[index+1].get("attempt_id", index+2) if index+1 < len(attempts) else None,
            "repair_report": attempt.get("repair_report"),
            "infrastructure_error": attempt.get("infrastructure_error"),
        })
    owner_failure = owner.get("failure_stage")
    represented = any(item.get("failure_stage") == owner_failure for item in result)
    if owner.get("valid") is not True and owner_failure and not represented:
        result.append({
            "attempt_id": None,
            "failure_stage": owner_failure,
            "error_type": normalize_error_type(owner),
            "errors": list(owner.get("scientific_errors") or owner.get("errors") or []),
            "recovered": False,
        })
    return result


def phase_exception(attempt: Mapping[str, Any]) -> dict[str, str] | None:
    """Identify the actual phase exception before outer CalledProcessError wrappers."""
    phase = str(attempt.get("failure_stage") or "__none__")
    diagnostics = attempt.get("diagnostics") or {}
    fallback = None
    for key in sorted(diagnostics, key=lambda key: ("native" not in key, "-out" not in key, key)):
        if phase not in key or "repair" in key:
            continue
        for line in str(diagnostics[key]).splitlines():
            if re.match(r"^(?:[\w.]+\.)?\w*(?:Error|Exception):", line):
                value = {"log": key, "exception": line}
                if "CalledProcessError:" not in line and "ProtocolError:" not in line:
                    return value
                fallback = fallback or value
    return fallback


def _phase_elapsed(owner: Mapping[str, Any], phase: str) -> float:
    value = finite_float((owner.get("phases") or {}).get(phase, {}).get("elapsed_seconds"))
    if value is not None:
        return value
    total = 0.0
    for attempt in owner.get("attempts") or []:
        if not isinstance(attempt, Mapping):
            continue
        amount = finite_float((attempt.get("phases") or {}).get(phase, {}).get("elapsed_seconds"))
        if amount is not None:
            total += amount
    return total


def _generation(owner: Mapping[str, Any], cards_by_id: Mapping[int, Mapping[str, Any]]) -> int:
    parents = [int(value) for value in owner.get("parent_ids") or []]
    if not parents:
        return 0
    return 1 + max(int((cards_by_id.get(parent) or {}).get("generation", 0)) for parent in parents)


def _patch_sha256(patch_text: str) -> str | None:
    if not patch_text:
        return None
    return hashlib.sha256(patch_text.encode("utf-8")).hexdigest()


def scientific_operation(owner: Mapping[str, Any], *, baseline: bool = False) -> str:
    """Return the scientific search operation instead of an execution-layer alias."""

    if baseline:
        return "baseline"
    plan = owner.get("action_plan")
    receipt = owner.get("selection_receipt")
    candidates = (
        plan.get("operation") if isinstance(plan, Mapping) else None,
        receipt.get("requested_mode") if isinstance(receipt, Mapping) else None,
        owner.get("mode"),
    )
    aliases = {
        "improve_direction": "improve",
        "improve": "improve",
        "new_direction": "new_direction",
        "crossover/component_transfer": "crossover",
        "component_transfer": "crossover",
        "crossover": "crossover",
        "draft": "draft",
    }
    for candidate in candidates:
        normalized = aliases.get(str(candidate or "").strip())
        if normalized:
            return normalized
    return "unknown"


def evaluation_facts(owner: Mapping[str, Any]) -> dict[str, Any]:
    """Return honest repeat statistics from one evaluator payload."""

    evaluation = (
        owner.get("evaluation") or owner.get("payload") or {}
    )
    runs = evaluation.get("runs") if isinstance(evaluation, Mapping) else []
    metrics = [
        finite_float(run.get("metric"))
        for run in (runs or [])
        if isinstance(run, Mapping) and run.get("valid") is not False
    ]
    metrics = [value for value in metrics if value is not None]
    variance = finite_float(evaluation.get("metric_variance")) if isinstance(evaluation, Mapping) else None
    if len(metrics) < 2:
        variance = None
        status = "not_estimated_single_evaluation" if len(metrics) == 1 else "unavailable"
    else:
        if variance is None:
            mean = sum(metrics) / len(metrics)
            variance = sum((value - mean) ** 2 for value in metrics) / len(metrics)
        status = "estimated_from_repeated_evaluations"
    return {
        "evaluation_run_count": len(metrics),
        "evaluation_metrics": metrics,
        "metric_variance": variance,
        "metric_variance_status": status,
    }


def build_experience_card(
    *,
    owner: Mapping[str, Any],
    direction: str,
    previous_cards: list[dict[str, Any]],
    patch_text: str = "",
    task: str | None = None,
    baseline: bool = False,
) -> dict[str, Any]:
    """Project one controller node into a deterministic Experience V1 card."""

    node_id = 0 if baseline else int(owner.get("node_id", -1))
    cards_by_id = {int(card["node_id"]): card for card in previous_cards}
    parents = [] if baseline else [int(value) for value in owner.get("parent_ids") or []]
    parent_scores = [
        finite_float((cards_by_id.get(parent) or {}).get("score")) for parent in parents
    ]
    parent_scores = [value for value in parent_scores if value is not None]
    parent_reference = None
    if parent_scores:
        parent_reference = max(parent_scores) if direction == "max" else min(parent_scores)
    proposal = owner.get("proposal") if isinstance(owner.get("proposal"), Mapping) else {}
    planned_profile = detect_method_profile(
        proposal,
        patch_text,
        task=task,
        baseline=baseline,
    )
    review = owner.get("implementation_review")
    if not isinstance(review, Mapping):
        review = {}
    review_implementation = (
        review.get("implementation")
        if isinstance(review.get("implementation"), Mapping)
        else {}
    )
    review_family = (
        review.get("family") if isinstance(review.get("family"), Mapping) else {}
    )
    review_available = review.get("review_status") in {"complete", "failed"}
    method_profile = dict(planned_profile)
    if review_available:
        method_profile.update(
            {
                "family": str(
                    review_family.get("name")
                    or review.get("actual_method_family")
                    or planned_profile["family"]
                ),
                "tags": list(
                    review_implementation.get("method_tags")
                    or review.get("actual_method_tags")
                    or planned_profile["tags"]
                ),
                "matched_phrases": list(review.get("evidence") or []),
                "family_candidates": [
                    {"family": family, "score": None, "matched_phrases": []}
                    for family in (
                        review_family.get("closest")
                        or review.get("closest_existing_families")
                        or []
                    )
                ],
            }
        )
    method_family = str(method_profile["family"])
    family_count = sum(
        card.get("method_family") == method_family for card in previous_cards
    )
    novelty = 1.0 / math.sqrt(1.0 + family_count)
    metric = finite_float(owner.get("metric"))
    evaluation = evaluation_facts(owner)
    technical_valid = bool(owner.get("technical_valid", owner.get("valid"))) and metric is not None
    implementation_executed = (
        True if baseline else owner.get("implementation_executed", technical_valid)
    )
    valid = technical_valid
    valid = valid and metric is not None
    error_type = None if valid else normalize_error_type(owner)
    controller_status = str(owner.get("status") or ("complete" if baseline else "unknown"))
    status = "valid" if valid else ("failed" if controller_status == "complete" else controller_status)
    if not baseline and review.get("review_status") == "incomplete":
        status = "review_incomplete"
    direct_agent_seconds = finite_float(
        (owner.get("phases") or {}).get("agent", {}).get("elapsed_seconds")
    )
    agent_seconds = direct_agent_seconds or 0.0
    if direct_agent_seconds is None:
        agent_seconds = sum(
            finite_float((attempt.get("phases") or {}).get("agent", {}).get("elapsed_seconds"))
            or 0.0
            for attempt in owner.get("attempts") or []
            if isinstance(attempt, Mapping) and attempt.get("kind") != "repair_replay"
        )
    training_seconds = _phase_elapsed(owner, "training")
    evaluation_seconds = _phase_elapsed(owner, "evaluation")
    repair_seconds = sum(
        finite_float((attempt.get("phases") or {}).get("agent", {}).get("elapsed_seconds")) or 0.0
        for attempt in owner.get("attempts") or []
        if isinstance(attempt, Mapping) and attempt.get("kind") == "repair_replay"
    )
    implementation_review_seconds = _phase_elapsed(owner, "implementation_review")
    total_seconds = finite_float(owner.get("elapsed_seconds"))
    if total_seconds is None:
        total_seconds = (
            agent_seconds
            + training_seconds
            + evaluation_seconds
            + repair_seconds
            + implementation_review_seconds
        )
    selection_receipt = owner.get("selection_receipt")
    if not isinstance(selection_receipt, Mapping):
        selection_receipt = None
    fitness_audit = owner.get("fitness_audit")
    if not isinstance(fitness_audit, Mapping):
        fitness_audit = None
    card = {
        "schema_version": 1,
        "experience_policy_version": EXPERIENCE_POLICY_VERSION,
        "task": task,
        "node_id": node_id,
        "operation": scientific_operation(owner, baseline=baseline),
        "node_role": "shipped_baseline" if baseline else "candidate",
        "parent_ids": parents,
        "generation": _generation(owner, cards_by_id),
        "score": metric,
        "evaluation_run_count": evaluation["evaluation_run_count"],
        "evaluation_metrics": evaluation["evaluation_metrics"],
        "metric_variance": evaluation["metric_variance"],
        "metric_variance_status": evaluation["metric_variance_status"],
        "direction": direction,
        "direction_aligned_score": direction_aligned(metric, direction),
        "delta_vs_parent": positive_delta(metric, parent_reference, direction),
        "valid": valid,
        "technical_valid": technical_valid,
        "scientific_valid": valid if implementation_executed is not None else None,
        "implementation_executed": implementation_executed,
        "implementation_review_status": "baseline_audited" if baseline else review.get("review_status"),
        "plan_alignment": "baseline" if baseline else review.get("plan_alignment"),
        "status": status,
        "controller_status": controller_status,
        "failure_stage": (
            (owner.get("attempts") or [{}])[-1].get("failure_stage")
            if owner.get("attempts")
            else owner.get("failure_stage")
        ),
        "error_type": error_type,
        "attempt_failures": attempt_failures(owner),
        "rank": None,
        "refreshed_best": bool(owner.get("improved_global_best")),
        "current_best": False,
        "phase_seconds": {
            "agent": agent_seconds,
            "training": training_seconds,
            "evaluation": evaluation_seconds,
            "repair": repair_seconds,
            "implementation_review": implementation_review_seconds,
            "total": total_seconds,
        },
        "hypothesis": str(proposal.get("hypothesis") or ""),
        "mechanism": str(proposal.get("mechanism") or ""),
        "changed_components": list(proposal.get("changed_components") or []),
        "change_categories": list(proposal.get("change_categories") or []),
        "run_params": dict(proposal.get("run_params") or {}),
        "planned_method_family": str(planned_profile["family"]),
        "method_family": method_family,
        "method_tags": list(method_profile["tags"]),
        "method_family_matches": list(method_profile["matched_phrases"]),
        "method_family_candidates": list(method_profile["family_candidates"]),
        "actual_summary": (
            baseline_method_profile(str(task))["summary"]
            if baseline and str(task or "") in BASELINE_METHOD_PROFILES
            else review_implementation.get("summary") or review.get("actual_summary")
        ),
        "actual_changed_components": (
            []
            if baseline
            else list(
                review_implementation.get("changed_components")
                or review.get("actual_changed_components")
                or []
            )
        ),
        "family_novelty": "baseline" if baseline else (
            "new" if family_count == 0 else "existing"
        ),
        "baseline_equivalent": True if baseline else (
            review_family.get("baseline_equivalent")
            if "baseline_equivalent" in review_family
            else (
                review.get("family_action") == "baseline_equivalent"
                if review.get("family_action") is not None else None
            )
        ),
        "family_rationale": (
            None
            if baseline
            else review_family.get("rationale") or review.get("distinction")
        ),
        "family_count_before": family_count,
        "is_new_direction": family_count == 0,
        "novelty": novelty,
        "selection_receipt": dict(selection_receipt) if selection_receipt else None,
        "selection_fitness": dict(fitness_audit) if fitness_audit else None,
        "patch_sha256": _patch_sha256(patch_text),
    }
    return card


def finalize_cards(cards: list[dict[str, Any]], direction: str) -> list[dict[str, Any]]:
    """Recompute rank/current-best fields without changing historical facts."""

    result = [dict(card) for card in cards]
    valid = [card for card in result if card.get("valid") and finite_float(card.get("score")) is not None]
    valid.sort(
        key=lambda card: (direction_aligned(card.get("score"), direction), -int(card["node_id"])),
        reverse=True,
    )
    for rank, card in enumerate(valid, 1):
        card["rank"] = rank
        card["current_best"] = rank == 1
    return result


def build_strategy_board(
    cards: list[dict[str, Any]],
    direction: str,
    *,
    task: str | None = None,
    search_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one non-redundant, fact-only audit view of the search."""

    cards = finalize_cards(cards, direction)
    search_snapshot = dict(search_snapshot or {})
    baseline = next((card for card in cards if card.get("node_role") == "shipped_baseline"), None)
    candidates = [card for card in cards if card.get("node_role") != "shipped_baseline"]
    valid = [
        card
        for card in cards
        if card.get("valid") and finite_float(card.get("score")) is not None
    ]
    valid.sort(key=lambda card: int(card.get("rank") or 10**9))

    families: dict[str, dict[str, Any]] = {}
    for family in sorted({str(card.get("method_family") or "unknown") for card in cards}):
        members = [
            card
            for card in cards
            if str(card.get("method_family") or "unknown") == family
        ]
        family_valid = [
            card
            for card in members
            if card.get("valid") and finite_float(card.get("score")) is not None
        ]
        family_valid.sort(
            key=lambda card: direction_aligned(card.get("score"), direction),
            reverse=True,
        )
        families[family] = {
            "count": len(members),
            "valid_count": len(family_valid),
            "failure_count": len(members) - len(family_valid),
            "failure_rate": (len(members) - len(family_valid)) / len(members),
            "best_score": family_valid[0]["score"] if family_valid else None,
            "best_node": family_valid[0]["node_id"] if family_valid else None,
        }

    failure_summary: dict[str, dict[str, Any]] = {}
    for card in cards:
        failures = card.get("attempt_failures") or (
            [{"error_type": card["error_type"], "failure_stage": card.get("failure_stage")}]
            if card.get("error_type")
            else []
        )
        for failure in failures:
            error_type = str(failure.get("error_type") or "unknown_failure")
            summary = failure_summary.setdefault(
                error_type,
                {"count": 0, "nodes": set(), "recovered_count": 0, "stages": Counter()},
            )
            summary["count"] += 1
            summary["nodes"].add(int(card["node_id"]))
            summary["recovered_count"] += int(bool(failure.get("recovered")))
            summary["stages"][str(failure.get("failure_stage") or "unknown")] += 1
    failures_by_root_cause = {
        error_type: {
            "count": value["count"],
            "nodes": sorted(value["nodes"]),
            "recovered_count": value["recovered_count"],
            "stages": dict(sorted(value["stages"].items())),
        }
        for error_type, value in sorted(failure_summary.items())
    }

    operation_summary: dict[str, dict[str, Any]] = {}
    for operation in sorted({str(card.get("operation") or "unknown") for card in candidates}):
        members = [
            card
            for card in candidates
            if str(card.get("operation") or "unknown") == operation
        ]
        operation_valid = [
            card
            for card in members
            if card.get("valid") and finite_float(card.get("score")) is not None
        ]
        operation_valid.sort(
            key=lambda card: direction_aligned(card.get("score"), direction),
            reverse=True,
        )
        alignments = Counter(
            str(card.get("plan_alignment"))
            for card in members
            if card.get("plan_alignment") in {"matched", "partial", "diverged"}
        )
        operation_summary[operation] = {
            "attempt_count": len(members),
            "valid_count": len(operation_valid),
            "failure_count": len(members) - len(operation_valid),
            "implementation_executed_count": sum(
                card.get("implementation_executed") is True for card in members
            ),
            "plan_alignment_counts": dict(sorted(alignments.items())),
            "best_node": operation_valid[0]["node_id"] if operation_valid else None,
            "best_score": operation_valid[0]["score"] if operation_valid else None,
        }

    reviewed = [
        card
        for card in candidates
        if card.get("implementation_review_status") in {"complete", "failed"}
    ]
    alignment_counts = Counter(
        str(card.get("plan_alignment"))
        for card in reviewed
        if card.get("plan_alignment") in {"matched", "partial", "diverged"}
    )
    implementation_quality = {
        "candidate_count": len(candidates),
        "reviewed_node_count": len(reviewed),
        "review_completion_rate": len(reviewed) / len(candidates) if candidates else None,
        "implementation_executed_count": sum(
            card.get("implementation_executed") is True for card in reviewed
        ),
        "implementation_execution_rate": (
            sum(card.get("implementation_executed") is True for card in reviewed)
            / len(reviewed)
            if reviewed
            else None
        ),
        "baseline_equivalent_count": sum(
            card.get("baseline_equivalent") is True for card in reviewed
        ),
        "plan_alignment_counts": dict(sorted(alignment_counts.items())),
    }

    node_outcomes = []
    for card in sorted(cards, key=lambda item: int(item["node_id"])):
        node_outcomes.append(
            {
                "node_id": card["node_id"],
                "node_role": card.get("node_role"),
                "operation": card.get("operation"),
                "parent_ids": list(card.get("parent_ids") or []),
                "status": card.get("status"),
                "valid": bool(card.get("valid")),
                "score": card.get("score"),
                "delta_vs_parent": card.get("delta_vs_parent"),
                "rank": card.get("rank"),
                "current_best": bool(card.get("current_best")),
                "refreshed_best": bool(card.get("refreshed_best")),
                "method_family": card.get("method_family"),
                "evaluation_metrics": list(card.get("evaluation_metrics") or []),
                "metric_variance": card.get("metric_variance"),
                "metric_variance_status": card.get("metric_variance_status"),
                "implementation": {
                    "review_status": card.get("implementation_review_status"),
                    "executed": card.get("implementation_executed"),
                    "plan_alignment": card.get("plan_alignment"),
                    "baseline_equivalent": card.get("baseline_equivalent"),
                    "actual_summary": card.get("actual_summary"),
                },
                "failures": [
                    {
                        "attempt_id": failure.get("attempt_id"),
                        "stage": failure.get("failure_stage"),
                        "root_cause": failure.get("error_type"),
                        "recovered": bool(failure.get("recovered")),
                        "exception_source": failure.get("exception_source"),
                    }
                    for failure in (card.get("attempt_failures") or [])
                ],
            }
        )

    phase_names = ("agent", "training", "evaluation", "repair", "implementation_review")
    phase_runtime: dict[str, dict[str, float | int | None]] = {}
    for phase in phase_names:
        values = [
            value
            for card in cards
            if (value := finite_float((card.get("phase_seconds") or {}).get(phase))) is not None
            and value > 0
        ]
        phase_runtime[phase] = {
            "execution_count": len(values),
            "cumulative_seconds": sum(values),
            "mean_seconds": sum(values) / len(values) if values else None,
            "max_seconds": max(values) if values else None,
        }
    candidate_totals = [
        value
        for card in candidates
        if (value := finite_float((card.get("phase_seconds") or {}).get("total"))) is not None
        and value > 0
    ]
    baseline_seconds = (
        finite_float((baseline.get("phase_seconds") or {}).get("total"))
        if baseline is not None
        else None
    )
    runtime = {
        "accounting": "controller_charged_wall_clock_parallel_union",
        "search_wall_clock_seconds": finite_float(
            search_snapshot.get("search_wall_clock_seconds")
        ),
        "remaining_seconds": finite_float(search_snapshot.get("remaining_seconds")),
        "cumulative_candidate_seconds": sum(candidate_totals),
        "baseline_execution_seconds": (
            baseline_seconds if baseline_seconds is not None and baseline_seconds > 0 else None
        ),
        "phases": phase_runtime,
    }

    selection_history = []
    for card in cards:
        receipt = card.get("selection_receipt")
        if not isinstance(receipt, Mapping):
            continue
        selection_history.append(
            {
                "node_id": card["node_id"],
                "plan_id": receipt.get("plan_id"),
                "operation": receipt.get("requested_mode") or card.get("operation"),
                "selected_parent_ids": list(receipt.get("selected_parent_ids") or []),
                "inspected_capabilities": list(receipt.get("inspected_capabilities") or []),
            }
        )

    completed_candidates = [
        card for card in candidates if card.get("controller_status") == "complete"
    ]
    from .report_contract import without_judgments
    for outcome in node_outcomes:
        outcome["implementation"].pop("executed", None)
    return without_judgments({
        "schema_version": 2,
        "experience_policy_version": EXPERIENCE_POLICY_VERSION,
        "task": task,
        "direction": direction,
        "snapshot": {
            "baseline_present": baseline is not None,
            "candidate_count": len(candidates),
            "completed_candidate_count": len(completed_candidates),
            "valid_candidate_count": sum(card.get("valid") is True for card in candidates),
            "failed_candidate_count": sum(
                card.get("controller_status") == "complete" and not card.get("valid")
                for card in candidates
            ),
            "in_progress_nodes": list(search_snapshot.get("in_progress_nodes") or []),
        },
        "observed_best": (
            {
                "node_id": valid[0]["node_id"],
                "score": valid[0]["score"],
                "method_family": valid[0]["method_family"],
            }
            if valid
            else None
        ),
        "node_outcomes": node_outcomes,
        "method_families": families,
        "operation_summary": operation_summary,
        "implementation_quality": implementation_quality,
        "failures_by_root_cause": failures_by_root_cause,
        "runtime": runtime,
        "parent_graph": {
            str(card["node_id"]): list(card.get("parent_ids") or []) for card in cards
        },
        "selection_history": selection_history,
    })
