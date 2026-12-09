from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import re
from collections.abc import Iterable
from typing import Any, Callable

TASK_MEMORY_SCHEMA_VERSION = 1
TASK_MEMORY_PROMPT_VERSION = "task-memory-node-card-v1.5"
_SEMANTIC_JSON_FENCE_RE = re.compile(
    r"\A```(?:json)?[ \t]*\r?\n(?P<body>.*)\r?\n```[ \t]*\Z",
    flags=re.IGNORECASE | re.DOTALL,
)


def _reject_nonfinite_json_constant(value: str) -> None:
    raise ValueError(f"semantic response contains non-finite JSON constant: {value}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"semantic response contains duplicate JSON key: {key}")
        payload[key] = value
    return payload


DEFAULT_TASK_MEMORY_CONFIG = {
    "semantic": {
        "max_calls_per_task": 128,
        "max_observation_chars": 8000,
        "max_task_description_chars": 4000,
        "max_total_input_chars": 12000,
        "max_completion_tokens": 1024,
        "max_enrichments_per_render": 2,
        "max_transient_retries": 1,
    },
    "view": {
        "max_chars": 8000,
        "global_max_chars": 4500,
        "local_max_chars": 3500,
        "max_clusters": 8,
        "max_interventions": 6,
        "saturation_attempts": 3,
        "recent_window": 3,
    },
}

ALLOWED_CHANGE_TYPES = {
    "initial",
    "same_recipe_refinement",
    "material_recipe_switch",
    "crossover_combine",
    "routine_debug_fix",
    "unknown",
}
ALLOWED_LESSON_DISPOSITIONS = {
    "keep",
    "avoid",
    "fix",
    "test",
    "combine",
    "none",
}

SEMANTIC_CARD_KEYS = {
    "node_id",
    "method_summary",
    "strategy_tags",
    "change_type",
    "changed_components",
    "change_summary",
    "lesson_disposition",
    "outcome_lesson",
    "evidence_node_ids",
}
SEMANTIC_REQUIRED_STRINGS = {
    "method_summary",
    "change_type",
    "change_summary",
    "lesson_disposition",
    "outcome_lesson",
}
SEMANTIC_TEXT_LIMITS = {
    "method_summary": 600,
    "change_summary": 400,
    "outcome_lesson": 400,
}

ALLOWED_CHANGED_COMPONENT_CATEGORIES = {
    "architecture",
    "augmentation",
    "calibration",
    "crossvalidation",
    "dataloading",
    "depth",
    "ensemble",
    "errorhandling",
    "featureengineering",
    "features",
    "folds",
    "hyperparameters",
    "inference",
    "inputshape",
    "labels",
    "loss",
    "metric",
    "model",
    "optimizer",
    "outputshape",
    "postprocessing",
    "preprocessing",
    "representation",
    "runtime",
    "scheduler",
    "seed",
    "submission",
    "target",
    "threshold",
    "training",
    "validation",
}

MODEL_PATTERNS = {
    "catboost": ("catboost",),
    "convnext": ("convnext",),
    "dncnn": ("dncnn",),
    "efficientnet": ("efficientnet",),
    "extra_trees": ("extratrees", "extra_trees"),
    "gnn": ("graphconv", "graphsage", "gatconv", "gcnconv", "gnn"),
    "hist_gradient_boosting": ("histgradientboosting", "hist_gradient_boosting"),
    "lightgbm": ("lightgbm", "lgbm"),
    "knn": ("kneighborsclassifier", "kneighborsregressor"),
    "logistic_regression": ("logisticregression", "logistic_regression"),
    "mlp": ("mlpclassifier", "mlpregressor", "multilayerperceptron"),
    "nfnet": ("nfnet",),
    "random_forest": ("randomforest", "random_forest"),
    "regnet": ("regnet",),
    "resnet": ("resnet", "resnest"),
    "ridge": ("ridgeclassifier", "ridgecv", "ridge("),
    "svm": ("svc(", "svr(", "linearsvc", "linear_svc"),
    "transformer": (
        "transformer",
        "bert",
        "deberta",
        "t5forconditionalgeneration",
        "t5tokenizer",
        "t5model",
        "t5-small",
        "mt5-small",
    ),
    "unet": ("unet", "u_net"),
    "vision_transformer": ("visiontransformer", "vit_", "swin"),
    "xgboost": ("xgboost", "xgbclassifier", "xgbregressor"),
}

REPRESENTATION_PATTERNS = {
    "geometry": ("geometry", "atomic", "rdf", "xyz"),
    "image": ("imagefolder", "imagedataset", "cv2", "pil.image"),
    "spectrogram": ("spectrogram", "melspectrogram", "librosa"),
    "tabular": ("dataframe", "read_csv", "onehotencoder", "targetencoder"),
    "tfidf": ("tfidf", "countvectorizer"),
}

VALIDATION_PATTERNS = {
    "group_kfold": ("groupkfold", "group_kfold"),
    "stratified_kfold": ("stratifiedkfold", "stratified_kfold"),
    "kfold": ("kfold", "cross_val"),
    "holdout": ("train_test_split", "holdout"),
}

STRATEGY_PATTERNS = {
    "class_weighting": ("class_weight", "pos_weight"),
    "cutmix": ("cutmix",),
    "feature_selection": ("selectkbest", "feature_selection", "rfe("),
    "focal_loss": ("focalloss", "focal_loss"),
    "label_smoothing": ("label_smoothing",),
    "mixup": ("mixup",),
    "pca": ("pca(", "principalcomponent"),
    "pseudo_labeling": ("pseudo_label", "pseudolabel"),
    "target_encoding": ("targetencoder", "target_encode"),
    "test_time_augmentation": (
        "test_time_augmentation",
        "tta(",
        "tta_",
        "_tta",
        "tta=",
    ),
}


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def _nested_config(config: Any, *keys: str) -> Any:
    current = config
    for key in keys:
        current = _config_get(current, key, {}) or {}
    return current


def resolve_prompt_memory_backend(experience: Any) -> str:
    prompt_memory = _nested_config(experience, "prompt_memory")
    if not bool(_config_get(experience, "enabled", False)) or not bool(
        _config_get(prompt_memory, "enabled", True)
    ):
        return "off"
    backend = str(_config_get(prompt_memory, "backend", "legacy")).strip().lower()
    if backend not in {"legacy", "node_card_v1"}:
        raise ValueError(f"Unsupported prompt memory backend: {backend}")
    if backend == "node_card_v1" and bool(
        _config_get(prompt_memory, "use_base_memory", False)
    ):
        raise ValueError("node_card_v1 cannot be combined with use_base_memory=true")
    return backend


def prompt_memory_backend(cfg: Any) -> str:
    return resolve_prompt_memory_backend(_nested_config(cfg, "experience"))


def task_memory_manager_enabled(cfg: Any) -> bool:
    return prompt_memory_backend(cfg) == "node_card_v1"


def task_memory_manager_config(cfg: Any) -> dict[str, Any]:
    manager = _nested_config(cfg, "experience", "prompt_memory", "node_card_v1")
    semantic = {
        **DEFAULT_TASK_MEMORY_CONFIG["semantic"],
        **dict(_config_get(manager, "semantic", {}) or {}),
    }
    view = {
        **DEFAULT_TASK_MEMORY_CONFIG["view"],
        **dict(_config_get(manager, "view", {}) or {}),
    }
    semantic["max_calls_per_task"] = max(0, int(semantic["max_calls_per_task"]))
    semantic["max_observation_chars"] = max(
        512,
        int(semantic["max_observation_chars"]),
    )
    semantic["max_task_description_chars"] = max(
        0,
        int(semantic["max_task_description_chars"]),
    )
    semantic["max_total_input_chars"] = max(
        int(semantic["max_observation_chars"]),
        int(semantic["max_total_input_chars"]),
    )
    semantic["max_completion_tokens"] = max(
        1,
        min(1999, int(semantic["max_completion_tokens"])),
    )
    semantic["max_enrichments_per_render"] = max(
        0,
        int(semantic["max_enrichments_per_render"]),
    )
    semantic["max_transient_retries"] = max(
        0,
        int(semantic["max_transient_retries"]),
    )
    return {"semantic": semantic, "view": view}


def _stable_hash(payload: Any) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _finite_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _card(node: Any) -> dict[str, Any]:
    card = getattr(node, "experience_card", None)
    return card if isinstance(card, dict) else {}


def _has_canonical_card(node: Any) -> bool:
    card = getattr(node, "experience_card", None)
    return isinstance(card, dict) and bool(card.get("node_id"))


def _node_id(node: Any) -> str:
    return str(getattr(node, "id", "") or "")


def _operator(node: Any, card: dict[str, Any]) -> str:
    operator = str(card.get("operator") or "").strip().lower()
    if operator:
        return operator
    operators = list(getattr(node, "operators_used", []) or [])
    return str(operators[0] if operators else "").strip().lower()


def _is_valid_card(card: dict[str, Any]) -> bool:
    if bool(card.get("is_buggy", False)):
        return False
    status = str(card.get("status") or "").strip().lower()
    if status in {
        "buggy",
        "error",
        "failed",
        "failure",
        "invalid",
        "sandbox_error",
        "scoring_failed",
        "submission_missing",
        "timeout",
    }:
        return False
    return _finite_float(card.get("fitness")) is not None


def _matched_labels(text: str, patterns: dict[str, tuple[str, ...]]) -> list[str]:
    normalized = re.sub(r"\s+", "", text.lower())
    return sorted(
        label
        for label, needles in patterns.items()
        if any(needle in normalized for needle in needles)
    )


def _executable_recipe_source(code: str) -> str:
    code = str(code or "")
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "\n".join(line.split("#", 1)[0] for line in code.splitlines())

    executable_top_level = [
        node
        for node in tree.body
        if not isinstance(node, (ast.Import, ast.ImportFrom))
        and not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
    ]
    preserve_declared_imports = not executable_top_level
    loaded_names = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }

    class RecipeCleaner(ast.NodeTransformer):
        def visit_Import(self, node: ast.Import) -> ast.Import | None:
            if preserve_declared_imports:
                return node
            aliases = [
                alias
                for alias in node.names
                if str(alias.asname or alias.name.split(".", 1)[0]) in loaded_names
            ]
            return ast.Import(names=aliases) if aliases else None

        def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom | None:
            if preserve_declared_imports:
                return node
            aliases = [
                alias
                for alias in node.names
                if str(alias.asname or alias.name) in loaded_names
            ]
            if not aliases:
                return None
            return ast.ImportFrom(
                module=node.module,
                names=aliases,
                level=node.level,
            )

        def visit_Expr(self, node: ast.Expr) -> ast.AST | None:
            if isinstance(node.value, ast.Constant) and isinstance(
                node.value.value,
                str,
            ):
                return None
            return self.generic_visit(node)

    cleaned = RecipeCleaner().visit(tree)
    ast.fix_missing_locations(cleaned)
    return ast.unparse(cleaned)


def extract_deterministic_recipe(code: str) -> dict[str, Any]:
    code = _executable_recipe_source(code)
    models = _matched_labels(code, MODEL_PATTERNS)
    representations = _matched_labels(code, REPRESENTATION_PATTERNS)
    validation = _matched_labels(code, VALIDATION_PATTERNS)
    strategy_signals = _matched_labels(code, STRATEGY_PATTERNS)
    normalized = re.sub(r"\s+", "", code.lower())
    ensemble = len(models) > 1 or any(
        token in normalized
        for token in ("ensemble", "votingclassifier", "stacking", "blend", "averag")
    )

    labels = set(models) | set(representations)
    if labels & {"unet", "dncnn"} or "denois" in normalized:
        pipeline = "denoising"
    elif labels & {"gnn", "geometry"}:
        pipeline = "graph"
    elif labels & {"tfidf", "transformer"}:
        pipeline = "text"
    elif labels & {"spectrogram"}:
        pipeline = "audio"
    elif labels & {
        "convnext",
        "efficientnet",
        "image",
        "resnet",
        "vision_transformer",
    }:
        pipeline = "vision"
    elif models or "read_csv" in normalized or "dataframe" in normalized:
        pipeline = "tabular"
    else:
        pipeline = "generic"

    core_models = models or ["generic"]
    return {
        "pipeline": pipeline,
        "core_models": core_models,
        "representations": representations,
        "validation": validation,
        "strategy_signals": strategy_signals,
        "ensemble": bool(ensemble),
    }


def _cluster_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    return {
        "pipeline": recipe["pipeline"],
        "core_models": recipe["core_models"],
        "ensemble": recipe["ensemble"],
    }


def _debug_material_recipe_switch(
    parent_recipe: dict[str, Any],
    child_recipe: dict[str, Any],
) -> bool:
    parent_models = set(parent_recipe.get("core_models") or []) - {"generic"}
    child_models = set(child_recipe.get("core_models") or []) - {"generic"}
    if bool(parent_models) != bool(child_models):
        return True
    if parent_models and child_models and (
        parent_models.isdisjoint(child_models)
        or not parent_models.issubset(child_models)
    ):
        return True
    parent_pipeline = str(parent_recipe.get("pipeline") or "generic")
    child_pipeline = str(child_recipe.get("pipeline") or "generic")
    return parent_pipeline != child_pipeline


def _allowed_change_types_for_node(node: Any) -> set[str]:
    operator = _operator(node, _card(node))
    allowed_by_operator = {
        "draft": {"initial", "unknown"},
        "improve": {
            "same_recipe_refinement",
            "material_recipe_switch",
            "unknown",
        },
        "crossover": {"crossover_combine", "unknown"},
        "debug": {"routine_debug_fix", "unknown"},
    }
    allowed = set(allowed_by_operator.get(operator, ALLOWED_CHANGE_TYPES))
    if operator != "debug":
        return allowed
    parents = [
        parent
        for parent in list(getattr(node, "parents", []) or [])
        if _has_canonical_card(parent)
    ]
    if parents and _debug_material_recipe_switch(
        extract_deterministic_recipe(getattr(parents[0], "code", "") or ""),
        extract_deterministic_recipe(getattr(node, "code", "") or ""),
    ):
        return {"material_recipe_switch", "unknown"}
    return allowed


def _allowed_lesson_dispositions_for_node(node: Any) -> set[str]:
    allowed = set(ALLOWED_LESSON_DISPOSITIONS)
    delta = _finite_float(_card(node).get("delta_vs_parent"))
    if not _is_valid_card(_card(node)) or (delta is not None and delta < 0.0):
        allowed.difference_update({"keep", "combine"})
    return allowed


def _allowed_strategy_tags(recipe: dict[str, Any]) -> list[str]:
    candidates = [
        *map(str, recipe.get("core_models") or []),
        str(recipe.get("pipeline") or ""),
        *map(str, recipe.get("representations") or []),
        *map(str, recipe.get("validation") or []),
        *map(str, recipe.get("strategy_signals") or []),
    ]
    if recipe.get("ensemble") is True:
        candidates.append("ensemble")
    tags: list[str] = []
    for candidate in candidates:
        candidate = candidate.strip()
        if candidate and candidate != "generic" and candidate not in tags:
            tags.append(candidate)
    return tags[:8]


def _parent_ids(node: Any, card: dict[str, Any]) -> list[str]:
    ids = [str(value) for value in list(card.get("parent_node_ids") or []) if value]
    if ids:
        return ids
    return [_node_id(parent) for parent in list(getattr(node, "parents", []) or []) if _node_id(parent)]


def _task_context_hash(task_description: str) -> str:
    return _stable_hash(str(task_description or ""))


def _semantic_input_fingerprint_with_context_hash(
    node: Any,
    *,
    model_id: str,
    task_context_hash: str,
    max_observation_chars: int,
    max_total_input_chars: int,
) -> str:
    payload = {
        "schema_version": TASK_MEMORY_SCHEMA_VERSION,
        "prompt_version": TASK_MEMORY_PROMPT_VERSION,
        "model_id": str(model_id or ""),
        "task_context_hash": str(task_context_hash or ""),
        "max_observation_chars": int(max_observation_chars),
        "max_total_input_chars": int(max_total_input_chars),
        "observation": build_semantic_observation(
            node,
            max_input_chars=max_observation_chars,
        ),
    }
    return _stable_hash(payload)


def semantic_input_fingerprint(
    node: Any,
    *,
    model_id: str = "",
    task_description: str = "",
    max_observation_chars: int = 8000,
    max_total_input_chars: int = 12000,
) -> str:
    max_observation_chars = int(max_observation_chars)
    max_total_input_chars = max(
        max_observation_chars,
        int(max_total_input_chars),
    )
    return _semantic_input_fingerprint_with_context_hash(
        node,
        model_id=model_id,
        task_context_hash=_task_context_hash(task_description),
        max_observation_chars=max_observation_chars,
        max_total_input_chars=max_total_input_chars,
    )


def semantic_card_is_current(
    node: Any,
    *,
    model_id: str | None = None,
    task_description: str | None = None,
    max_observation_chars: int | None = None,
    max_total_input_chars: int | None = None,
) -> bool:
    memory = _card(node).get("memory_v1")
    if not isinstance(memory, dict):
        return False
    resolved_model_id = str(
        (memory.get("model_id") if model_id is None else model_id) or ""
    )
    task_context_hash = (
        str(memory.get("task_context_hash") or "")
        if task_description is None
        else _task_context_hash(task_description)
    )
    if not task_context_hash:
        task_context_hash = _task_context_hash(
            str(memory.get("task_description") or "")
        )
    resolved_max_observation_chars = int(
        max_observation_chars
        if max_observation_chars is not None
        else memory.get("max_observation_chars") or 8000
    )
    resolved_max_total_input_chars = max(
        resolved_max_observation_chars,
        int(
            max_total_input_chars
            if max_total_input_chars is not None
            else memory.get("max_total_input_chars") or 12000
        ),
    )
    audit = memory.get("audit")
    return bool(
        memory.get("schema_version") == TASK_MEMORY_SCHEMA_VERSION
        and memory.get("prompt_version") == TASK_MEMORY_PROMPT_VERSION
        and memory.get("input_fingerprint")
        == _semantic_input_fingerprint_with_context_hash(
            node,
            model_id=resolved_model_id,
            task_context_hash=task_context_hash,
            max_observation_chars=resolved_max_observation_chars,
            max_total_input_chars=resolved_max_total_input_chars,
        )
        and isinstance(memory.get("semantic"), dict)
        and isinstance(audit, dict)
        and audit.get("valid") is True
    )


def _bounded_source(value: Any, max_chars: int) -> str:
    text = str(value or "")
    max_chars = max(0, int(max_chars))
    if max_chars == 0:
        return ""
    if len(text) <= max_chars:
        return text
    marker = "\n... [middle omitted] ...\n"
    if max_chars <= len(marker):
        return text[:max_chars]
    available = max(0, max_chars - len(marker))
    head_chars = available * 2 // 3
    tail_chars = available - head_chars
    tail = text[-tail_chars:] if tail_chars else ""
    return f"{text[:head_chars]}{marker}{tail}"


def _redact_score_lines(value: Any, max_chars: int) -> str:
    text = _bounded_source(value, max_chars)
    redacted_lines = []
    for line in text.splitlines():
        if re.search(
            r"(?i)(##\s*score\s*##|^\s*score\s*:|\b(final|official|private|public|test)\b.*\bscore\b)",
            line,
        ):
            redacted_lines.append("[score line redacted]")
        else:
            redacted_lines.append(line)
    return "\n".join(redacted_lines)


def _serialized_chars(payload: Any) -> int:
    return len(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _fit_observation_to_budget(
    observation: dict[str, Any],
    max_chars: int,
) -> dict[str, Any]:
    max_chars = max(512, int(max_chars))
    text_fields = ("code_evidence", "analysis", "plan")
    while _serialized_chars(observation) > max_chars:
        field = max(text_fields, key=lambda key: len(str(observation.get(key) or "")))
        value = str(observation.get(field) or "")
        if not value:
            break
        overflow = _serialized_chars(observation) - max_chars
        observation[field] = _bounded_source(
            value,
            max(0, len(value) - max(32, overflow)),
        )

    if _serialized_chars(observation) > max_chars:
        for parent in observation.get("parents", []):
            parent["deterministic_recipe"] = {}
    if _serialized_chars(observation) > max_chars:
        observation["parents"] = [
            {"node_id": parent.get("node_id")}
            for parent in observation.get("parents", [])
        ]
    if _serialized_chars(observation) > max_chars:
        observation["parents"] = []
    if _serialized_chars(observation) > max_chars:
        for key in ("plan", "analysis", "code_evidence", "parents"):
            if not observation.get(key):
                observation.pop(key, None)
        if not observation.get("parent_node_ids"):
            observation.pop("parent_node_ids", None)
        deterministic = observation.get("deterministic")
        if isinstance(deterministic, dict):
            for key in ("fitness", "delta_vs_parent", "error_signature"):
                if deterministic.get(key) is None:
                    deterministic.pop(key, None)
            recipe = deterministic.get("recipe")
            if isinstance(recipe, dict):
                for key in ("representations", "validation", "strategy_signals"):
                    if not recipe.get(key):
                        recipe.pop(key, None)
                if recipe.get("ensemble") is False:
                    recipe.pop("ensemble", None)
    if _serialized_chars(observation) > max_chars:
        deterministic = observation.get("deterministic")
        if isinstance(deterministic, dict):
            deterministic.pop("status", None)
            recipe = deterministic.get("recipe")
            if isinstance(recipe, dict):
                deterministic["recipe"] = {
                    key: recipe[key]
                    for key in ("pipeline", "core_models", "ensemble")
                    if key in recipe
                }
    if _serialized_chars(observation) > max_chars:
        raise ValueError(
            "semantic observation cannot fit within max_observation_chars "
            "without truncating deterministic constraints"
        )
    return observation


def build_semantic_observation(
    node: Any,
    *,
    max_input_chars: int,
) -> dict[str, Any]:
    card = _card(node)
    recipe = extract_deterministic_recipe(getattr(node, "code", "") or "")
    parent_cards = []
    for parent in list(getattr(node, "parents", []) or [])[:2]:
        parent_card = _card(parent)
        if not _has_canonical_card(parent):
            continue
        parent_cards.append(
            {
                "node_id": _node_id(parent),
                "status": parent_card.get("status"),
                "fitness": parent_card.get("fitness"),
                "deterministic_recipe": extract_deterministic_recipe(
                    getattr(parent, "code", "") or ""
                ),
            }
        )
    observation = {
        "node_id": _node_id(node),
        "operator": _operator(node, card),
        "parent_node_ids": [str(parent["node_id"]) for parent in parent_cards],
        "constraints": {
            "allowed_change_types": sorted(_allowed_change_types_for_node(node)),
            "allowed_lesson_dispositions": sorted(
                _allowed_lesson_dispositions_for_node(node)
            ),
            "allowed_strategy_tags": _allowed_strategy_tags(recipe),
        },
        "deterministic": {
            "status": card.get("status"),
            "valid": _is_valid_card(card),
            "fitness": card.get("fitness"),
            "delta_vs_parent": card.get("delta_vs_parent"),
            "error_signature": card.get("error_signature"),
            "recipe": recipe,
        },
        "plan": _redact_score_lines(getattr(node, "plan", "") or "", 1000),
        "analysis": _redact_score_lines(
            getattr(node, "analysis", "") or card.get("analysis") or "",
            1000,
        ),
        "code_evidence": _bounded_source(
            getattr(node, "code", "") or "",
            max(512, int(max_input_chars)),
        ),
        "parents": parent_cards,
    }
    return _fit_observation_to_budget(observation, max_input_chars)


def _parse_semantic_payload(response: Any) -> dict[str, Any]:
    if isinstance(response, dict):
        return response
    text = str(response or "").strip()
    if text.startswith("```"):
        match = _SEMANTIC_JSON_FENCE_RE.fullmatch(text)
        if match is None:
            raise ValueError("semantic response must contain exactly one JSON fence")
        text = match.group("body").strip()
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError("semantic response must be one complete JSON object") from exc
    if not isinstance(parsed, dict):
        raise ValueError("semantic response JSON must be an object")
    return parsed


def _truncate_semantic_text(value: str, max_chars: int) -> str:
    value = value.strip()
    if len(value) <= max_chars:
        return value
    prefix = value[: max_chars - 1].rstrip()
    return f"{prefix}…"


def _can_default_failed_draft_outcome(
    node: Any,
    semantic: dict[str, Any],
    canonical_parents: list[Any],
) -> bool:
    card = _card(node)
    return (
        _operator(node, card) == "draft"
        and semantic.get("change_type") == "initial"
        and not canonical_parents
        and not _is_valid_card(card)
        and _finite_float(card.get("fitness")) is None
        and semantic.get("lesson_disposition") == "none"
    )


def _normalize_semantic_envelope(
    payload: Any,
    nodes: Iterable[Any],
) -> tuple[Any, dict[str, list[str]]]:
    """Conservatively normalize bounded, deterministic envelope fields.

    The deployed SGLang endpoint returns text instead of enforcing the supplied
    function schema. Keep malformed structure and substantive semantic claims
    fail-closed, while making only information-removing or deterministic
    envelope repairs before the full validator runs.
    """
    nodes = list(nodes)
    expected = {_node_id(node): node for node in nodes}
    if not isinstance(payload, dict) or set(payload) != {"cards"}:
        return payload, {}
    cards = payload.get("cards")
    if not isinstance(cards, list) or len(cards) != len(expected):
        return payload, {}
    if any(not isinstance(semantic, dict) for semantic in cards):
        return payload, {}
    returned_ids = [semantic.get("node_id") for semantic in cards]
    if (
        any(not isinstance(node_id, str) for node_id in returned_ids)
        or set(returned_ids) != set(expected)
        or len(set(returned_ids)) != len(returned_ids)
    ):
        return payload, {}

    # Do not normalize a response that already violates substantive or
    # provenance constraints. The full validator remains the final authority.
    for semantic in cards:
        node = expected[semantic["node_id"]]
        if set(semantic) != SEMANTIC_CARD_KEYS:
            return payload, {}
        if any(
            not isinstance(semantic.get(key), str)
            for key in SEMANTIC_REQUIRED_STRINGS
        ):
            return payload, {}
        if any(
            not isinstance(semantic.get(key), list)
            or any(not isinstance(value, str) for value in semantic[key])
            or len(semantic[key]) != len(set(semantic[key]))
            for key in ("strategy_tags", "changed_components", "evidence_node_ids")
        ):
            return payload, {}
        if semantic["change_type"] not in ALLOWED_CHANGE_TYPES:
            return payload, {}
        if semantic["lesson_disposition"] not in ALLOWED_LESSON_DISPOSITIONS:
            return payload, {}
        if semantic["lesson_disposition"] not in _allowed_lesson_dispositions_for_node(
            node
        ):
            return payload, {}
        recipe = extract_deterministic_recipe(getattr(node, "code", "") or "")
        if not set(semantic["strategy_tags"]).issubset(
            set(_allowed_strategy_tags(recipe))
        ):
            return payload, {}
        canonical_parents = [
            parent
            for parent in list(getattr(node, "parents", []) or [])
            if _has_canonical_card(parent)
        ]
        allowed_evidence = {_node_id(node), *map(_node_id, canonical_parents)}
        evidence = set(semantic["evidence_node_ids"])
        if _node_id(node) not in evidence or not evidence.issubset(allowed_evidence):
            return payload, {}
        if not semantic["method_summary"].strip():
            return payload, {}
        if not semantic["outcome_lesson"].strip() and not (
            _can_default_failed_draft_outcome(
                node,
                semantic,
                canonical_parents,
            )
        ):
            return payload, {}
        if not semantic["change_summary"].strip():
            is_initial_draft = (
                _operator(node, _card(node)) == "draft"
                and semantic["change_type"] == "initial"
                and not canonical_parents
                and not semantic["changed_components"]
            )
            if not is_initial_draft:
                return payload, {}

    # Validate the complete, untruncated narratives before removing any text.
    # Otherwise an unsupported claim after the display limit could disappear
    # during truncation and evade the grounding checks below.
    prevalidated = copy.deepcopy(payload)
    actions: dict[str, list[str]] = {}
    for semantic in prevalidated["cards"]:
        node_id = semantic["node_id"]
        node = expected[node_id]
        node_actions: list[str] = []
        if semantic["change_type"] not in _allowed_change_types_for_node(node):
            semantic["change_type"] = "unknown"
            node_actions.append("change_type_downgraded_to_unknown")
        if not semantic["change_summary"]:
            semantic["change_summary"] = (
                "Initial implementation; no parent-relative change."
            )
            node_actions.append("draft_change_summary_defaulted")
        if not semantic["outcome_lesson"]:
            semantic["outcome_lesson"] = (
                "Execution produced no valid score; no model-quality conclusion is supported."
            )
            node_actions.append("failed_draft_outcome_lesson_defaulted")
        if node_actions:
            actions[node_id] = node_actions

    try:
        validate_semantic_batch(
            prevalidated,
            nodes,
            enforce_text_limits=False,
        )
    except ValueError:
        return payload, {}

    normalized = prevalidated
    for semantic in normalized["cards"]:
        node_id = semantic["node_id"]
        node_actions = actions.setdefault(node_id, [])
        for field, max_chars in SEMANTIC_TEXT_LIMITS.items():
            original = semantic[field]
            bounded = _truncate_semantic_text(original, max_chars)
            if bounded != original.strip():
                node_actions.append(f"{field}_truncated")
            semantic[field] = bounded
        if not node_actions:
            actions.pop(node_id)
    return normalized, actions


def _semantic_error_code(exc: Exception) -> str:
    message = str(exc).lower()
    if "evidence" in message or "node_id" in message:
        return "invalid_provenance"
    if "strategy tag" in message:
        return "unsupported_strategy_tag"
    if "grounded" in message or "unsupported model" in message:
        return "ungrounded_method"
    if "operator/change_type" in message:
        return "inconsistent_change_type"
    if "failed node" in message or "regressing child" in message:
        return "invalid_outcome_claim"
    if "text limit" in message or "required text" in message:
        return "invalid_text_envelope"
    if "top-level" in message or "unexpected fields" in message:
        return "invalid_schema"
    return "invalid_semantic_response"


def _usage_payload(metrics: Any) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        return {}
    usage = metrics.get("usage")
    return dict(usage) if isinstance(usage, dict) else dict(metrics)


def _merge_usage(left: Any, right: Any) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    left_usage = _usage_payload(left)
    right_usage = _usage_payload(right)
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        merged[key] = int(left_usage.get(key) or 0) + int(
            right_usage.get(key) or 0
        )
    merged["cost"] = float(left_usage.get("cost") or 0.0) + float(
        right_usage.get("cost") or 0.0
    )
    merged["latency"] = float(
        left_usage.get("latency") or left_usage.get("latency_seconds") or 0.0
    ) + float(
        right_usage.get("latency") or right_usage.get("latency_seconds") or 0.0
    )
    return merged


def _normalize_usage_snapshot(payload: Any) -> tuple[int, dict[str, Any]]:
    if not isinstance(payload, dict):
        return 0, {}
    raw_usage = payload.get("usage")
    if not isinstance(raw_usage, dict):
        raw_usage = payload
    try:
        return int(payload.get("semantic_calls") or 0), {
            "prompt_tokens": int(raw_usage.get("prompt_tokens") or 0),
            "completion_tokens": int(raw_usage.get("completion_tokens") or 0),
            "total_tokens": int(raw_usage.get("total_tokens") or 0),
            "cost": float(raw_usage.get("cost") or 0.0),
            "latency": float(
                raw_usage.get("latency")
                or raw_usage.get("latency_seconds")
                or 0.0
            ),
        }
    except (TypeError, ValueError):
        return 0, {}


class TaskMemoryManagerV1:
    def __init__(
        self,
        cfg: Any,
        *,
        task_description: str,
        lower_is_better: bool,
        extract_fn: Any | None,
        model_id: str = "",
        logger: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.config = task_memory_manager_config(cfg)
        self.task_description = str(task_description or "")
        self.semantic_task_description = self.task_description[
            : int(self.config["semantic"]["max_task_description_chars"])
        ]
        self.lower_is_better = bool(lower_is_better)
        self.extract_fn = extract_fn
        self.model_id = str(model_id or "")
        self.logger = logger
        if prompt_memory_backend(cfg) != "node_card_v1":
            raise ValueError("TaskMemoryManagerV1 requires the node_card_v1 backend")
        self.cards_by_id: dict[str, dict[str, Any]] = {}
        self._index_cache_key: tuple[tuple[str, str], ...] | None = None
        self._index_cache: dict[str, Any] | None = None
        self._persist_callback: Callable[[dict[str, Any]], None] | None = None
        self._usage_persist_callback: Callable[[dict[str, Any]], None] | None = None
        self.semantic_calls = 0
        self.usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost": 0.0,
            "latency": 0.0,
        }

    def set_persist_callback(
        self,
        callback: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        self._persist_callback = callback

    def set_usage_persist_callback(
        self,
        callback: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        self._usage_persist_callback = callback

    def _persist_card(self, card: dict[str, Any]) -> None:
        if self._persist_callback is not None:
            self._persist_callback(card)

    def usage_ledger(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "backend": "node_card_v1",
            "semantic_calls": self.semantic_calls,
            "usage": dict(self.usage),
        }

    def _persist_usage_ledger(self) -> None:
        if self._usage_persist_callback is not None:
            self._usage_persist_callback(self.usage_ledger())

    def restore(
        self,
        cards: Iterable[dict[str, Any]],
        nodes: Iterable[Any] | None = None,
        usage_ledger: dict[str, Any] | None = None,
        accounting_cards: Iterable[dict[str, Any]] | None = None,
    ) -> None:
        canonical_cards = list(cards)
        self.cards_by_id = {
            str(card.get("node_id")): card
            for card in canonical_cards
            if isinstance(card, dict) and card.get("node_id")
        }
        self._index_cache_key = None
        self._index_cache = None
        self.semantic_calls = 0
        self.usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost": 0.0,
            "latency": 0.0,
        }
        cumulative_snapshot_calls = 0
        cumulative_snapshot_usage: dict[str, Any] = {}
        usage_source_cards = (
            list(accounting_cards)
            if accounting_cards is not None
            else list(self.cards_by_id.values())
        )
        for card in usage_source_cards:
            if not isinstance(card, dict):
                continue
            memory = card.get("memory_v1")
            if not isinstance(memory, dict):
                continue
            snapshot_calls, snapshot_usage = _normalize_usage_snapshot(
                memory.get("task_usage_snapshot")
            )
            cumulative_snapshot_calls = max(
                cumulative_snapshot_calls,
                snapshot_calls,
            )
            for key, value in snapshot_usage.items():
                cumulative_snapshot_usage[key] = max(
                    cumulative_snapshot_usage.get(key, 0),
                    value,
                )
            audit = memory.get("audit") if isinstance(memory, dict) else None
            if not isinstance(audit, dict) or not audit.get("status"):
                continue
            call_count = memory.get("total_call_count")
            if call_count is None:
                call_count = int(
                    audit.get("status")
                    in {
                        "ready",
                        "invalid_semantic_response",
                        "transient_extractor_error",
                        "transient_retry_exhausted",
                    }
                )
            self.semantic_calls += int(call_count or 0)
            usage = memory.get("usage")
            if isinstance(usage, dict):
                self._record_usage(usage)
        ledger_calls, normalized_ledger_usage = _normalize_usage_snapshot(
            usage_ledger
        )
        self.semantic_calls = max(
            self.semantic_calls,
            ledger_calls,
            cumulative_snapshot_calls,
        )
        for usage_candidate in (
            normalized_ledger_usage,
            cumulative_snapshot_usage,
        ):
            for key, value in usage_candidate.items():
                self.usage[key] = max(self.usage[key], value)
        for node in list(nodes or []):
            card = self.cards_by_id.get(_node_id(node))
            if card is None:
                continue
            node.experience_card = card
            self.observe(card=card, node=node)
        self._persist_usage_ledger()

    def _record_usage(self, metrics: Any) -> dict[str, Any]:
        raw_usage = _usage_payload(metrics)
        usage = {
            "prompt_tokens": int(raw_usage.get("prompt_tokens") or 0),
            "completion_tokens": int(raw_usage.get("completion_tokens") or 0),
            "total_tokens": int(raw_usage.get("total_tokens") or 0),
            "cost": float(raw_usage.get("cost") or 0.0),
            "latency": float(
                raw_usage.get("latency")
                or raw_usage.get("latency_seconds")
                or 0.0
            ),
        }
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.usage[key] += usage[key]
        self.usage["cost"] += usage["cost"]
        self.usage["latency"] += usage["latency"]
        return usage

    def observe(self, *, card: dict[str, Any], node: Any) -> dict[str, Any]:
        node.experience_card = card
        node_id = _node_id(node)
        previous_memory = card.get("memory_v1")
        previous_index_token = (
            previous_memory.get("cluster_signature"),
            previous_memory.get("variant_signature"),
        ) if isinstance(previous_memory, dict) else None
        related_nodes = [
            parent
            for parent in list(getattr(node, "parents", []) or [])
            if _has_canonical_card(parent)
        ] + [node]
        build_task_method_index(related_nodes, lower_is_better=self.lower_is_better)
        memory = card["memory_v1"]
        current_index_token = (
            memory.get("cluster_signature"),
            memory.get("variant_signature"),
        )
        if node_id not in self.cards_by_id or previous_index_token != current_index_token:
            self._index_cache_key = None
            self._index_cache = None
        fingerprint = semantic_input_fingerprint(
            node,
            model_id=self.model_id,
            task_description=self.semantic_task_description,
            max_observation_chars=int(
                self.config["semantic"]["max_observation_chars"]
            ),
            max_total_input_chars=int(
                self.config["semantic"]["max_total_input_chars"]
            ),
        )
        audit = memory.get("audit")
        same_fingerprint = memory.get("input_fingerprint") == fingerprint
        audit_status = str(audit.get("status") if isinstance(audit, dict) else "")
        capacity_available = (
            self.extract_fn is not None
            and self.semantic_calls
            < int(self.config["semantic"]["max_calls_per_task"])
        )
        if same_fingerprint and isinstance(audit, dict):
            if audit_status in {"budget_skipped", "extractor_unavailable"} and capacity_available:
                memory["audit"] = {"valid": False, "status": "pending"}
                self.cards_by_id[node_id] = card
                return card
            if audit_status in {
                "ready",
                "invalid_semantic_response",
                "budget_skipped",
                "extractor_unavailable",
                "transient_extractor_error",
                "transient_retry_exhausted",
                "pending",
            }:
                self.cards_by_id[node_id] = card
                return card

        memory["input_fingerprint"] = fingerprint
        memory["model_id"] = self.model_id
        memory["task_context_hash"] = _task_context_hash(
            self.semantic_task_description
        )
        memory["max_observation_chars"] = int(
            self.config["semantic"]["max_observation_chars"]
        )
        memory["max_total_input_chars"] = int(
            self.config["semantic"]["max_total_input_chars"]
        )
        memory.pop("task_description", None)
        memory.pop("semantic", None)
        memory.pop("transient_failures", None)
        memory["fingerprint_call_count"] = 0
        memory["audit"] = {"valid": False, "status": "pending"}
        self.cards_by_id[node_id] = card
        return card

    def _ensure_semantic(self, node: Any) -> None:
        if not _has_canonical_card(node):
            return
        card = _card(node)
        self.observe(card=card, node=node)
        memory = card["memory_v1"]
        audit = memory.get("audit")
        status = str(audit.get("status") if isinstance(audit, dict) else "")
        if status in {
            "ready",
            "invalid_semantic_response",
            "budget_skipped",
            "extractor_unavailable",
            "transient_retry_exhausted",
        }:
            return

        call_limit = int(self.config["semantic"]["max_calls_per_task"])
        if self.extract_fn is None or self.semantic_calls >= call_limit:
            memory.pop("semantic", None)
            memory["audit"] = {
                "valid": False,
                "status": "budget_skipped" if self.extract_fn is not None else "extractor_unavailable",
            }
            self.cards_by_id[_node_id(node)] = card
            self._persist_card(card)
            return card

        transient_failures = int(memory.get("transient_failures") or 0)
        max_transient_retries = int(
            self.config["semantic"]["max_transient_retries"]
        )
        if transient_failures > max_transient_retries:
            memory["audit"] = {
                "valid": False,
                "status": "transient_retry_exhausted",
            }
            self._persist_card(card)
            return

        observation = build_semantic_observation(
            node,
            max_input_chars=int(self.config["semantic"]["max_observation_chars"]),
        )
        self.semantic_calls += 1
        memory["total_call_count"] = int(memory.get("total_call_count") or 0) + 1
        memory["fingerprint_call_count"] = int(
            memory.get("fingerprint_call_count") or 0
        ) + 1
        memory["task_usage_snapshot"] = self.usage_ledger()
        # The task-level ledger is independent of checkpointed evidence cards.
        # Persist the call reservation before the request so a crash cannot
        # refund the hard call budget.
        self._persist_usage_ledger()
        try:
            result = self.extract_fn(observation)
        except Exception as exc:
            memory.pop("semantic", None)
            memory["transient_failures"] = transient_failures + 1
            memory["audit"] = {
                "valid": False,
                "status": "transient_extractor_error",
                "error_type": type(exc).__name__,
            }
            if self.logger is not None:
                self.logger.warning(
                    f"Task memory semantic transport failed for node {_node_id(node)}: {type(exc).__name__}"
                )
            self._persist_card(card)
            return

        try:
            if isinstance(result, tuple) and len(result) == 2:
                response, metrics = result
            else:
                response, metrics = result, {}
            usage = self._record_usage(metrics)
            memory["task_usage_snapshot"] = self.usage_ledger()
            self._persist_usage_ledger()
            payload = _parse_semantic_payload(response)
            payload, normalization_actions = _normalize_semantic_envelope(
                payload,
                [node],
            )
            semantic = validate_semantic_batch(payload, [node])[_node_id(node)]
        except Exception as exc:
            memory.pop("semantic", None)
            memory["usage"] = _merge_usage(
                memory.get("usage"),
                locals().get("usage", {}),
            )
            memory["audit"] = {
                "valid": False,
                "status": "invalid_semantic_response",
                "error_type": type(exc).__name__,
                "error_code": _semantic_error_code(exc),
            }
            node_normalizations = locals().get("normalization_actions", {}).get(
                _node_id(node),
                [],
            )
            if node_normalizations:
                memory["audit"]["normalizations"] = node_normalizations
            if self.logger is not None:
                self.logger.warning(
                    "Task memory semantic extraction failed for node "
                    f"{_node_id(node)}: {_semantic_error_code(exc)}"
                )
            self._persist_card(card)
            return

        memory["semantic"] = semantic
        memory.pop("transient_failures", None)
        memory["usage"] = _merge_usage(memory.get("usage"), usage)
        memory["audit"] = {"valid": True, "status": "ready"}
        node_normalizations = normalization_actions.get(_node_id(node), [])
        if node_normalizations:
            memory["audit"]["normalizations"] = node_normalizations
        self.cards_by_id[_node_id(node)] = card
        self._persist_card(card)

    def render(
        self,
        *,
        operator: str,
        parent_nodes: list[Any],
        journal: Any,
        current_node: Any | None = None,
    ) -> str:
        nodes = [
            node
            for node in list(getattr(journal, "nodes", []) or [])
            if _has_canonical_card(node)
        ]
        for node in [*parent_nodes, current_node]:
            if node is not None and _has_canonical_card(node) and all(
                _node_id(existing) != _node_id(node) for existing in nodes
            ):
                nodes.append(node)
        index_key = tuple(
            sorted(
                (
                    _node_id(node),
                    _stable_hash(
                        {
                            "code": str(getattr(node, "code", "") or ""),
                            "operator": _operator(node, _card(node)),
                            "parents": _parent_ids(node, _card(node)),
                            "fitness": _card(node).get("fitness"),
                            "status": _card(node).get("status"),
                            "is_buggy": bool(_card(node).get("is_buggy", False)),
                        }
                    ),
                )
                for node in nodes
            )
        )
        if self._index_cache_key == index_key and self._index_cache is not None:
            index = self._index_cache
        else:
            index = build_task_method_index(
                nodes,
                lower_is_better=self.lower_is_better,
            )
            self._index_cache_key = index_key
            self._index_cache = index
        candidates = select_semantic_candidates(
            operator,
            parent_nodes,
            nodes=nodes,
            index=index,
            current_node=current_node,
        )
        enrichment_limit = int(
            self.config["semantic"]["max_enrichments_per_render"]
        )
        enrichments = 0
        for candidate in candidates:
            if enrichment_limit <= 0 or enrichments >= enrichment_limit:
                break
            before_calls = self.semantic_calls
            self._ensure_semantic(candidate)
            if self.semantic_calls > before_calls:
                enrichments += 1
        return build_task_memory_view(
            operator,
            parent_nodes,
            journal=journal,
            lower_is_better=self.lower_is_better,
            config=self.cfg,
            current_node=current_node,
            method_index=index,
        )

    def audit_state(self) -> dict[str, Any]:
        invalid = 0
        pending = 0
        ready = 0
        status_count: dict[str, int] = {}
        for card in self.cards_by_id.values():
            memory = card.get("memory_v1")
            audit = memory.get("audit") if isinstance(memory, dict) else None
            if not isinstance(audit, dict):
                continue
            status = str(audit.get("status") or "unknown")
            status_count[status] = status_count.get(status, 0) + 1
            if audit.get("valid") is True:
                ready += 1
            elif status == "pending":
                pending += 1
            else:
                invalid += 1
        return {
            "backend": "node_card_v1",
            "model_id": self.model_id,
            "semantic_calls": self.semantic_calls,
            "ready_semantic_cards": ready,
            "pending_semantic_cards": pending,
            "invalid_semantic_cards": invalid,
            "semantic_status_count": status_count,
            **self.usage,
        }


def _better(left: float, right: float, lower_is_better: bool) -> bool:
    return left < right if lower_is_better else left > right


def build_task_method_index(
    nodes: Iterable[Any],
    *,
    lower_is_better: bool,
) -> dict[str, Any]:
    nodes_by_id = {
        _node_id(node): node
        for node in nodes
        if _node_id(node) and _has_canonical_card(node)
    }
    node_to_signature: dict[str, str] = {}

    def assign_signature(node_id: str, visiting: set[str] | None = None) -> str:
        if node_id in node_to_signature:
            return node_to_signature[node_id]
        visiting = set(visiting or set())
        if node_id in visiting:
            signature = _stable_hash({"pipeline": "generic", "core_models": ["generic"]})
            node_to_signature[node_id] = signature
            return signature
        visiting.add(node_id)

        node = nodes_by_id[node_id]
        card = _card(node)
        code = str(getattr(node, "code", "") or "")
        code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
        previous_memory = card.get("memory_v1")
        recipe = (
            previous_memory.get("deterministic_recipe")
            if isinstance(previous_memory, dict)
            and previous_memory.get("deterministic_code_hash") == code_hash
            and isinstance(previous_memory.get("deterministic_recipe"), dict)
            else extract_deterministic_recipe(code)
        )
        parent_ids = _parent_ids(node, card)
        operator = _operator(node, card)
        inheritance = "deterministic_recipe"
        if operator == "debug" and parent_ids:
            if parent_ids[0] in nodes_by_id:
                parent_signature = assign_signature(parent_ids[0], visiting)
                parent_node = nodes_by_id[parent_ids[0]]
                parent_memory = _card(parent_node).get("memory_v1")
                parent_recipe = (
                    parent_memory.get("deterministic_recipe")
                    if isinstance(parent_memory, dict)
                    else extract_deterministic_recipe(
                        getattr(parent_node, "code", "") or ""
                    )
                )
                if _debug_material_recipe_switch(parent_recipe, recipe):
                    signature = _stable_hash(_cluster_recipe(recipe))
                    inheritance = "debug_material_recipe_switch"
                else:
                    signature = parent_signature
                    inheritance = "routine_debug_parent"
            else:
                previous_signature = (
                    previous_memory.get("cluster_signature")
                    if isinstance(previous_memory, dict)
                    else None
                )
                signature = str(
                    previous_signature or _stable_hash(_cluster_recipe(recipe))
                )
                inheritance = (
                    "routine_debug_parent"
                    if previous_signature
                    else "deterministic_recipe"
                )
        else:
            signature = _stable_hash(_cluster_recipe(recipe))

        cluster_id = f"m_{signature[:8]}"
        task_memory = dict(previous_memory) if isinstance(previous_memory, dict) else {}
        task_memory.update({
            "schema_version": TASK_MEMORY_SCHEMA_VERSION,
            "prompt_version": TASK_MEMORY_PROMPT_VERSION,
            "deterministic_recipe": recipe,
            "deterministic_code_hash": code_hash,
            "cluster_signature": signature,
            "cluster_id": cluster_id,
            "variant_signature": _stable_hash(recipe),
            "cluster_inheritance": inheritance,
        })
        card["memory_v1"] = task_memory
        node_to_signature[node_id] = signature
        return signature

    for node_id in sorted(nodes_by_id):
        assign_signature(node_id)

    clusters_by_signature: dict[str, dict[str, Any]] = {}
    node_to_cluster: dict[str, str] = {}
    for node_id in sorted(nodes_by_id):
        node = nodes_by_id[node_id]
        card = _card(node)
        task_memory = card["memory_v1"]
        signature = task_memory["cluster_signature"]
        cluster = clusters_by_signature.setdefault(
            signature,
            {
                "cluster_id": task_memory["cluster_id"],
                "cluster_signature": signature,
                "recipe": _cluster_recipe(task_memory["deterministic_recipe"]),
                "node_ids": [],
                "attempts": 0,
                "valid_count": 0,
                "failed_count": 0,
                "best_node_id": None,
                "best_fitness": None,
                "variant_signatures": set(),
            },
        )
        node_to_cluster[node_id] = cluster["cluster_id"]
        cluster["node_ids"].append(node_id)
        cluster["attempts"] += 1
        cluster["variant_signatures"].add(task_memory["variant_signature"])
        if _is_valid_card(card):
            cluster["valid_count"] += 1
            fitness = float(card["fitness"])
            best = _finite_float(cluster["best_fitness"])
            if best is None or _better(fitness, best, lower_is_better):
                cluster["best_fitness"] = fitness
                cluster["best_node_id"] = node_id
        else:
            cluster["failed_count"] += 1

    clusters = []
    for signature in sorted(clusters_by_signature):
        cluster = clusters_by_signature[signature]
        cluster["node_ids"].sort(
            key=lambda node_id: (
                int(
                    _card(nodes_by_id[node_id]).get("step_id")
                    or getattr(nodes_by_id[node_id], "step", 0)
                    or 0
                ),
                node_id,
            )
        )
        variants = cluster.pop("variant_signatures")
        cluster["variant_count"] = len(variants)
        clusters.append(cluster)
    return {
        "schema_version": TASK_MEMORY_SCHEMA_VERSION,
        "clusters": clusters,
        "node_to_cluster": node_to_cluster,
    }


def select_semantic_candidates(
    operator: str,
    parent_nodes: list[Any],
    *,
    nodes: list[Any],
    index: dict[str, Any],
    current_node: Any | None = None,
) -> list[Any]:
    nodes_by_id = {
        _node_id(node): node for node in nodes if _has_canonical_card(node)
    }
    selected: list[Any] = []
    selected_ids: set[str] = set()

    def add(node: Any | None) -> None:
        node_id = _node_id(node)
        if node_id and node_id in nodes_by_id and node_id not in selected_ids:
            selected.append(nodes_by_id[node_id])
            selected_ids.add(node_id)

    normalized_operator = str(operator or "").strip().lower()
    if normalized_operator == "debug":
        add(current_node)
    for parent in parent_nodes[:2]:
        add(parent)

    parent_ids = {_node_id(parent) for parent in parent_nodes if _node_id(parent)}
    related_children = [
        node
        for node in nodes
        if _operator(node, _card(node)) == normalized_operator
        and parent_ids.intersection(_parent_ids(node, _card(node)))
    ]
    related_children.sort(
        key=lambda node: int(
            _card(node).get("step_id") or getattr(node, "step", 0) or 0
        ),
        reverse=True,
    )
    for child in related_children:
        add(child)

    if normalized_operator == "debug" and current_node is not None:
        signature = str(_card(current_node).get("error_signature") or "unknown")
        if signature != "unknown":
            failed_ids = {
                _node_id(node)
                for node in nodes
                if not _is_valid_card(_card(node))
                and str(_card(node).get("error_signature") or "unknown") == signature
            }
            for node in reversed(nodes):
                if (
                    _operator(node, _card(node)) == "debug"
                    and _is_valid_card(_card(node))
                    and failed_ids.intersection(_parent_ids(node, _card(node)))
                ):
                    add(node)

    for cluster in _rank_clusters_for_view(index["clusters"]):
        add(nodes_by_id.get(str(cluster.get("best_node_id") or "")))
        failed = next(
            (
                nodes_by_id[node_id]
                for node_id in reversed(cluster["node_ids"])
                if node_id in nodes_by_id
                and not _is_valid_card(_card(nodes_by_id[node_id]))
            ),
            None,
        )
        add(failed)
        if cluster["node_ids"]:
            add(nodes_by_id.get(cluster["node_ids"][-1]))
    return selected


def build_selected_parent_state(
    parent: Any,
    nodes: Iterable[Any],
    *,
    lower_is_better: bool,
    child_operator: str | None = None,
    saturation_attempts: int = 3,
    recent_window: int = 3,
) -> dict[str, Any]:
    nodes = list(nodes)
    parent_id = _node_id(parent)
    parent_card = _card(parent)
    valid_nodes = [node for node in nodes if _is_valid_card(_card(node))]
    best_node = None
    for node in valid_nodes:
        if best_node is None:
            best_node = node
            continue
        node_fitness = float(_card(node)["fitness"])
        best_fitness = float(_card(best_node)["fitness"])
        if _better(node_fitness, best_fitness, lower_is_better):
            best_node = node

    offspring = [
        node
        for node in nodes
        if parent_id in _parent_ids(node, _card(node))
        and (
            not child_operator
            or _operator(node, _card(node)) == str(child_operator).lower()
        )
    ]
    offspring.sort(key=lambda node: int(_card(node).get("step_id") or getattr(node, "step", 0) or 0))
    valid_offspring = [node for node in offspring if _is_valid_card(_card(node))]
    parent_fitness = _finite_float(parent_card.get("fitness"))
    gains = []
    for child in valid_offspring:
        child_fitness = _finite_float(_card(child).get("fitness"))
        delta = None
        if parent_fitness is not None and child_fitness is not None:
            delta = (
                parent_fitness - child_fitness
                if lower_is_better
                else child_fitness - parent_fitness
            )
        if delta is None:
            delta = _finite_float(_card(child).get("delta_vs_parent"))
        if delta is not None:
            gains.append(delta)

    parent_gain_count = sum(gain > 0.0 for gain in gains)
    best_hit_count = sum(
        _card(child).get("current_best") is True for child in valid_offspring
    )
    attempts = len(offspring)
    saturated = (
        attempts >= max(1, int(saturation_attempts))
        and parent_gain_count == 0
    )
    current_best = best_node is not None and _node_id(best_node) == parent_id
    if not _is_valid_card(parent_card):
        recommended_action = "repair"
    elif saturated:
        recommended_action = "deprioritize"
    else:
        recommended_action = "continue"

    recent_gains = gains[-max(1, int(recent_window)) :]
    return {
        "parent_node_id": parent_id,
        "current_best": current_best,
        "offspring_attempts": attempts,
        "offspring_valid_count": len(valid_offspring),
        "offspring_best_hit_count": best_hit_count,
        "offspring_parent_gain_count": parent_gain_count,
        "offspring_validity_rate": len(valid_offspring) / attempts if attempts else None,
        "recent_lineage_trend": (
            sum(recent_gains) / len(recent_gains) if recent_gains else None
        ),
        "best_offspring_gain": max(gains) if gains else None,
        "saturated": saturated,
        "recommended_action": recommended_action,
    }


def validate_semantic_batch(
    payload: Any,
    nodes: Iterable[Any],
    *,
    enforce_text_limits: bool = True,
) -> dict[str, dict[str, Any]]:
    nodes = list(nodes)
    expected = {_node_id(node): node for node in nodes}
    if not isinstance(payload, dict) or set(payload) != {"cards"}:
        raise ValueError("semantic response has invalid top-level fields")
    cards = payload["cards"]
    if not isinstance(cards, list):
        raise ValueError("semantic response must contain a cards list")
    if any(not isinstance(card, dict) for card in cards):
        raise ValueError("semantic card must be an object")
    for semantic in cards:
        node_id = semantic.get("node_id")
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("semantic card has invalid node_id")
    returned_ids = [semantic["node_id"] for semantic in cards]
    if (
        len(cards) != len(expected)
        or set(returned_ids) != set(expected)
        or len(set(returned_ids)) != len(returned_ids)
    ):
        raise ValueError("semantic response must return exactly one semantic card per requested node")

    normalized: dict[str, dict[str, Any]] = {}
    for semantic in cards:
        node_id = semantic["node_id"]
        if set(semantic) != SEMANTIC_CARD_KEYS:
            raise ValueError(f"semantic card {node_id} has unexpected fields")
        if any(
            not isinstance(semantic.get(key), str)
            or not semantic[key].strip()
            for key in SEMANTIC_REQUIRED_STRINGS
        ):
            raise ValueError(f"semantic card {node_id} is missing required text")
        if semantic["change_type"] not in ALLOWED_CHANGE_TYPES:
            raise ValueError(f"semantic card {node_id} has invalid change_type")
        if semantic["lesson_disposition"] not in ALLOWED_LESSON_DISPOSITIONS:
            raise ValueError(f"semantic card {node_id} has invalid lesson_disposition")
        for list_key in ("strategy_tags", "changed_components", "evidence_node_ids"):
            values = semantic.get(list_key)
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                raise ValueError(f"semantic card {node_id} has invalid {list_key}")
            if len(values) != len(set(values)):
                raise ValueError(f"semantic card {node_id} has duplicate {list_key}")
        if len(semantic["strategy_tags"]) > 8 or len(semantic["changed_components"]) > 8:
            raise ValueError(f"semantic card {node_id} has too many semantic tags")
        if not 1 <= len(semantic["evidence_node_ids"]) <= 3:
            raise ValueError(f"semantic card {node_id} has invalid evidence_node_ids")
        if any(
            not value.strip() or len(value) > 48
            for value in [*semantic["strategy_tags"], *semantic["changed_components"]]
        ):
            raise ValueError(f"semantic card {node_id} has invalid semantic tag text")

        node = expected[node_id]
        canonical_parents = [
            parent
            for parent in list(getattr(node, "parents", []) or [])
            if _has_canonical_card(parent)
        ]
        allowed_evidence = {node_id, *map(_node_id, canonical_parents)}
        evidence = set(semantic["evidence_node_ids"])
        if not evidence.issubset(allowed_evidence):
            raise ValueError(f"semantic card {node_id} contains illegal evidence node ids")
        if node_id not in evidence:
            raise ValueError(f"semantic card {node_id} evidence must include the current node")
        if semantic["change_type"] not in _allowed_change_types_for_node(node):
            raise ValueError(
                f"semantic card {node_id} has inconsistent operator/change_type"
            )
        delta = _finite_float(_card(node).get("delta_vs_parent"))
        if semantic["lesson_disposition"] not in _allowed_lesson_dispositions_for_node(
            node
        ) and not _is_valid_card(_card(node)):
            raise ValueError(f"semantic card {node_id} cannot keep a failed node")
        if (
            delta is not None
            and delta < 0.0
            and semantic["lesson_disposition"]
            not in _allowed_lesson_dispositions_for_node(node)
        ):
            raise ValueError(
                f"semantic card {node_id} cannot keep a regressing child"
            )
        code = str(getattr(node, "code", "") or "")
        executable_source = _executable_recipe_source(code)
        normalized_source = re.sub(
            r"[^a-z0-9]+",
            "",
            executable_source.lower(),
        )
        recipe = extract_deterministic_recipe(code)
        evidence_recipes = [
            recipe,
            *[
                extract_deterministic_recipe(getattr(parent, "code", "") or "")
                for parent in canonical_parents
            ],
        ]
        grounded_models = {
            model
            for evidence_recipe in evidence_recipes
            for model in evidence_recipe["core_models"]
            if model != "generic"
        }
        core_models = [
            model for model in recipe["core_models"] if model != "generic"
        ]
        current_models = set(core_models)
        if core_models:
            normalized_summary = re.sub(
                r"[^a-z0-9]+",
                "",
                str(semantic["method_summary"]).lower(),
            )
            supported_model_terms = {
                re.sub(r"[^a-z0-9]+", "", term.lower())
                for model in core_models
                for term in (model, *MODEL_PATTERNS.get(model, ()))
            }
            if not any(
                term and term in normalized_summary
                for term in supported_model_terms
            ):
                raise ValueError(
                    f"semantic card {node_id} method summary is not grounded in the deterministic model"
                )
        current_method_narrative = " ".join(
            (
                str(semantic["method_summary"]),
                *map(str, semantic["strategy_tags"]),
            )
        )
        current_method_models = set(
            _matched_labels(current_method_narrative, MODEL_PATTERNS)
        )
        unsupported_current_models = current_method_models - current_models
        if unsupported_current_models:
            raise ValueError(
                f"semantic card {node_id} method summary is not grounded in current code: "
                f"{sorted(unsupported_current_models)}"
            )
        relative_narrative = " ".join(
            (
                str(semantic["change_summary"]),
                str(semantic["outcome_lesson"]),
                *map(str, semantic["changed_components"]),
            )
        )
        mentioned_models = set(_matched_labels(relative_narrative, MODEL_PATTERNS))
        unsupported_models = mentioned_models - grounded_models
        if unsupported_models:
            raise ValueError(
                f"semantic card {node_id} method claims are not grounded: "
                f"{sorted(unsupported_models)}"
            )
        allowed_strategy_tags = set(_allowed_strategy_tags(recipe))
        for tag in semantic["strategy_tags"]:
            if tag not in allowed_strategy_tags:
                raise ValueError(
                    f"semantic card {node_id} has unsupported strategy tag: {tag}"
                )
        for component in semantic["changed_components"]:
            normalized_component = re.sub(
                r"[^a-z0-9]+",
                "",
                component.lower(),
            )
            if normalized_component in normalized_source:
                continue
            if any(
                category in normalized_component
                or normalized_component in category
                for category in ALLOWED_CHANGED_COMPONENT_CATEGORIES
            ):
                continue
            raise ValueError(
                f"semantic card {node_id} has unsupported changed component: {component}"
            )
        if enforce_text_limits and any(
            len(str(semantic[key])) > max_length
            for key, max_length in SEMANTIC_TEXT_LIMITS.items()
        ):
            raise ValueError(f"semantic card {node_id} exceeds text limits")
        normalized[node_id] = dict(semantic)
    return normalized


def _compact(value: Any, max_chars: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 1)].rstrip() + "…"


def _bounded_lines(lines: Iterable[str], max_chars: int) -> str:
    selected: list[str] = []
    used = 0
    for line in lines:
        line = str(line)
        added = len(line) + (1 if selected else 0)
        if used + added > max_chars:
            break
        selected.append(line)
        used += added
    return "\n".join(selected)


def _rank_clusters_for_view(clusters: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    clusters = list(clusters)
    frequent = sorted(
        clusters,
        key=lambda cluster: (-int(cluster["attempts"]), cluster["cluster_id"]),
    )
    promising = sorted(
        clusters,
        key=lambda cluster: (
            cluster.get("best_fitness") is None,
            -float(cluster.get("valid_count") or 0)
            / max(1, int(cluster.get("attempts") or 0)),
            int(cluster["attempts"]),
            cluster["cluster_id"],
        ),
    )
    ranked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index in range(max(len(frequent), len(promising))):
        for collection in (frequent, promising):
            if index >= len(collection):
                continue
            cluster = collection[index]
            cluster_id = str(cluster["cluster_id"])
            if cluster_id not in seen:
                ranked.append(cluster)
                seen.add(cluster_id)
    return ranked


def _global_view_lines(
    index: dict[str, Any],
    nodes_by_id: dict[str, Any],
    max_clusters: int,
) -> list[str]:
    clusters = _rank_clusters_for_view(index["clusters"])[
        : max(1, int(max_clusters))
    ]
    lines = ["Task-global method index"]
    for cluster in clusters:
        representative_id = cluster.get("best_node_id") or cluster["node_ids"][-1]
        representative = nodes_by_id.get(representative_id)
        card = _card(representative) if representative is not None else {}
        memory = card.get("memory_v1")
        semantic = memory.get("semantic") if isinstance(memory, dict) else None
        summary = ""
        if isinstance(semantic, dict):
            summary = _compact(semantic.get("method_summary"), 220)
        if not summary:
            summary = _compact(
                _redact_score_lines(card.get("analysis") or card.get("plan"), 220),
                220,
            )
        recipe = cluster["recipe"]
        members = [nodes_by_id[node_id] for node_id in cluster["node_ids"]]
        success_nodes = [
            node
            for node in members
            if _is_valid_card(_card(node))
            and (
                _finite_float(_card(node).get("delta_vs_parent")) is None
                or float(_card(node)["delta_vs_parent"]) >= 0.0
            )
        ]
        success = next(
            (
                node
                for node in success_nodes
                if _node_id(node) == cluster.get("best_node_id")
            ),
            success_nodes[-1] if success_nodes else None,
        )
        failure_nodes = [
            node
            for node in members
            if not _is_valid_card(_card(node))
            or (
                _finite_float(_card(node).get("delta_vs_parent")) is not None
                and float(_card(node)["delta_vs_parent"]) < 0.0
            )
        ]
        failure = next(
            (node for node in reversed(failure_nodes) if not _is_valid_card(_card(node))),
            failure_nodes[-1] if failure_nodes else None,
        )

        def outcome_lesson(node: Any | None) -> str:
            if node is None:
                return "none"
            node_card = _card(node)
            node_memory = node_card.get("memory_v1")
            node_semantic = (
                node_memory.get("semantic")
                if isinstance(node_memory, dict)
                else None
            )
            lesson = (
                node_semantic.get("outcome_lesson")
                if isinstance(node_semantic, dict)
                else _redact_score_lines(node_card.get("analysis"), 220)
            )
            return _compact(lesson, 220) or "unavailable"

        opportunity_deltas = [
            delta
            for node in members
            if _operator(node, _card(node)) in {"improve", "crossover"}
            and (delta := _finite_float(_card(node).get("delta_vs_parent")))
            is not None
        ]
        if int(cluster["valid_count"]) == 0:
            opportunity = "repair"
        elif int(cluster["failed_count"]) > int(cluster["valid_count"]):
            opportunity = "repair"
        elif len(opportunity_deltas) >= 3 and not any(
            delta > 0.0 for delta in opportunity_deltas
        ):
            opportunity = "deprioritize"
        else:
            opportunity = "continue"
        lines.append(
            "- "
            f"{cluster['cluster_id']}: pipeline={recipe['pipeline']}, "
            f"models={','.join(recipe['core_models'])}, attempts={cluster['attempts']}, "
            f"valid={cluster['valid_count']}, failed={cluster['failed_count']}, "
            f"variants={cluster['variant_count']}, best_node={cluster.get('best_node_id') or 'none'}, "
            f"best_fitness={cluster.get('best_fitness')}; summary={summary or 'unavailable'}"
        )
        lines.append(
            "  "
            f"success_evidence={_node_id(success) if success else 'none'}; "
            f"lesson={outcome_lesson(success)}"
        )
        lines.append(
            "  "
            f"failure_evidence={_node_id(failure) if failure else 'none'}; "
            f"lesson={outcome_lesson(failure)}"
        )
        lines.append(f"  opportunity={opportunity}")
    return lines


def _intervention_lines(
    parent: Any,
    nodes: list[Any],
    max_interventions: int,
    *,
    child_operator: str,
) -> list[str]:
    parent_id = _node_id(parent)
    children = [
        node
        for node in nodes
        if parent_id in _parent_ids(node, _card(node))
        and _operator(node, _card(node)) == child_operator
    ]
    children.sort(
        key=lambda node: int(_card(node).get("step_id") or getattr(node, "step", 0) or 0),
        reverse=True,
    )
    lines = ["Offspring intervention ledger"]
    for child in children[: max(1, int(max_interventions))]:
        card = _card(child)
        memory = card.get("memory_v1")
        semantic = memory.get("semantic") if isinstance(memory, dict) else None
        lesson = ""
        change = ""
        if isinstance(semantic, dict):
            change = _compact(semantic.get("change_summary"), 140)
            lesson = _compact(semantic.get("outcome_lesson"), 180)
        if not change:
            change = _compact(_redact_score_lines(card.get("plan"), 140), 140)
        if not lesson:
            lesson = _compact(
                _redact_score_lines(card.get("analysis"), 180),
                180,
            )
        lines.append(
            "- "
            f"child={_node_id(child)}, operator={card.get('operator') or 'unknown'}, "
            f"status={card.get('status') or 'unknown'}, gain={card.get('delta_vs_parent')}; "
            f"change={change or 'unavailable'}; lesson={lesson or 'unavailable'}"
        )
    if len(lines) == 1:
        lines.append("- none")
    return lines


def _crossover_view_lines(
    parent_nodes: list[Any],
    nodes: list[Any],
    index: dict[str, Any],
) -> list[str]:
    first, second = parent_nodes[:2]
    first_cluster = index["node_to_cluster"].get(_node_id(first))
    second_cluster = index["node_to_cluster"].get(_node_id(second))
    relationship = (
        "same_method_cluster"
        if first_cluster == second_cluster
        else "different_method_clusters"
    )
    first_recipe = _card(first).get("memory_v1", {}).get(
        "deterministic_recipe",
        extract_deterministic_recipe(getattr(first, "code", "") or ""),
    )
    second_recipe = _card(second).get("memory_v1", {}).get(
        "deterministic_recipe",
        extract_deterministic_recipe(getattr(second, "code", "") or ""),
    )

    def components(recipe: dict[str, Any]) -> set[str]:
        return {
            *map(str, recipe.get("core_models") or []),
            *map(str, recipe.get("representations") or []),
            *map(str, recipe.get("validation") or []),
        } - {"generic"}

    first_components = components(first_recipe)
    second_components = components(second_recipe)
    pair_key = frozenset((first_cluster, second_cluster))
    pair_children = []
    for child in nodes:
        child_card = _card(child)
        if _operator(child, child_card) != "crossover":
            continue
        child_parent_clusters = frozenset(
            index["node_to_cluster"].get(parent_id)
            for parent_id in _parent_ids(child, child_card)
            if index["node_to_cluster"].get(parent_id)
        )
        if child_parent_clusters == pair_key:
            pair_children.append(child)
    valid_pair_children = [
        child for child in pair_children if _is_valid_card(_card(child))
    ]
    positive_pair_children = [
        child
        for child in valid_pair_children
        if (_finite_float(_card(child).get("delta_vs_parent")) or 0.0) > 0.0
    ]
    conflict = next(
        (
            child
            for child in reversed(pair_children)
            if not _is_valid_card(_card(child))
        ),
        None,
    )
    conflict_card = _card(conflict) if conflict is not None else {}
    conflict_memory = conflict_card.get("memory_v1")
    conflict_semantic = (
        conflict_memory.get("semantic")
        if isinstance(conflict_memory, dict)
        else None
    )
    conflict_lesson = (
        conflict_semantic.get("outcome_lesson")
        if isinstance(conflict_semantic, dict)
        else _redact_score_lines(conflict_card.get("analysis"), 240)
    )
    return [
        "Crossover complementarity",
        (
            "- "
            f"parent_1={_node_id(first)}:{first_cluster}, "
            f"parent_2={_node_id(second)}:{second_cluster}, "
            f"relationship={relationship}"
        ),
        (
            "- "
            f"shared_components={','.join(sorted(first_components & second_components)) or 'none'}; "
            f"parent_1_unique={','.join(sorted(first_components - second_components)) or 'none'}; "
            f"parent_2_unique={','.join(sorted(second_components - first_components)) or 'none'}"
        ),
        (
            "- "
            f"pair_history_attempts={len(pair_children)}, valid={len(valid_pair_children)}, "
            f"positive_gain={len(positive_pair_children)}"
        ),
        (
            "- known_conflict="
            + (
                f"{_node_id(conflict)}:{conflict_card.get('error_signature') or 'unknown'}; "
                f"lesson={_compact(conflict_lesson, 240) or 'unavailable'}"
                if conflict is not None
                else "none"
            )
        ),
    ]


def _debug_view_lines(current_node: Any, nodes: list[Any]) -> list[str]:
    current_card = _card(current_node)
    signature = str(current_card.get("error_signature") or "unknown")
    debug_depth = 0
    cursor = current_node
    while cursor is not None and _operator(cursor, _card(cursor)) == "debug":
        debug_depth += 1
        cursor = next(iter(list(getattr(cursor, "parents", []) or [])), None)

    last_known_good = None
    queue = list(getattr(current_node, "parents", []) or [])
    visited: set[str] = set()
    while queue:
        candidate = queue.pop(0)
        candidate_id = _node_id(candidate)
        if not candidate_id or candidate_id in visited:
            continue
        visited.add(candidate_id)
        if _is_valid_card(_card(candidate)):
            last_known_good = candidate
            break
        queue.extend(list(getattr(candidate, "parents", []) or []))

    lines = [
        "Debug repair memory",
        (
            f"- current_node={_node_id(current_node)}, error_signature={signature}, "
            f"debug_depth={debug_depth}"
        ),
        "Successful same-error repairs",
    ]
    repairs = []
    children_by_parent: dict[str, list[Any]] = {}
    for child in nodes:
        for parent_id in _parent_ids(child, _card(child)):
            children_by_parent.setdefault(parent_id, []).append(child)
    if signature != "unknown":
        for failed in nodes:
            failed_card = _card(failed)
            if (
                str(failed_card.get("error_signature") or "unknown") != signature
                or _is_valid_card(failed_card)
            ):
                continue
            for child in children_by_parent.get(_node_id(failed), []):
                child_card = _card(child)
                if (
                    _operator(child, child_card) == "debug"
                    and _is_valid_card(child_card)
                ):
                    repairs.append((failed, child))
    for failed, repaired in repairs[-6:]:
        repaired_card = _card(repaired)
        memory = repaired_card.get("memory_v1")
        semantic = memory.get("semantic") if isinstance(memory, dict) else None
        lesson = (
            semantic.get("outcome_lesson")
            if isinstance(semantic, dict)
            else _redact_score_lines(repaired_card.get("analysis"), 280)
        )
        lines.append(
            f"- {_node_id(failed)} -> {_node_id(repaired)}: "
            f"{_compact(lesson, 280) or 'repair succeeded'}"
        )
    if signature == "unknown":
        lines.append("- none (error signature unavailable; no cross-error retrieval)")
    elif not repairs:
        lines.append("- none")
    lines.append(
        f"- last_known_good={_node_id(last_known_good) if last_known_good else 'none'}"
    )
    return lines


def build_task_memory_view(
    operator: str,
    parent_nodes: list[Any],
    *,
    journal: Any,
    lower_is_better: bool,
    config: Any,
    current_node: Any | None = None,
    method_index: dict[str, Any] | None = None,
) -> str:
    nodes = list(getattr(journal, "nodes", []) or [])
    for parent in parent_nodes:
        if _node_id(parent) and all(_node_id(node) != _node_id(parent) for node in nodes):
            nodes.append(parent)
    if current_node is not None and all(
        _node_id(node) != _node_id(current_node) for node in nodes
    ):
        nodes.append(current_node)
    nodes_by_id = {
        _node_id(node): node
        for node in nodes
        if _node_id(node) and _has_canonical_card(node)
    }
    if not nodes_by_id:
        return ""

    resolved = task_memory_manager_config(config)["view"]
    max_chars = max(256, int(resolved["max_chars"]))
    normalized_operator = str(operator or "").strip().lower()
    index = method_index or build_task_method_index(
        nodes_by_id.values(), lower_is_better=lower_is_better
    )

    if normalized_operator == "debug":
        focus = current_node or (parent_nodes[0] if parent_nodes else None)
        if focus is None:
            return ""
        return _bounded_lines(_debug_view_lines(focus, list(nodes_by_id.values())), max_chars)

    global_budget = min(
        int(resolved["global_max_chars"]),
        max_chars if normalized_operator == "draft" else max(128, int(max_chars * 0.48)),
    )
    global_memory = _bounded_lines(
        _global_view_lines(index, nodes_by_id, int(resolved["max_clusters"])),
        global_budget,
    )
    if normalized_operator == "draft" or not parent_nodes:
        return global_memory[:max_chars]

    local_lines: list[str] = []
    if normalized_operator == "crossover" and len(parent_nodes) >= 2:
        local_lines.extend(
            _crossover_view_lines(
                parent_nodes,
                list(nodes_by_id.values()),
                index,
            )
        )
    for parent_index, parent in enumerate(parent_nodes[:2], start=1):
        state = build_selected_parent_state(
            parent,
            nodes_by_id.values(),
            lower_is_better=lower_is_better,
            child_operator=normalized_operator,
            saturation_attempts=int(resolved["saturation_attempts"]),
            recent_window=int(resolved["recent_window"]),
        )
        title = "Selected parent opportunity" if len(parent_nodes) == 1 else f"Parent {parent_index} opportunity"
        local_lines.extend(
            [
                title,
                (
                    "- "
                    f"node={state['parent_node_id']}, current_best={state['current_best']}, "
                    f"attempts={state['offspring_attempts']}, valid={state['offspring_valid_count']}, "
                    f"best_hits={state['offspring_best_hit_count']}, "
                    f"parent_gains={state['offspring_parent_gain_count']}, "
                    f"recent_trend={state['recent_lineage_trend']}, saturated={state['saturated']}, "
                    f"recommended_action={state['recommended_action']}"
                ),
            ]
        )
        local_lines.extend(
            _intervention_lines(
                parent,
                list(nodes_by_id.values()),
                int(resolved["max_interventions"]),
                child_operator=normalized_operator,
            )
        )
    local_budget = min(int(resolved["local_max_chars"]), max_chars - len(global_memory) - 2)
    local_memory = _bounded_lines(local_lines, max(0, local_budget))
    combined = "\n\n".join(part for part in (global_memory, local_memory) if part)
    return combined[:max_chars]
