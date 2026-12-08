#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import yaml
from dotenv import load_dotenv


class StopSearch(RuntimeError):
    pass


def _load_yaml(path: Path) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")))


def _build_evolutionary_solver_config(
    *, runner_cfg, task_cfg, aira_evo_dir, operators, memory_cfg, debug_memory_cfg,
    experience_cfg, cross_improve_cfg, solver_defaults, base_solver_defaults,
):
    """Build the actual runtime config used by main, including repair policy."""
    from dojo.config_dataclasses.solver.evo import EvolutionarySolverConfig

    solver_cfg_overrides = dict(runner_cfg.get("solver") or {})
    time_limit_secs = int(
        runner_cfg.get("model_plus_sandbox_time_budget")
        or solver_cfg_overrides.get("time_limit_secs")
        or base_solver_defaults.get("time_limit_secs")
    )
    solver_cfg = EvolutionarySolverConfig(
        step_limit=int(solver_cfg_overrides.get("step_limit", solver_defaults["step_limit"])),
        available_packages=list(
            solver_cfg_overrides.get(
                "available_packages",
                base_solver_defaults["available_packages"],
            )
        ),
        operators=operators,
        memory=memory_cfg,
        debug_memory=debug_memory_cfg,
        exp_name=str(task_cfg["task_name"]).replace("/", "_").replace("\\", "_"),
        execution_timeout=int(
            solver_cfg_overrides.get(
                "execution_timeout",
                base_solver_defaults["execution_timeout"],
            )
        ),
        time_limit_secs=time_limit_secs,
        export_search_results=bool(
            solver_cfg_overrides.get(
                "export_search_results",
                base_solver_defaults.get("export_search_results", True),
            )
        ),
        checkpoint_path=str(aira_evo_dir / "checkpoint"),
        use_test_score=bool(
            solver_cfg_overrides.get(
                "use_test_score",
                solver_defaults.get("use_test_score", False),
            )
        ),
        use_complexity=bool(
            solver_cfg_overrides.get(
                "use_complexity",
                solver_defaults.get("use_complexity", False),
            )
        ),
        max_llm_call_retries=int(
            solver_cfg_overrides.get(
                "max_llm_call_retries",
                base_solver_defaults.get("max_llm_call_retries", 3),
            )
        ),
        num_islands=int(solver_cfg_overrides.get("num_islands", solver_defaults["num_islands"])),
        max_island_size=int(
            solver_cfg_overrides.get(
                "max_island_size",
                solver_defaults["max_island_size"],
            )
        ),
        crossover_prob=float(
            solver_cfg_overrides.get(
                "crossover_prob",
                solver_defaults["crossover_prob"],
            )
        ),
        migration_prob=float(
            solver_cfg_overrides.get(
                "migration_prob",
                solver_defaults["migration_prob"],
            )
        ),
        initial_temp=float(
            solver_cfg_overrides.get(
                "initial_temp",
                solver_defaults["initial_temp"],
            )
        ),
        final_temp=float(
            solver_cfg_overrides.get(
                "final_temp",
                solver_defaults["final_temp"],
            )
        ),
        num_generations_till_migration=int(
            solver_cfg_overrides.get(
                "num_generations_till_migration",
                solver_defaults["num_generations_till_migration"],
            )
        ),
        num_generations_till_crossover=int(
            solver_cfg_overrides.get(
                "num_generations_till_crossover",
                solver_defaults["num_generations_till_crossover"],
            )
        ),
        few_shot=dict(
            solver_cfg_overrides.get(
                "few_shot",
                base_solver_defaults["few_shot"],
            )
        ),
        num_generations=int(
            solver_cfg_overrides.get(
                "num_generations",
                solver_defaults["num_generations"],
            )
        ),
        individuals_per_generation=int(
            solver_cfg_overrides.get(
                "individuals_per_generation",
                solver_defaults["individuals_per_generation"],
            )
        ),
        max_debug_time=float(
            solver_cfg_overrides.get(
                "max_debug_time",
                solver_defaults["max_debug_time"],
            )
        ),
        max_debug_depth=int(
            solver_cfg_overrides.get(
                "max_debug_depth",
                solver_defaults["max_debug_depth"],
            )
        ),
        data_preview=bool(
            solver_cfg_overrides.get(
                "data_preview",
                solver_defaults["data_preview"],
            )
        ),
        experience=experience_cfg,
        cross_improve=cross_improve_cfg,
        debug_gate=dict(solver_cfg_overrides.get("debug_gate") or {}),
        repair_prompt=dict(solver_cfg_overrides.get("repair_prompt") or {}),
    )

    for key in ("debug_gate", "repair_prompt"):
        expected = dict(solver_cfg_overrides.get(key) or {})
        if getattr(solver_cfg, key) != expected:
            raise ValueError(f"Runtime solver lost {key} configuration")
    return solver_cfg



def _strip_target(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key != "_target_"}


def _merge_generation_kwargs(
    base_kwargs: dict[str, Any],
    override_kwargs: dict[str, Any],
) -> dict[str, Any]:
    merged = dict(base_kwargs)
    override_payload = dict(override_kwargs)
    if "extra_body" in base_kwargs and "extra_body" in override_kwargs:
        override_payload["extra_body"] = {
            **dict(base_kwargs["extra_body"] or {}),
            **dict(override_kwargs["extra_body"] or {}),
        }
    merged.update(override_payload)
    return merged


def _finalize_node_card_generation_kwargs(
    generation_kwargs: dict[str, Any],
    *,
    configured_limit: int,
) -> dict[str, Any]:
    hardened = dict(generation_kwargs)
    configured_limit = min(1999, max(1, int(configured_limit)))
    requested_limits = [
        int(hardened[key])
        for key in ("max_tokens", "max_completion_tokens")
        if hardened.get(key) is not None
    ]
    requested_limit = min(requested_limits, default=configured_limit)
    hardened["max_tokens"] = min(configured_limit, max(1, requested_limit))
    hardened.pop("max_completion_tokens", None)
    hardened["temperature"] = 0.0
    hardened["top_p"] = 1.0

    extra_body = hardened.get("extra_body")
    if isinstance(extra_body, dict):
        extra_body = dict(extra_body)
        chat_template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
        has_nested_thinking_control = "enable_thinking" in chat_template_kwargs
        has_top_level_thinking_control = "enable_thinking" in extra_body
        has_reasoning_controls = (
            "separate_reasoning" in extra_body
            or has_nested_thinking_control
            or has_top_level_thinking_control
        )
        if has_reasoning_controls:
            if has_nested_thinking_control:
                chat_template_kwargs["enable_thinking"] = False
                extra_body["chat_template_kwargs"] = chat_template_kwargs
            if has_top_level_thinking_control:
                extra_body["enable_thinking"] = False
            extra_body["separate_reasoning"] = False
        hardened["extra_body"] = extra_body

    return hardened


def _prompt_content(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "\n".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
    return str(content or "")


def _extract_prompt_messages(
    operator_metric: dict[str, Any] | None,
) -> tuple[str, str, str]:
    if not operator_metric:
        return "", "", ""

    prompt_messages = list(operator_metric.get("prompt_messages") or [])
    completion_text = str(operator_metric.get("completion_text") or "")
    system_prompt = ""
    user_prompt = ""
    for message in prompt_messages:
        if not system_prompt and str(message.get("role")) == "system":
            system_prompt = _prompt_content(message)
        if str(message.get("role")) == "user":
            user_prompt = _prompt_content(message)
    return system_prompt, user_prompt, completion_text


def _sum_operator_usage(operator_metrics: list[dict[str, Any]]) -> dict[str, float]:
    totals = {
        "cost": 0.0,
        "prompt_tokens": 0.0,
        "completion_tokens": 0.0,
        "total_tokens": 0.0,
        "latency": 0.0,
    }
    for operator_metric in operator_metrics:
        usage = dict(operator_metric.get("usage") or {})
        totals["cost"] += float(usage.get("cost") or 0.0)
        totals["prompt_tokens"] += float(usage.get("prompt_tokens") or 0.0)
        totals["completion_tokens"] += float(usage.get("completion_tokens") or 0.0)
        totals["total_tokens"] += float(usage.get("total_tokens") or 0.0)
        totals["latency"] += float(usage.get("latency") or 0.0)
    return totals


def _sum_named_operator_usage(
    nodes: list[Any],
    operator_name: str,
) -> tuple[int, dict[str, float]]:
    matching_metrics: list[dict[str, Any]] = []
    for node in nodes:
        operators = list(getattr(node, "operators_used", []) or [])
        metrics = list(getattr(node, "operators_metrics", []) or [])
        for index, operator in enumerate(operators):
            if str(operator) == str(operator_name) and index < len(metrics):
                metric = metrics[index]
                if isinstance(metric, dict):
                    matching_metrics.append(metric)
    return len(matching_metrics), _sum_operator_usage(matching_metrics)


def _sum_rejected_repair_usage(nodes: list[Any]) -> dict[str, Any]:
    """Include generated-but-rejected candidates without charging accepted ones twice."""
    events: dict[str, dict[str, Any]] = {}
    for node in nodes:
        info = getattr(getattr(node, "metric", None), "info", {}) or {}
        for event in info.get("debug_gate_events") or []:
            if event.get("event") == "preflight" and event.get("accepted") is False:
                events.setdefault(str(event["event_id"]), event)
    usage = _sum_operator_usage(list(events.values()))
    return {
        "event_count": len(events),
        "model_call_count": sum(
            int((event.get("repair_contract") or {}).get("model_call_count") or 0)
            for event in events.values()
        ),
        **usage,
    }


def _summarize_task_model_usage(
    step_stats: list[dict[str, Any]],
    memory_usage: dict[str, Any],
    rejected_repair_usage: dict[str, Any],
) -> dict[str, Any]:
    # Keep operator_total_* comparable to existing executed-node summaries.
    # Rejected candidates have no node/step; their separate ledger is additive.
    totals: dict[str, Any] = {"rejected_repair_usage": dict(rejected_repair_usage)}
    for name, step_key, usage_key, convert in (
        ("cost", "cost", "cost", float),
        ("prompt_tokens", "prompt_tokens", "prompt_tokens", int),
        ("completion_tokens", "completion_tokens", "completion_tokens", int),
        ("tokens", "total_tokens", "total_tokens", int),
        ("model_time", "model_time_used", "latency", float),
    ):
        operator_total = sum(convert(step[step_key]) for step in step_stats)
        totals["operator_total_" + name] = operator_total
        totals["total_" + name] = (
            operator_total
            + convert(memory_usage.get(usage_key) or 0)
            + convert(rejected_repair_usage.get(usage_key) or 0)
        )
    return totals


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(text, encoding="utf-8")
    temporary_path.replace(path)


def _load_task_memory_usage_ledger(output_dir: Path) -> dict[str, Any] | None:
    ledger_path = output_dir / "task_memory_usage_v1.json"
    if not ledger_path.exists():
        return None
    try:
        payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("backend") != "node_card_v1":
        return None
    return payload


def _persist_task_memory_usage_ledger(
    ledger: dict[str, Any],
    *,
    output_dir: Path,
) -> None:
    _atomic_write_text(
        output_dir / "task_memory_usage_v1.json",
        json.dumps(ledger, indent=2),
    )


def _persist_experience_card(
    card: dict[str, Any],
    *,
    experience_cards: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    node_id = str(card.get("node_id") or "")
    replaced = False
    for index, existing in enumerate(experience_cards):
        if str(existing.get("node_id") or "") == node_id:
            experience_cards[index] = card
            replaced = True
            break
    if not replaced:
        experience_cards.append(card)

    _atomic_write_text(
        output_dir / "experience_cards.jsonl",
        "\n".join(json.dumps(item) for item in experience_cards) + "\n",
    )
    step_id = card.get("step_id")
    if step_id is not None:
        _atomic_write_text(
            output_dir / f"step_{int(step_id)}" / "experience_card.json",
            json.dumps(card, indent=2),
        )


def _persist_repair_event(
    output_dir: Path,
    event: dict[str, Any],
    *,
    node_step: int | None,
    experience_cards: list[dict[str, Any]],
) -> None:
    """Persist late repair metadata without replaying node execution or usage."""
    ledger_path = output_dir / "repair_events.jsonl"
    events = (
        [json.loads(line) for line in ledger_path.read_text().splitlines() if line.strip()]
        if ledger_path.exists() else []
    )
    existing = next((item for item in events if item.get("event_id") == event["event_id"]), None)
    if existing is not None and existing != event:
        raise ValueError(f"Conflicting repair event ID: {event['event_id']}")
    if existing is None:
        events.append(event)
        _atomic_write_text(ledger_path, "\n".join(json.dumps(item) for item in events) + "\n")

    node_events = [item for item in events if item.get("node_id") == event.get("node_id")]
    metadata = {"debug_gate_events": node_events}
    decisions = [item for item in node_events if item.get("event") == "decision"]
    if decisions:
        metadata["debug_gate"] = decisions[-1]
    if node_step is not None:
        step_dir = output_dir / f"step_{int(node_step) - 1}"
        for filename in ("stat.json", "experience_card.json"):
            path = step_dir / filename
            if path.exists():
                payload = json.loads(path.read_text())
                payload.update(metadata)
                _atomic_write_text(path, json.dumps(payload, indent=2))
    for card in experience_cards:
        if str(card.get("node_id")) == str(event.get("node_id")):
            card.update(metadata)
            _persist_experience_card(card, experience_cards=experience_cards, output_dir=output_dir)
            break


def _restore_repair_events(
    output_dir: Path,
    nodes: list[Any],
    *,
    experience_cards: list[dict[str, Any]],
    step_stats: list[dict[str, Any]],
) -> None:
    """Replay durable metadata only for nodes retained by the checkpoint."""
    ledger_path = output_dir / "repair_events.jsonl"
    if not ledger_path.exists():
        return
    node_index = {str(node.id): node for node in nodes}
    for line in ledger_path.read_text().splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        node = node_index.get(str(event.get("node_id")))
        if node is None or node.metric is None:
            continue
        info = node.metric.info
        events = info.setdefault("debug_gate_events", [])
        existing = next((item for item in events if item.get("event_id") == event["event_id"]), None)
        if existing is not None and existing != event:
            raise ValueError(f"Conflicting checkpoint repair event: {event['event_id']}")
        if existing is None:
            events.append(event)
        if event.get("event") == "decision":
            info["debug_gate"] = event
        _persist_repair_event(
            output_dir, event, node_step=node.step, experience_cards=experience_cards,
        )
        for item in step_stats:
            if item.get("node_id") == node.id:
                item["debug_gate_events"] = list(events)
                item["debug_gate"] = info.get("debug_gate")


def _node_sort_key(node: Any) -> tuple[int, str]:
    step = getattr(node, "step", None)
    try:
        step_value = int(step) if step is not None else -1
    except (TypeError, ValueError):
        step_value = -1
    return step_value, str(getattr(node, "id", ""))


def _node_selection_score(node: Any) -> Any | None:
    if getattr(node, "metric", None) is None:
        return None
    aux_info = dict(node.metric.info or {})
    if "selection_score" in aux_info:
        return aux_info.get("selection_score")
    return aux_info.get("validation_score")


def _final_score_source(selected_source: str | None, aux_source: Any | None) -> str | None:
    if selected_source == "random_no_valid":
        return "random_no_valid"
    return str(aux_source) if aux_source is not None else selected_source


def _coerce_float_value(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric != numeric or numeric in (float("inf"), float("-inf")):
        return None
    return numeric


def _score_is_better_value(
    candidate: Any,
    incumbent: Any,
    *,
    higher_is_better: bool,
) -> bool:
    candidate_score = _coerce_float_value(candidate)
    incumbent_score = _coerce_float_value(incumbent)
    if candidate_score is None:
        return False
    if incumbent_score is None:
        return True
    if higher_is_better:
        return candidate_score > incumbent_score
    return candidate_score < incumbent_score


def _submit_score_from_result(
    result: dict[str, Any] | None,
    *,
    evaluation_protocol: str,
) -> float | None:
    if not result:
        return None
    submit_score = _coerce_float_value(result.get("submit_score"))
    if submit_score is not None:
        return submit_score
    if str(evaluation_protocol).strip().lower() == "method2_0616":
        test_score = _coerce_float_value(result.get("test_score"))
        if test_score is not None:
            return test_score
        raw_scores = dict(result.get("raw_scores") or {})
        return _coerce_float_value(raw_scores.get("sandbox_test_score"))
    return _coerce_float_value(result.get("score"))


def _select_method2_oracle_score(
    *,
    final_test_score: Any,
    submit_test_score: Any,
    higher_is_better: bool,
) -> tuple[float | None, str | None]:
    # Method2 oracle is intentionally scoped to the validation-selected final node.
    # It compares that selected node's test score observed during search with the
    # fresh submit rerun test score for the same selected node. It must not scan
    # all search nodes and choose the global best test score.
    best_score = None
    best_source = None
    for source, score in (
        ("final_test_score", final_test_score),
        ("submit_test_score", submit_test_score),
    ):
        if _score_is_better_value(
            score,
            best_score,
            higher_is_better=higher_is_better,
        ):
            best_score = _coerce_float_value(score)
            best_source = source
    return best_score, best_source


def _select_best_available_node(
    solver: Any,
    *,
    seed: int,
    task_name: str,
    sample_index: int,
) -> Any | None:
    candidate_nodes = [
        node
        for node in solver.journal.nodes
        if not solver.journal.is_root_node(node) and str(getattr(node, "code", "") or "")
    ]
    valid_nodes = [
        node
        for node in candidate_nodes
        if _node_selection_score(node) is not None
    ]
    if valid_nodes:
        selected = max(valid_nodes, key=lambda node: node.metric)
        setattr(selected, "_final_selection_source", "validation")
        return selected

    if candidate_nodes:
        stable_candidates = sorted(candidate_nodes, key=_node_sort_key)
        rng = random.Random(f"{seed}:{task_name}:{sample_index}:final_select")
        selected = rng.choice(stable_candidates)
        setattr(selected, "_final_selection_source", "random_no_valid")
        return selected
    return None


def _rank_submit_candidates(solver: Any) -> list[Any]:
    """Rank executable candidates by validation metric without test feedback."""

    candidates = [
        node
        for node in solver.journal.nodes
        if not solver.journal.is_root_node(node)
        and str(getattr(node, "code", "") or "")
        and _node_selection_score(node) is not None
    ]
    return sorted(candidates, key=lambda node: node.metric, reverse=True)


def _next_submit_candidate_index(
    *,
    current_index: int,
    candidate_count: int,
    result: dict[str, Any],
    has_successful_submit: bool,
    max_fallbacks: int,
) -> int:
    """Advance only after deterministic failure and before any successful submit."""

    if has_successful_submit or max_fallbacks <= 0:
        return current_index
    status = str(result.get("status") or "").strip().lower()
    deterministic_failures = {
        "code_execution_error",
        "scoring_failed",
        "submission_missing",
    }
    last_allowed_index = min(max(0, candidate_count - 1), int(max_fallbacks))
    if status in deterministic_failures and current_index < last_allowed_index:
        return current_index + 1
    return current_index


def _step_index_from_payload(step_payload: dict[str, Any]) -> int | None:
    try:
        return int(step_payload["step"])
    except (KeyError, TypeError, ValueError):
        return None


def _step_index_from_experience_card(card: dict[str, Any]) -> int | None:
    try:
        return int(card["step_id"])
    except (KeyError, TypeError, ValueError):
        return None


def _load_checkpoint_current_step(checkpoint_dir: Path) -> int:
    state_path = checkpoint_dir / "state.json"
    if not state_path.exists():
        return 0

    state_payload = json.loads(state_path.read_text(encoding="utf-8"))
    current_step = max(0, int(state_payload.get("current_step") or 0))
    if current_step > 0 and not (checkpoint_dir / "journal.jsonl").exists():
        raise FileNotFoundError(
            f"Checkpoint state exists at {state_path}, but journal.jsonl is missing."
        )
    return current_step


def _step_validation_time(step_payload: dict[str, Any]) -> float:
    try:
        is_successful_validation = int(step_payload.get("status_code")) == 200
    except (TypeError, ValueError):
        is_successful_validation = False

    if not is_successful_validation:
        return 0.0

    for key in ("sandbox_time_used", "val_time_used", "run_time"):
        value = step_payload.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return 0.0


def _next_archive_path(archive_root: Path, step_dir_name: str) -> Path:
    archive_path = archive_root / step_dir_name
    suffix = 1
    while archive_path.exists():
        archive_path = archive_root / f"{step_dir_name}.{suffix}"
        suffix += 1
    return archive_path


def _archive_orphan_step_dirs(
    output_dir: Path,
    orphan_step_indices: set[int],
) -> None:
    if not orphan_step_indices:
        return

    archive_root = output_dir / "orphaned_steps_after_checkpoint"
    archive_root.mkdir(parents=True, exist_ok=True)
    for step_index in sorted(orphan_step_indices):
        step_dir = output_dir / f"step_{step_index}"
        if not step_dir.exists():
            continue
        shutil.move(str(step_dir), str(_next_archive_path(archive_root, step_dir.name)))


def _reconcile_resume_steps_with_checkpoint(
    output_dir: Path,
    checkpoint_dir: Path,
    existing_task_stat: dict[str, Any],
) -> tuple[list[dict[str, Any]], set[int], float, bool]:
    step_stats = list(existing_task_stat.get("steps") or [])
    if existing_task_stat.get("submit_score") is not None:
        written_steps = {
            step_index
            for step in step_stats
            if (step_index := _step_index_from_payload(step)) is not None
        }
        validation_time_used = float(existing_task_stat.get("val_time") or 0.0)
        return step_stats, written_steps, validation_time_used, False

    checkpoint_current_step = _load_checkpoint_current_step(checkpoint_dir)
    checkpoint_step_count = max(0, checkpoint_current_step - 1)
    kept_step_stats: list[dict[str, Any]] = []
    orphan_step_indices: set[int] = set()

    for step in step_stats:
        step_index = _step_index_from_payload(step)
        if step_index is None:
            kept_step_stats.append(step)
            continue
        if step_index < checkpoint_step_count:
            kept_step_stats.append(step)
        else:
            orphan_step_indices.add(step_index)

    for step_dir in output_dir.glob("step_*"):
        if not step_dir.is_dir():
            continue
        try:
            step_index = int(step_dir.name.removeprefix("step_"))
        except ValueError:
            continue
        if step_index >= checkpoint_step_count:
            orphan_step_indices.add(step_index)

    _archive_orphan_step_dirs(output_dir, orphan_step_indices)
    written_steps = {
        step_index
        for step in kept_step_stats
        if (step_index := _step_index_from_payload(step)) is not None
    }
    validation_time_used = sum(_step_validation_time(step) for step in kept_step_stats)
    return kept_step_stats, written_steps, validation_time_used, True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single AIRA Dojo task")
    parser.add_argument("--task-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--runner-config", required=True)
    parser.add_argument("--sample-index", required=True, type=int)
    args = parser.parse_args()

    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    repo_root = Path(__file__).resolve().parents[4]
    example_dir = Path(__file__).resolve().parent
    task_dir = Path(args.task_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    runner_config_path = Path(args.runner_config).resolve()
    aira_evo_dir = output_dir / "aira_evo"
    aira_evo_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("LOGGING_DIR", str(aira_evo_dir))

    discovery_root = Path(__file__).resolve().parents[4]
    if str(discovery_root) not in sys.path:
        sys.path.insert(0, str(discovery_root))
    dojo_src_dir = Path(__file__).resolve().parents[2] / "src"
    if str(dojo_src_dir) not in sys.path:
        sys.path.insert(0, str(dojo_src_dir))
    if str(example_dir) not in sys.path:
        sys.path.insert(0, str(example_dir))

    from base_task import SandboxMLEBenchTask
    from dojo.config_dataclasses.client.base import ClientConfig
    from dojo.config_dataclasses.interpreter.python import PythonInterpreterConfig
    from dojo.config_dataclasses.llm.generic_llm import GenericLLMConfig
    from dojo.config_dataclasses.llm.jinjaprompt import JinjaPromptConfig
    from dojo.config_dataclasses.logger import LoggerConfig
    from dojo.config_dataclasses.operators.base import OperatorConfig
    from dojo.config_dataclasses.operators.memory import MemoryOpConfig
    from dojo.core.interpreters.python import PythonInterpreter
    from dojo.core.solvers.utils.response import parse_thinking_tags
    from dojo.core.solvers.utils.search_exporter import export_search_results
    from dojo.solvers.evo.experience import (
        attach_operation_router_outcome,
        build_experience_card,
        build_strategy_board,
        load_experience_cards,
    )
    from dojo.solvers.evo.evo import Evolutionary
    from dojo.solvers.evo.planner_modes import resolve_cross_improve_planner
    from dojo.solvers.evo.task_memory_manager import resolve_prompt_memory_backend
    from dojo.utils.logger import config_logger
    from tts_search import eval_utils
    from tts_search.airaevo_search_brain_config import (
        build_search_brain_client_config,
    )

    runner_cfg = _load_yaml(runner_config_path)
    task_cfg = _load_yaml(task_dir / "config.yaml")
    task_cfg["submission_contract_guidance"] = bool(runner_cfg.get("submission_contract_guidance", False))

    if runner_cfg.get("leaderboard_dir"):
        task_cfg["leaderboard_dir"] = runner_cfg["leaderboard_dir"]

    seed = int(runner_cfg.get("seed", 42)) + int(args.sample_index)
    random.seed(seed)
    np.random.seed(seed)

    logger_cfg = LoggerConfig(
        output_dir=str(aira_evo_dir),
        use_console=bool(runner_cfg.get("logger", {}).get("use_console", True)),
        use_wandb=bool(runner_cfg.get("logger", {}).get("use_wandb", False)),
        use_json=bool(runner_cfg.get("logger", {}).get("use_json", True)),
        print_config=False,
        write_env_vars=False,
    )
    logger = config_logger(SimpleNamespace(logger=logger_cfg))

    task = SandboxMLEBenchTask(
        task_cfg,
        time_budget=runner_cfg.get("time_budget"),
    )
    higher_is_better = bool(task_cfg["higher_is_better"])

    def coerce_float(value: Any) -> float | None:
        return _coerce_float_value(value)

    def score_is_better(candidate: Any, incumbent: Any) -> bool:
        return _score_is_better_value(
            candidate,
            incumbent,
            higher_is_better=higher_is_better,
        )

    def submit_score_from_result(result: dict[str, Any] | None) -> float | None:
        return _submit_score_from_result(
            result,
            evaluation_protocol=str(task.evaluation_protocol),
        )

    def select_best_submit_result(
        submit_results: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        best_result = submit_results[0] if submit_results else None
        best_score = submit_score_from_result(best_result)
        for result in submit_results[1:]:
            score = submit_score_from_result(result)
            if score_is_better(score, best_score):
                best_result = result
                best_score = score
        return best_result

    def build_submit_attempt_payload(
        result: dict[str, Any],
        *,
        attempt_index: int,
        leaderboard: Any | None,
    ) -> dict[str, Any]:
        score = submit_score_from_result(result)
        grade, medal = eval_utils.build_submit_grade_and_medal(score, leaderboard)
        return {
            "attempt_index": attempt_index,
            "status_code": result.get("status_code"),
            "status": result.get("status"),
            "submit_score": score,
            "score": result.get("score"),
            "submit_valid_score": result.get("valid_score"),
            "submit_test_score": result.get("test_score"),
            "submit_raw_scores": dict(result.get("raw_scores") or {}) or None,
            "submit_score_source": result.get("submit_score_source"),
            "submit_reward": result.get("submit_reward", result.get("reward")),
            "submit_grade": grade,
            "submit_medal": medal,
            "run_time": result.get("run_time"),
            "queue_time": result.get("queue_time"),
            "job_id": result.get("job_id"),
            "eval_split": result.get("eval_split"),
            "requested_eval_split": result.get("requested_eval_split"),
            "data_dir": result.get("data_dir"),
            "submit_candidate_node_id": result.get("submit_candidate_node_id"),
            "submit_candidate_step": result.get("submit_candidate_step"),
            "submit_candidate_rank": result.get("submit_candidate_rank"),
            "submit_candidate_fallback": result.get("submit_candidate_fallback"),
        }

    def mean_or_none(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    step_stats: list[dict[str, Any]] = []
    written_steps: set[int] = set()
    resume_stat_reconciled = False
    existing_task_stat_path = output_dir / "stat.json"
    if existing_task_stat_path.exists():
        existing_task_stat = json.loads(
            existing_task_stat_path.read_text(encoding="utf-8")
        )
        step_stats, written_steps, validation_time_used, resume_stat_reconciled = (
            _reconcile_resume_steps_with_checkpoint(
                output_dir,
                aira_evo_dir / "checkpoint",
                existing_task_stat,
            )
        )
        task.validation_time_used = validation_time_used

    interpreter_cfg = PythonInterpreterConfig(
        working_dir=str(aira_evo_dir / "workspace"),
        timeout=int(runner_cfg["solver"]["execution_timeout"]),
        use_symlinks=bool(runner_cfg.get("interpreter", {}).get("use_symlinks", True)),
        format_tb_ipython=bool(
            runner_cfg.get("interpreter", {}).get("format_tb_ipython", False)
        ),
    )
    solver_interpreter = PythonInterpreter(
        interpreter_cfg,
        data_dir=Path(task_cfg["data_dir"]),
    )

    client_cfg = ClientConfig(
        api=str(runner_cfg["llm"].get("api", "litellm")),
        model_id=str(runner_cfg["llm"]["model_id"]),
        base_url=str(runner_cfg["llm"]["base_url"]),
        use_azure_client=bool(runner_cfg["llm"].get("use_azure_client", False)),
        provider=str(runner_cfg["llm"].get("provider", "selfhosted")),
    )

    configs_root = dojo_src_dir / "dojo" / "configs"
    solver_root = configs_root / "solver"

    def build_prompt_config(prompt_payload: dict[str, Any]) -> JinjaPromptConfig:
        return JinjaPromptConfig(**_strip_target(dict(prompt_payload)))

    def maybe_build_prompt_config(prompt_payload: dict[str, Any] | None) -> JinjaPromptConfig:
        if prompt_payload is None:
            return JinjaPromptConfig()
        return build_prompt_config(prompt_payload)

    def build_operator_config(
        name: str,
        relative_path: str,
        *,
        operator_client_cfg: ClientConfig | None = None,
        generation_overrides: dict[str, Any] | None = None,
        inherit_runner_generation_kwargs: bool = True,
    ) -> OperatorConfig:
        operator_yaml = _load_yaml(solver_root / "operators" / relative_path)
        operator_payload = dict(operator_yaml[name])
        llm_payload = _strip_target(dict(operator_payload["llm"]))
        generation_kwargs = (
            dict(runner_cfg["llm"].get("generation_kwargs") or {})
            if inherit_runner_generation_kwargs
            else {}
        )
        generation_kwargs = _merge_generation_kwargs(
            generation_kwargs,
            dict(llm_payload.get("generation_kwargs") or {}),
        )

        solver_operator_overrides = (
            runner_cfg.get("solver", {}).get("operators", {}).get(name, {})
        )
        generation_kwargs = _merge_generation_kwargs(
            generation_kwargs,
            dict(
                solver_defaults["operators"].get(name, {})
                .get("llm", {})
                .get("generation_kwargs", {})
            ),
        )
        generation_kwargs = _merge_generation_kwargs(
            generation_kwargs,
            dict(
                solver_operator_overrides.get("llm", {}).get("generation_kwargs", {})
            ),
        )
        generation_kwargs = _merge_generation_kwargs(
            generation_kwargs,
            dict(generation_overrides or {}),
        )
        if name == "node_card_extract_v1":
            semantic_cfg = dict(node_card_v1_cfg.get("semantic") or {})
            generation_kwargs = _finalize_node_card_generation_kwargs(
                generation_kwargs,
                configured_limit=int(
                    semantic_cfg.get("max_completion_tokens", 1024)
                ),
            )

        return OperatorConfig(
            llm=GenericLLMConfig(
                client=operator_client_cfg or client_cfg,
                generation_kwargs=generation_kwargs,
            ),
            system_message_prompt_template=maybe_build_prompt_config(
                operator_payload.get("system_message_prompt_template")
            ),
            init_user_message_prompt_template=maybe_build_prompt_config(
                operator_payload.get("init_user_message_prompt_template")
            ),
            user_message_prompt_template=maybe_build_prompt_config(
                operator_payload.get("user_message_prompt_template")
            ),
        )

    base_solver_defaults = _load_yaml(solver_root / "evo.yaml")
    solver_defaults = _load_yaml(solver_root / "mlebench" / "evo.yaml")
    solver_cfg_overrides = dict(runner_cfg.get("solver") or {})

    experience_cfg = dict(
        solver_cfg_overrides.get(
            "experience",
            solver_defaults.get("experience", {}),
        )
    )
    experience_cfg_enabled = bool(experience_cfg.get("enabled", False))
    prompt_memory_cfg = dict(experience_cfg.get("prompt_memory") or {})
    prompt_memory_backend = resolve_prompt_memory_backend(experience_cfg)
    node_card_v1_cfg = dict(prompt_memory_cfg.get("node_card_v1") or {})
    node_card_v1_enabled = prompt_memory_backend == "node_card_v1"
    cross_improve_cfg = dict(solver_cfg_overrides.get("cross_improve") or {})
    cross_improve_enabled = bool(cross_improve_cfg.get("enabled", False))
    planner_spec = resolve_cross_improve_planner(cross_improve_cfg)
    fallback_to_legacy = bool(cross_improve_cfg.get("fallback_to_legacy", True))
    brain_llm_cfg = dict(cross_improve_cfg.get("brain_llm") or {})
    brain_generation_kwargs = dict(
        brain_llm_cfg.pop("generation_kwargs", {}) or {}
    )
    brain_client_cfg = build_search_brain_client_config(
        client_cfg,
        brain_llm_cfg,
    )

    improve_operator_path = (
        "mlebench/aira_operators/improve_experience.yaml"
        if experience_cfg_enabled
        else "mlebench/aira_operators/improve.yaml"
    )
    debug_operator_path = (
        "mlebench/aira_operators/debug_experience.yaml"
        if experience_cfg_enabled
        else "mlebench/aira_operators/debug.yaml"
    )
    crossover_operator_path = (
        "mlebench/aira_operators/crossover_experience.yaml"
        if experience_cfg_enabled
        else "mlebench/aira_operators/crossover.yaml"
    )

    operators = {
        "draft": build_operator_config("draft", "mlebench/aira_operators/draft.yaml"),
        "improve": build_operator_config("improve", improve_operator_path),
        "debug": build_operator_config("debug", debug_operator_path),
        "analyze": build_operator_config("analyze", "mlebench/aide_operators/analyze.yaml"),
        "crossover": build_operator_config("crossover", crossover_operator_path),
    }
    if cross_improve_enabled and planner_spec.mode == "agentic":
        operators["search_brain"] = build_operator_config(
            "search_brain",
            planner_spec.operator_yaml,
            operator_client_cfg=brain_client_cfg,
            generation_overrides=brain_generation_kwargs,
            inherit_runner_generation_kwargs=False,
        )
        if fallback_to_legacy:
            operators["cross_improve_planner"] = build_operator_config(
                "cross_improve_planner",
                "mlebench/aira_operators/cross_improve_planner.yaml",
            )
    elif cross_improve_enabled:
        operators[planner_spec.operator_name] = build_operator_config(
            planner_spec.operator_name,
            planner_spec.operator_yaml,
        )
    if node_card_v1_enabled:
        operators["node_card_extract_v1"] = build_operator_config(
            "node_card_extract_v1",
            "mlebench/aira_operators/node_card_extract_v1.yaml",
        )
    elif prompt_memory_backend == "legacy":
        operators["rich_memory_summary"] = build_operator_config(
            "rich_memory_summary",
            "mlebench/aira_operators/rich_memory_summary.yaml",
        )

    memory_cfg = MemoryOpConfig(
        **_strip_target(_load_yaml(solver_root / "memory" / "simple_memory.yaml"))
    )
    debug_memory_cfg = MemoryOpConfig(
        **_strip_target(_load_yaml(solver_root / "memory" / "debug_memory.yaml"))
    )

    solver_cfg = _build_evolutionary_solver_config(
        runner_cfg=runner_cfg, task_cfg=task_cfg, aira_evo_dir=aira_evo_dir,
        operators=operators, memory_cfg=memory_cfg, debug_memory_cfg=debug_memory_cfg,
        experience_cfg=experience_cfg, cross_improve_cfg=cross_improve_cfg,
        solver_defaults=solver_defaults, base_solver_defaults=base_solver_defaults,
    )

    dojo_config_payload = {
        "seed": seed,
        "sample_index": int(args.sample_index),
        "task": task_cfg,
        "interpreter": asdict(interpreter_cfg),
        "logger": asdict(logger_cfg),
        "solver": asdict(solver_cfg),
    }
    (aira_evo_dir / "dojo_config.json").write_text(
        json.dumps(dojo_config_payload, indent=2),
        encoding="utf-8",
    )

    state, task_info = task.prepare(
        solver_interpreter=solver_interpreter,
        eval_interpreter=None,
    )
    solver = Evolutionary(solver_cfg, task_info=task_info)
    solver.load_checkpoint()
    experience_enabled = bool(
        dict(getattr(solver_cfg, "experience", {}) or {}).get("enabled", False)
    )
    experience_cards: list[dict[str, Any]] = []
    if experience_enabled:
        all_experience_cards = load_experience_cards(output_dir)
        experience_cards = [
            card
            for card in all_experience_cards
            if (step_index := _step_index_from_experience_card(card)) is None or step_index in written_steps
        ]
        cards_by_node_id = {
            str(card.get("node_id")): card
            for card in experience_cards
            if card.get("node_id") is not None
        }
        for journal_node in solver.journal.nodes:
            card = cards_by_node_id.get(str(getattr(journal_node, "id", "")))
            if card is not None:
                journal_node.experience_card = card
        solver.set_prompt_memory_persist_callback(
            lambda card: _persist_experience_card(
                card,
                experience_cards=experience_cards,
                output_dir=output_dir,
            )
        )
        usage_ledger = None
        if node_card_v1_enabled:
            usage_ledger = _load_task_memory_usage_ledger(output_dir)
            solver.set_prompt_memory_usage_persist_callback(
                lambda ledger: _persist_task_memory_usage_ledger(
                    ledger,
                    output_dir=output_dir,
                )
            )
        solver.restore_prompt_memory(
            experience_cards,
            usage_ledger=usage_ledger,
            accounting_cards=all_experience_cards if node_card_v1_enabled else None,
        )

    _restore_repair_events(
        output_dir, list(solver.journal.nodes),
        experience_cards=experience_cards, step_stats=step_stats,
    )

    def write_task_stat(
        *,
        best_node: Any | None = None,
        submit_result: dict[str, Any] | None = None,
        submit_results: list[dict[str, Any]] | None = None,
        test_time: float = 0.0,
    ) -> None:
        final_score = None
        final_reward = None
        final_selection_score = None
        final_validation_score = None
        final_sandbox_score = None
        final_raw_scores = None
        final_model_final_validation_score = None
        final_valid_score = None
        final_test_score = None
        final_score_source = None
        final_step = None
        if best_node is not None:
            selected_source = getattr(best_node, "_final_selection_source", None)
            if getattr(best_node, "metric", None) is not None:
                aux_info = dict(best_node.metric.info or {})
                raw_scores = dict(aux_info.get("raw_scores") or {})
                final_raw_scores = raw_scores or None
                final_selection_score = aux_info.get("selection_score")
                if final_selection_score is None and "selection_score" not in aux_info:
                    final_selection_score = _node_selection_score(best_node)
                final_validation_score = aux_info.get("validation_score")
                final_model_final_validation_score = raw_scores.get(
                    "model_final_validation_score",
                    aux_info.get("model_final_validation_score"),
                )
                final_sandbox_score = raw_scores.get(
                    "sandbox_score",
                    aux_info.get("sandbox_score", aux_info.get("raw_score", aux_info.get("score"))),
                )
                final_valid_score = raw_scores.get(
                    "sandbox_valid_score",
                    aux_info.get("sandbox_valid_score", aux_info.get("valid_score")),
                )
                final_test_score = raw_scores.get(
                    "sandbox_test_score",
                    aux_info.get("sandbox_test_score", aux_info.get("test_score")),
                )
                final_score = final_selection_score
                final_reward = aux_info.get("selection_reward", aux_info.get("validation_reward"))
                final_score_source = _final_score_source(
                    selected_source,
                    aux_info.get("selection_score_source"),
                )
            final_step = int(best_node.step) - 1 if best_node.step is not None else None

        all_submit_results = list(submit_results or [])
        if submit_result is not None and not all_submit_results:
            all_submit_results = [submit_result]
        submit_result = select_best_submit_result(all_submit_results)

        submit_raw_scores = dict(submit_result.get("raw_scores") or {}) if submit_result else {}
        submit_valid_score = submit_result.get("valid_score") if submit_result else None
        submit_test_score = submit_result.get("test_score") if submit_result else None
        submit_score = submit_score_from_result(submit_result)
        submit_reward = (
            submit_result.get("submit_reward", submit_result.get("reward"))
            if submit_result
            else None
        )

        task_memory_state = solver.prompt_memory_audit_state()
        if task_memory_state is None and prompt_memory_backend == "legacy":
            legacy_call_count, legacy_usage = _sum_named_operator_usage(
                list(solver.journal.nodes),
                "rich_memory_summary",
            )
            task_memory_state = {
                "backend": "legacy",
                "semantic_calls": legacy_call_count,
                **legacy_usage,
            }
        model_usage_totals = _summarize_task_model_usage(
            step_stats,
            dict(task_memory_state or {}),
            _sum_rejected_repair_usage(list(solver.journal.nodes)),
        )
        total_model_time = model_usage_totals["total_model_time"]
        total_sandbox_time = float(task.validation_time_used) + test_time
        total_model_plus_sandbox_time = total_model_time + total_sandbox_time

        status_count: dict[str, int] = {}
        for step in step_stats:
            status = str(step["status"])
            status_count[status] = status_count.get(status, 0) + 1

        leaderboard_needed = (
            submit_score is not None
            or final_sandbox_score is not None
            or bool(all_submit_results)
        )
        leaderboard = eval_utils.load_leaderboard(task_cfg) if leaderboard_needed else None
        submit_grade, submit_medal = eval_utils.build_submit_grade_and_medal(
            submit_score,
            leaderboard,
        )
        submit_attempts = [
            build_submit_attempt_payload(
                result,
                attempt_index=attempt_index,
                leaderboard=leaderboard,
            )
            for attempt_index, result in enumerate(all_submit_results, start=1)
        ]
        attempt_scores = [
            score
            for attempt in submit_attempts
            if (score := coerce_float(attempt.get("submit_score"))) is not None
        ]
        attempt_grades = [
            float(attempt["submit_grade"])
            for attempt in submit_attempts
            if attempt.get("submit_grade") is not None
        ]
        submit_score_avg = mean_or_none(attempt_scores)
        submit_grade_avg = mean_or_none(attempt_grades)
        submit_medal_avg = (
            eval_utils.get_medal_for_grade(submit_grade_avg, leaderboard)
            if submit_grade_avg is not None and leaderboard is not None
            else "N/A"
        )
        submit_grade_best = min(attempt_grades) if attempt_grades else submit_grade
        submit_medal_best = (
            eval_utils.get_medal_for_grade(submit_grade_best, leaderboard)
            if leaderboard is not None
            else submit_medal
        )

        self_valid_oracle_score = None
        self_valid_oracle_source = None
        is_self_valid = (
            str(task.evaluation_protocol).strip().lower() not in {"method1_0616", "method2_0616"}
            and bool(task_cfg.get("sandbox", {}).get("use_clear_run_log_score", False))
        )
        if is_self_valid:
            for source, score in (
                ("final_sandbox_score", final_sandbox_score),
                ("submit_score", submit_score),
            ):
                if score_is_better(score, self_valid_oracle_score):
                    self_valid_oracle_score = coerce_float(score)
                    self_valid_oracle_source = source
        self_valid_oracle_grade, self_valid_oracle_medal = (
            eval_utils.build_submit_grade_and_medal(
                self_valid_oracle_score,
                leaderboard,
            )
            if self_valid_oracle_source is not None
            else ((1.0, "N/A") if is_self_valid else (None, None))
        )
        is_method2 = str(task.evaluation_protocol).strip().lower() == "method2_0616"
        method2_oracle_score = None
        method2_oracle_source = None
        method2_oracle_grade = None
        method2_oracle_medal = None
        if is_method2:
            method2_oracle_score, method2_oracle_source = _select_method2_oracle_score(
                final_test_score=final_test_score,
                submit_test_score=submit_test_score,
                higher_is_better=higher_is_better,
            )
            method2_oracle_grade, method2_oracle_medal = (
                eval_utils.build_submit_grade_and_medal(
                    method2_oracle_score,
                    leaderboard,
                )
                if method2_oracle_source is not None
                else (1.0, "N/A")
            )

        task_stat_payload = {
            "task_name": task_cfg["task_name"],
            "val_data_dir": task.validation_data_dir,
            "submit_data_dir": task.submit_data_dir,
            "steps": step_stats,
            "num_steps": len(step_stats),
            "step_limit": int(solver_cfg.step_limit),
            "num_generations": int(solver_cfg.num_generations),
            "individuals_per_generation": int(solver_cfg.individuals_per_generation),
            "final_score": final_score,
            "final_reward": float(final_reward) if final_reward is not None else None,
            "final_selection_score": final_selection_score,
            "final_validation_score": final_validation_score,
            "final_model_final_validation_score": final_model_final_validation_score,
            "final_sandbox_score": final_sandbox_score,
            "final_valid_score": final_valid_score,
            "final_test_score": final_test_score,
            "final_raw_scores": final_raw_scores,
            "final_score_source": final_score_source,
            "final_step": final_step,
            "submit_score": submit_score,
            "submit_valid_score": submit_valid_score,
            "submit_test_score": submit_test_score,
            "submit_raw_scores": submit_raw_scores or None,
            "submit_score_source": (
                submit_result.get("submit_score_source") if submit_result else None
            ),
            "submit_reward": float(submit_reward) if submit_reward is not None else None,
            "submit_grade": submit_grade,
            "submit_medal": submit_medal,
            "submit_candidate_node_id": (
                submit_result.get("submit_candidate_node_id") if submit_result else None
            ),
            "submit_candidate_step": (
                submit_result.get("submit_candidate_step") if submit_result else None
            ),
            "submit_candidate_rank": (
                submit_result.get("submit_candidate_rank") if submit_result else None
            ),
            "submit_attempts": submit_attempts if len(submit_attempts) > 1 else None,
            "submit_repeats": len(submit_attempts) if submit_attempts else 0,
            "submit_score_best": submit_score,
            "submit_grade_best": submit_grade_best,
            "submit_medal_best": submit_medal_best,
            "submit_score_avg": submit_score_avg,
            "submit_grade_avg": submit_grade_avg,
            "submit_medal_avg": submit_medal_avg,
            "self_valid_oracle_best_score": self_valid_oracle_score,
            "self_valid_oracle_best_score_source": self_valid_oracle_source,
            "self_valid_oracle_best_grade": self_valid_oracle_grade,
            "self_valid_oracle_best_medal": self_valid_oracle_medal,
            **model_usage_totals,
            "val_time": float(task.validation_time_used),
            "test_time": test_time,
            "total_time": float(task.validation_time_used) + test_time,
            "total_sandbox_time": total_sandbox_time,
            "total_model_plus_sandbox_time": total_model_plus_sandbox_time,
            "sandbox_12h_score": total_sandbox_time
            / eval_utils.TIME_SCALING_SCORE_SECONDS,
            "model_plus_sandbox_12h_score": total_model_plus_sandbox_time
            / eval_utils.TIME_SCALING_SCORE_SECONDS,
            "status_count": status_count,
            "task_memory": task_memory_state,
        }
        if is_method2:
            task_stat_payload.update(
                {
                    # Backward-compatible Method2 oracle fields. Despite the
                    # "best" name, this is only the better of two test scores
                    # for the validation-selected final node:
                    #   1. final_test_score from the search-stage evaluation.
                    #   2. submit_test_score from the final submit rerun.
                    "method2_oracle_best_test_score": method2_oracle_score,
                    "method2_oracle_best_test_score_source": method2_oracle_source,
                    "method2_oracle_best_grade": method2_oracle_grade,
                    "method2_oracle_best_medal": method2_oracle_medal,
                    "method2_oracle_search_test_score": final_test_score,
                    "method2_oracle_submit_test_score": submit_test_score,
                }
            )
        (output_dir / "stat.json").write_text(
            json.dumps(task_stat_payload, indent=2),
            encoding="utf-8",
        )

    if resume_stat_reconciled:
        write_task_stat(
            best_node=_select_best_available_node(
                solver,
                seed=seed,
                task_name=str(task_cfg["task_name"]),
                sample_index=int(args.sample_index),
            )
        )

    def mirror_latest_node() -> None:
        current_step = int(solver.state.current_step)
        node = solver.journal[current_step]
        if solver.journal.is_root_node(node):
            return

        step_index = int(node.step) - 1
        if step_index in written_steps:
            return

        written_steps.add(step_index)
        step_dir = output_dir / f"step_{step_index}"
        step_dir.mkdir(parents=True, exist_ok=True)

        creation_metric = node.operators_metrics[0] if node.operators_metrics else None
        system_prompt, user_prompt, completion_text = _extract_prompt_messages(
            creation_metric
        )
        reasoning_content, _ = parse_thinking_tags(completion_text)
        aux_info = dict(node.metric.info or {}) if node.metric is not None else {}
        usage = _sum_operator_usage(node.operators_metrics)
        sandbox_time_used = float(aux_info.get("run_time") or node.exec_time or 0.0)
        raw_scores = dict(aux_info.get("raw_scores") or {})
        model_final_validation_score = raw_scores.get(
            "model_final_validation_score",
            aux_info.get("model_final_validation_score"),
        )
        sandbox_score = raw_scores.get(
            "sandbox_score",
            aux_info.get("sandbox_score", aux_info.get("raw_score", aux_info.get("score"))),
        )
        valid_score = raw_scores.get(
            "sandbox_valid_score",
            aux_info.get("sandbox_valid_score", aux_info.get("valid_score")),
        )
        test_score = raw_scores.get(
            "sandbox_test_score",
            aux_info.get("sandbox_test_score", aux_info.get("test_score")),
        )
        validation_score = aux_info.get("validation_score")
        scores_by_split = aux_info.get("scores_by_split")
        selection_score = aux_info.get("selection_score")
        if selection_score is None and "selection_score" not in aux_info:
            selection_score = node.metric.value if node.metric is not None else None
        reported_score = selection_score
        validation_reward = aux_info.get("validation_reward")
        selection_reward = aux_info.get("selection_reward")
        reported_reward = (
            selection_reward if selection_reward is not None else validation_reward
        )
        operator = (
            str(node.operators_used[0])
            if node.operators_used
            else ("debug" if node.is_buggy else "unknown")
        )
        raw_run_log = str(aux_info.get("raw_run_log") or "")
        clear_run_log = str(aux_info.get("clear_run_log") or node.term_out or "")
        feedback = str(aux_info.get("feedback") or node.analysis or node.term_out or "")

        (step_dir / "system_prompt.md").write_text(system_prompt, encoding="utf-8")
        (step_dir / "user_prompt.md").write_text(user_prompt, encoding="utf-8")
        (step_dir / "response.md").write_text(completion_text, encoding="utf-8")
        (step_dir / "reasoning_content.md").write_text(
            reasoning_content,
            encoding="utf-8",
        )
        (step_dir / "valid_code.py").write_text(node.code, encoding="utf-8")
        (step_dir / "raw_run_log.txt").write_text(raw_run_log, encoding="utf-8")
        (step_dir / "clear_run_log.txt").write_text(clear_run_log, encoding="utf-8")
        (step_dir / "feedback.txt").write_text(feedback, encoding="utf-8")

        step_stat_payload = {
            "mode": operator,
            "operator": operator,
            "generation_id": int(solver.state.current_generation),
            "temperature": float(solver.linear_decay(int(solver.state.current_generation))),
            "score": reported_score,
            "raw_score": sandbox_score,
            "raw_scores": raw_scores or None,
            "model_final_validation_score": model_final_validation_score,
            "sandbox_score": sandbox_score,
            "sandbox_valid_score": valid_score,
            "sandbox_test_score": test_score,
            "validation_score": validation_score,
            "valid_score": valid_score,
            "test_score": test_score,
            "scores_by_split": scores_by_split,
            "eval_split": aux_info.get("eval_split"),
            "requested_eval_split": aux_info.get("requested_eval_split"),
            "selection_score": selection_score,
            "selection_score_source": aux_info.get("selection_score_source"),
            "submit_score": aux_info.get("submit_score"),
            "submit_score_source": aux_info.get("submit_score_source"),
            "score_source": aux_info.get("selection_score_source"),
            "reward": float(reported_reward or 0.0),
            "sandbox_reward": float(
                aux_info.get("sandbox_reward", aux_info.get("reward")) or 0.0
            ),
            "validation_reward": float(validation_reward or 0.0),
            "selection_reward": float(selection_reward or 0.0),
            "fitness": selection_score,
            "cost": float(usage["cost"]),
            "prompt_tokens": int(usage["prompt_tokens"]),
            "completion_tokens": int(usage["completion_tokens"]),
            "total_tokens": int(usage["total_tokens"]),
            "status": str(aux_info.get("status") or ("buggy" if node.is_buggy else "unknown")),
            "status_code": aux_info.get("status_code"),
            "model_time_used": float(usage["latency"]),
            "sandbox_time_used": sandbox_time_used,
            "model_plus_sandbox_time_used": float(usage["latency"]) + sandbox_time_used,
            "is_buggy": bool(node.is_buggy),
            "parent_steps": [
                int(parent.step) - 1 for parent in list(node.parents or []) if parent.step
            ],
            "node_id": node.id,
            "debug_gate": aux_info.get("debug_gate"),
            "debug_gate_events": list(aux_info.get("debug_gate_events") or []),
        }
        if experience_enabled:
            card = build_experience_card(
                node=node,
                step_index=step_index,
                generation_id=int(solver.state.current_generation),
                lower_is_better=bool(solver.lower_is_better),
                previous_cards=experience_cards,
                step_stat=step_stat_payload,
                usage=usage,
                clear_run_log=clear_run_log,
                raw_run_log=raw_run_log,
            )
            parent_selection_trace = getattr(
                node,
                "experience_parent_selection",
                None,
            )
            if isinstance(parent_selection_trace, dict):
                card["parent_selection_trace"] = parent_selection_trace
                selected_node_ids = {
                    str(node_id) for node_id in parent_selection_trace.get("selected_node_ids", [])
                }
                selected_utilities = [
                    candidate
                    for candidate in parent_selection_trace.get("candidates", [])
                    if str(candidate.get("node_id")) in selected_node_ids
                ]
                if selected_utilities:
                    card["selection_utility"] = selected_utilities
                attach_operation_router_outcome(
                    card,
                    lower_is_better=bool(solver.lower_is_better),
                )

            card = solver.observe_experience_card(card, node)

            experience_cards.append(card)
            board = build_strategy_board(
                experience_cards,
                lower_is_better=bool(solver.lower_is_better),
            )
            card["rank"] = board["rank_by_node"].get(card["node_id"])
            card["current_best"] = board["current_best_by_node"].get(card["node_id"])
            experience_cards[-1] = card
            board = build_strategy_board(
                experience_cards,
                lower_is_better=bool(solver.lower_is_better),
            )
            node.experience_card = card
            step_stat_payload["experience_card_path"] = str(
                step_dir / "experience_card.json"
            )
            step_stat_payload["strategy_board_path"] = str(
                output_dir / "strategy_board.json"
            )
            _persist_experience_card(
                card,
                experience_cards=experience_cards,
                output_dir=output_dir,
            )
            (output_dir / "strategy_board.json").write_text(
                json.dumps(board, indent=2),
                encoding="utf-8",
            )
        (step_dir / "stat.json").write_text(
            json.dumps(step_stat_payload, indent=2),
            encoding="utf-8",
        )
        step_stats.append({"step": step_index, **step_stat_payload})
        write_task_stat(
            best_node=_select_best_available_node(
                solver,
                seed=seed,
                task_name=str(task_cfg["task_name"]),
                sample_index=int(args.sample_index),
            )
        )

    original_log_journal = solver.log_journal

    def patched_log_journal() -> None:
        original_log_journal()
        mirror_latest_node()

    solver.log_journal = patched_log_journal

    def persist_repair_event(node: Any, event: dict[str, Any]) -> None:
        _persist_repair_event(
            output_dir, event, node_step=getattr(node, "step", None),
            experience_cards=experience_cards,
        )
        # Keep task-level snapshots consistent with the independently updated step.
        for item in step_stats:
            if item.get("node_id") == node.id:
                info = node.metric.info or {}
                item["debug_gate"] = info.get("debug_gate")
                item["debug_gate_events"] = list(info.get("debug_gate_events") or [])
                break

    solver.repair_event_sink = persist_repair_event

    def should_stop_search() -> bool:
        if task.stop_requested:
            return True
        if time.monotonic() - solver.start_time >= float(solver_cfg.time_limit_secs):
            return True
        return int(solver.state.current_step) >= int(solver_cfg.step_limit)

    def guard_operator_call(fn: Any) -> Any:
        def wrapped(*operator_args: Any, **operator_kwargs: Any) -> Any:
            if should_stop_search():
                raise StopSearch("Search budget reached.")
            return fn(*operator_args, **operator_kwargs)

        return wrapped

    solver._draft = guard_operator_call(solver._draft)
    solver._improve = guard_operator_call(solver._improve)
    solver._debug = guard_operator_call(solver._debug)
    solver._crossover = guard_operator_call(solver._crossover)

    best_node = None
    submit_results: list[dict[str, Any]] = []
    test_time = 0.0

    try:
        _, _, best_node = solver(task, state)
    except StopSearch:
        solver.save_checkpoint()
        export_search_results(solver.cfg, solver.journal, logger, "EVO")
        best_node = _select_best_available_node(
            solver,
            seed=seed,
            task_name=str(task_cfg["task_name"]),
            sample_index=int(args.sample_index),
        )
    finally:
        best_node = _select_best_available_node(
            solver,
            seed=seed,
            task_name=str(task_cfg["task_name"]),
            sample_index=int(args.sample_index),
        )

        best_code = best_node.code if best_node is not None else ""
        (output_dir / "valid_code_final.py").write_text(best_code, encoding="utf-8")

        submit_candidates = _rank_submit_candidates(solver)
        if best_node is not None and not submit_candidates:
            submit_candidates = [best_node]
        candidate_index = 0
        has_successful_submit = False

        for attempt_index in range(1, int(task.submit_repeats) + 1):
            active_node = (
                submit_candidates[candidate_index] if submit_candidates else best_node
            )
            active_code = active_node.code if active_node is not None else ""
            submit_code = task.build_submit_code(active_code)
            (output_dir / "submit_code.py").write_text(submit_code, encoding="utf-8")
            submit_result = task.evaluate_code(active_code, phase="test")
            submit_result.update(
                {
                    "submit_candidate_node_id": (
                        str(active_node.id) if active_node is not None else None
                    ),
                    "submit_candidate_step": (
                        int(active_node.step) if getattr(active_node, "step", None) is not None else None
                    ),
                    "submit_candidate_rank": candidate_index + 1,
                    "submit_candidate_fallback": candidate_index > 0,
                }
            )
            submit_results.append(submit_result)
            has_successful_submit = has_successful_submit or bool(
                submit_result.get("status_code") == 200
                and submit_score_from_result(submit_result) is not None
            )
            candidate_index = _next_submit_candidate_index(
                current_index=candidate_index,
                candidate_count=len(submit_candidates),
                result=submit_result,
                has_successful_submit=has_successful_submit,
                max_fallbacks=int(task.submit_candidate_fallbacks),
            )
            if submit_result["status_code"] == 200 and submit_result.get("run_time") is not None:
                test_time += float(submit_result["run_time"])

            raw_log = str(submit_result.get("raw_run_log") or "")
            clear_log = str(submit_result.get("clear_run_log") or "")
            feedback = str(submit_result.get("feedback") or "")
            (output_dir / f"submit_attempt_{attempt_index}_raw_run_log.txt").write_text(
                raw_log,
                encoding="utf-8",
            )
            (
                output_dir / f"submit_attempt_{attempt_index}_clear_run_log.txt"
            ).write_text(clear_log, encoding="utf-8")
            (output_dir / f"submit_attempt_{attempt_index}_feedback.txt").write_text(
                feedback,
                encoding="utf-8",
            )
            if attempt_index == 1:
                (output_dir / "submit_raw_run_log.txt").write_text(
                    raw_log,
                    encoding="utf-8",
                )
                (output_dir / "submit_clear_run_log.txt").write_text(
                    clear_log,
                    encoding="utf-8",
                )
                (output_dir / "submit_feedback.txt").write_text(
                    feedback,
                    encoding="utf-8",
                )

        write_task_stat(
            best_node=best_node,
            submit_results=submit_results,
            test_time=test_time,
        )
        task.close(state)
        logger.stop()


if __name__ == "__main__":
    main()
