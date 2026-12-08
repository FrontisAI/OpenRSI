"""Bounded agentic Search Brain for one five-proposal search generation."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from collections import Counter
from typing import Any

from dojo.core.solvers.llm_helpers.generic_llm import GenericLLM
from dojo.core.solvers.utils.journal import Journal
from dojo.solvers.evo.direction_registry import (
    canonical_model_families,
    render_direction_registry,
    resolve_direction_key,
    supported_model_families,
)
from dojo.solvers.evo.search_brain_tools import (
    GET_EXEMPLAR_CODE,
    SEARCH_BRAIN_TOOL_DEFINITIONS,
    SearchBrainToolbox,
)
from dojo.utils.code_parsing import parse_json_output


RESERVE_PORTFOLIO = "reserve_portfolio"
logger = logging.getLogger(__name__)
SEARCH_BRAIN_OPERATIONS = {
    "improve_direction",
    "crossover",
    "new_direction",
    "stop_or_defer",
}
PROPOSAL_KEYS = {
    "proposal_id",
    "rank",
    "operation",
    "mode",
    "parent_key",
    "donor_keys",
    "source_keys",
    "model_families",
    "primary_mechanism",
    "optimization_plan",
    "preserve",
    "required_checks",
}


class AgenticSearchBrainError(RuntimeError):
    """A bounded Brain session failed before producing a reserved portfolio."""

    def __init__(self, message: str, *, metrics: dict[str, Any]):
        super().__init__(message)
        self.metrics = metrics


def _cross_improve_config(cfg: Any) -> dict[str, Any]:
    value = cfg.get("cross_improve") if isinstance(cfg, dict) else getattr(cfg, "cross_improve", None)
    return dict(value or {})


def _string_list(value: Any, field: str, *, allow_empty: bool = True) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{field} must be a list of non-empty strings")
    if not allow_empty and not value:
        raise ValueError(f"{field} must not be empty")
    return [item.strip() for item in value]


def _proposal_direction_keys(proposal: dict[str, Any]) -> list[str]:
    operation = proposal["operation"]
    if operation == "improve_direction":
        return [proposal["parent_key"]]
    if operation == "crossover" and proposal["mode"] == "component_transfer":
        return [proposal["parent_key"], *proposal["donor_keys"]]
    if operation == "crossover" and proposal["mode"] == "pipeline_fusion":
        return list(proposal["source_keys"])
    return []


def _proposal_signature(proposal: dict[str, Any]) -> tuple[Any, ...]:
    return (
        proposal["proposal_id"],
        proposal["operation"],
        proposal["mode"],
        proposal["parent_key"],
        tuple(proposal["donor_keys"]),
        tuple(proposal["source_keys"]),
        tuple(proposal["model_families"]),
        " ".join(proposal["primary_mechanism"].lower().split()),
    )


def _require_valid_exemplar(direction: dict[str, Any], proposal_id: str, role: str) -> None:
    if not direction.get("best_node_id") or direction.get("best_score") is None:
        raise ValueError(
            f"proposal {proposal_id} {role} has no valid scored exemplar"
        )


def validate_search_brain_portfolio(
    proposals: Any,
    registry: dict[str, Any],
    *,
    expected_count: int,
    max_parent_uses: int = 2,
    unavailable_families: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Validate and normalize one coordinated V7 portfolio."""

    if not isinstance(proposals, list) or len(proposals) != int(expected_count):
        raise ValueError(f"expected exactly {int(expected_count)} proposals")
    unavailable = set(canonical_model_families(list(unavailable_families or ["tabnet"])))
    supported = set(supported_model_families())
    expected_ids = {f"P{index}" for index in range(1, int(expected_count) + 1)}
    expected_ranks = set(range(1, int(expected_count) + 1))
    validated = []
    parent_uses: Counter[str] = Counter()
    operation_forms = set()
    stop_count = 0
    identities = set()

    for index, raw in enumerate(proposals):
        if not isinstance(raw, dict) or set(raw) != PROPOSAL_KEYS:
            raise ValueError(f"proposal {index} must contain exactly {sorted(PROPOSAL_KEYS)}")
        proposal_id = str(raw["proposal_id"] or "").strip()
        if proposal_id not in expected_ids:
            raise ValueError(f"proposal {index} has invalid proposal_id {proposal_id!r}")
        rank = raw["rank"]
        if isinstance(rank, bool) or not isinstance(rank, int) or rank not in expected_ranks:
            raise ValueError(f"proposal {proposal_id} has invalid rank")
        operation = str(raw["operation"] or "").strip()
        if operation not in SEARCH_BRAIN_OPERATIONS:
            raise ValueError(f"proposal {proposal_id} has unsupported operation {operation!r}")
        mode = raw["mode"]
        parent_key = raw["parent_key"]
        donor_keys = _string_list(raw["donor_keys"], "donor_keys")
        source_keys = _string_list(raw["source_keys"], "source_keys")
        families = canonical_model_families(raw["model_families"]) if raw["model_families"] else []
        mechanism = str(raw["primary_mechanism"] or "").strip()
        plan = str(raw["optimization_plan"] or "").strip()
        preserve = _string_list(raw["preserve"], "preserve")
        checks = _string_list(raw["required_checks"], "required_checks")
        if len(mechanism) < 12 or len(plan) < 40:
            raise ValueError(f"proposal {proposal_id} mechanism or optimization_plan is too short")
        if operation != "stop_or_defer" and (not preserve or not checks):
            raise ValueError(f"proposal {proposal_id} must define preserve and required_checks")
        if set(families) & unavailable:
            raise ValueError(f"proposal {proposal_id} uses unavailable family {sorted(set(families) & unavailable)}")
        if not set(families).issubset(supported):
            raise ValueError(f"proposal {proposal_id} uses unsupported family {sorted(set(families) - supported)}")

        if operation == "improve_direction":
            if mode is not None or not isinstance(parent_key, str) or donor_keys or source_keys:
                raise ValueError(f"proposal {proposal_id} improve_direction route is invalid")
            parent = resolve_direction_key(registry, parent_key)
            _require_valid_exemplar(parent, proposal_id, "parent")
            if families != list(parent.get("model_families") or []):
                raise ValueError(f"proposal {proposal_id} families must match its parent")
            parent_key = str(parent["direction_id"])
            parent_uses[parent_key] += 1
            operation_forms.add(operation)
        elif operation == "new_direction":
            if mode is not None or parent_key is not None or donor_keys or source_keys or not families:
                raise ValueError(f"proposal {proposal_id} new_direction route is invalid")
            covered = [
                direction
                for direction in registry.get("directions", [])
                if set(families).issubset(set(direction.get("model_families") or []))
            ]
            if covered:
                raise ValueError(
                    f"proposal {proposal_id} new direction is already covered by "
                    f"{covered[0]['direction_key']}"
                )
            operation_forms.add(operation)
        elif operation == "stop_or_defer":
            if mode is not None or parent_key is not None or donor_keys or source_keys or families:
                raise ValueError(f"proposal {proposal_id} stop_or_defer route is invalid")
            stop_count += 1
            operation_forms.add(operation)
        elif mode == "component_transfer":
            if not isinstance(parent_key, str) or len(donor_keys) != 1 or source_keys:
                raise ValueError(f"proposal {proposal_id} component_transfer route is invalid")
            parent = resolve_direction_key(registry, parent_key)
            donor = resolve_direction_key(registry, donor_keys[0])
            _require_valid_exemplar(parent, proposal_id, "parent")
            _require_valid_exemplar(donor, proposal_id, "donor")
            if parent["direction_key"] == donor["direction_key"]:
                raise ValueError(f"proposal {proposal_id} parent and donor must differ")
            if families != list(parent.get("model_families") or []):
                raise ValueError(f"proposal {proposal_id} transfer families must match its parent")
            parent_key = str(parent["direction_id"])
            donor_keys = [str(donor["direction_id"])]
            parent_uses[parent_key] += 1
            operation_forms.add("crossover:component_transfer")
        elif mode == "pipeline_fusion":
            if parent_key is not None or donor_keys or not 2 <= len(source_keys) <= 3:
                raise ValueError(f"proposal {proposal_id} pipeline_fusion route is invalid")
            sources = [resolve_direction_key(registry, key) for key in source_keys]
            for source in sources:
                _require_valid_exemplar(source, proposal_id, "source")
            normalized_sources = [str(source["direction_id"]) for source in sources]
            if len(set(normalized_sources)) != len(normalized_sources):
                raise ValueError(f"proposal {proposal_id} pipeline sources must differ")
            source_families = sorted(
                {
                    family
                    for source in sources
                    for family in list(source.get("model_families") or [])
                }
            )
            if families != source_families:
                raise ValueError(f"proposal {proposal_id} fusion families must equal the source-family union")
            source_keys = normalized_sources
            operation_forms.add("crossover:pipeline_fusion")
        else:
            raise ValueError(f"proposal {proposal_id} has unsupported crossover mode {mode!r}")

        normalized = {
            "proposal_id": proposal_id,
            "rank": rank,
            "operation": operation,
            "mode": mode,
            "parent_key": parent_key,
            "donor_keys": donor_keys,
            "source_keys": source_keys,
            "model_families": families,
            "primary_mechanism": mechanism,
            "optimization_plan": plan,
            "preserve": preserve,
            "required_checks": checks,
        }
        identity = (
            operation,
            mode,
            tuple(_proposal_direction_keys(normalized)),
            " ".join(mechanism.lower().split()),
        )
        if identity in identities:
            raise ValueError("portfolio contains duplicate routes and mechanisms")
        identities.add(identity)
        validated.append(normalized)

    if {proposal["proposal_id"] for proposal in validated} != expected_ids:
        raise ValueError("portfolio proposal IDs must be unique and complete")
    if {proposal["rank"] for proposal in validated} != expected_ranks:
        raise ValueError("portfolio ranks must be unique and complete")
    if stop_count > 1:
        raise ValueError("portfolio may contain at most one stop_or_defer")
    if any(count > int(max_parent_uses) for count in parent_uses.values()):
        raise ValueError(f"the same parent may appear at most {int(max_parent_uses)} times")
    if expected_count > 1 and len(operation_forms) < 2:
        raise ValueError("portfolio must use at least two operation forms")
    return sorted(validated, key=lambda proposal: proposal["rank"])


def _proposal_schema() -> dict[str, Any]:
    string_array = {"type": "array", "items": {"type": "string"}}
    return {
        "type": "object",
        "properties": {
            "proposal_id": {"type": "string"},
            "rank": {"type": "integer"},
            "operation": {"type": "string", "enum": sorted(SEARCH_BRAIN_OPERATIONS)},
            "mode": {"type": ["string", "null"]},
            "parent_key": {"type": ["string", "null"]},
            "donor_keys": string_array,
            "source_keys": string_array,
            "model_families": string_array,
            "primary_mechanism": {"type": "string"},
            "optimization_plan": {"type": "string"},
            "preserve": string_array,
            "required_checks": string_array,
        },
        "required": sorted(PROPOSAL_KEYS),
        "additionalProperties": False,
    }


def _protocol_schema(expected_count: int) -> str:
    tools = [definition["function"]["name"] for definition in SEARCH_BRAIN_TOOL_DEFINITIONS]
    return json.dumps(
        {
            "oneOf": [
                {
                    "type": "object",
                    "properties": {
                        "type": {"const": "tool_request"},
                        "tool": {"type": "string", "enum": [*tools, RESERVE_PORTFOLIO]},
                        "arguments": {"type": "object", "additionalProperties": True},
                    },
                    "required": ["type", "tool", "arguments"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {
                        "type": {"const": "final_portfolio"},
                        "portfolio": {
                            "type": "object",
                            "properties": {
                                "proposals": {
                                    "type": "array",
                                    "minItems": int(expected_count),
                                    "maxItems": int(expected_count),
                                    "items": _proposal_schema(),
                                }
                            },
                            "required": ["proposals"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["type", "portfolio"],
                    "additionalProperties": False,
                },
            ]
        }
    )


def _usage_totals(metrics_list: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {}
    for metrics in metrics_list:
        for key, value in dict(metrics.get("usage") or {}).items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                continue
            if key == "cumulative_num_llm_calls":
                totals[key] = max(float(totals.get(key, 0)), value)
            else:
                totals[key] = totals.get(key, 0) + value
    return totals


def _safe_exception_summary(error: Exception) -> str:
    detail = re.sub(
        r"(?i)(?:bearer\s+|sk-)[a-z0-9._-]+",
        "[redacted-credential]",
        str(error),
    )
    return f"{type(error).__name__}: {detail[:500]}"


def agentic_search_brain_op(
    brain_llm: GenericLLM,
    cfg: Any,
    *,
    task_description: str,
    registry: dict[str, Any],
    journal: Journal,
    lower_is_better: bool,
    expected_count: int,
    remaining_time: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one bounded tool-using Brain session and return a reserved portfolio."""

    config = _cross_improve_config(cfg)
    agent_config = dict(config.get("agentic") or {})
    max_model_calls = max(1, int(agent_config.get("max_model_calls", 14)))
    max_tool_calls = max(1, int(agent_config.get("max_tool_calls", 12)))
    max_total_seconds = max(1.0, float(agent_config.get("max_total_seconds", 1800)))
    max_unique_exemplars = max(1, int(agent_config.get("max_unique_exemplars", 6)))
    max_exemplar_chars = max(1, int(agent_config.get("max_exemplar_chars", 100_000)))
    max_parent_uses = max(1, int(agent_config.get("max_parent_uses", 2)))
    started = time.monotonic()
    registry_text = ""
    messages = None
    reserved: list[dict[str, Any]] | None = None
    inspected_keys: list[str] = []
    inspected_chars = 0
    tool_records = []
    validation_errors = []
    call_metrics = []

    def snapshot() -> dict[str, Any]:
        client_cfg = brain_llm.cfg.llm.client
        return {
            "planner_mode": "agentic",
            "planner_operator": "search_brain",
            "model_id": str(getattr(client_cfg, "model_id", "")),
            "model_base_url": str(getattr(client_cfg, "base_url", "")),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "model_call_count": len(call_metrics),
            "tool_call_count": len(tool_records),
            "validation_error_count": len(validation_errors),
            "validation_errors": validation_errors[-10:],
            "tool_calls": tool_records,
            "inspected_direction_keys": inspected_keys,
            "inspected_code_chars": inspected_chars,
            "direction_registry_chars": len(registry_text),
            "usage": _usage_totals(call_metrics),
        }

    def fail(message: str) -> None:
        raise AgenticSearchBrainError(message, metrics=snapshot())

    try:
        registry_text = render_direction_registry(
            registry,
            max_chars=int(agent_config.get("max_registry_chars", 60_000)),
            max_code_chars_per_direction=0,
        )
    except (TypeError, ValueError) as error:
        fail(f"direction registry failed: {_safe_exception_summary(error)}")
    toolbox = SearchBrainToolbox(
        journal,
        lower_is_better,
        registry,
        remaining_time_seconds=remaining_time,
    )
    query_data = {
        "task_description": task_description,
        "direction_registry": registry_text,
        "proposal_count": int(expected_count),
        "remaining_time_seconds": max(0, int(remaining_time)),
        "metric_direction": "minimize" if lower_is_better else "maximize",
        "tool_definitions": json.dumps(SEARCH_BRAIN_TOOL_DEFINITIONS, ensure_ascii=False),
        "supported_model_families": ", ".join(supported_model_families()),
    }
    protocol_schema = _protocol_schema(expected_count)

    for _ in range(max_model_calls):
        if time.monotonic() - started >= max_total_seconds:
            fail("agent total-time budget exhausted before final portfolio")
        kwargs = {
            "json_schema": protocol_schema,
            "function_name": "search_brain_protocol",
            "function_description": "Request one Search Brain tool or return the final reserved portfolio.",
        }
        try:
            if messages is None:
                response, metrics = brain_llm(query_data=query_data, **kwargs)
                messages = list(metrics.get("prompt_messages") or [])
            else:
                response, metrics = brain_llm(messages=messages, **kwargs)
        except Exception as error:
            fail(f"model call failed: {_safe_exception_summary(error)}")
        call_metrics.append(dict(metrics or {}))
        logger.info(
            "Search Brain model call %d/%d completed; session_elapsed=%.1fs",
            len(call_metrics),
            max_model_calls,
            time.monotonic() - started,
        )
        payload = parse_json_output(response)
        response_text = response if isinstance(response, str) else json.dumps(response, ensure_ascii=False)
        if not isinstance(payload, dict) or payload.get("type") not in {"tool_request", "final_portfolio"}:
            error = "response must be one tool_request or final_portfolio JSON object"
            validation_errors.append(error)
            messages.extend(
                [
                    {"role": "assistant", brain_llm.client_content_key: response_text},
                    {"role": "user", brain_llm.client_content_key: f"SEARCH_BRAIN_PROTOCOL_ERROR: {error}"},
                ]
            )
            continue

        if payload["type"] == "final_portfolio":
            proposals = dict(payload.get("portfolio") or {}).get("proposals")
            if reserved is None:
                error = "final portfolio requires a successful reserve_portfolio tool call first"
            else:
                try:
                    validated = validate_search_brain_portfolio(
                        proposals,
                        registry,
                        expected_count=expected_count,
                        max_parent_uses=max_parent_uses,
                        unavailable_families=list(config.get("unavailable_families") or ["tabnet"]),
                    )
                except ValueError as exc:
                    error = str(exc)
                else:
                    if [
                        _proposal_signature(item) for item in validated
                    ] != [_proposal_signature(item) for item in reserved]:
                        error = "final portfolio differs from the accepted reservation"
                    else:
                        return validated, snapshot()
            validation_errors.append(error)
            messages.extend(
                [
                    {"role": "assistant", brain_llm.client_content_key: response_text},
                    {"role": "user", brain_llm.client_content_key: f"SEARCH_BRAIN_FINAL_ERROR: {error}"},
                ]
            )
            continue

        if len(tool_records) >= max_tool_calls:
            fail("agent tool-call budget exhausted before final portfolio")
        tool_name = payload.get("tool")
        arguments = payload.get("arguments")
        if not isinstance(tool_name, str) or not isinstance(arguments, dict):
            result = {"error": "tool_request requires string tool and object arguments"}
        else:
            try:
                if tool_name == RESERVE_PORTFOLIO:
                    reserved = validate_search_brain_portfolio(
                        arguments.get("proposals"),
                        registry,
                        expected_count=expected_count,
                        max_parent_uses=max_parent_uses,
                        unavailable_families=list(config.get("unavailable_families") or ["tabnet"]),
                    )
                    reservation_payload = json.dumps(
                        [_proposal_signature(proposal) for proposal in reserved],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    result = {
                        "accepted": True,
                        "reservation_id": "R_" + hashlib.sha256(reservation_payload.encode()).hexdigest()[:12],
                        "proposal_ids": [proposal["proposal_id"] for proposal in reserved],
                    }
                else:
                    result = toolbox.call(tool_name, arguments)
                    if tool_name == GET_EXEMPLAR_CODE:
                        direction_key = str(result["direction_key"])
                        code_chars = len(str(result.get("code") or ""))
                        if direction_key in inspected_keys:
                            result = {
                                key: value
                                for key, value in result.items()
                                if key != "code"
                            } | {
                                "already_inspected": True,
                                "note": "The full code is already present earlier in this session.",
                            }
                        else:
                            if len(inspected_keys) >= max_unique_exemplars:
                                raise ValueError("unique exemplar-code budget exhausted")
                            if inspected_chars + code_chars > max_exemplar_chars:
                                raise ValueError("exemplar-code character budget exhausted")
                            inspected_keys.append(direction_key)
                            inspected_chars += code_chars
            except (TypeError, ValueError) as exc:
                result = {"error": str(exc)}
        rendered_result = json.dumps(result, ensure_ascii=False, sort_keys=True)
        tool_records.append(
            {
                "tool": tool_name,
                "arguments": arguments,
                "success": "error" not in result,
                "result_chars": len(rendered_result),
                "result_sha256": hashlib.sha256(rendered_result.encode()).hexdigest(),
            }
        )
        logger.info(
            "Search Brain tool %s completed success=%s result_chars=%d",
            tool_name,
            "error" not in result,
            len(rendered_result),
        )
        messages.extend(
            [
                {"role": "assistant", brain_llm.client_content_key: response_text},
                {
                    "role": "user",
                    brain_llm.client_content_key: "SEARCH_BRAIN_TOOL_RESULT " + rendered_result,
                },
            ]
        )

    fail("agent model-call budget exhausted before final portfolio")
    raise AssertionError("unreachable")
