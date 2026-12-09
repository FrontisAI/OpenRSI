"""One-session portfolio Search Brain planners and deterministic contracts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from dojo.core.solvers.llm_helpers.generic_llm import GenericLLM
from dojo.core.solvers.utils.journal import Journal
from dojo.solvers.evo.direction_registry import (
    ALLOWED_CHANGED_COMPONENTS,
    resolve_direction_key,
    supported_model_families,
)
from dojo.solvers.evo.search_brain_history import (
    SEARCH_BRAIN_HISTORY_NOTE,
    build_search_brain_evidence_summary,
)
from dojo.solvers.evo.planner_modes import V10_PLANNER_MODE, V11_PLANNER_MODE, V14_PLANNER_MODE, V15_PLANNER_MODE
from dojo.solvers.evo.search_brain_router import route_search_brain_decision
from dojo.solvers.evo.search_brain_tools import SearchBrainToolbox
from dojo.utils.code_parsing import parse_json_output


PORTFOLIO_SIZE = 5
ALLOWED_OPERATIONS = {
    "improve_direction",
    "crossover",
    "new_direction",
    "stop_or_defer",
}
TRANSFER_VERB_PATTERN = re.compile(
    r"\b(?:transfer|import|transplant|reuse|adapt)\w*\b",
    flags=re.I,
)
NOVELTY_AXES = {
    "learning_objective",
    "model_family",
    "pipeline_structure",
    "prediction_interface",
    "representation",
}
DIRECTION_KEY_PATTERN = re.compile(r"\bD\d+\b", flags=re.I)


def _portfolio_config(cfg: Any) -> dict[str, Any]:
    value = cfg.get("cross_improve") if isinstance(cfg, dict) else getattr(cfg, "cross_improve", None)
    return dict(value or {})


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _canonical_family(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def _canonical_families(values: Any) -> list[str]:
    if not isinstance(values, list):
        raise ValueError("model_families must be a list")
    families = sorted({_canonical_family(value) for value in values if _canonical_family(value)})
    return families


def _canonical_labels(values: Any, *, field_name: str) -> list[str]:
    if not isinstance(values, list):
        raise ValueError(f"{field_name} must be a list")
    labels = [_canonical_family(value) for value in values]
    if any(not label for label in labels) or len(set(labels)) != len(labels):
        raise ValueError(f"{field_name} must contain distinct non-empty labels")
    return labels


def _referenced_direction_keys(proposal: dict[str, Any]) -> set[str]:
    text = " ".join(
        str(proposal.get(field) or "")
        for field in ("primary_mechanism", "optimization_plan")
    )
    return {match.upper() for match in DIRECTION_KEY_PATTERN.findall(text)}


def _mechanism_terms(value: Any) -> list[str]:
    ignored = {
        "apply",
        "change",
        "direction",
        "existing",
        "from",
        "into",
        "model",
        "parent",
        "primary",
        "selected",
        "using",
        "with",
    }
    terms = {
        _canonical_family(token) for token in re.findall(r"[A-Za-z][A-Za-z0-9_+.-]{3,}", str(value or "").lower())
    }
    return sorted(term for term in terms if term and term not in ignored)[:64]


def _jaccard(left: list[str], right: list[str]) -> float:
    left_set, right_set = set(left), set(right)
    if not left_set and not right_set:
        return 1.0
    return len(left_set & right_set) / max(1, len(left_set | right_set))


def _direction_keys(proposal: dict[str, Any]) -> list[str]:
    operation = proposal.get("operation")
    mode = proposal.get("mode")
    if operation == "improve_direction":
        return [str(proposal.get("parent_key"))] if proposal.get("parent_key") else []
    if operation == "crossover" and mode == "component_transfer":
        return [str(proposal.get("parent_key")), *map(str, proposal.get("donor_keys") or [])]
    if operation == "crossover" and mode == "pipeline_fusion":
        return sorted(map(str, proposal.get("source_keys") or []))
    return []


def _proposal_signature(proposal: dict[str, Any]) -> dict[str, Any]:
    return {
        "operation": proposal.get("operation"),
        "mode": proposal.get("mode"),
        "parent_key": proposal.get("parent_key"),
        "direction_keys": _direction_keys(proposal),
        "model_families": _canonical_families(proposal.get("model_families") or []),
        "changed_components": _canonical_labels(
            proposal.get("changed_components"),
            field_name="changed_components",
        ),
        "novelty_axes": _canonical_labels(
            proposal.get("novelty_axes"),
            field_name="novelty_axes",
        ),
        "mechanism_terms": _mechanism_terms(proposal.get("primary_mechanism")),
        "repeat_count": proposal.get("repeat_count"),
    }


def _compact_registry(registry: dict[str, Any], max_chars: int) -> str:
    cards = []
    for direction in registry.get("directions") or []:
        cards.append(
            {
                key: direction.get(key)
                for key in (
                    "direction_key",
                    "direction_id",
                    "rank",
                    "pipeline",
                    "model_families",
                    "ensemble",
                    "attempt_count",
                    "valid_count",
                    "failed_count",
                    "valid_rate",
                    "variant_count",
                    "best_node_id",
                    "best_score",
                    "best_runtime_seconds",
                    "runtime_p50_seconds",
                    "timeout_rate",
                    "debug_count",
                    "debug_recovery_rate",
                    "error_counts",
                    "recent_attempts",
                    "brain_attempt_count",
                    "last_brain_attempt",
                )
            }
        )
    rendered = _stable_json(
        {
            "history_note": SEARCH_BRAIN_HISTORY_NOTE,
            "lower_is_better": bool(registry.get("lower_is_better")),
            "direction_count": len(cards),
            "directions": cards,
        }
    )
    if len(rendered) > int(max_chars):
        raise ValueError(f"compact direction registry exceeds max_registry_chars: {len(rendered)} > {int(max_chars)}")
    return rendered


def _global_metric_ceiling(toolbox: "PortfolioSearchBrainToolbox") -> bool:
    if not bool(toolbox.config.get("allow_stop_at_global_ceiling", False)):
        return False
    scores = [_finite(direction.get("best_score")) for direction in toolbox.registry.get("directions") or []]
    scores = [score for score in scores if score is not None]
    if not scores:
        return False
    epsilon = float(toolbox.config.get("metric_ceiling_epsilon", 1e-12))
    if toolbox.lower_is_better:
        bound = _finite(toolbox.config.get("metric_lower_bound"))
        return bound is not None and min(scores) <= bound + epsilon
    bound = _finite(toolbox.config.get("metric_upper_bound"))
    return bound is not None and max(scores) >= bound - epsilon


def _aggregate_usage(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    usage: dict[str, Any] = {}
    keys = {key for metric in metrics for key in dict(metric.get("usage") or {})}
    for key in keys:
        values = [dict(metric.get("usage") or {}).get(key) for metric in metrics]
        numeric = [value for value in values if isinstance(value, (int, float))]
        if not numeric:
            continue
        usage[key] = max(numeric) if key == "cumulative_num_llm_calls" else sum(numeric)
    return usage


@dataclass
class PortfolioSearchBrainToolbox:
    """Bounded deterministic tools exposed to one V8 portfolio session."""

    journal: Journal
    registry: dict[str, Any]
    lower_is_better: bool
    config: dict[str, Any]
    started_direction_keys: set[str] = field(default_factory=set)
    inspected_direction_keys: set[str] = field(default_factory=set)
    inspected_code_sha256: dict[str, str] = field(default_factory=dict)
    code_offsets: dict[str, int] = field(default_factory=dict)
    inspected_code_chars: int = 0
    novelty_checks: list[dict[str, Any]] = field(default_factory=list)
    cost_checks: list[dict[str, Any]] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    reserved_portfolio: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.history_tools = SearchBrainToolbox(
            journal=self.journal,
            lower_is_better=self.lower_is_better,
            registry=self.registry,
        )
        self.compact_registry = _compact_registry(
            self.registry,
            int(self.config.get("max_registry_chars", 60_000)),
        )
        self.search_evidence = build_search_brain_evidence_summary(
            list(self.journal.nodes),
            registry=self.registry,
            lower_is_better=self.lower_is_better,
        )

    def _record(self, tool: str, arguments: dict[str, Any], result: dict[str, Any]) -> None:
        compact_result = {key: value for key, value in result.items() if key != "code"}
        self.calls.append(
            {
                "tool": tool,
                "arguments": dict(arguments),
                "result": compact_result,
            }
        )

    def _get_exemplar_code(self, direction_key: str, offset: int = 0) -> dict[str, Any]:
        direction = resolve_direction_key(self.registry, direction_key)
        key = str(direction["direction_key"])
        already_inspected = key in self.inspected_direction_keys
        max_inspections = int(self.config.get("max_code_inspections", 6))
        if key not in self.started_direction_keys and len(self.started_direction_keys) >= max_inspections:
            raise ValueError(f"code inspection budget exceeded ({max_inspections})")
        exemplar = self.history_tools.get_exemplar_code(key)
        code = str(exemplar.pop("code"))
        digest = hashlib.sha256(code.encode()).hexdigest()
        self.inspected_code_sha256[key] = digest
        if already_inspected:
            return {
                **exemplar,
                "direction_key": key,
                "code_sha256": digest,
                "original_code_chars": len(code),
                "code_offset": len(code),
                "next_offset": None,
                "full_code_returned": False,
                "inspection_complete": True,
                "already_inspected": True,
                "code": "",
            }

        expected_offset = self.code_offsets.get(key, 0)
        try:
            requested_offset = int(offset)
        except (TypeError, ValueError) as error:
            raise ValueError("get_exemplar_code offset must be an integer") from error
        if requested_offset != expected_offset:
            raise ValueError(f"get_exemplar_code offset mismatch for {key}: expected {expected_offset}")

        per_call = int(
            self.config.get(
                "max_code_chars_per_call",
                self.config.get("max_code_chars_per_direction", 24_000),
            )
        )
        total_limit = int(self.config.get("max_total_code_chars", 100_000))
        remaining = total_limit - self.inspected_code_chars
        if per_call <= 0 or remaining <= 0:
            raise ValueError(f"total code inspection budget exceeded ({total_limit})")
        end = min(len(code), expected_offset + min(per_call, remaining))
        rendered_code = code[expected_offset:end]
        self.started_direction_keys.add(key)
        self.code_offsets[key] = end
        self.inspected_code_chars += len(rendered_code)
        inspection_complete = end == len(code)
        if inspection_complete:
            self.inspected_direction_keys.add(key)
        return {
            **exemplar,
            "direction_key": key,
            "code_sha256": digest,
            "original_code_chars": len(code),
            "code_offset": expected_offset,
            "next_offset": None if inspection_complete else end,
            "full_code_returned": expected_offset == 0 and inspection_complete,
            "inspection_complete": inspection_complete,
            "already_inspected": False,
            "code": rendered_code,
        }

    def _check_direction_novelty(self, arguments: dict[str, Any]) -> dict[str, Any]:
        proposed = set(_canonical_families(arguments.get("model_families")))
        if not proposed:
            raise ValueError("new_direction model_families cannot be empty")
        supported = set(supported_model_families()) - {"generic"}
        unavailable = set(_canonical_families(list(self.config.get("unavailable_families") or [])))
        unsupported = sorted(proposed - supported)
        unavailable_proposed = sorted(proposed & unavailable)
        overlaps = []
        for direction in self.registry.get("directions") or []:
            existing = set(_canonical_families(direction.get("model_families") or []))
            intersection = sorted(proposed & existing)
            if intersection:
                overlaps.append(
                    {
                        "direction_key": direction.get("direction_key"),
                        "intersection": intersection,
                    }
                )
        result = {
            "proposed_families": sorted(proposed),
            "is_genuinely_absent": not overlaps and not unsupported and not unavailable_proposed,
            "overlaps": overlaps,
            "unsupported_families": unsupported,
            "unavailable_families": unavailable_proposed,
        }
        self.novelty_checks.append(result)
        return result

    def _estimate_execution_cost(self, arguments: dict[str, Any]) -> dict[str, Any]:
        operation = str(arguments.get("operation") or "")
        keys = list(map(str, arguments.get("direction_keys") or []))
        if operation != "pipeline_fusion" or not 2 <= len(set(keys)) <= 3:
            raise ValueError("cost estimation requires pipeline_fusion with 2-3 directions")
        directions = [resolve_direction_key(self.registry, key) for key in keys]
        code_chars = sum(len(str(direction.get("best_code") or "")) for direction in directions)
        risk_points = len(keys) + (2 if code_chars > 100_000 else 0)
        result = {
            "operation": operation,
            "direction_keys": sorted(keys),
            "combined_representative_code_chars": code_chars,
            "estimated_runtime_risk": "high" if risk_points >= 5 else "medium" if risk_points >= 3 else "low",
            "remaining_time_seconds": self.config.get("remaining_time_seconds"),
        }
        self.cost_checks.append(result)
        return result

    def _reserve_portfolio(self, proposals: Any) -> dict[str, Any]:
        if self.reserved_portfolio:
            raise ValueError("portfolio is already reserved; finalize the same routes or correct only plan prose")
        planner_mode = self.config.get("planner_mode")
        flexible_budget = planner_mode in {V10_PLANNER_MODE, V11_PLANNER_MODE, V14_PLANNER_MODE, V15_PLANNER_MODE}
        if planner_mode in {V11_PLANNER_MODE, V14_PLANNER_MODE, V15_PLANNER_MODE}:
            validator = validate_evidence_calibrated_portfolio
        elif flexible_budget:
            validator = validate_flexible_portfolio
        else:
            validator = validate_portfolio
        validated = validator(
            proposals,
            toolbox=self,
            **(
                {
                    "max_execution_slots": int(self.config.get("max_execution_slots", PORTFOLIO_SIZE)),
                    **(
                        {
                            "search_evidence": self.search_evidence,
                            "remaining_time_seconds": int(self.config.get("remaining_time_seconds", 0)),
                        }
                        if planner_mode in {V11_PLANNER_MODE, V14_PLANNER_MODE, V15_PLANNER_MODE}
                        else {}
                    ),
                }
                if flexible_budget
                else {"expected_count": PORTFOLIO_SIZE}
            ),
            require_reservations=False,
        )
        reservations = []
        self.reserved_portfolio = {}
        for index, proposal in enumerate(validated, start=1):
            signature = _proposal_signature(proposal)
            entry = {
                "proposal_id": proposal["proposal_id"],
                "reservation_id": f"R{index:02d}",
                "signature": signature,
            }
            reservations.append(entry)
            self.reserved_portfolio[proposal["proposal_id"]] = entry
        return {"accepted": True, "reservations": reservations}

    def execute(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool == "inspect_direction_history":
            result = self.history_tools.inspect_direction_history(**arguments)
        elif tool == "get_exemplar_code":
            result = self._get_exemplar_code(
                str(arguments.get("direction_key") or ""),
                arguments.get("offset", 0),
            )
        elif tool == "check_direction_novelty":
            result = self._check_direction_novelty(arguments)
        elif tool == "estimate_execution_cost":
            result = self._estimate_execution_cost(arguments)
        elif tool == "reserve_portfolio":
            result = self._reserve_portfolio(arguments.get("proposals"))
        else:
            raise ValueError(f"unsupported V8 Search Brain tool: {tool}")
        self._record(tool, arguments, result)
        return result


def validate_portfolio(
    proposals: Any,
    *,
    toolbox: PortfolioSearchBrainToolbox,
    expected_count: int,
    require_reservations: bool = False,
    _flexible_allocation: bool = False,
) -> list[dict[str, Any]]:
    """Validate one portfolio against the current deterministic snapshot."""

    limit = int(expected_count)
    if _flexible_allocation:
        if not isinstance(proposals, list) or not 1 <= len(proposals) <= limit:
            raise ValueError(f"portfolio must contain between 1 and {limit} experiment intents")
        expected_ids = [f"P{index}" for index in range(1, len(proposals) + 1)]
        expected_ranks = list(range(1, len(proposals) + 1))
    else:
        if not isinstance(proposals, list) or len(proposals) != limit:
            raise ValueError(f"portfolio must contain exactly {limit} proposals")
        expected_ids = [f"P{index}" for index in range(1, limit + 1)]
        expected_ranks = list(range(1, limit + 1))
    proposal_ids = [proposal.get("proposal_id") for proposal in proposals if isinstance(proposal, dict)]
    if proposal_ids != expected_ids:
        expected_label = ", ".join(expected_ids)
        raise ValueError(f"proposal IDs and order must be exactly {expected_label}")
    if [proposal.get("rank") for proposal in proposals] != expected_ranks:
        raise ValueError("proposal ranks must be contiguous and match proposal order")

    signatures = []
    stop_count = 0
    new_direction_count = 0
    allocated_execution_slots = 0
    for proposal in proposals:
        operation = proposal.get("operation")
        if operation not in ALLOWED_OPERATIONS:
            raise ValueError(f"unsupported operation for {proposal['proposal_id']}: {operation}")
        if _flexible_allocation:
            repeat_count = proposal.get("repeat_count")
            if operation == "stop_or_defer":
                if isinstance(repeat_count, bool) or repeat_count != 0:
                    raise ValueError(f"{proposal['proposal_id']} stop_or_defer repeat_count must be 0")
            elif (
                isinstance(repeat_count, bool)
                or not isinstance(repeat_count, int)
                or not 1 <= repeat_count <= limit
            ):
                raise ValueError(
                    f"{proposal['proposal_id']} executable repeat_count must be an integer from 1 to {limit}"
                )
            else:
                allocated_execution_slots += repeat_count
        route_search_brain_decision(
            proposal,
            registry=toolbox.registry,
            journal=toolbox.journal,
        )
        mechanism = str(proposal.get("primary_mechanism") or "").strip()
        plan = str(proposal.get("optimization_plan") or "").strip()
        if operation != "stop_or_defer" and len(mechanism) < 12:
            raise ValueError(f"{proposal['proposal_id']} primary_mechanism is too short")
        if len(plan) < 80:
            raise ValueError(f"{proposal['proposal_id']} optimization_plan is too short")
        if not isinstance(proposal.get("preserve"), list) or not proposal["preserve"]:
            raise ValueError(f"{proposal['proposal_id']} preserve cannot be empty")
        if not isinstance(proposal.get("required_checks"), list) or not proposal["required_checks"]:
            raise ValueError(f"{proposal['proposal_id']} required_checks cannot be empty")

        changed_components = _canonical_labels(
            proposal.get("changed_components"),
            field_name="changed_components",
        )
        novelty_axes = _canonical_labels(
            proposal.get("novelty_axes"),
            field_name="novelty_axes",
        )
        if operation == "stop_or_defer":
            if changed_components or novelty_axes:
                raise ValueError(
                    f"{proposal['proposal_id']} stop_or_defer requires empty changed_components and novelty_axes"
                )
        else:
            if len(changed_components) != 1:
                raise ValueError(
                    f"{proposal['proposal_id']} changed_components must contain exactly one item"
                )
            if changed_components[0] not in ALLOWED_CHANGED_COMPONENTS:
                raise ValueError(f"{proposal['proposal_id']} changed_components contains an unsupported component")
            if operation != "new_direction" and novelty_axes:
                raise ValueError(f"{proposal['proposal_id']} novelty_axes must be empty outside new_direction")
        if operation == "crossover" and proposal.get("mode") == "pipeline_fusion":
            if changed_components != ["ensemble"]:
                raise ValueError(
                    f"{proposal['proposal_id']} pipeline_fusion changed_components must be ['ensemble']"
                )

        declared_keys = {key.upper() for key in _direction_keys(proposal)}
        undeclared_keys = sorted(_referenced_direction_keys(proposal) - declared_keys)
        if undeclared_keys:
            raise ValueError(
                f"{proposal['proposal_id']} references undeclared direction keys {undeclared_keys}; "
                "declare donor/source and use crossover or remove the cross-direction dependency"
            )

        required_code = set(_direction_keys(proposal))
        if required_code - toolbox.inspected_direction_keys:
            raise ValueError(
                f"{proposal['proposal_id']} did not inspect required exemplar code: "
                f"{sorted(required_code - toolbox.inspected_direction_keys)}"
            )
        if operation == "crossover" and proposal.get("mode") == "component_transfer":
            donor = str((proposal.get("donor_keys") or [""])[0])
            if donor.lower() not in mechanism.lower() or not TRANSFER_VERB_PATTERN.search(mechanism):
                raise ValueError(f"{proposal['proposal_id']} component transfer is not donor-grounded")
        if operation == "crossover" and proposal.get("mode") == "pipeline_fusion":
            source_keys = sorted(map(str, proposal.get("source_keys") or []))
            if not any(check["direction_keys"] == source_keys for check in toolbox.cost_checks):
                raise ValueError(f"{proposal['proposal_id']} pipeline fusion has no matching cost check")
        if operation == "new_direction":
            new_direction_count += 1
            if (
                len(novelty_axes) < 2
                or "model_family" not in novelty_axes
                or not (set(novelty_axes) - {"model_family"})
            ):
                raise ValueError(
                    f"{proposal['proposal_id']} new_direction requires at least two novelty_axes: "
                    "model_family plus one non-family axis"
                )
            unsupported_axes = sorted(set(novelty_axes) - NOVELTY_AXES)
            if unsupported_axes:
                raise ValueError(
                    f"{proposal['proposal_id']} novelty_axes contains unsupported axes {unsupported_axes}"
                )
            families = set(_canonical_families(proposal.get("model_families") or []))
            if not any(
                set(check["proposed_families"]) == families and check["is_genuinely_absent"]
                for check in toolbox.novelty_checks
            ):
                raise ValueError(f"{proposal['proposal_id']} new direction has no passing novelty check")
        if operation == "stop_or_defer":
            stop_count += 1

        signature = _proposal_signature(proposal)
        signature["proposal_id"] = proposal["proposal_id"]
        signatures.append(signature)

    if _flexible_allocation:
        if stop_count and len(proposals) != 1:
            raise ValueError("V10 cannot mix stop_or_defer with executable experiment intents")
        if allocated_execution_slots > limit:
            raise ValueError(
                f"portfolio allocation exceeds the execution slot limit: "
                f"{allocated_execution_slots} > {limit}"
            )
    else:
        if stop_count > 1:
            raise ValueError("portfolio allows at most one stop_or_defer")
        if stop_count and not _global_metric_ceiling(toolbox):
            raise ValueError("stop_or_defer requires a configured global metric ceiling")
    if new_direction_count > 1:
        raise ValueError("portfolio allows at most one new_direction")
    for index, left in enumerate(signatures):
        for right in signatures[index + 1 :]:
            if all(
                left[key] == right[key]
                for key in (
                    "operation",
                    "mode",
                    "direction_keys",
                    "model_families",
                    "changed_components",
                    "novelty_axes",
                    "mechanism_terms",
                )
            ):
                raise ValueError(
                    f"portfolio contains exact duplicate proposals {left['proposal_id']} and {right['proposal_id']}"
                )
            same_route = all(left[key] == right[key] for key in ("operation", "mode", "direction_keys"))
            if same_route and _jaccard(left["mechanism_terms"], right["mechanism_terms"]) >= 0.55:
                raise ValueError(
                    f"portfolio contains near-duplicate route proposals {left['proposal_id']} and {right['proposal_id']}"
                )

    if require_reservations:
        for proposal, signature in zip(proposals, signatures):
            reserved = toolbox.reserved_portfolio.get(proposal["proposal_id"])
            if not reserved or proposal.get("reservation_id") != reserved["reservation_id"]:
                raise ValueError(f"{proposal['proposal_id']} reservation_id does not match")
            expected = reserved["signature"]
            for key in (
                "operation",
                "mode",
                "parent_key",
                "direction_keys",
                "model_families",
                "changed_components",
                "novelty_axes",
                "repeat_count",
            ):
                if signature[key] != expected[key]:
                    raise ValueError(f"{proposal['proposal_id']} changed reserved {key}")
            if _jaccard(signature["mechanism_terms"], expected["mechanism_terms"]) < 0.35:
                raise ValueError(f"{proposal['proposal_id']} changed reserved primary mechanism")

    return [dict(proposal) for proposal in proposals]


def validate_flexible_portfolio(
    proposals: Any,
    *,
    toolbox: PortfolioSearchBrainToolbox,
    max_execution_slots: int,
    require_reservations: bool = False,
) -> list[dict[str, Any]]:
    """Validate V10 experiment intents and their bounded execution allocation."""

    return validate_portfolio(
        proposals,
        toolbox=toolbox,
        expected_count=max_execution_slots,
        require_reservations=require_reservations,
        _flexible_allocation=True,
    )


def validate_evidence_calibrated_portfolio(
    proposals: Any,
    *,
    toolbox: PortfolioSearchBrainToolbox,
    max_execution_slots: int,
    search_evidence: dict[str, Any],
    remaining_time_seconds: int,
    require_reservations: bool = False,
) -> list[dict[str, Any]]:
    """Validate V11 allocation using measured task-run evidence, not quotas."""

    validated = validate_flexible_portfolio(
        proposals,
        toolbox=toolbox,
        max_execution_slots=max_execution_slots,
        require_reservations=require_reservations,
    )
    max_repeat_count = int(toolbox.config.get("max_repeat_count", 2))
    for proposal in validated:
        repeat_count = int(proposal.get("repeat_count", 0))
        if repeat_count > max_repeat_count:
            raise ValueError(
                f"{proposal['proposal_id']} repeat_count must be at most {max_repeat_count} in V11"
            )

    attempt_count = int(search_evidence.get("attempt_count", 0) or 0)
    consecutive_non_frontier = int(
        search_evidence.get("consecutive_non_frontier_attempts", 0) or 0
    )
    valid_direction_count = int(search_evidence.get("valid_direction_count", 0) or 0)
    min_attempts_before_defer = int(
        toolbox.config.get("min_evidence_attempts_before_defer", 8)
    )
    min_stagnation_before_defer = int(
        toolbox.config.get("min_consecutive_non_frontier_before_defer", 5)
    )
    low_time_threshold = int(
        toolbox.config.get("defer_low_remaining_time_seconds", 9_000)
    )
    high_time = int(remaining_time_seconds) > low_time_threshold
    is_defer = bool(validated and validated[0].get("operation") == "stop_or_defer")
    if is_defer:
        mature_stagnation = (
            attempt_count >= min_attempts_before_defer
            and consecutive_non_frontier >= min_stagnation_before_defer
        )
        if high_time and not mature_stagnation and not _global_metric_ceiling(toolbox):
            raise ValueError(
                "insufficient evidence for terminal defer: continue search until the task-run "
                "has enough evaluated attempts and sustained frontier stagnation"
            )
        return validated

    allocated_slots = sum(int(proposal["repeat_count"]) for proposal in validated)
    if high_time and attempt_count < min_attempts_before_defer:
        preferred_min = int(toolbox.config.get("preferred_min_execution_slots", 3))
        required_min = 2 if valid_direction_count == 0 else preferred_min
        if allocated_slots < required_min:
            raise ValueError(
                f"early V11 search requires at least {required_min} execution slots while "
                "evidence is still sparse and time remains"
            )
    return validated


def expand_flexible_portfolio(
    proposals: list[dict[str, Any]],
    *,
    max_execution_slots: int,
) -> list[dict[str, Any]]:
    """Expand V10 experiment intents into independently generated attempts."""

    if proposals and proposals[0].get("operation") == "stop_or_defer":
        return []
    attempts = []
    for experiment in proposals:
        experiment_id = str(experiment["proposal_id"])
        experiment_rank = int(experiment["rank"])
        repeat_count = int(experiment["repeat_count"])
        for sample_index in range(1, repeat_count + 1):
            execution_slot = len(attempts) + 1
            attempts.append(
                {
                    **experiment,
                    "proposal_id": f"{experiment_id}-S{sample_index}",
                    "rank": execution_slot,
                    "experiment_id": experiment_id,
                    "experiment_rank": experiment_rank,
                    "sample_index": sample_index,
                    "execution_slot": execution_slot,
                }
            )
    if len(attempts) > int(max_execution_slots):
        raise ValueError(
            f"expanded portfolio exceeds the execution slot limit: "
            f"{len(attempts)} > {int(max_execution_slots)}"
        )
    return attempts


def _response_object(response: Any) -> dict[str, Any]:
    value = response if isinstance(response, dict) else parse_json_output(str(response))
    if not isinstance(value, dict):
        raise ValueError("Search Brain response must be a JSON object")
    return value


def portfolio_search_brain_op(
    planner_llm: GenericLLM,
    cfg: Any,
    *,
    task_description: str,
    journal: Journal,
    registry: dict[str, Any],
    expected_count: int,
    remaining_time: float,
    _flexible_allocation: bool = False,
    _evidence_calibrated: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one bounded agentic session and finalize a portfolio."""

    config = _portfolio_config(cfg)
    if _flexible_allocation:
        if not 1 <= int(expected_count) <= PORTFOLIO_SIZE:
            raise ValueError(f"V10 execution slot limit must be between 1 and {PORTFOLIO_SIZE}")
        config["max_execution_slots"] = int(expected_count)
    elif int(expected_count) != PORTFOLIO_SIZE:
        raise ValueError(f"V8 portfolio requires exactly {PORTFOLIO_SIZE} proposals")
    config["remaining_time_seconds"] = max(0, int(remaining_time))
    toolbox = PortfolioSearchBrainToolbox(
        journal=journal,
        registry=registry,
        lower_is_better=bool(registry.get("lower_is_better")),
        config=config,
    )
    query_data = {
        "task_description": task_description,
        "direction_registry": toolbox.compact_registry,
        "proposal_count": PORTFOLIO_SIZE,
        "max_execution_slots": int(expected_count),
        "remaining_time_seconds": config["remaining_time_seconds"],
        "supported_model_families": supported_model_families(),
        "search_evidence": _stable_json(toolbox.search_evidence),
        "efficiency_guidance": (
            "Use failure signatures, debug recovery cost, timeout/OOM history, and expected total runtime "
            "as first-class evidence. Prefer a cheaper falsification check, do not repeat a known failure, "
            "and leave capacity unused when the expected frontier gain per second is low."
            if config.get("planner_mode") == V14_PLANNER_MODE
            else ""
        ),
    }
    messages: list[dict[str, str]] | None = None
    metrics_history: list[dict[str, Any]] = []
    validation_errors: list[str] = []
    content_key = planner_llm.client_content_key

    for _ in range(int(config.get("max_brain_steps", 22))):
        if messages is None:
            response, metrics = planner_llm(query_data=query_data)
            messages = [dict(message) for message in metrics.get("prompt_messages") or []]
        else:
            response, metrics = planner_llm(messages=messages)
        metrics_history.append(dict(metrics or {}))
        response_text = response if isinstance(response, str) else _stable_json(response)
        messages.append({"role": "assistant", content_key: response_text})
        try:
            value = _response_object(response)
            if value.get("type") == "tool_request":
                tool = str(value.get("tool") or "")
                arguments = value.get("arguments")
                if not isinstance(arguments, dict):
                    raise ValueError("tool_request arguments must be an object")
                result = toolbox.execute(tool, arguments)
                planner_mode = config.get("planner_mode")
                planner_label = (
                    "V15"
                    if planner_mode == V15_PLANNER_MODE
                    else "V14"
                    if planner_mode == V14_PLANNER_MODE
                    else "V11"
                    if _evidence_calibrated
                    else "V10"
                    if _flexible_allocation
                    else "V8"
                )
                messages.append(
                    {
                        "role": "user",
                        content_key: f"{planner_label}_TOOL_RESULT "
                        + _stable_json({"tool": tool, "result": result}),
                    }
                )
                continue
            if value.get("type") != "final_portfolio":
                raise ValueError("response type must be tool_request or final_portfolio")
            portfolio = value.get("portfolio")
            proposals = portfolio.get("proposals") if isinstance(portfolio, dict) else None
            if _evidence_calibrated:
                validator = validate_evidence_calibrated_portfolio
            elif _flexible_allocation:
                validator = validate_flexible_portfolio
            else:
                validator = validate_portfolio
            validated = validator(
                proposals,
                toolbox=toolbox,
                **(
                    {
                        "max_execution_slots": int(expected_count),
                        **(
                            {
                                "search_evidence": toolbox.search_evidence,
                                "remaining_time_seconds": config["remaining_time_seconds"],
                            }
                            if _evidence_calibrated
                            else {}
                        ),
                    }
                    if _flexible_allocation or _evidence_calibrated
                    else {"expected_count": PORTFOLIO_SIZE}
                ),
                require_reservations=True,
            )
            attempts = (
                expand_flexible_portfolio(validated, max_execution_slots=int(expected_count))
                if _flexible_allocation
                else validated
            )
            result_metrics = {
                "usage": _aggregate_usage(metrics_history),
                "model_call_count": len(metrics_history),
                "tool_call_count": len(toolbox.calls),
                "tool_calls": toolbox.calls,
                "inspected_direction_keys": sorted(toolbox.inspected_direction_keys),
                "inspected_code_sha256": dict(toolbox.inspected_code_sha256),
                "direction_registry_chars": len(toolbox.compact_registry),
                "search_evidence": toolbox.search_evidence,
                "planner_validation_errors": validation_errors,
            }
            if _flexible_allocation:
                result_metrics.update(
                    {
                        "experiment_count": len(validated),
                        "allocated_execution_slots": len(attempts),
                        "unused_execution_slots": int(expected_count) - len(attempts),
                        "deferred": not attempts,
                    }
                )
            return attempts, result_metrics
        except ValueError as error:
            validation_errors.append(str(error))
            planner_label = "V11" if _evidence_calibrated else "V10" if _flexible_allocation else "V8"
            messages.append(
                {
                    "role": "user",
                    content_key: f"{planner_label}_VALIDATION_ERROR: "
                    + str(error)
                    + ". Correct only the invalid request or proposal.",
                }
            )

    raise RuntimeError(
        (
            "V11 evidence-calibrated"
            if _evidence_calibrated
            else "V10 flexible-budget"
            if _flexible_allocation
            else "V8 portfolio"
        )
        + " Search Brain exhausted max_brain_steps without a valid portfolio: "
        + (validation_errors[-1] if validation_errors else "no final portfolio")
    )


def flexible_portfolio_search_brain_op(
    planner_llm: GenericLLM,
    cfg: Any,
    *,
    task_description: str,
    journal: Journal,
    registry: dict[str, Any],
    expected_count: int,
    remaining_time: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run V10 and return zero to five expanded execution attempts."""

    return portfolio_search_brain_op(
        planner_llm,
        cfg,
        task_description=task_description,
        journal=journal,
        registry=registry,
        expected_count=expected_count,
        remaining_time=remaining_time,
        _flexible_allocation=True,
    )


def evidence_calibrated_portfolio_search_brain_op(
    planner_llm: GenericLLM,
    cfg: Any,
    *,
    task_description: str,
    journal: Journal,
    registry: dict[str, Any],
    expected_count: int,
    remaining_time: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run V11 with flexible attempts plus online evidence-calibrated guards."""

    return portfolio_search_brain_op(
        planner_llm,
        cfg,
        task_description=task_description,
        journal=journal,
        registry=registry,
        expected_count=expected_count,
        remaining_time=remaining_time,
        _flexible_allocation=True,
        _evidence_calibrated=True,
    )
