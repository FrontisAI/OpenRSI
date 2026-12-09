"""Resolve formal cross-improve planner modes from one shared contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CrossImprovePlannerSpec:
    mode: str
    operator_name: str
    operator_yaml: str


V10_PLANNER_MODE = "v10_flexible_budget"
V11_PLANNER_MODE = "v11_evidence_calibrated"
V14_PLANNER_MODE = "v14_cost_aware"
V15_PLANNER_MODE = "v15_reliable_feedback"
PORTFOLIO_PLANNER_MODES = frozenset(
    {"v8_portfolio", "v9_quality_first", V10_PLANNER_MODE, V11_PLANNER_MODE, V14_PLANNER_MODE, V15_PLANNER_MODE}
)


PLANNER_SPECS = {
    "legacy": CrossImprovePlannerSpec(
        mode="legacy",
        operator_name="cross_improve_planner",
        operator_yaml="mlebench/aira_operators/cross_improve_planner.yaml",
    ),
    "v8_portfolio": CrossImprovePlannerSpec(
        mode="v8_portfolio",
        operator_name="portfolio_search_brain",
        operator_yaml="mlebench/aira_operators/portfolio_search_brain.yaml",
    ),
    "v9_quality_first": CrossImprovePlannerSpec(
        mode="v9_quality_first",
        operator_name="portfolio_search_brain",
        operator_yaml="mlebench/aira_operators/portfolio_search_brain.yaml",
    ),
    V10_PLANNER_MODE: CrossImprovePlannerSpec(
        mode=V10_PLANNER_MODE,
        operator_name="portfolio_search_brain_v10",
        operator_yaml="mlebench/aira_operators/portfolio_search_brain_v10.yaml",
    ),
    V11_PLANNER_MODE: CrossImprovePlannerSpec(
        mode=V11_PLANNER_MODE,
        operator_name="portfolio_search_brain_v11",
        operator_yaml="mlebench/aira_operators/portfolio_search_brain_v11.yaml",
    ),
    V14_PLANNER_MODE: CrossImprovePlannerSpec(
        mode=V14_PLANNER_MODE,
        operator_name="portfolio_search_brain_v11",
        operator_yaml="mlebench/aira_operators/portfolio_search_brain_v11.yaml",
    ),
    V15_PLANNER_MODE: CrossImprovePlannerSpec(
        mode=V15_PLANNER_MODE,
        operator_name="portfolio_search_brain_v11",
        operator_yaml="mlebench/aira_operators/portfolio_search_brain_v11.yaml",
    ),
    "agentic": CrossImprovePlannerSpec(
        mode="agentic",
        operator_name="search_brain",
        operator_yaml="mlebench/aira_operators/search_brain.yaml",
    ),
}


def resolve_cross_improve_planner(config: Any) -> CrossImprovePlannerSpec:
    """Return the selected planner spec, preserving legacy as the default."""

    payload = dict(config or {})
    mode = str(payload.get("planner_mode") or "legacy").strip().lower()
    try:
        return PLANNER_SPECS[mode]
    except KeyError as error:
        supported = ", ".join(sorted(PLANNER_SPECS))
        raise ValueError(f"unsupported cross-improve planner_mode {mode!r}; expected one of: {supported}") from error
