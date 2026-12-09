import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

EXPERIENCE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "dojo"
    / "solvers"
    / "evo"
    / "experience.py"
)
spec = importlib.util.spec_from_file_location("experience_under_test", EXPERIENCE_PATH)
experience = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(experience)


def make_node(code: str, metric: float | None, *, parents=None, is_buggy=False):
    node = SimpleNamespace(
        id=uuid4().hex,
        code=code,
        plan="plan",
        parents=list(parents or []),
        operators_used=["improve" if parents else "draft"],
        metric=SimpleNamespace(value=metric, info={"status": "success"}),
        is_buggy=is_buggy,
        analysis="existing aira analysis",
        step=1,
        exec_time=12.0,
    )
    return node


def attach_card(node, *, fitness=None, delta=None, family="lightgbm", rich_summary=None, runtime=12.0):
    node.experience_card = {
        "node_id": node.id,
        "method_family_auto": family,
        "fitness": fitness if fitness is not None else node.metric.value,
        "delta_vs_parent": delta,
        "rank": None,
        "current_best": False,
        "is_new_direction": False,
        "status": "success",
        "is_buggy": False,
        "sandbox_time_used": runtime,
        "analysis": "legacy analysis",
    }
    if rich_summary is not None:
        node.experience_card["rich_summary"] = rich_summary
    return node


def make_offspring_card(
    parent,
    *,
    child_fitness: float | None,
    operator: str = "improve",
    valid: bool = True,
    parent_quality: float = 0.5,
    family: str = "lightgbm",
    cost_seconds: float | None = None,
):
    card = {
        "node_id": uuid4().hex,
        "operator": operator,
        "parent_node_ids": [parent.id],
        "fitness": child_fitness,
        "delta_vs_parent": (
            None if child_fitness is None else child_fitness - parent.metric.value
        ),
        "status": "success" if valid else "failed",
        "is_buggy": not valid,
        "method_family_auto": family,
        "parent_selection_trace": {
            "operator": operator,
            "selected_node_ids": [parent.id],
            "candidates": [
                {
                    "node_id": parent.id,
                    "method_family_auto": family,
                    "fitness": parent.metric.value,
                    "score_component": parent_quality,
                },
                {
                    "node_id": "scale-anchor",
                    "method_family_auto": "unknown",
                    "fitness": 0.0,
                    "score_component": 0.0,
                },
            ],
        },
    }
    if cost_seconds is not None:
        card["model_plus_sandbox_time_used"] = cost_seconds
    return card


def isolated_parent_weights(signal: str) -> dict[str, float]:
    weights = {
        "score": 0.0,
        "delta": 0.0,
        "novelty": 0.0,
        "offspring_history": 0.0,
        "best_hit": 0.0,
        "required_gain": 0.0,
        "validity": 0.0,
        "lineage_trend": 0.0,
        "attempt_saturation": 0.0,
        "failure_streak": 0.0,
        "expected_cost": 0.0,
    }
    weights[signal] = 1.0
    return weights


def test_auto_card_extracts_method_family_delta_and_novelty():
    parent = make_node(
        "import lightgbm as lgb\nprint('parent')",
        0.70,
    )
    child = make_node(
        "import lightgbm as lgb\nfrom catboost import CatBoostClassifier\nprint('child')",
        0.76,
        parents=[parent],
    )

    card = experience.build_experience_card(
        node=child,
        step_index=3,
        generation_id=1,
        lower_is_better=False,
        previous_cards=[],
        step_stat={"status": "success", "status_code": 200, "score": 0.76, "reward": 0.76},
        usage={"cost": 0.1, "prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "latency": 4.0},
        clear_run_log="ok",
        raw_run_log="ok",
    )

    assert card["node_id"] == child.id
    assert card["step_id"] == 3
    assert card["parents"] == [0]
    assert card["imports"] == ["catboost", "lightgbm"]
    assert card["method_family_auto"] == "catboost+lightgbm"
    assert card["delta_vs_parent"] == pytest.approx(0.06)
    assert card["is_new_direction"] is True
    assert card["novelty_score"] == pytest.approx(1.0)
    assert card["analysis"] == "existing aira analysis"


def test_board_aggregates_family_stats_and_repeated_errors():
    cards = [
        {
            "node_id": "a",
            "step_id": 0,
            "operator": "draft",
            "parents": [],
            "fitness": 0.70,
            "status": "success",
            "is_buggy": False,
            "method_family_auto": "lightgbm",
            "error_signature": None,
            "delta_vs_parent": None,
            "sandbox_time_used": 10.0,
            "model_time_used": 1.0,
        },
        {
            "node_id": "b",
            "step_id": 1,
            "operator": "improve",
            "parents": [0],
            "fitness": 0.76,
            "status": "valid",
            "is_buggy": False,
            "method_family_auto": "catboost",
            "error_signature": None,
            "delta_vs_parent": 0.06,
            "sandbox_time_used": 20.0,
            "model_time_used": 2.0,
        },
        {
            "node_id": "c",
            "step_id": 2,
            "operator": "debug",
            "parents": [1],
            "fitness": None,
            "status": "timeout",
            "is_buggy": True,
            "method_family_auto": "neural_net",
            "error_signature": "timeout",
            "delta_vs_parent": None,
            "sandbox_time_used": 30.0,
            "model_time_used": 3.0,
        },
    ]

    board = experience.build_strategy_board(cards, lower_is_better=False)

    assert board["best_node"] == "b"
    assert board["best_score"] == pytest.approx(0.76)
    assert board["current_best_family"] == "catboost"
    assert board["method_family_stats"]["catboost"]["best"] == pytest.approx(0.76)
    assert board["method_family_stats"]["catboost"]["fail_rate"] == pytest.approx(0.0)
    assert board["method_family_stats"]["neural_net"]["fail_rate"] == pytest.approx(1.0)
    assert board["repeated_errors"] == {"timeout": 1}
    assert board["operator_counts"] == {"draft": 1, "improve": 1, "debug": 1}
    assert board["recent_delta_trend"] == pytest.approx(0.06)


def test_parent_utilities_combine_score_delta_and_novelty():
    best_parent = make_node("import lightgbm", 0.90)
    improved_parent_parent = make_node("import xgboost", 0.60)
    improved_parent = make_node("import xgboost", 0.82, parents=[improved_parent_parent])
    new_direction = make_node("from catboost import CatBoostRegressor", 0.78)

    previous_cards = [
        {"node_id": best_parent.id, "method_family_auto": "lightgbm"},
        {"node_id": improved_parent_parent.id, "method_family_auto": "xgboost"},
        {"node_id": improved_parent.id, "method_family_auto": "xgboost"},
    ]

    utilities = experience.compute_parent_utilities(
        [best_parent, improved_parent, new_direction],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights={"score": 1.0, "delta": 0.4, "novelty": 0.25},
    )

    by_id = {item["node_id"]: item for item in utilities}
    assert by_id[best_parent.id]["score_component"] == pytest.approx(1.0)
    assert by_id[improved_parent.id]["delta_component"] > by_id[best_parent.id]["delta_component"]
    assert by_id[new_direction.id]["novelty_component"] == pytest.approx(1.0)
    assert by_id[best_parent.id]["utility"] > by_id[new_direction.id]["utility"]
    assert math.isclose(sum(item["probability"] for item in utilities), 1.0)


def test_parent_utilities_add_weighted_offspring_history_component():
    productive_parent = attach_card(
        make_node("import lightgbm", 0.5),
        family="lightgbm",
    )
    regressive_parent = attach_card(
        make_node("import xgboost", 0.5),
        family="xgboost",
    )
    previous_cards = [
        productive_parent.experience_card,
        regressive_parent.experience_card,
        make_offspring_card(
            productive_parent,
            child_fitness=1.0,
            family="lightgbm",
        ),
        make_offspring_card(
            regressive_parent,
            child_fitness=0.0,
            family="xgboost",
        ),
    ]

    utilities = experience.compute_parent_utilities(
        [productive_parent, regressive_parent],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights={
            "score": 0.0,
            "delta": 0.0,
            "novelty": 0.0,
            "offspring_history": 1.0,
        },
        operator="improve",
    )

    by_id = {item["node_id"]: item for item in utilities}
    productive = by_id[productive_parent.id]
    regressive = by_id[regressive_parent.id]
    assert productive["offspring_node_attempts"] == pytest.approx(1.0)
    assert regressive["offspring_node_attempts"] == pytest.approx(1.0)
    assert productive["offspring_posterior_gain"] > 0.0
    assert regressive["offspring_posterior_gain"] < 0.0
    assert productive["offspring_history_component"] > regressive["offspring_history_component"]
    assert productive["utility"] > regressive["utility"]


def test_invalid_offspring_lowers_validity_without_changing_conditional_gain():
    parent = attach_card(make_node("import lightgbm", 0.5), family="lightgbm")
    valid_card = make_offspring_card(
        parent,
        child_fitness=1.0,
        family="lightgbm",
    )
    invalid_card = make_offspring_card(
        parent,
        child_fitness=None,
        valid=False,
        family="lightgbm",
    )
    weights = {
        "score": 0.0,
        "delta": 0.0,
        "novelty": 0.0,
        "offspring_history": 1.0,
    }

    before = experience.compute_parent_utilities(
        [parent],
        lower_is_better=False,
        previous_cards=[parent.experience_card, valid_card],
        weights=weights,
        operator="improve",
    )[0]
    after = experience.compute_parent_utilities(
        [parent],
        lower_is_better=False,
        previous_cards=[parent.experience_card, valid_card, invalid_card],
        weights=weights,
        operator="improve",
    )[0]

    assert after["offspring_node_attempts"] == pytest.approx(2.0)
    assert after["offspring_valid_rate"] < before["offspring_valid_rate"]
    assert after["offspring_posterior_gain"] == pytest.approx(
        before["offspring_posterior_gain"]
    )


def test_offspring_history_uses_family_prior_and_isolates_operators():
    observed_parent = attach_card(
        make_node("import lightgbm", 0.5),
        family="lightgbm",
    )
    unseen_same_family = make_node("import lightgbm", 0.5)
    unseen_other_family = make_node("import xgboost", 0.5)
    previous_cards = [
        observed_parent.experience_card,
        make_offspring_card(
            observed_parent,
            child_fitness=1.0,
            family="lightgbm",
        ),
    ]
    weights = {
        "score": 0.0,
        "delta": 0.0,
        "novelty": 0.0,
        "offspring_history": 1.0,
    }

    improve = experience.compute_parent_utilities(
        [unseen_same_family, unseen_other_family],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights=weights,
        operator="improve",
    )
    crossover = experience.compute_parent_utilities(
        [unseen_same_family],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights=weights,
        operator="crossover",
    )[0]

    improve_by_id = {item["node_id"]: item for item in improve}
    assert improve_by_id[unseen_same_family.id]["offspring_node_attempts"] == 0.0
    assert (
        improve_by_id[unseen_same_family.id]["offspring_posterior_gain"]
        > improve_by_id[unseen_other_family.id]["offspring_posterior_gain"]
    )
    assert crossover["offspring_global_attempts"] == 0.0
    assert crossover["offspring_posterior_gain"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("lower_is_better", "parent_score", "incumbent_score", "child_scores"),
    [
        (False, 0.70, 0.80, [0.85, 0.83, 0.90]),
        (True, 0.30, 0.20, [0.15, 0.18, 0.10]),
    ],
)
def test_offspring_observations_label_best_hits_against_running_incumbent(
    lower_is_better,
    parent_score,
    incumbent_score,
    child_scores,
):
    parent = attach_card(
        make_node("import lightgbm", parent_score),
        family="lightgbm",
    )
    incumbent = attach_card(
        make_node("import xgboost", incumbent_score),
        family="xgboost",
    )
    cards = [
        parent.experience_card,
        incumbent.experience_card,
        *[
            make_offspring_card(
                parent,
                child_fitness=child_score,
                family="lightgbm",
            )
            for child_score in child_scores
        ],
        make_offspring_card(
            parent,
            child_fitness=None,
            valid=False,
            family="lightgbm",
        ),
    ]

    observations = experience._offspring_observations(
        cards,
        lower_is_better=lower_is_better,
        best_hit_epsilon=0.0,
    )

    assert [observation["best_hit"] for observation in observations] == [
        True,
        False,
        True,
        False,
    ]


def test_best_hit_posterior_is_an_independent_parent_utility_factor():
    productive_parent = attach_card(
        make_node("import lightgbm", 0.70),
        family="lightgbm",
    )
    stagnant_parent = attach_card(
        make_node("import xgboost", 0.75),
        family="xgboost",
    )
    previous_cards = [
        productive_parent.experience_card,
        stagnant_parent.experience_card,
        make_offspring_card(
            productive_parent,
            child_fitness=0.80,
            family="lightgbm",
        ),
        make_offspring_card(
            stagnant_parent,
            child_fitness=0.77,
            family="xgboost",
        ),
    ]

    utilities = experience.compute_parent_utilities(
        [productive_parent, stagnant_parent],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights={
            "score": 0.0,
            "delta": 0.0,
            "novelty": 0.0,
            "offspring_history": 0.0,
            "best_hit": 1.0,
        },
        offspring_history={
            "task_prior_strength": 0.0,
            "global_prior_strength": 0.0,
            "family_prior_strength": 0.0,
            "default_best_hit_rate": 0.1,
        },
        operator="improve",
    )

    by_id = {item["node_id"]: item for item in utilities}
    productive = by_id[productive_parent.id]
    stagnant = by_id[stagnant_parent.id]
    assert productive["offspring_best_hit_posterior"] == pytest.approx(1.0)
    assert stagnant["offspring_best_hit_posterior"] == pytest.approx(0.0)
    assert productive["best_hit_component"] == pytest.approx(1.0)
    assert stagnant["best_hit_component"] == pytest.approx(0.0)
    assert productive["utility"] > stagnant["utility"]
    assert productive["probability"] > stagnant["probability"]


def test_best_hit_posterior_uses_family_prior_and_isolates_operators():
    observed_parent = attach_card(
        make_node("import lightgbm", 0.50),
        family="lightgbm",
    )
    incumbent = attach_card(
        make_node("import xgboost", 0.60),
        family="xgboost",
    )
    unseen_same_family = make_node("import lightgbm", 0.55)
    unseen_other_family = make_node("import xgboost", 0.55)
    previous_cards = [
        observed_parent.experience_card,
        incumbent.experience_card,
        make_offspring_card(
            observed_parent,
            child_fitness=0.70,
            family="lightgbm",
        ),
    ]
    posterior_config = {
        "task_prior_strength": 5.0,
        "global_prior_strength": 2.0,
        "family_prior_strength": 1.0,
        "default_best_hit_rate": 0.1,
    }

    improve = experience.compute_parent_utilities(
        [unseen_same_family, unseen_other_family],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights={"best_hit": 1.0},
        offspring_history=posterior_config,
        operator="improve",
    )
    crossover = experience.compute_parent_utilities(
        [unseen_same_family],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights={"best_hit": 1.0},
        offspring_history=posterior_config,
        operator="crossover",
    )[0]

    improve_by_id = {item["node_id"]: item for item in improve}
    assert (
        improve_by_id[unseen_same_family.id]["offspring_best_hit_posterior"]
        > improve_by_id[unseen_other_family.id]["offspring_best_hit_posterior"]
    )
    assert crossover["offspring_best_hit_posterior"] == pytest.approx(0.1)
    assert crossover["offspring_node_best_hit_attempts"] == pytest.approx(0.0)


def test_zero_best_hit_weight_preserves_existing_parent_utility():
    parents = [
        make_node("import lightgbm", 0.80),
        make_node("import xgboost", 0.70),
    ]
    legacy = experience.compute_parent_utilities(
        parents,
        lower_is_better=False,
        weights={
            "score": 1.0,
            "delta": 0.4,
            "novelty": 0.25,
            "offspring_history": 0.4,
        },
    )
    explicit_zero = experience.compute_parent_utilities(
        parents,
        lower_is_better=False,
        weights={
            "score": 1.0,
            "delta": 0.4,
            "novelty": 0.25,
            "offspring_history": 0.4,
            "best_hit": 0.0,
        },
    )

    assert [item["utility"] for item in explicit_zero] == pytest.approx(
        [item["utility"] for item in legacy]
    )
    assert [item["probability"] for item in explicit_zero] == pytest.approx(
        [item["probability"] for item in legacy]
    )


def test_best_hit_config_clamps_probability_and_epsilon():
    normalized = experience.offspring_history_config(
        {
            "default_best_hit_rate": 2.0,
            "best_hit_epsilon": -0.5,
        }
    )

    assert normalized["default_best_hit_rate"] == pytest.approx(1.0)
    assert normalized["best_hit_epsilon"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    (
        "lower_is_better",
        "incumbent_score",
        "best_score",
        "worse_score",
        "expected_gaps",
    ),
    [
        (False, 0.90, 0.80, 0.50, (0.10, 0.40)),
        (True, 0.10, 0.20, 0.50, (0.10, 0.40)),
    ],
)
def test_required_gain_factor_prefers_nodes_closest_to_current_best(
    lower_is_better,
    incumbent_score,
    best_score,
    worse_score,
    expected_gaps,
):
    best = make_node("import lightgbm", best_score)
    worse = make_node("import xgboost", worse_score)

    utilities = experience.compute_parent_utilities(
        [best, worse],
        lower_is_better=lower_is_better,
        previous_cards=[
            {
                "node_id": "task-incumbent",
                "fitness": incumbent_score,
                "status": "success",
            }
        ],
        weights=isolated_parent_weights("required_gain"),
    )

    by_id = {item["node_id"]: item for item in utilities}
    assert by_id[best.id]["current_best_fitness"] == pytest.approx(incumbent_score)
    assert by_id[best.id]["required_gain_to_best"] == pytest.approx(expected_gaps[0])
    assert by_id[worse.id]["required_gain_to_best"] == pytest.approx(expected_gaps[1])
    assert by_id[best.id]["required_gain_component"] == pytest.approx(1.0)
    assert by_id[worse.id]["required_gain_component"] == pytest.approx(0.0)
    assert by_id[best.id]["utility"] > by_id[worse.id]["utility"]


def test_validity_posterior_is_an_independent_parent_factor():
    reliable = attach_card(make_node("import lightgbm", 0.5), family="lightgbm")
    unreliable = attach_card(make_node("import xgboost", 0.5), family="xgboost")
    previous_cards = [
        reliable.experience_card,
        unreliable.experience_card,
        make_offspring_card(reliable, child_fitness=0.7, family="lightgbm"),
        make_offspring_card(
            unreliable,
            child_fitness=None,
            valid=False,
            family="xgboost",
        ),
    ]

    utilities = experience.compute_parent_utilities(
        [reliable, unreliable],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights=isolated_parent_weights("validity"),
        offspring_history={
            "task_prior_strength": 0.0,
            "global_prior_strength": 0.0,
            "family_prior_strength": 0.0,
        },
        operator="improve",
    )

    by_id = {item["node_id"]: item for item in utilities}
    assert by_id[reliable.id]["validity_component"] == pytest.approx(1.0)
    assert by_id[unreliable.id]["validity_component"] == pytest.approx(0.0)
    assert by_id[reliable.id]["probability"] > by_id[unreliable.id]["probability"]


def test_recent_lineage_trend_uses_recent_operator_conditioned_gains():
    improving = attach_card(make_node("import lightgbm", 0.5), family="lightgbm")
    regressing = attach_card(make_node("import xgboost", 0.5), family="xgboost")
    previous_cards = [
        improving.experience_card,
        regressing.experience_card,
        make_offspring_card(improving, child_fitness=0.6, family="lightgbm"),
        make_offspring_card(regressing, child_fitness=0.1, family="xgboost"),
        make_offspring_card(improving, child_fitness=0.9, family="lightgbm"),
        make_offspring_card(regressing, child_fitness=0.0, family="xgboost"),
        make_offspring_card(
            regressing,
            child_fitness=1.0,
            operator="crossover",
            family="xgboost",
        ),
    ]

    utilities = experience.compute_parent_utilities(
        [improving, regressing],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights=isolated_parent_weights("lineage_trend"),
        offspring_history={"recent_lineage_window": 2},
        operator="improve",
    )

    by_id = {item["node_id"]: item for item in utilities}
    assert by_id[improving.id]["offspring_recent_lineage_gain"] > 0.0
    assert by_id[regressing.id]["offspring_recent_lineage_gain"] < 0.0
    assert by_id[improving.id]["lineage_trend_component"] > by_id[regressing.id][
        "lineage_trend_component"
    ]
    assert by_id[regressing.id]["offspring_node_attempts"] == pytest.approx(2.0)


def test_attempt_saturation_factor_prefers_less_tried_parent():
    fresh = attach_card(make_node("import lightgbm", 0.5), family="lightgbm")
    saturated = attach_card(make_node("import xgboost", 0.5), family="xgboost")
    previous_cards = [fresh.experience_card, saturated.experience_card]
    previous_cards.extend(
        make_offspring_card(saturated, child_fitness=0.6, family="xgboost")
        for _ in range(4)
    )

    utilities = experience.compute_parent_utilities(
        [fresh, saturated],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights=isolated_parent_weights("attempt_saturation"),
        offspring_history={"attempt_saturation_scale": 4.0},
        operator="improve",
    )

    by_id = {item["node_id"]: item for item in utilities}
    assert by_id[fresh.id]["offspring_attempt_saturation"] == pytest.approx(0.0)
    assert by_id[saturated.id]["offspring_attempt_saturation"] == pytest.approx(0.5)
    assert by_id[fresh.id]["attempt_saturation_component"] == pytest.approx(1.0)
    assert by_id[saturated.id]["attempt_saturation_component"] == pytest.approx(0.5)
    assert by_id[fresh.id]["utility"] > by_id[saturated.id]["utility"]


def test_failure_streak_factor_uses_consecutive_failures_and_resets_on_success():
    recovered = attach_card(make_node("import lightgbm", 0.5), family="lightgbm")
    failing = attach_card(make_node("import xgboost", 0.5), family="xgboost")
    previous_cards = [
        recovered.experience_card,
        failing.experience_card,
        make_offspring_card(recovered, child_fitness=None, valid=False, family="lightgbm"),
        make_offspring_card(recovered, child_fitness=0.6, family="lightgbm"),
        make_offspring_card(failing, child_fitness=0.6, family="xgboost"),
        make_offspring_card(failing, child_fitness=None, valid=False, family="xgboost"),
        make_offspring_card(failing, child_fitness=None, valid=False, family="xgboost"),
    ]

    utilities = experience.compute_parent_utilities(
        [recovered, failing],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights=isolated_parent_weights("failure_streak"),
        offspring_history={"failure_streak_scale": 2.0},
        operator="improve",
    )

    by_id = {item["node_id"]: item for item in utilities}
    assert by_id[recovered.id]["offspring_failure_streak"] == 0
    assert by_id[failing.id]["offspring_failure_streak"] == 2
    assert by_id[recovered.id]["failure_streak_component"] == pytest.approx(1.0)
    assert by_id[failing.id]["failure_streak_component"] == pytest.approx(0.5)
    assert by_id[recovered.id]["probability"] > by_id[failing.id]["probability"]


def test_expected_cost_factor_prefers_lower_hierarchical_offspring_cost():
    cheap = attach_card(make_node("import lightgbm", 0.5), family="lightgbm")
    expensive = attach_card(make_node("import xgboost", 0.5), family="xgboost")
    cheap_child = make_offspring_card(
        cheap,
        child_fitness=0.6,
        family="lightgbm",
        cost_seconds=10.0,
    )
    expensive_child = make_offspring_card(
        expensive,
        child_fitness=0.6,
        family="xgboost",
    )
    expensive_child["model_time_used"] = 20.0
    expensive_child["sandbox_time_used"] = 80.0

    utilities = experience.compute_parent_utilities(
        [cheap, expensive],
        lower_is_better=False,
        previous_cards=[
            cheap.experience_card,
            expensive.experience_card,
            cheap_child,
            expensive_child,
        ],
        weights=isolated_parent_weights("expected_cost"),
        offspring_history={
            "task_prior_strength": 0.0,
            "global_prior_strength": 0.0,
            "family_prior_strength": 0.0,
        },
        operator="improve",
    )

    by_id = {item["node_id"]: item for item in utilities}
    assert by_id[cheap.id]["offspring_expected_cost_seconds"] == pytest.approx(10.0)
    assert by_id[expensive.id]["offspring_expected_cost_seconds"] == pytest.approx(100.0)
    assert by_id[cheap.id]["expected_cost_component"] == pytest.approx(1.0)
    assert by_id[expensive.id]["expected_cost_component"] == pytest.approx(0.0)
    assert by_id[cheap.id]["utility"] > by_id[expensive.id]["utility"]


def test_zero_new_metadata_weights_preserve_existing_parent_utility():
    parents = [make_node("import lightgbm", 0.8), make_node("import xgboost", 0.7)]
    legacy_weights = {
        "score": 1.0,
        "delta": 0.4,
        "novelty": 0.25,
        "offspring_history": 0.4,
        "best_hit": 0.2,
    }
    legacy = experience.compute_parent_utilities(
        parents,
        lower_is_better=False,
        weights=legacy_weights,
    )
    explicit_zero = experience.compute_parent_utilities(
        parents,
        lower_is_better=False,
        weights={
            **legacy_weights,
            "required_gain": 0.0,
            "validity": 0.0,
            "lineage_trend": 0.0,
            "attempt_saturation": 0.0,
            "failure_streak": 0.0,
            "expected_cost": 0.0,
        },
    )

    assert [item["utility"] for item in explicit_zero] == pytest.approx(
        [item["utility"] for item in legacy]
    )
    assert [item["probability"] for item in explicit_zero] == pytest.approx(
        [item["probability"] for item in legacy]
    )


def test_operation_router_probability_mix_floor_and_ineligible_actions():
    mixed = experience.mix_operation_probabilities(
        current_policy={"improve": 0.5, "crossover": 0.5},
        router_probabilities={"improve": 1.0, "crossover": 0.0},
        eligible_operations=["improve", "crossover"],
        alpha=0.25,
        minimum_probability=0.15,
    )
    assert mixed == pytest.approx({"improve": 0.625, "crossover": 0.375})

    floored = experience.mix_operation_probabilities(
        current_policy={"improve": 0.0, "crossover": 1.0},
        router_probabilities={"improve": 0.0, "crossover": 1.0},
        eligible_operations=["improve", "crossover"],
        alpha=1.0,
        minimum_probability=0.15,
    )
    assert floored == pytest.approx({"improve": 0.15, "crossover": 0.85})

    improve_only = experience.mix_operation_probabilities(
        current_policy={"improve": 1.0, "crossover": 0.0},
        router_probabilities={"improve": 0.2, "crossover": 0.8},
        eligible_operations=["improve"],
        alpha=1.0,
        minimum_probability=0.15,
    )
    assert improve_only == {"improve": 1.0, "crossover": 0.0}


def test_operation_router_config_decouples_operation_and_action_control():
    shadow = experience.operation_router_config({"mode": "shadow"})
    assert shadow["operation_control_enabled"] is False
    assert shadow["action_control_enabled"] is False
    assert shadow["action_mix_alpha"] == pytest.approx(1.0)

    legacy_mixed = experience.operation_router_config({"mode": "mixed"})
    assert legacy_mixed["operation_control_enabled"] is True
    assert legacy_mixed["action_control_enabled"] is True
    assert legacy_mixed["action_mix_alpha"] == pytest.approx(1.0)

    action_only = experience.operation_router_config(
        {
            "mode": "shadow",
            "operation_control_enabled": False,
            "action_control_enabled": True,
            "action_mix_alpha": 0.25,
        }
    )
    assert action_only["operation_control_enabled"] is False
    assert action_only["action_control_enabled"] is True
    assert action_only["action_mix_alpha"] == pytest.approx(0.25)


def test_operation_router_exposes_independent_current_score_and_expected_gain_signals():
    high_score = attach_card(make_node("import lightgbm", 0.9), family="lightgbm")
    low_score = attach_card(make_node("import xgboost", 0.4), family="xgboost")
    previous_cards = [high_score.experience_card, low_score.experience_card]
    previous_cards.extend(
        make_offspring_card(
            low_score,
            child_fitness=1.0,
            operator="improve",
            family="xgboost",
        )
        for _ in range(4)
    )

    trace = experience.build_operation_router_trace(
        [high_score, low_score],
        lower_is_better=False,
        previous_cards=previous_cards,
        parent_selection_config={},
        router_config={
            "enabled": True,
            "mode": "shadow",
            "weights": {
                "expected_quality": 0.0,
                "current_score": 1.0,
                "expected_gain": 0.0,
                "validity": 0.0,
                "attempt_saturation": 0.0,
                "family_complementarity": 0.0,
                "recent_operator_outcome": 0.0,
                "expected_cost": 0.0,
            },
        },
        current_crossover_probability=0.0,
        base_operation="improve",
        random_value=0.0,
        crossover_eligible=False,
        temperature=1.0,
    )

    by_node = {
        action["node_ids"][0]: action
        for action in trace["actions"]["improve"]
    }
    high_action = by_node[high_score.id]
    low_action = by_node[low_score.id]
    assert high_action["current_score"] == pytest.approx(1.0)
    assert low_action["current_score"] == pytest.approx(0.0)
    assert low_action["expected_gain"] > high_action["expected_gain"]
    assert high_action["logit"] == pytest.approx(high_action["current_score"])
    assert low_action["logit"] == pytest.approx(low_action["current_score"])
    assert high_action["logit"] > low_action["logit"]

    config = experience.operation_router_config({})
    assert config["weights"]["current_score"] == pytest.approx(0.0)
    assert config["weights"]["expected_gain"] == pytest.approx(0.0)


def test_operation_control_switch_preserves_base_operation_when_disabled():
    nodes = [
        attach_card(make_node("import lightgbm", 0.8), family="lightgbm"),
        attach_card(make_node("import xgboost", 0.7), family="xgboost"),
    ]
    trace = experience.build_operation_router_trace(
        nodes,
        lower_is_better=False,
        previous_cards=[node.experience_card for node in nodes],
        parent_selection_config={},
        router_config={
            "enabled": True,
            "mode": "mixed",
            "operation_control_enabled": False,
            "action_control_enabled": True,
            "action_mix_alpha": 0.25,
        },
        current_crossover_probability=0.5,
        base_operation="improve",
        random_value=0.0,
        crossover_eligible=True,
        temperature=1.0,
    )

    assert trace["operation_control_enabled"] is False
    assert trace["action_control_enabled"] is True
    assert trace["action_mix_alpha"] == pytest.approx(0.25)
    assert trace["actually_executed"] == "improve"
    assert trace["final_probabilities"] == trace["current_policy"]


def test_operation_router_uses_top_k_mean_and_bounded_complementary_pairs():
    assert experience.family_complementarity("unknown", "xgboost") == pytest.approx(0.0)
    assert experience.family_complementarity(
        "lightgbm+ensemble",
        "lightgbm",
    ) == pytest.approx(0.5)

    families = ["lightgbm", "xgboost", "catboost"]
    nodes = [
        attach_card(
            make_node(f"import {families[index % len(families)]}", 0.5),
            family=families[index % len(families)],
        )
        for index in range(12)
    ]
    trace = experience.build_operation_router_trace(
        nodes,
        lower_is_better=False,
        previous_cards=[node.experience_card for node in nodes],
        parent_selection_config={
            "weights": {
                "score": 0.0,
                "delta": 0.0,
                "novelty": 0.0,
                "offspring_history": 1.0,
            }
        },
        router_config={
            "enabled": True,
            "mode": "shadow",
            "opportunity_top_k": 2,
            "weights": {
                "expected_quality": 1.0,
                "validity": 0.0,
                "attempt_saturation": 0.0,
                "family_complementarity": 1.0,
                "recent_operator_outcome": 0.0,
                "expected_cost": 0.0,
            },
        },
        current_crossover_probability=0.5,
        base_operation="improve",
        random_value=0.75,
        crossover_eligible=True,
        temperature=1.0,
    )

    improve_actions = trace["actions"]["improve"]
    crossover_actions = trace["actions"]["crossover"]
    pair_keys = {
        tuple(sorted(action["node_ids"]))
        for action in crossover_actions
    }
    assert len(improve_actions) == 12
    assert 0 < len(crossover_actions) <= 32
    assert len(pair_keys) == len(crossover_actions)
    assert all(action["anchor_rank"] < 8 for action in crossover_actions)
    assert all(action["partner_rank"] < 4 for action in crossover_actions)
    assert trace["router_scores"]["improve"] == pytest.approx(
        experience.top_k_mean(
            [action["logit"] for action in improve_actions],
            k=2,
        )
    )
    assert trace["router_scores"]["crossover"] == pytest.approx(
        experience.top_k_mean(
            [action["logit"] for action in crossover_actions],
            k=2,
        )
    )
    assert trace["recommended_operation"] == "crossover"
    assert trace["actually_executed"] == "improve"
    assert trace["final_probabilities"] == trace["current_policy"]


def test_operation_router_uses_recent_outcome_and_expected_cost():
    first = attach_card(make_node("import lightgbm", 0.5), family="lightgbm")
    second = attach_card(make_node("import xgboost", 0.5), family="xgboost")
    previous_cards = [first.experience_card, second.experience_card]
    for index in range(4):
        improve_card = make_offspring_card(
            first,
            child_fitness=1.0,
            operator="improve",
            family="lightgbm",
        )
        improve_card["model_plus_sandbox_time_used"] = 10.0 + index
        previous_cards.append(improve_card)

        crossover_card = make_offspring_card(
            second,
            child_fitness=None,
            operator="crossover",
            valid=False,
            family="xgboost",
        )
        crossover_card["model_plus_sandbox_time_used"] = 100.0 + index
        previous_cards.append(crossover_card)

    trace = experience.build_operation_router_trace(
        [first, second],
        lower_is_better=False,
        previous_cards=previous_cards,
        parent_selection_config={},
        router_config={
            "enabled": True,
            "mode": "shadow",
            "weights": {
                "expected_quality": 0.0,
                "validity": 0.0,
                "attempt_saturation": 0.0,
                "family_complementarity": 0.0,
                "recent_operator_outcome": 1.0,
                "expected_cost": 1.0,
            },
        },
        current_crossover_probability=0.5,
        base_operation="crossover",
        random_value=0.25,
        crossover_eligible=True,
        temperature=1.0,
    )

    recent = trace["task_operator_state"]
    assert recent["improve"]["recent_outcome"] > recent["crossover"]["recent_outcome"]
    assert recent["improve"]["expected_cost_seconds"] < recent["crossover"]["expected_cost_seconds"]
    assert recent["improve"]["normalized_expected_cost"] == pytest.approx(0.0)
    assert recent["crossover"]["normalized_expected_cost"] == pytest.approx(1.0)
    assert trace["router_scores"]["improve"] > trace["router_scores"]["crossover"]


def test_operation_router_outcome_is_attached_only_after_evaluation():
    parent = attach_card(make_node("import lightgbm", 0.0), family="lightgbm")
    anchor = attach_card(make_node("import xgboost", 0.5), family="xgboost")
    trace = experience.build_operation_router_trace(
        [parent, anchor],
        lower_is_better=False,
        previous_cards=[parent.experience_card, anchor.experience_card],
        parent_selection_config={},
        router_config={"enabled": True, "mode": "shadow"},
        current_crossover_probability=0.0,
        base_operation="improve",
        random_value=0.9,
        crossover_eligible=False,
        temperature=1.0,
    )
    assert "outcome" not in trace
    assert trace["eligible_operations"] == ["improve"]
    assert trace["final_probabilities"] == {"improve": 1.0, "crossover": 0.0}

    trace["selected_action"] = {
        "operation": "improve",
        "node_ids": [parent.id],
    }
    parent_trace = {
        "operator": "improve",
        "selected_node_ids": [parent.id],
        "candidates": trace["parent_candidates"]["improve"],
        "operation_router": trace,
    }
    card = {
        "fitness": 1.0,
        "status": "success",
        "status_code": 200,
        "is_buggy": False,
        "model_plus_sandbox_time_used": 14.0,
        "parent_selection_trace": parent_trace,
    }
    experience.attach_operation_router_outcome(card, lower_is_better=False)

    outcome = trace["outcome"]
    assert outcome["actual_child_valid"] is True
    assert outcome["actual_child_gain"] > 0.0
    assert outcome["actual_child_fitness"] == pytest.approx(1.0)
    assert outcome["actual_child_cost_seconds"] == pytest.approx(14.0)


def test_zero_offspring_weight_preserves_three_factor_utility():
    first = attach_card(make_node("import lightgbm", 0.8), family="lightgbm")
    second = attach_card(make_node("import xgboost", 0.6), family="xgboost")
    previous_cards = [
        first.experience_card,
        second.experience_card,
        make_offspring_card(first, child_fitness=0.0, family="lightgbm"),
    ]
    legacy_weights = {"score": 1.0, "delta": 0.4, "novelty": 0.25}

    legacy = experience.compute_parent_utilities(
        [first, second],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights=legacy_weights,
    )
    explicit_zero = experience.compute_parent_utilities(
        [first, second],
        lower_is_better=False,
        previous_cards=previous_cards,
        weights={**legacy_weights, "offspring_history": 0.0},
        operator="improve",
    )

    assert [item["utility"] for item in explicit_zero] == pytest.approx(
        [item["utility"] for item in legacy]
    )
    assert [item["probability"] for item in explicit_zero] == pytest.approx(
        [item["probability"] for item in legacy]
    )


def test_parent_utilities_use_self_validation_not_official_score():
    high_val_low_official = make_node("import lightgbm", 0.99)
    high_val_low_official.metric.info = {
        "score": 0.10,
        "raw_score": 0.10,
        "validation_score": 0.99,
        "status": "success",
        "status_code": 200,
    }
    low_val_high_official = make_node("import lightgbm", 0.84)
    low_val_high_official.metric.info = {
        "score": 0.98,
        "raw_score": 0.98,
        "validation_score": 0.84,
        "status": "success",
        "status_code": 200,
    }
    missing_official_high_val = make_node("import lightgbm", 0.95)
    missing_official_high_val.metric.info = {
        "score": None,
        "raw_score": None,
        "validation_score": 0.95,
        "status": "success",
        "status_code": 200,
    }

    utilities = experience.compute_parent_utilities(
        [high_val_low_official, low_val_high_official, missing_official_high_val],
        lower_is_better=False,
        previous_cards=[],
        weights={"score": 1.0, "delta": 0.0, "novelty": 0.0},
    )

    by_id = {item["node_id"]: item for item in utilities}
    assert by_id[high_val_low_official.id]["official_score"] == pytest.approx(0.10)
    assert by_id[low_val_high_official.id]["official_score"] == pytest.approx(0.98)
    assert by_id[missing_official_high_val.id]["official_score"] is None
    assert by_id[high_val_low_official.id]["score_source"] == "self_validation"
    assert by_id[high_val_low_official.id]["official_score_used"] is False
    assert by_id[missing_official_high_val.id]["official_score_missing"] is False
    assert by_id[high_val_low_official.id]["score_component"] == pytest.approx(1.0)
    assert by_id[missing_official_high_val.id]["score_component"] > by_id[low_val_high_official.id]["score_component"]
    assert by_id[high_val_low_official.id]["utility"] > by_id[low_val_high_official.id]["utility"]
    assert by_id[missing_official_high_val.id]["utility"] > by_id[low_val_high_official.id]["utility"]


def test_parent_utilities_can_switch_score_component_normalization():
    nodes = [
        make_node("import lightgbm", 0.900),
        make_node("import lightgbm", 0.805),
        make_node("import lightgbm", 0.804),
        make_node("import lightgbm", 0.803),
        make_node("import lightgbm", 0.802),
    ]

    minmax_utilities = experience.compute_parent_utilities(
        nodes,
        lower_is_better=False,
        previous_cards=[],
        weights={"score": 1.0, "delta": 0.0, "novelty": 0.0},
        component_normalization={"score": "minmax", "delta": "minmax"},
    )
    rank_utilities = experience.compute_parent_utilities(
        nodes,
        lower_is_better=False,
        previous_cards=[],
        weights={"score": 1.0, "delta": 0.0, "novelty": 0.0},
        component_normalization={"score": "rank", "delta": "minmax"},
    )
    hybrid_utilities = experience.compute_parent_utilities(
        nodes,
        lower_is_better=False,
        previous_cards=[],
        weights={"score": 1.0, "delta": 0.0, "novelty": 0.0},
        component_normalization={"score": "hybrid", "delta": "minmax", "hybrid_minmax_weight": 0.5},
    )

    minmax_by_id = {item["node_id"]: item for item in minmax_utilities}
    rank_by_id = {item["node_id"]: item for item in rank_utilities}
    hybrid_by_id = {item["node_id"]: item for item in hybrid_utilities}
    second_node = nodes[1]

    assert minmax_by_id[second_node.id]["score_component"] < 0.05
    assert rank_by_id[nodes[0].id]["score_component"] == pytest.approx(1.0)
    assert rank_by_id[second_node.id]["score_component"] == pytest.approx(0.75)
    assert rank_by_id[nodes[-1].id]["score_component"] == pytest.approx(0.0)
    expected_hybrid = 0.5 * minmax_by_id[second_node.id]["score_component"] + 0.5 * 0.75
    assert hybrid_by_id[second_node.id]["score_component"] == pytest.approx(expected_hybrid)


def test_parent_utilities_can_switch_delta_component_normalization():
    parent = make_node("import lightgbm", 0.50)
    large_delta = make_node("import lightgbm", 0.60, parents=[parent])
    mid_delta = make_node("import lightgbm", 0.52, parents=[parent])
    small_delta = make_node("import lightgbm", 0.518, parents=[parent])
    no_delta = make_node("import lightgbm", 0.50, parents=[parent])

    minmax_utilities = experience.compute_parent_utilities(
        [large_delta, mid_delta, small_delta, no_delta],
        lower_is_better=False,
        previous_cards=[],
        weights={"score": 0.0, "delta": 1.0, "novelty": 0.0},
        component_normalization={"score": "minmax", "delta": "minmax"},
    )
    rank_utilities = experience.compute_parent_utilities(
        [large_delta, mid_delta, small_delta, no_delta],
        lower_is_better=False,
        previous_cards=[],
        weights={"score": 0.0, "delta": 1.0, "novelty": 0.0},
        component_normalization={"score": "minmax", "delta": "rank"},
    )

    minmax_by_id = {item["node_id"]: item for item in minmax_utilities}
    rank_by_id = {item["node_id"]: item for item in rank_utilities}

    assert minmax_by_id[mid_delta.id]["delta_component"] == pytest.approx(0.2)
    assert rank_by_id[large_delta.id]["delta_component"] == pytest.approx(1.0)
    assert rank_by_id[mid_delta.id]["delta_component"] == pytest.approx(2 / 3)
    assert rank_by_id[small_delta.id]["delta_component"] == pytest.approx(1 / 3)
    assert rank_by_id[no_delta.id]["delta_component"] == pytest.approx(0.0)


def test_method_and_error_helpers_are_stable():
    code = "import xgboost as xgb\nfrom sklearn.ensemble import VotingClassifier\n"
    assert experience.extract_imports(code) == ["sklearn", "xgboost"]
    assert experience.detect_method_family(code, experience.extract_imports(code)) == "ensemble+xgboost"
    assert experience.detect_error_signature("timeout", None, "", "") == "timeout"
    assert experience.detect_error_signature("failed", 400, "ModuleNotFoundError: nope", "") == "import_error"
    assert experience.detect_error_signature("success", 200, "previous attempt timed out", "") is None


def test_board_repeated_errors_ignores_successful_polluted_cards():
    cards = [
        {
            "node_id": "success",
            "step_id": 0,
            "operator": "debug",
            "parents": [],
            "fitness": 0.90,
            "status": "success",
            "status_code": 200,
            "is_buggy": False,
            "method_family_auto": "lightgbm",
            "error_signature": "timeout",
            "delta_vs_parent": None,
        },
        {
            "node_id": "failed",
            "step_id": 1,
            "operator": "debug",
            "parents": [],
            "fitness": None,
            "status": "timeout",
            "status_code": 504,
            "is_buggy": True,
            "method_family_auto": "neural_net",
            "error_signature": "timeout",
            "delta_vs_parent": None,
        },
    ]

    board = experience.build_strategy_board(cards, lower_is_better=False)

    assert board["repeated_errors"] == {"timeout": 1}


def test_improve_experience_memory_includes_parent_card_and_board_stats():
    parent = make_node("import lightgbm", 0.78)
    attach_card(
        parent,
        fitness=0.78,
        delta=0.04,
        rich_summary={
            "method_overview": "LightGBM with target encoding and 5-fold validation.",
            "parent_comparison_experience": "Improved over the parent by adding safer categorical handling.",
        },
    )
    other = make_node("from catboost import CatBoostClassifier", 0.73)
    attach_card(other, fitness=0.73, family="catboost")
    journal = SimpleNamespace(nodes=[parent, other])

    memory = experience.build_operator_experience_memory(
        "improve",
        [parent],
        journal=journal,
        lower_is_better=False,
    )

    assert "Targeted Memory Context for IMPROVE" in memory
    assert f"parent_node_id: {parent.id}" in memory
    assert "score=0.78" in memory
    assert "delta_vs_parent=0.04" in memory
    assert "runtime_seconds=12" in memory
    assert "LightGBM with target encoding and 5-fold validation." in memory
    assert "parent_family_stats: count=1" in memory
    assert "current_best_family: lightgbm" in memory
    assert "underexplored_families: catboost, lightgbm" in memory


def test_crossover_experience_memory_includes_two_cards_and_complementarity():
    node_a = make_node("import lightgbm", 0.80)
    node_b = make_node("from catboost import CatBoostRegressor", 0.77)
    attach_card(
        node_a,
        fitness=0.80,
        family="lightgbm",
        rich_summary={
            "method_overview": "Strong LightGBM tabular baseline.",
            "parent_comparison_experience": "Stable validation score with fast runtime.",
        },
    )
    attach_card(
        node_b,
        fitness=0.77,
        family="catboost",
        rich_summary={
            "method_overview": "CatBoost handles categorical features directly.",
            "parent_comparison_experience": "Slightly weaker score but complementary method family.",
        },
    )
    journal = SimpleNamespace(nodes=[node_a, node_b])

    memory = experience.build_operator_experience_memory(
        "crossover",
        [node_a, node_b],
        journal=journal,
        lower_is_better=False,
    )

    assert "Targeted Memory Context for CROSSOVER" in memory
    assert f"parent_1_node_id: {node_a.id}" in memory
    assert f"parent_2_node_id: {node_b.id}" in memory
    assert "family_complementarity: different_method_families" in memory
    assert "combine lightgbm with catboost" in memory
    assert "Strong LightGBM tabular baseline." in memory
    assert "CatBoost handles categorical features directly." in memory


def test_debug_experience_memory_includes_current_error_and_repeated_errors():
    buggy = make_node("import missing_package", None, is_buggy=True)
    buggy.metric.info = {
        "status": "failed",
        "status_code": 400,
        "raw_run_log": "ModuleNotFoundError: No module named missing_package",
    }
    buggy.experience_card = {
        "node_id": buggy.id,
        "method_family_auto": "unknown",
        "fitness": None,
        "delta_vs_parent": None,
        "status": "failed",
        "is_buggy": True,
        "error_signature": "import_error",
        "sandbox_time_used": 5.0,
        "rich_summary": {
            "method_overview": "The current node imports a missing package before any training starts.",
            "parent_comparison_experience": "Compared with its parent, this attempt fails earlier due to an import error.",
        },
    }
    failed_before = make_node("import missing_package", None, is_buggy=True)
    failed_before.experience_card = {
        "node_id": failed_before.id,
        "method_family_auto": "unknown",
        "fitness": None,
        "status": "failed",
        "is_buggy": True,
        "error_signature": "import_error",
        "operator": "debug",
    }
    journal = SimpleNamespace(nodes=[failed_before])

    memory = experience.build_operator_experience_memory(
        "debug",
        [buggy],
        journal=journal,
        lower_is_better=False,
        current_node=buggy,
    )

    assert "Targeted Memory Context for DEBUG" in memory
    assert "current_error_signature: import_error" in memory
    assert f"current_buggy_node_id: {buggy.id}" in memory
    assert "The current node imports a missing package" in memory
    assert "repeated_errors: import_error=" in memory
    assert f"related_error_node: {failed_before.id}" in memory


def test_collect_operator_memory_nodes_uses_parent_ancestors_and_top_siblings():
    ancestor_1 = attach_card(make_node("import lightgbm", 0.60), fitness=0.60)
    ancestor_2 = attach_card(make_node("import lightgbm", 0.65, parents=[ancestor_1]), fitness=0.65, delta=0.05)
    ancestor_3 = attach_card(make_node("import lightgbm", 0.70, parents=[ancestor_2]), fitness=0.70, delta=0.05)
    parent = attach_card(make_node("import lightgbm", 0.74, parents=[ancestor_3]), fitness=0.74, delta=0.04)
    sibling_best = attach_card(make_node("import lightgbm", 0.73, parents=[ancestor_3]), fitness=0.73, delta=0.03)
    sibling_next = attach_card(make_node("from catboost import CatBoostClassifier", 0.72, parents=[ancestor_3]), fitness=0.72, delta=0.02, family="catboost")
    sibling_low = attach_card(make_node("import sklearn", 0.55, parents=[ancestor_3]), fitness=0.55, delta=-0.15, family="sklearn")
    cousin = attach_card(make_node("import xgboost", 0.90, parents=[ancestor_2]), fitness=0.90, delta=0.25, family="xgboost")
    journal = SimpleNamespace(
        nodes=[
            ancestor_1,
            ancestor_2,
            ancestor_3,
            parent,
            sibling_best,
            sibling_next,
            sibling_low,
            cousin,
        ]
    )

    sections = experience.collect_operator_memory_nodes(
        "improve",
        [parent],
        journal=journal,
        lower_is_better=False,
        sibling_k=2,
        ancestor_k=3,
    )

    assert [node.id for node in sections["primary"]] == [parent.id]
    assert [node.id for node in sections["vertical"]] == [ancestor_3.id, ancestor_2.id, ancestor_1.id]
    assert [node.id for node in sections["horizontal"]] == [sibling_best.id, sibling_next.id]
    assert cousin.id not in [node.id for node in sections["horizontal"]]


def test_prompt_memory_master_switch_disables_targeted_memory():
    assert experience.prompt_memory_enabled({"experience": {"enabled": False}}) is False
    assert experience.prompt_memory_enabled({"experience": {"enabled": True}}) is True
    assert (
        experience.prompt_memory_enabled(
            {
                "experience": {
                    "enabled": True,
                    "prompt_memory": {"enabled": False},
                }
            }
        )
        is False
    )
