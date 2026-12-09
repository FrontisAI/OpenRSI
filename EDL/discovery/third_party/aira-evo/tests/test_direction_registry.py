import pytest

from dojo.core.solvers.utils.journal import Journal, Node
from dojo.core.solvers.utils.metric import MetricValue, WorstMetricValue
from dojo.solvers.evo.direction_registry import (
    build_direction_registry,
    render_direction_registry,
    validate_cross_improve_proposals,
    validate_generated_code,
)


def make_node(
    node_id: str,
    code: str,
    score: float | None,
    *,
    is_buggy: bool = False,
    exec_time: float = 10.0,
) -> Node:
    metric = WorstMetricValue(maximize=True) if score is None else MetricValue(score, maximize=True)
    return Node(
        id=node_id,
        code=code,
        plan=f"plan-{node_id}",
        metric=metric,
        is_buggy=is_buggy,
        exec_time=exec_time,
    )


LIGHTGBM_CODE = """
import os
import pandas as pd
from lightgbm import LGBMClassifier
data_dir = os.environ["DATA_DIR"]
train = pd.read_csv(os.path.join(data_dir, "train.csv"))
model = LGBMClassifier(num_leaves=31)
submission = pd.DataFrame({"prediction": [0.5]})
submission.to_csv("submission.csv", index=False)
"""

CATBOOST_CODE = """
import os
import pandas as pd
from catboost import CatBoostClassifier
data_dir = os.environ["DATA_DIR"]
train = pd.read_csv(os.path.join(data_dir, "train.csv"))
model = CatBoostClassifier(iterations=100)
submission = pd.DataFrame({"prediction": [0.5]})
submission.to_csv("submission.csv", index=False)
"""


def test_registry_groups_macro_direction_and_ranks_valid_nodes():
    nodes = [
        make_node("lgb-low", LIGHTGBM_CODE, 0.71, exec_time=20),
        make_node(
            "lgb-best",
            LIGHTGBM_CODE.replace("31", "63")
            + "\nfrom sklearn.model_selection import StratifiedKFold\ncv = StratifiedKFold(5)\n",
            0.78,
            exec_time=30,
        ),
        make_node("lgb-bad", LIGHTGBM_CODE, None, is_buggy=True),
        make_node("cat", CATBOOST_CODE, 0.74),
    ]

    registry = build_direction_registry(nodes, lower_is_better=False)

    assert len(registry["directions"]) == 2
    lightgbm = next(direction for direction in registry["directions"] if direction["model_families"] == ["lightgbm"])
    assert lightgbm["attempt_count"] == 3
    assert lightgbm["valid_count"] == 2
    assert lightgbm["failed_count"] == 1
    assert lightgbm["valid_rate"] == pytest.approx(2 / 3)
    assert lightgbm["variant_count"] == 2
    assert lightgbm["best_node_id"] == "lgb-best"
    assert lightgbm["best_score"] == pytest.approx(0.78)
    assert registry["directions"][0]["best_node_id"] == "lgb-best"


def test_registry_respects_lower_is_better_and_renderer_keeps_every_header():
    registry = build_direction_registry(
        [
            make_node("lgb", LIGHTGBM_CODE, 0.4),
            make_node("cat", CATBOOST_CODE, 0.2),
        ],
        lower_is_better=True,
    )
    rendered = render_direction_registry(
        registry,
        max_chars=4000,
        max_code_chars_per_direction=80,
    )

    assert registry["directions"][0]["best_node_id"] == "cat"
    assert all(direction["direction_id"] in rendered for direction in registry["directions"])
    assert "absence means it was omitted" in rendered
    assert len(rendered) <= 4000
    with pytest.raises(ValueError, match="headers exceed"):
        render_direction_registry(registry, max_chars=20, max_code_chars_per_direction=0)


def proposal(**overrides):
    payload = {
        "action": "cross_improve",
        "parent_node_id": "lgb",
        "model_families": ["lightgbm"],
        "target_direction": "Improve regularization and add stable aggregate features.",
        "optimization_plan": "Preserve LightGBM and change only feature engineering with leakage-safe validation.",
        "changed_components": ["feature_engineering"],
        "expected_runtime_ratio": 1.1,
    }
    payload.update(overrides)
    return payload


def test_proposal_verifier_rejects_fake_draft_and_accepts_true_new_direction():
    registry = build_direction_registry(
        [make_node("lgb", LIGHTGBM_CODE, 0.75), make_node("cat", CATBOOST_CODE, 0.70)],
        lower_is_better=False,
    )
    with pytest.raises(ValueError, match="already covered.*cross_improve"):
        validate_cross_improve_proposals(
            [
                proposal(
                    action="draft_new_direction",
                    parent_node_id=None,
                    model_families=["lightgbm"],
                )
            ],
            registry,
            expected_count=1,
        )

    validated = validate_cross_improve_proposals(
        [
            proposal(
                action="draft_new_direction",
                parent_node_id=None,
                model_families=["xgboost"],
                target_direction="Try an unexplored XGBoost family.",
            )
        ],
        registry,
        expected_count=1,
    )
    assert validated[0]["action"] == "draft_new_direction"


def test_proposal_verifier_enforces_parent_family_rank_and_bounded_change():
    registry = build_direction_registry(
        [make_node("lgb", LIGHTGBM_CODE, 0.75), make_node("cat", CATBOOST_CODE, 0.70)],
        lower_is_better=False,
    )

    assert (
        validate_cross_improve_proposals([proposal()], registry, expected_count=1, top_parent_directions=1)[0][
            "parent_node_id"
        ]
        == "lgb"
    )
    with pytest.raises(ValueError, match="must exactly match parent"):
        validate_cross_improve_proposals([proposal(model_families=["catboost"])], registry, expected_count=1)
    with pytest.raises(ValueError, match="top 1 directions"):
        validate_cross_improve_proposals(
            [proposal(parent_node_id="cat", model_families=["catboost"])],
            registry,
            expected_count=1,
            top_parent_directions=1,
        )
    with pytest.raises(ValueError, match="model families"):
        validate_cross_improve_proposals([proposal(model_families=["tfidf"])], registry, expected_count=1)
    with pytest.raises(ValueError, match="unavailable"):
        validate_cross_improve_proposals([proposal(model_families=["tabnet"])], registry, expected_count=1)
    with pytest.raises(ValueError, match="unsupported model family"):
        validate_cross_improve_proposals([proposal(model_families=["mystery_network"])], registry, expected_count=1)
    with pytest.raises(ValueError, match="concrete model family"):
        validate_cross_improve_proposals(
            [
                proposal(
                    action="draft_new_direction",
                    parent_node_id=None,
                    model_families=["generic"],
                )
            ],
            registry,
            expected_count=1,
        )
    with pytest.raises(ValueError, match="at most 1"):
        validate_cross_improve_proposals(
            [proposal(changed_components=["model", "features"])], registry, expected_count=1
        )
    with pytest.raises(ValueError, match="runtime ratio"):
        validate_cross_improve_proposals([proposal(expected_runtime_ratio=2.0)], registry, expected_count=1)
    with pytest.raises(ValueError, match="remaining search time"):
        validate_cross_improve_proposals(
            [proposal(expected_runtime_ratio=1.1)],
            registry,
            expected_count=1,
            remaining_time_seconds=5,
        )

    registry_with_weaker_node = build_direction_registry(
        [
            make_node("lgb", LIGHTGBM_CODE, 0.75),
            make_node("lgb-weaker", LIGHTGBM_CODE.replace("31", "15"), 0.72),
        ],
        lower_is_better=False,
    )
    with pytest.raises(ValueError, match="best representative"):
        validate_cross_improve_proposals(
            [proposal(parent_node_id="lgb-weaker")],
            registry_with_weaker_node,
            expected_count=1,
        )


def test_generated_code_preflight_checks_family_contract_and_execution_envelope():
    valid = proposal()
    assert validate_generated_code(LIGHTGBM_CODE, valid)["core_models"] == ["lightgbm"]

    with pytest.raises(ValueError, match="Python syntax"):
        validate_generated_code("def broken(:", valid)
    with pytest.raises(ValueError, match="DATA_DIR"):
        validate_generated_code(LIGHTGBM_CODE.replace('os.environ["DATA_DIR"]', '"/tmp/data"'), valid)
    with pytest.raises(ValueError, match="submission.csv"):
        validate_generated_code(LIGHTGBM_CODE.replace('"submission.csv"', '"pred.csv"'), valid)
    with pytest.raises(ValueError, match="family drift"):
        validate_generated_code(CATBOOST_CODE, valid)
    with pytest.raises(ValueError, match="forbidden code pattern"):
        validate_generated_code(
            LIGHTGBM_CODE + "\nforbidden_exact_model()", valid, forbidden_code_patterns=["forbidden_exact_model"]
        )
    with pytest.raises(ValueError, match="compute envelope"):
        validate_generated_code(
            LIGHTGBM_CODE + "\nN_SPLITS = 10\nEPOCHS = 30\n",
            valid,
            max_static_compute_units=100,
        )
    with pytest.raises(ValueError, match="unavailable pretrained model"):
        validate_generated_code(
            LIGHTGBM_CODE + '\nimport timm\nimage_model = timm.create_model("efficientnetv2_s", pretrained=True)\n',
            {**valid, "model_families": ["efficientnet", "lightgbm"]},
            unavailable_pretrained_models=["efficientnetv2_s"],
        )


def test_node_checkpoint_preserves_direction_proposal():
    node = make_node("lgb", LIGHTGBM_CODE, 0.7)
    node.direction_proposal = proposal()
    journal = Journal()
    journal.append(node)

    restored = Journal.from_export_data({"nodes": journal.node_list()})

    assert restored.nodes[0].direction_proposal == proposal()
