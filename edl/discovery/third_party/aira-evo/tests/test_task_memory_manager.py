import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "dojo"
    / "solvers"
    / "evo"
    / "task_memory_manager.py"
)
spec = importlib.util.spec_from_file_location("task_memory_manager_under_test", MODULE_PATH)
task_memory = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(task_memory)


def make_node(
    node_id,
    code,
    fitness,
    *,
    operator="draft",
    parents=None,
    status="success",
    is_buggy=False,
    delta=None,
    error_signature=None,
    analysis="",
    step=0,
):
    parents = list(parents or [])
    node = SimpleNamespace(
        id=node_id,
        code=code,
        plan=f"plan for {node_id}",
        analysis=analysis,
        parents=parents,
        operators_used=[operator],
        is_buggy=is_buggy,
        term_out=analysis,
        metric=SimpleNamespace(value=fitness, info={"status": status}),
        step=step,
    )
    node.experience_card = {
        "schema_version": 1,
        "node_id": node_id,
        "step_id": step,
        "operator": operator,
        "parent_node_ids": [parent.id for parent in parents],
        "parents": [parent.step for parent in parents],
        "fitness": fitness,
        "status": status,
        "status_code": 200 if status == "success" else 400,
        "is_buggy": is_buggy,
        "delta_vs_parent": delta,
        "error_signature": error_signature,
        "sandbox_time_used": 10.0,
        "analysis": analysis,
        "plan": node.plan,
    }
    return node


def manager_config(*, max_chars=8000, saturation_attempts=3):
    return {
        "experience": {
            "enabled": True,
            "prompt_memory": {
                "enabled": True,
                "backend": "node_card_v1",
                "node_card_v1": {
                    "view": {
                        "max_chars": max_chars,
                        "global_max_chars": max_chars,
                        "local_max_chars": max_chars,
                        "max_clusters": 8,
                        "max_interventions": 6,
                        "saturation_attempts": saturation_attempts,
                    },
                },
            },
        }
    }


def test_manager_switch_requires_all_three_parent_switches():
    assert task_memory.task_memory_manager_enabled(manager_config()) is True
    assert task_memory.task_memory_manager_enabled({}) is False
    assert (
        task_memory.task_memory_manager_enabled(
            {
                "experience": {
                    "enabled": True,
                    "prompt_memory": {
                        "enabled": False,
                        "backend": "node_card_v1",
                    },
                }
            }
        )
        is False
    )


def test_deterministic_cluster_ids_do_not_depend_on_node_order():
    draft = make_node(
        "draft-lgb",
        "import lightgbm as lgb\nmodel = lgb.LGBMClassifier()",
        0.70,
        step=1,
    )
    improved = make_node(
        "improve-lgb",
        "import lightgbm as lgb\nmodel = lgb.LGBMClassifier(num_leaves=63)",
        0.74,
        operator="improve",
        parents=[draft],
        delta=0.04,
        step=2,
    )
    catboost = make_node(
        "draft-cat",
        "from catboost import CatBoostClassifier\nmodel = CatBoostClassifier()",
        0.72,
        step=3,
    )

    forward = task_memory.build_task_method_index(
        [draft, improved, catboost], lower_is_better=False
    )
    reverse = task_memory.build_task_method_index(
        [catboost, improved, draft], lower_is_better=False
    )

    assert forward["node_to_cluster"] == reverse["node_to_cluster"]
    assert forward["node_to_cluster"][draft.id] == forward["node_to_cluster"][improved.id]
    assert forward["node_to_cluster"][draft.id] != forward["node_to_cluster"][catboost.id]
    assert sorted(cluster["cluster_id"] for cluster in forward["clusters"]) == sorted(
        cluster["cluster_id"] for cluster in reverse["clusters"]
    )


def test_routine_debug_inherits_parent_cluster_even_when_fix_adds_fallback_model():
    parent = make_node(
        "failed-lgb",
        "import lightgbm as lgb\nmodel = lgb.LGBMClassifier()",
        None,
        status="failed",
        is_buggy=True,
        error_signature="column_mismatch",
        step=1,
    )
    fixed = make_node(
        "fixed-lgb",
        "import lightgbm as lgb\nfrom sklearn.ensemble import RandomForestClassifier\nmodel = lgb.LGBMClassifier()",
        0.68,
        operator="debug",
        parents=[parent],
        delta=None,
        step=2,
    )

    index = task_memory.build_task_method_index(
        [parent, fixed], lower_is_better=False
    )

    assert index["node_to_cluster"][parent.id] == index["node_to_cluster"][fixed.id]
    fixed_card = fixed.experience_card["memory_v1"]
    assert fixed_card["cluster_inheritance"] == "routine_debug_parent"


def test_debug_material_model_replacement_uses_child_cluster():
    parent = make_node(
        "failed-nfnet",
        "from timm import create_model\nmodel = create_model('nfnet_f0')",
        None,
        status="failed",
        is_buggy=True,
        error_signature="shape_mismatch",
        step=1,
    )
    switched = make_node(
        "fixed-efficientnet",
        "from timm import create_model\nmodel = create_model('efficientnet_b0')",
        0.68,
        operator="debug",
        parents=[parent],
        step=2,
    )

    index = task_memory.build_task_method_index(
        [parent, switched], lower_is_better=False
    )

    assert index["node_to_cluster"][parent.id] != index["node_to_cluster"][switched.id]
    assert (
        switched.experience_card["memory_v1"]["cluster_inheritance"]
        == "debug_material_recipe_switch"
    )


def test_synthetic_root_is_excluded_from_task_memory_index_and_first_draft_observe():
    root = SimpleNamespace(
        id="synthetic-root",
        code="",
        plan="",
        analysis="",
        parents=[],
        operators_used=[],
        is_buggy=False,
        step=0,
    )
    draft = make_node(
        "first-draft",
        "import lightgbm",
        0.70,
        parents=[root],
        step=1,
    )

    index = task_memory.build_task_method_index(
        [root, draft], lower_is_better=False
    )
    assert set(index["node_to_cluster"]) == {draft.id}

    calls = []

    def extract(observation):
        calls.append(observation["node_id"])
        return {
            "cards": [
                {
                    "node_id": draft.id,
                    "method_summary": "LightGBM baseline.",
                    "strategy_tags": ["lightgbm"],
                    "change_type": "initial",
                    "changed_components": [],
                    "change_summary": "Initial draft.",
                    "lesson_disposition": "test",
                    "outcome_lesson": "Use as baseline evidence.",
                    "evidence_node_ids": [draft.id],
                }
            ]
        }, {}

    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    assert (
        manager.render(
            operator="draft",
            parent_nodes=[],
            journal=SimpleNamespace(nodes=[root]),
        )
        == ""
    )
    manager.observe(card=draft.experience_card, node=draft)

    assert calls == []
    manager.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[root, draft]),
    )
    assert calls == [draft.id]
    assert not hasattr(root, "experience_card")


def test_selected_parent_state_deprioritizes_saturated_current_best():
    parent = make_node("best", "import lightgbm", 0.90, step=1)
    children = [
        make_node(
            f"child-{index}",
            "import lightgbm",
            score,
            operator="improve",
            parents=[parent],
            delta=score - 0.90,
            step=index + 2,
        )
        for index, score in enumerate([0.88, 0.89, 0.87])
    ]

    state = task_memory.build_selected_parent_state(
        parent,
        [parent, *children],
        lower_is_better=False,
        saturation_attempts=3,
        recent_window=3,
    )

    assert state["current_best"] is True
    assert state["offspring_attempts"] == 3
    assert state["offspring_valid_count"] == 3
    assert state["offspring_best_hit_count"] == 0
    assert state["offspring_parent_gain_count"] == 0
    assert state["saturated"] is True
    assert state["recommended_action"] == "deprioritize"


def test_selected_parent_state_repairs_invalid_parent_before_improving():
    parent = make_node(
        "buggy",
        "import lightgbm",
        None,
        status="failed",
        is_buggy=True,
        error_signature="import_error",
    )

    state = task_memory.build_selected_parent_state(
        parent,
        [parent],
        lower_is_better=False,
    )

    assert state["recommended_action"] == "repair"


def test_improve_parent_state_excludes_other_operation_offspring():
    parent = make_node("best", "import lightgbm", 0.90, step=1)
    improve_children = [
        make_node(
            f"improve-{index}",
            "import lightgbm",
            score,
            operator="improve",
            parents=[parent],
            delta=score - 0.90,
            step=index + 2,
        )
        for index, score in enumerate([0.88, 0.89, 0.87])
    ]
    crossover = make_node(
        "crossover-win",
        "from catboost import CatBoostClassifier",
        0.95,
        operator="crossover",
        parents=[parent],
        delta=0.05,
        step=8,
    )
    crossover.experience_card["current_best"] = True

    state = task_memory.build_selected_parent_state(
        parent,
        [parent, *improve_children, crossover],
        lower_is_better=False,
        child_operator="improve",
        saturation_attempts=3,
    )

    assert state["offspring_attempts"] == 3
    assert state["offspring_best_hit_count"] == 0
    assert state["offspring_parent_gain_count"] == 0
    assert state["recommended_action"] == "deprioritize"


def test_semantic_batch_rejects_missing_nodes_and_illegal_evidence():
    parent = make_node("parent", "import lightgbm", 0.70)
    child = make_node(
        "child",
        "import lightgbm",
        0.72,
        operator="improve",
        parents=[parent],
        delta=0.02,
    )

    with pytest.raises(ValueError, match="exactly one semantic card"):
        task_memory.validate_semantic_batch(
            {"cards": []},
            [child],
        )

    payload = {
        "cards": [
            {
                "node_id": child.id,
                "method_summary": "LightGBM baseline.",
                "strategy_tags": ["lightgbm"],
                "change_type": "same_recipe_refinement",
                "changed_components": ["hyperparameters"],
                "change_summary": "Changed num_leaves.",
                "lesson_disposition": "keep",
                "outcome_lesson": "The change improved validation.",
                "evidence_node_ids": ["unrelated-node"],
            }
        ]
    }
    with pytest.raises(ValueError, match="illegal evidence"):
        task_memory.validate_semantic_batch(payload, [child])


def test_semantic_guard_rejects_failed_keep_empty_evidence_and_ungrounded_tags():
    failed = make_node(
        "failed",
        "import lightgbm",
        None,
        status="failed",
        is_buggy=True,
    )
    semantic = {
        "node_id": failed.id,
        "method_summary": "LightGBM baseline.",
        "strategy_tags": ["quantum_gnn"],
        "change_type": "initial",
        "changed_components": [],
        "change_summary": "Initial draft.",
        "lesson_disposition": "keep",
        "outcome_lesson": "Keep the failed method.",
        "evidence_node_ids": [],
    }

    with pytest.raises(ValueError, match="evidence_node_ids"):
        task_memory.validate_semantic_batch({"cards": [semantic]}, [failed])

    semantic["evidence_node_ids"] = [failed.id]
    with pytest.raises(ValueError, match="failed node"):
        task_memory.validate_semantic_batch({"cards": [semantic]}, [failed])

    semantic["lesson_disposition"] = "avoid"
    with pytest.raises(ValueError, match="unsupported|not grounded"):
        task_memory.validate_semantic_batch({"cards": [semantic]}, [failed])

    semantic["strategy_tags"] = ["lightgbm"]
    semantic["method_summary"] = "Quantum graph neural network."
    with pytest.raises(ValueError, match="method summary"):
        task_memory.validate_semantic_batch({"cards": [semantic]}, [failed])


def test_semantic_cache_lives_on_canonical_card_and_requires_matching_fingerprint():
    node = make_node("node-a", "import lightgbm", 0.70)
    fingerprint = task_memory.semantic_input_fingerprint(node)
    node.experience_card["memory_v1"] = {
        "schema_version": task_memory.TASK_MEMORY_SCHEMA_VERSION,
        "prompt_version": task_memory.TASK_MEMORY_PROMPT_VERSION,
        "input_fingerprint": fingerprint,
        "semantic": {"method_summary": "LightGBM baseline."},
        "audit": {"valid": True},
    }

    assert task_memory.semantic_card_is_current(node) is True
    node.code = "from catboost import CatBoostClassifier"
    assert task_memory.semantic_card_is_current(node) is False


def test_improve_view_has_global_and_parent_sections_with_hard_budget():
    parent = make_node("parent", "import lightgbm", 0.90, step=1)
    children = [
        make_node(
            f"child-{index}",
            "import lightgbm",
            0.89 - index * 0.01,
            operator="improve",
            parents=[parent],
            delta=-0.01 - index * 0.01,
            analysis="A detailed intervention outcome " * 10,
            step=index + 2,
        )
        for index in range(5)
    ]
    other = make_node(
        "catboost",
        "from catboost import CatBoostClassifier",
        0.85,
        analysis="A distinct categorical strategy " * 10,
        step=10,
    )
    journal = SimpleNamespace(nodes=[parent, *children, other])

    memory = task_memory.build_task_memory_view(
        "improve",
        [parent],
        journal=journal,
        lower_is_better=False,
        config=manager_config(max_chars=1200),
    )

    assert len(memory) <= 1200
    assert "Task-global method index" in memory
    assert "Selected parent opportunity" in memory
    assert "parent" in memory
    assert "recommended_action=deprioritize" in memory


def test_debug_view_uses_successful_repair_transition_for_same_error():
    failed = make_node(
        "old-failure",
        "import lightgbm",
        None,
        status="failed",
        is_buggy=True,
        error_signature="column_mismatch",
        analysis="Train and test columns differ.",
        step=1,
    )
    repaired = make_node(
        "old-repair",
        "import lightgbm",
        0.70,
        operator="debug",
        parents=[failed],
        analysis="Aligned columns before prediction.",
        step=2,
    )
    current = make_node(
        "current-failure",
        "import lightgbm",
        None,
        status="failed",
        is_buggy=True,
        error_signature="column_mismatch",
        analysis="Prediction columns differ.",
        step=3,
    )
    journal = SimpleNamespace(nodes=[failed, repaired, current])

    memory = task_memory.build_task_memory_view(
        "debug",
        [current],
        journal=journal,
        current_node=current,
        lower_is_better=False,
        config=manager_config(),
    )

    assert "Successful same-error repairs" in memory
    assert "old-failure -> old-repair" in memory
    assert "Aligned columns before prediction" in memory


def test_debug_view_does_not_treat_unknown_errors_as_same_error_history():
    failed = make_node(
        "old-unknown",
        "import lightgbm",
        None,
        status="failed",
        is_buggy=True,
        error_signature=None,
        step=1,
    )
    repaired = make_node(
        "old-repair",
        "import lightgbm",
        0.70,
        operator="debug",
        parents=[failed],
        step=2,
    )
    current = make_node(
        "current-unknown",
        "from catboost import CatBoostClassifier",
        None,
        status="failed",
        is_buggy=True,
        error_signature=None,
        step=3,
    )
    journal = SimpleNamespace(nodes=[failed, repaired, current])

    memory = task_memory.build_task_memory_view(
        "debug",
        [current],
        journal=journal,
        current_node=current,
        lower_is_better=False,
        config=manager_config(),
    )

    assert "old-unknown -> old-repair" not in memory
    assert "error signature unavailable" in memory


def test_debug_view_reports_depth_and_last_known_good_ancestor():
    base = make_node("base", "import lightgbm", 0.70, step=1)
    first_debug = make_node(
        "debug-1",
        "import lightgbm",
        None,
        operator="debug",
        parents=[base],
        status="failed",
        is_buggy=True,
        error_signature="shape_mismatch",
        step=2,
    )
    second_debug = make_node(
        "debug-2",
        "import lightgbm",
        None,
        operator="debug",
        parents=[first_debug],
        status="failed",
        is_buggy=True,
        error_signature="shape_mismatch",
        step=3,
    )

    memory = task_memory.build_task_memory_view(
        "debug",
        [second_debug],
        journal=SimpleNamespace(nodes=[base, first_debug, second_debug]),
        current_node=second_debug,
        lower_is_better=False,
        config=manager_config(),
    )

    assert "debug_depth=2" in memory
    assert "last_known_good=base" in memory


def test_manager_observes_each_fingerprint_once_and_writes_same_card():
    calls = []

    def extract(observation):
        calls.append(observation)
        node_id = observation["node_id"]
        return (
            {
                "cards": [
                    {
                        "node_id": node_id,
                        "method_summary": "LightGBM with bounded tree depth.",
                        "strategy_tags": ["lightgbm"],
                        "change_type": "initial",
                        "changed_components": [],
                        "change_summary": "Initial draft.",
                        "lesson_disposition": "test",
                        "outcome_lesson": "Keep as a deterministic baseline.",
                        "evidence_node_ids": [node_id],
                    }
                ]
            },
            {"usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130}},
        )

    node = make_node("node-a", "import lightgbm", 0.70)
    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="Binary classification",
        lower_is_better=False,
        extract_fn=extract,
    )

    observed = manager.observe(card=node.experience_card, node=node)
    manager.observe(card=node.experience_card, node=node)

    assert observed is node.experience_card
    assert calls == []
    manager.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )
    assert len(calls) == 1
    assert observed["memory_v1"]["semantic"]["method_summary"].startswith("LightGBM")
    assert observed["memory_v1"]["audit"]["valid"] is True
    assert "task_description" not in observed["memory_v1"]
    assert observed["memory_v1"]["task_context_hash"]
    assert manager.audit_state()["semantic_calls"] == 1
    assert manager.audit_state()["total_tokens"] == 130

    manager.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )
    assert len(calls) == 1

    node.code = "import lightgbm\n# materially changed source"
    manager.observe(card=node.experience_card, node=node)
    manager.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )
    assert len(calls) == 2


def test_manager_records_invalid_semantic_result_without_legacy_fallback():
    def invalid_extract(observation):
        return {"cards": []}, {"usage": {"total_tokens": 25}}

    node = make_node("node-a", "import lightgbm", 0.70)
    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="Binary classification",
        lower_is_better=False,
        extract_fn=invalid_extract,
    )

    manager.observe(card=node.experience_card, node=node)
    manager.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )

    memory = node.experience_card["memory_v1"]
    assert memory["audit"]["valid"] is False
    assert memory["audit"]["status"] == "invalid_semantic_response"
    assert "semantic" not in memory
    assert manager.audit_state()["invalid_semantic_cards"] == 1


def test_semantic_payload_parser_accepts_only_complete_json_or_single_json_fence():
    payload = {"cards": [{"node_id": "n1"}]}

    assert task_memory._parse_semantic_payload(payload) is payload
    assert task_memory._parse_semantic_payload(json.dumps(payload)) == payload
    assert (
        task_memory._parse_semantic_payload(
            f"```json\n{json.dumps(payload)}\n```"
        )
        == payload
    )
    assert (
        task_memory._parse_semantic_payload(f"```\n{json.dumps(payload)}\n```")
        == payload
    )


@pytest.mark.parametrize(
    "response",
    [
        'prefix {"cards": []}',
        '```javascript\n{"cards": []}\n```',
        '```json\n{"cards": []}\n``` trailing',
        '```json\n{"cards": []}\n```\n```json\n{"cards": []}\n```',
        '{"cards": []} trailing',
        '{"cards": []}{"cards": []}',
        '[{"cards": []}]',
        '<think>done</think>{"cards": []}',
        '{"cards": [],}',
        '{"cards": [], "score": NaN}',
        '{"cards": [], "cards": []}',
    ],
)
def test_semantic_payload_parser_rejects_ambiguous_or_non_object_text(response):
    with pytest.raises(ValueError):
        task_memory._parse_semantic_payload(response)


def test_semantic_envelope_normalization_is_bounded_and_conservative():
    node = make_node("node-a", "import lightgbm", 0.70)
    payload = {
        "cards": [
            {
                "node_id": node.id,
                "method_summary": "LightGBM " + "bounded description " * 50,
                "strategy_tags": ["lightgbm"],
                "change_type": "initial",
                "changed_components": [],
                "change_summary": "",
                "lesson_disposition": "test",
                "outcome_lesson": "Supported lesson " * 40,
                "evidence_node_ids": [node.id],
            }
        ]
    }

    normalized, actions = task_memory._normalize_semantic_envelope(
        payload,
        [node],
    )
    semantic = normalized["cards"][0]

    assert len(semantic["method_summary"]) <= 600
    assert len(semantic["outcome_lesson"]) <= 400
    assert semantic["change_type"] == "initial"
    assert semantic["change_summary"] == (
        "Initial implementation; no parent-relative change."
    )
    assert set(actions[node.id]) == {
        "method_summary_truncated",
        "outcome_lesson_truncated",
        "draft_change_summary_defaulted",
    }
    assert task_memory.validate_semantic_batch(normalized, [node])[node.id]


def test_semantic_envelope_downgrades_material_debug_claim_to_unknown():
    parent = make_node(
        "parent-ensemble",
        (
            "import lightgbm\n"
            "from transformers import AutoModel\n"
            "tree = lightgbm.LGBMClassifier()\n"
            "text_model = AutoModel.from_pretrained('bert-base-uncased')"
        ),
        None,
        status="failed",
        is_buggy=True,
        step=1,
    )
    child = make_node(
        "debug-tree-only",
        "import lightgbm\nmodel = lightgbm.LGBMClassifier()",
        0.70,
        operator="debug",
        parents=[parent],
        step=2,
    )
    payload = {
        "cards": [
            {
                "node_id": child.id,
                "method_summary": "LightGBM classifier after removing the text model.",
                "strategy_tags": ["lightgbm", "tabular"],
                "change_type": "routine_debug_fix",
                "changed_components": ["model"],
                "change_summary": "Removed the parent transformer and retained LightGBM.",
                "lesson_disposition": "fix",
                "outcome_lesson": "The reduced LightGBM pipeline executed successfully.",
                "evidence_node_ids": [child.id, parent.id],
            }
        ]
    }

    normalized, actions = task_memory._normalize_semantic_envelope(
        payload,
        [child],
    )

    assert normalized["cards"][0]["change_type"] == "unknown"
    assert actions == {child.id: ["change_type_downgraded_to_unknown"]}
    assert task_memory.validate_semantic_batch(normalized, [child])[child.id]


def test_semantic_envelope_normalization_does_not_repair_substantive_errors():
    parent = make_node("parent", "import lightgbm", 0.70, step=1)
    child = make_node(
        "child",
        "import lightgbm",
        None,
        operator="improve",
        parents=[parent],
        status="failed",
        is_buggy=True,
        step=2,
    )
    payload = {
        "cards": [
            {
                "node_id": child.id,
                "method_summary": "LightGBM failed attempt.",
                "strategy_tags": ["invented_tag"],
                "change_type": "same_recipe_refinement",
                "changed_components": [],
                "change_summary": "",
                "lesson_disposition": "keep",
                "outcome_lesson": "Keep the failed attempt.",
                "evidence_node_ids": ["illegal-node"],
            }
        ]
    }

    normalized, actions = task_memory._normalize_semantic_envelope(
        payload,
        [child],
    )

    assert normalized["cards"][0] == payload["cards"][0]
    assert actions == {}
    with pytest.raises(ValueError):
        task_memory.validate_semantic_batch(normalized, [child])


def test_semantic_envelope_defaults_only_failed_initial_draft_outcome():
    failed_draft = make_node(
        "failed-draft",
        "import lightgbm",
        None,
        status="unknown",
        is_buggy=False,
    )
    payload = {
        "cards": [
            {
                "node_id": failed_draft.id,
                "method_summary": "LightGBM baseline.",
                "strategy_tags": ["lightgbm"],
                "change_type": "initial",
                "changed_components": [],
                "change_summary": "",
                "lesson_disposition": "none",
                "outcome_lesson": "",
                "evidence_node_ids": [failed_draft.id],
            }
        ]
    }

    normalized, actions = task_memory._normalize_semantic_envelope(
        payload,
        [failed_draft],
    )

    semantic = normalized["cards"][0]
    assert semantic["change_summary"] == (
        "Initial implementation; no parent-relative change."
    )
    assert semantic["outcome_lesson"] == (
        "Execution produced no valid score; no model-quality conclusion is supported."
    )
    assert actions == {
        failed_draft.id: [
            "draft_change_summary_defaulted",
            "failed_draft_outcome_lesson_defaulted",
        ]
    }
    assert task_memory.validate_semantic_batch(normalized, [failed_draft])[
        failed_draft.id
    ]


@pytest.mark.parametrize(
    ("operator", "fitness", "lesson_disposition"),
    [
        ("draft", 0.70, "test"),
        ("improve", None, "none"),
        ("debug", None, "none"),
        ("crossover", None, "none"),
    ],
)
def test_semantic_envelope_does_not_default_empty_outcome_outside_failed_draft(
    operator,
    fitness,
    lesson_disposition,
):
    parent = make_node("parent-outcome", "import lightgbm", 0.70, step=1)
    parents = [] if operator == "draft" else [parent]
    node = make_node(
        f"{operator}-empty-outcome",
        "import lightgbm",
        fitness,
        operator=operator,
        parents=parents,
        status="success" if fitness is not None else "failed",
        is_buggy=fitness is None,
        step=2,
    )
    allowed_change = {
        "draft": "initial",
        "improve": "same_recipe_refinement",
        "debug": "routine_debug_fix",
        "crossover": "crossover_combine",
    }[operator]
    payload = {
        "cards": [
            {
                "node_id": node.id,
                "method_summary": "LightGBM baseline.",
                "strategy_tags": ["lightgbm"],
                "change_type": allowed_change,
                "changed_components": [],
                "change_summary": "No material recipe change.",
                "lesson_disposition": lesson_disposition,
                "outcome_lesson": "",
                "evidence_node_ids": [node.id, *[item.id for item in parents]],
            }
        ]
    }

    normalized, actions = task_memory._normalize_semantic_envelope(payload, [node])

    assert normalized == payload
    assert actions == {}
    with pytest.raises(ValueError, match="missing required text"):
        task_memory.validate_semantic_batch(normalized, [node])


def test_semantic_envelope_checks_full_narrative_before_truncating_it():
    node = make_node("node-grounding", "import lightgbm", 0.70)
    payload = {
        "cards": [
            {
                "node_id": node.id,
                "method_summary": (
                    "LightGBM validated tabular pipeline "
                    + "with bounded evidence " * 40
                    + "Also uses an XGBoost classifier."
                ),
                "strategy_tags": ["lightgbm"],
                "change_type": "initial",
                "changed_components": [],
                "change_summary": "Initial implementation.",
                "lesson_disposition": "test",
                "outcome_lesson": "Evaluate the LightGBM baseline.",
                "evidence_node_ids": [node.id],
            }
        ]
    }

    normalized, actions = task_memory._normalize_semantic_envelope(payload, [node])

    assert normalized == payload
    assert actions == {}
    with pytest.raises(ValueError, match="not grounded in current code"):
        task_memory.validate_semantic_batch(
            payload,
            [node],
            enforce_text_limits=False,
        )


def test_t5_method_alias_is_grounded_as_transformer_without_short_token_false_positive():
    node = make_node(
        "t5-node",
        (
            "from transformers import T5ForConditionalGeneration, T5Tokenizer\n"
            "tokenizer = T5Tokenizer.from_pretrained('t5-small')\n"
            "model = T5ForConditionalGeneration.from_pretrained('t5-small')"
        ),
        0.70,
    )
    semantic = {
        "node_id": node.id,
        "method_summary": "T5-small sequence-to-sequence text normalization.",
        "strategy_tags": ["transformer", "text"],
        "change_type": "initial",
        "changed_components": [],
        "change_summary": "Initial text normalization implementation.",
        "lesson_disposition": "test",
        "outcome_lesson": "Evaluate the T5 baseline.",
        "evidence_node_ids": [node.id],
    }

    assert task_memory.extract_deterministic_recipe(node.code)["core_models"] == [
        "transformer"
    ]
    assert task_memory.validate_semantic_batch({"cards": [semantic]}, [node])[
        node.id
    ]
    assert task_memory._matched_labels("dataset5 folds", task_memory.MODEL_PATTERNS) == []


def test_manager_accepts_valid_fenced_semantic_payload_but_rejects_invalid_enum():
    node = make_node("node-a", "import lightgbm", 0.70)
    valid_card = {
        "node_id": node.id,
        "method_summary": "LightGBM baseline.",
        "strategy_tags": ["lightgbm"],
        "change_type": "initial",
        "changed_components": [],
        "change_summary": "Initial draft.",
        "lesson_disposition": "test",
        "outcome_lesson": "Retain as baseline evidence.",
        "evidence_node_ids": [node.id],
    }

    def fenced_extract(_observation):
        return (
            f"```json\n{json.dumps({'cards': [valid_card]})}\n```",
            {"usage": {"total_tokens": 10}},
        )

    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="Binary classification",
        lower_is_better=False,
        extract_fn=fenced_extract,
    )
    manager.observe(card=node.experience_card, node=node)
    manager.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )
    assert node.experience_card["memory_v1"]["audit"]["status"] == "ready"

    invalid_node = make_node("node-b", "import lightgbm", 0.69)
    invalid_card = {**valid_card, "node_id": invalid_node.id, "lesson_disposition": "positive"}
    invalid_card["evidence_node_ids"] = [invalid_node.id]

    def invalid_fenced_extract(_observation):
        return f"```json\n{json.dumps({'cards': [invalid_card]})}\n```", {}

    invalid_manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="Binary classification",
        lower_is_better=False,
        extract_fn=invalid_fenced_extract,
    )
    invalid_manager.observe(card=invalid_node.experience_card, node=invalid_node)
    invalid_manager.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[invalid_node]),
    )
    invalid_memory = invalid_node.experience_card["memory_v1"]
    assert invalid_memory["audit"]["status"] == "invalid_semantic_response"
    assert "semantic" not in invalid_memory


def test_manager_persists_conservative_normalizations_without_extra_llm_calls():
    node = make_node("node-normalized", "import lightgbm", 0.70)
    calls = []

    def extract(observation):
        calls.append(observation["node_id"])
        return (
            {
                "cards": [
                    {
                        "node_id": node.id,
                        "method_summary": "LightGBM " + "bounded description " * 50,
                        "strategy_tags": ["lightgbm"],
                        "change_type": "initial",
                        "changed_components": [],
                        "change_summary": "",
                        "lesson_disposition": "test",
                        "outcome_lesson": "Supported lesson " * 40,
                        "evidence_node_ids": [node.id],
                    }
                ]
            },
            {
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                }
            },
        )

    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="Binary classification",
        lower_is_better=False,
        extract_fn=extract,
    )
    manager.observe(card=node.experience_card, node=node)
    for _ in range(2):
        manager.render(
            operator="draft",
            parent_nodes=[],
            journal=SimpleNamespace(nodes=[node]),
        )

    memory = node.experience_card["memory_v1"]
    assert calls == [node.id]
    assert memory["audit"] == {
        "valid": True,
        "status": "ready",
        "normalizations": [
            "draft_change_summary_defaulted",
            "method_summary_truncated",
            "outcome_lesson_truncated",
        ],
    }
    assert len(memory["semantic"]["method_summary"]) <= 600
    assert len(memory["semantic"]["outcome_lesson"]) <= 400
    assert memory["semantic"]["change_summary"] == (
        "Initial implementation; no parent-relative change."
    )
    assert memory["total_call_count"] == 1
    assert manager.audit_state()["total_tokens"] == 120


def test_debug_validation_change_remains_routine_not_material_recipe_switch():
    parent = make_node(
        "failed-lgb",
        "import lightgbm as lgb\nmodel = lgb.LGBMClassifier()",
        None,
        status="failed",
        is_buggy=True,
        step=1,
    )
    child = make_node(
        "fixed-lgb-cv",
        (
            "import lightgbm as lgb\n"
            "from sklearn.model_selection import StratifiedKFold\n"
            "model = lgb.LGBMClassifier()\n"
            "cv = StratifiedKFold(n_splits=5)"
        ),
        0.70,
        operator="debug",
        parents=[parent],
        step=2,
    )
    semantic = {
        "node_id": child.id,
        "method_summary": "LightGBM with stratified cross-validation.",
        "strategy_tags": ["lightgbm", "kfold"],
        "change_type": "routine_debug_fix",
        "changed_components": ["crossvalidation"],
        "change_summary": "Added stratified folds while retaining LightGBM.",
        "lesson_disposition": "fix",
        "outcome_lesson": "Use stratified folds for valid class coverage.",
        "evidence_node_ids": [child.id, parent.id],
    }

    validated = task_memory.validate_semantic_batch({"cards": [semantic]}, [child])
    assert validated[child.id]["change_type"] == "routine_debug_fix"

    with pytest.raises(ValueError, match="operator/change_type"):
        task_memory.validate_semantic_batch(
            {"cards": [{**semantic, "change_type": "material_recipe_switch"}]},
            [child],
        )


def test_manager_rejects_prose_wrapped_otherwise_valid_semantic_payload():
    node = make_node("node-a", "import lightgbm", 0.70)
    card = {
        "node_id": node.id,
        "method_summary": "LightGBM baseline.",
        "strategy_tags": ["lightgbm"],
        "change_type": "initial",
        "changed_components": [],
        "change_summary": "Initial draft.",
        "lesson_disposition": "test",
        "outcome_lesson": "Retain as baseline evidence.",
        "evidence_node_ids": [node.id],
    }

    def ambiguous_extract(_observation):
        return (
            f"Here is the result: {json.dumps({'cards': [card]})}",
            {"usage": {"total_tokens": 10}},
        )

    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="Binary classification",
        lower_is_better=False,
        extract_fn=ambiguous_extract,
    )
    manager.observe(card=node.experience_card, node=node)
    manager.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )

    memory = node.experience_card["memory_v1"]
    assert memory["audit"]["status"] == "invalid_semantic_response"
    assert "semantic" not in memory
    assert manager.audit_state()["total_tokens"] == 10


def test_semantic_batch_enforces_top_level_and_required_string_schema():
    node = make_node("node-a", "import lightgbm", 0.70)
    semantic = {
        "node_id": node.id,
        "method_summary": "LightGBM baseline.",
        "strategy_tags": ["lightgbm"],
        "change_type": "initial",
        "changed_components": [],
        "change_summary": "Initial draft.",
        "lesson_disposition": "test",
        "outcome_lesson": "Retain as baseline evidence.",
        "evidence_node_ids": [node.id],
    }

    with pytest.raises(ValueError, match="top-level fields"):
        task_memory.validate_semantic_batch(
            {"cards": [semantic], "unexpected": True},
            [node],
        )

    for field in ("method_summary", "change_summary", "outcome_lesson"):
        malformed = {**semantic, field: 123}
        with pytest.raises(ValueError, match="required text"):
            task_memory.validate_semantic_batch({"cards": [malformed]}, [node])

    with pytest.raises(ValueError, match="node_id"):
        task_memory.validate_semantic_batch(
            {"cards": [{**semantic, "node_id": 123}]},
            [node],
        )


def test_semantic_observation_is_bounded_and_excludes_raw_or_official_scores():
    node = make_node(
        "node-a",
        "import lightgbm\n" + "model.fit(X, y)\n" * 1000,
        0.70,
        analysis=(
            "Final Official Test Score: 0.9999\n"
            "##SCORE## 0.9876\n"
            "Score: 0.8765\n"
            "use stratified folds"
        ),
    )
    node.term_out = "PRIVATE SCORE 1.0 secret raw log"

    observation = task_memory.build_semantic_observation(
        node,
        max_input_chars=600,
    )
    serialized = str(observation).lower()

    assert len(observation["code_evidence"]) <= 600
    assert len(json.dumps(observation, ensure_ascii=False, sort_keys=True)) <= 600
    assert "private score" not in serialized
    assert "official test score" not in serialized
    assert "0.9876" not in serialized
    assert "0.8765" not in serialized
    assert "term_out" not in observation


def test_semantic_observation_exposes_validator_owned_constraints_for_failed_improve():
    parent = make_node(
        "parent-12345678-1234-1234-1234-123456789abc",
        "import lightgbm",
        0.70,
        step=1,
    )
    failed = make_node(
        "failed-12345678-1234-1234-1234-123456789abc",
        (
            "from lightgbm import LGBMClassifier\n"
            "model = LGBMClassifier().fit(X, labels)"
        ),
        None,
        operator="improve",
        parents=[parent],
        status="failed",
        is_buggy=True,
        step=2,
    )

    observation = task_memory.build_semantic_observation(
        failed,
        max_input_chars=512,
    )

    assert len(json.dumps(observation, ensure_ascii=False, sort_keys=True)) <= 512
    assert observation["constraints"] == {
        "allowed_change_types": [
            "material_recipe_switch",
            "same_recipe_refinement",
            "unknown",
        ],
        "allowed_lesson_dispositions": ["avoid", "fix", "none", "test"],
        "allowed_strategy_tags": ["lightgbm", "tabular"],
    }

    semantic = {
        "node_id": failed.id,
        "method_summary": "Failed LightGBM training attempt.",
        "strategy_tags": [],
        "change_type": "unknown",
        "changed_components": ["labels"],
        "change_summary": "The target labels were referenced incorrectly.",
        "lesson_disposition": "fix",
        "outcome_lesson": "Define labels before fitting LightGBM.",
        "evidence_node_ids": [failed.id],
    }
    validated = task_memory.validate_semantic_batch({"cards": [semantic]}, [failed])
    assert validated[failed.id]["change_type"] == "unknown"

    with pytest.raises(ValueError, match="unsupported strategy tag"):
        task_memory.validate_semantic_batch(
            {
                "cards": [
                    {**semantic, "strategy_tags": ["binary-classification"]}
                ]
            },
            [failed],
        )


def test_allowed_strategy_tags_include_deterministic_ensemble_only():
    recipe = task_memory.extract_deterministic_recipe(
        "from lightgbm import LGBMClassifier\n"
        "from xgboost import XGBClassifier\n"
        "lgb = LGBMClassifier().fit(X, y)\n"
        "xgb = XGBClassifier().fit(X, y)\n"
        "pred = 0.5 * lgb.predict_proba(X) + 0.5 * xgb.predict_proba(X)"
    )

    assert task_memory._allowed_strategy_tags(recipe) == [
        "lightgbm",
        "xgboost",
        "tabular",
        "ensemble",
    ]


def test_target_encoder_does_not_create_false_test_time_augmentation_tag():
    recipe = task_memory.extract_deterministic_recipe(
        "from category_encoders import TargetEncoder\n"
        "encoder = TargetEncoder(cols=['city'])\n"
        "features = encoder.fit_transform(X, y)"
    )

    assert "target_encoding" in recipe["strategy_signals"]
    assert "test_time_augmentation" not in recipe["strategy_signals"]
    assert "test_time_augmentation" not in task_memory._allowed_strategy_tags(recipe)


def test_manager_config_clamps_llm_completion_below_two_thousand_tokens():
    config = manager_config()
    config["experience"]["prompt_memory"]["node_card_v1"]["semantic"] = {
        "max_completion_tokens": 100_000
    }

    resolved = task_memory.task_memory_manager_config(config)

    assert resolved["semantic"]["max_completion_tokens"] == 1999


def test_manager_restore_reuses_canonical_semantic_usage_and_call_budget():
    calls = []

    def extract(observation):
        calls.append(observation["node_id"])
        return {
            "cards": [
                {
                    "node_id": observation["node_id"],
                    "method_summary": "LightGBM baseline.",
                    "strategy_tags": ["lightgbm"],
                    "change_type": "initial",
                    "changed_components": [],
                    "change_summary": "Initial draft.",
                    "lesson_disposition": "test",
                    "outcome_lesson": "Keep as baseline evidence.",
                    "evidence_node_ids": [observation["node_id"]],
                }
            ]
        }, {"usage": {"total_tokens": 90}}

    node = make_node("node-a", "import lightgbm", 0.70)
    first = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    first.observe(card=node.experience_card, node=node)
    first.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )

    resumed = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    resumed.restore([node.experience_card], [node])
    resumed.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )

    assert calls == ["node-a"]
    assert resumed.audit_state()["semantic_calls"] == 1
    assert resumed.audit_state()["total_tokens"] == 90


def test_durable_usage_ledger_preserves_orphan_call_cost_and_budget():
    calls = []
    persisted_ledgers = []

    def extract(observation):
        calls.append(observation["node_id"])
        return {
            "cards": [
                {
                    "node_id": observation["node_id"],
                    "method_summary": "LightGBM baseline.",
                    "strategy_tags": ["lightgbm"],
                    "change_type": "initial",
                    "changed_components": [],
                    "change_summary": "Initial draft.",
                    "lesson_disposition": "test",
                    "outcome_lesson": "Keep as baseline evidence.",
                    "evidence_node_ids": [observation["node_id"]],
                }
            ]
        }, {"usage": {"total_tokens": 90, "cost": 0.25}}

    config = manager_config()
    config["experience"]["prompt_memory"]["node_card_v1"]["semantic"] = {
        "max_calls_per_task": 1
    }
    orphan = make_node("orphan", "import lightgbm", 0.70)
    first = task_memory.TaskMemoryManagerV1(
        config,
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    first.set_usage_persist_callback(
        lambda ledger: persisted_ledgers.append(json.loads(json.dumps(ledger)))
    )
    first.observe(card=orphan.experience_card, node=orphan)
    first.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[orphan]),
    )

    # Simulate checkpoint reconciliation dropping the orphan evidence card.
    retained = make_node("retained", "import xgboost", 0.72)
    resumed = task_memory.TaskMemoryManagerV1(
        config,
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    resumed.restore(
        [],
        [],
        usage_ledger=persisted_ledgers[-1],
    )
    resumed.observe(card=retained.experience_card, node=retained)
    resumed.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[retained]),
    )

    assert calls == ["orphan"]
    assert resumed.audit_state()["semantic_calls"] == 1
    assert resumed.audit_state()["total_tokens"] == 90
    assert resumed.audit_state()["cost"] == pytest.approx(0.25)


def test_cumulative_card_snapshot_recovers_post_response_ledger_write_failure():
    def extract(observation):
        return {
            "cards": [
                {
                    "node_id": observation["node_id"],
                    "method_summary": "XGBoost baseline.",
                    "strategy_tags": ["xgboost"],
                    "change_type": "initial",
                    "changed_components": [],
                    "change_summary": "Initial draft.",
                    "lesson_disposition": "test",
                    "outcome_lesson": "Keep as baseline evidence.",
                    "evidence_node_ids": [observation["node_id"]],
                }
            ]
        }, {"usage": {"total_tokens": 20, "cost": 0.1}}

    existing = make_node("existing", "import lightgbm", 0.70)
    existing.experience_card["memory_v1"] = {
        "audit": {"valid": True, "status": "ready"},
        "total_call_count": 1,
        "usage": {"total_tokens": 50, "cost": 0.2},
    }
    current = make_node("current", "import xgboost", 0.72)
    disk_ledger = {
        "schema_version": 1,
        "backend": "node_card_v1",
        "semantic_calls": 2,
        "usage": {"total_tokens": 150, "cost": 0.6},
    }

    def persist_ledger(ledger):
        if int(ledger["usage"]["total_tokens"]) > 150:
            raise OSError("simulated post-response ledger write failure")
        disk_ledger.clear()
        disk_ledger.update(json.loads(json.dumps(ledger)))

    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    manager.set_usage_persist_callback(persist_ledger)
    manager.set_persist_callback(lambda card: None)
    manager.restore(
        [existing.experience_card, current.experience_card],
        [current],
        usage_ledger=disk_ledger,
    )
    manager.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[current]),
    )

    assert disk_ledger["semantic_calls"] == 3
    assert disk_ledger["usage"]["total_tokens"] == 150
    assert current.experience_card["memory_v1"]["usage"]["total_tokens"] == 20
    assert current.experience_card["memory_v1"]["task_usage_snapshot"]["usage"][
        "total_tokens"
    ] == 170

    resumed = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    retained_cards = json.loads(json.dumps([existing.experience_card]))
    all_accounting_cards = json.loads(
        json.dumps([existing.experience_card, current.experience_card])
    )
    resumed.restore(
        retained_cards,
        [],
        usage_ledger=json.loads(json.dumps(disk_ledger)),
        accounting_cards=all_accounting_cards,
    )

    assert resumed.audit_state()["semantic_calls"] == 3
    assert resumed.audit_state()["total_tokens"] == 170
    assert resumed.audit_state()["cost"] == pytest.approx(0.7)
    assert "current" not in resumed.cards_by_id


def test_manager_recomputes_semantic_card_when_model_provenance_changes():
    calls = []

    def extract(observation):
        calls.append(observation["node_id"])
        return {
            "cards": [
                {
                    "node_id": observation["node_id"],
                    "method_summary": "LightGBM baseline.",
                    "strategy_tags": ["lightgbm"],
                    "change_type": "initial",
                    "changed_components": [],
                    "change_summary": "Initial draft.",
                    "lesson_disposition": "test",
                    "outcome_lesson": "Use as a baseline.",
                    "evidence_node_ids": [observation["node_id"]],
                }
            ]
        }, {}

    node = make_node("node-a", "import lightgbm", 0.70)
    first = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
        model_id="model-a",
    )
    first.observe(card=node.experience_card, node=node)
    first.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )
    resumed = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
        model_id="model-b",
    )
    resumed.restore([node.experience_card], [node])
    resumed.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )

    assert calls == ["node-a", "node-a"]
    assert node.experience_card["memory_v1"]["model_id"] == "model-b"


def test_manager_retries_transient_extractor_error_once():
    calls = []

    def extract(observation):
        calls.append(observation["node_id"])
        if len(calls) == 1:
            raise TimeoutError("temporary timeout")
        return {
            "cards": [
                {
                    "node_id": observation["node_id"],
                    "method_summary": "LightGBM baseline.",
                    "strategy_tags": ["lightgbm"],
                    "change_type": "initial",
                    "changed_components": [],
                    "change_summary": "Initial draft.",
                    "lesson_disposition": "test",
                    "outcome_lesson": "Use as baseline evidence.",
                    "evidence_node_ids": [observation["node_id"]],
                }
            ]
        }, {}

    node = make_node("node-a", "import lightgbm", 0.70)
    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    manager.observe(card=node.experience_card, node=node)
    journal = SimpleNamespace(nodes=[node])

    manager.render(operator="draft", parent_nodes=[], journal=journal)
    assert node.experience_card["memory_v1"]["audit"]["status"] == "transient_extractor_error"
    manager.render(operator="draft", parent_nodes=[], journal=journal)

    assert calls == ["node-a", "node-a"]
    assert node.experience_card["memory_v1"]["audit"]["status"] == "ready"


def test_json_roundtrip_resume_reuses_semantic_card():
    calls = []

    def extract(observation):
        calls.append(observation["node_id"])
        return {
            "cards": [
                {
                    "node_id": observation["node_id"],
                    "method_summary": "LightGBM baseline.",
                    "strategy_tags": ["lightgbm"],
                    "change_type": "initial",
                    "changed_components": [],
                    "change_summary": "Initial draft.",
                    "lesson_disposition": "test",
                    "outcome_lesson": "Use as baseline evidence.",
                    "evidence_node_ids": [observation["node_id"]],
                }
            ]
        }, {"usage": {"total_tokens": 75}}

    node = make_node("node-a", "import lightgbm", 0.70)
    first = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    first.observe(card=node.experience_card, node=node)
    first.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )

    restored_card = json.loads(json.dumps(node.experience_card))
    restored_node = make_node("node-a", "import lightgbm", 0.70)
    restored_node.experience_card = restored_card
    resumed = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    resumed.restore([restored_card], [restored_node])
    resumed.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[restored_node]),
    )

    assert calls == ["node-a"]
    assert resumed.audit_state()["total_tokens"] == 75


def test_manager_rejects_mixed_legacy_and_node_card_memory():
    config = manager_config()
    config["experience"]["prompt_memory"]["use_base_memory"] = True

    with pytest.raises(ValueError, match="use_base_memory"):
        task_memory.TaskMemoryManagerV1(
            config,
            task_description="task",
            lower_is_better=False,
            extract_fn=None,
        )


def test_semantic_guard_enforces_operator_and_outcome_direction():
    parent = make_node("parent", "import lightgbm", 0.70)
    child = make_node(
        "child",
        "import lightgbm",
        0.60,
        operator="improve",
        parents=[parent],
        delta=-0.10,
    )
    payload = {
        "cards": [
            {
                "node_id": child.id,
                "method_summary": "LightGBM baseline.",
                "strategy_tags": ["lightgbm"],
                "change_type": "initial",
                "changed_components": ["depth"],
                "change_summary": "Changed depth.",
                "lesson_disposition": "keep",
                "outcome_lesson": "Keep this regression.",
                "evidence_node_ids": [child.id],
            }
        ]
    }

    with pytest.raises(ValueError, match="operator/change_type"):
        task_memory.validate_semantic_batch(payload, [child])

    payload["cards"][0]["change_type"] = "same_recipe_refinement"
    with pytest.raises(ValueError, match="regressing child"):
        task_memory.validate_semantic_batch(payload, [child])


def test_global_cluster_card_keeps_positive_and_negative_evidence():
    parent = make_node("parent", "import lightgbm", 0.70, step=1)
    better = make_node(
        "better",
        "import lightgbm",
        0.75,
        operator="improve",
        parents=[parent],
        delta=0.05,
        step=2,
    )
    failed = make_node(
        "failed",
        "import lightgbm",
        None,
        operator="improve",
        parents=[parent],
        status="failed",
        is_buggy=True,
        delta=None,
        step=3,
    )
    better.experience_card["memory_v1"] = {
        "semantic": {
            "method_summary": "LightGBM with bounded leaves.",
            "outcome_lesson": "Bounded leaves improved validation.",
        }
    }
    failed.experience_card["memory_v1"] = {
        "semantic": {
            "method_summary": "LightGBM with unsafe target encoding.",
            "outcome_lesson": "Avoid leaking target encoding across folds.",
        }
    }
    journal = SimpleNamespace(nodes=[parent, better, failed])

    memory = task_memory.build_task_memory_view(
        "draft",
        [],
        journal=journal,
        lower_is_better=False,
        config=manager_config(),
    )

    assert "success_evidence=better" in memory
    assert "Bounded leaves improved validation" in memory
    assert "failure_evidence=failed" in memory
    assert "Avoid leaking target encoding" in memory
    assert "opportunity=" in memory


def test_crossover_view_states_cluster_complementarity():
    lightgbm = make_node("lgb", "import lightgbm", 0.75)
    catboost = make_node("cat", "from catboost import CatBoostClassifier", 0.74)
    failed_pair = make_node(
        "failed-pair",
        "import lightgbm\nfrom catboost import CatBoostClassifier",
        None,
        operator="crossover",
        parents=[lightgbm, catboost],
        status="failed",
        is_buggy=True,
        error_signature="column_mismatch",
        analysis="The feature columns were incompatible.",
    )
    journal = SimpleNamespace(nodes=[lightgbm, catboost, failed_pair])

    memory = task_memory.build_task_memory_view(
        "crossover",
        [lightgbm, catboost],
        journal=journal,
        lower_is_better=False,
        config=manager_config(),
    )

    assert "Crossover complementarity" in memory
    assert "different_method_clusters" in memory
    assert "parent_1_unique=lightgbm" in memory
    assert "parent_2_unique=catboost" in memory
    assert "pair_history_attempts=1" in memory
    assert "known_conflict=failed-pair:column_mismatch" in memory
    assert "lgb" in memory
    assert "cat" in memory


def test_debug_unknown_to_known_model_switch_uses_child_cluster():
    parent = make_node(
        "failed-knn",
        "from sklearn.neighbors import KNeighborsClassifier\nmodel = KNeighborsClassifier()",
        None,
        status="failed",
        is_buggy=True,
        error_signature="shape_mismatch",
        step=1,
    )
    switched = make_node(
        "fixed-lightgbm",
        "import lightgbm as lgb\nmodel = lgb.LGBMClassifier()",
        0.68,
        operator="debug",
        parents=[parent],
        step=2,
    )

    index = task_memory.build_task_method_index(
        [parent, switched], lower_is_better=False
    )

    assert index["node_to_cluster"][parent.id] != index["node_to_cluster"][switched.id]
    assert (
        switched.experience_card["memory_v1"]["cluster_inheritance"]
        == "debug_material_recipe_switch"
    )


def test_debug_knn_to_ridge_switch_uses_child_cluster():
    parent = make_node(
        "failed-knn",
        (
            "from sklearn.neighbors import KNeighborsClassifier\n"
            "model = KNeighborsClassifier()"
        ),
        None,
        status="failed",
        is_buggy=True,
        error_signature="shape_mismatch",
        step=1,
    )
    switched = make_node(
        "fixed-ridge",
        "from sklearn.linear_model import RidgeClassifier\nmodel = RidgeClassifier()",
        0.68,
        operator="debug",
        parents=[parent],
        step=2,
    )

    index = task_memory.build_task_method_index(
        [parent, switched], lower_is_better=False
    )

    assert index["node_to_cluster"][parent.id] != index["node_to_cluster"][switched.id]


def test_synthetic_root_is_excluded_from_semantic_parent_evidence():
    root = SimpleNamespace(
        id="synthetic-root",
        code="",
        plan="",
        analysis="",
        parents=[],
        operators_used=[],
        is_buggy=False,
        step=0,
    )
    draft = make_node(
        "first-draft",
        "import lightgbm",
        0.70,
        parents=[root],
        step=1,
    )

    observation = task_memory.build_semantic_observation(
        draft,
        max_input_chars=2000,
    )
    assert observation["parent_node_ids"] == []
    assert observation["parents"] == []

    semantic = {
        "node_id": draft.id,
        "method_summary": "LightGBM baseline.",
        "strategy_tags": ["lightgbm"],
        "change_type": "initial",
        "changed_components": [],
        "change_summary": "Initial draft.",
        "lesson_disposition": "test",
        "outcome_lesson": "Use as baseline evidence.",
        "evidence_node_ids": [draft.id, root.id],
    }
    with pytest.raises(ValueError, match="illegal evidence"):
        task_memory.validate_semantic_batch({"cards": [semantic]}, [draft])


def test_semantic_guard_rejects_plan_only_method_and_strategy_claims():
    node = make_node("node-a", "import lightgbm", 0.70)
    node.plan = "Maybe try a quantum GNN later."
    semantic = {
        "node_id": node.id,
        "method_summary": "LightGBM with a quantum GNN representation.",
        "strategy_tags": ["lightgbm", "quantum_gnn"],
        "change_type": "initial",
        "changed_components": ["quantum circuit"],
        "change_summary": "Added a quantum graph representation.",
        "lesson_disposition": "test",
        "outcome_lesson": "Test the quantum graph representation again.",
        "evidence_node_ids": [node.id],
    }

    with pytest.raises(ValueError, match="not grounded|unsupported"):
        task_memory.validate_semantic_batch({"cards": [semantic]}, [node])


def test_semantic_fingerprint_includes_total_prompt_budget():
    node = make_node("node-a", "import lightgbm\n" + "x = 1\n" * 800, 0.70)

    smaller = task_memory.semantic_input_fingerprint(
        node,
        task_description="task" * 2000,
        max_observation_chars=8000,
        max_total_input_chars=9000,
    )
    larger = task_memory.semantic_input_fingerprint(
        node,
        task_description="task" * 2000,
        max_observation_chars=8000,
        max_total_input_chars=12000,
    )

    assert smaller != larger


def test_manager_stops_after_transient_retry_budget_is_exhausted():
    calls = []

    def extract(observation):
        calls.append(observation["node_id"])
        raise TimeoutError("still unavailable")

    node = make_node("node-a", "import lightgbm", 0.70)
    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    manager.observe(card=node.experience_card, node=node)
    journal = SimpleNamespace(nodes=[node])

    for _ in range(5):
        manager.render(operator="draft", parent_nodes=[], journal=journal)

    assert calls == ["node-a", "node-a"]
    memory = node.experience_card["memory_v1"]
    assert memory["transient_failures"] == 2
    assert memory["fingerprint_call_count"] == 2
    assert memory["audit"]["status"] == "transient_retry_exhausted"


def test_manager_persists_lazy_semantic_result_immediately():
    persisted = []

    def extract(observation):
        node_id = observation["node_id"]
        return {
            "cards": [
                {
                    "node_id": node_id,
                    "method_summary": "LightGBM baseline.",
                    "strategy_tags": ["lightgbm"],
                    "change_type": "initial",
                    "changed_components": [],
                    "change_summary": "Initial draft.",
                    "lesson_disposition": "test",
                    "outcome_lesson": "Use as baseline evidence.",
                    "evidence_node_ids": [node_id],
                }
            ]
        }, {"usage": {"total_tokens": 50}}

    node = make_node("node-a", "import lightgbm", 0.70)
    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    manager.set_persist_callback(
        lambda card: persisted.append(json.loads(json.dumps(card)))
    )
    manager.observe(card=node.experience_card, node=node)
    manager.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )

    assert persisted[-1]["node_id"] == "node-a"
    assert persisted[-1]["memory_v1"]["audit"]["status"] == "ready"
    assert persisted[-1]["memory_v1"]["usage"]["total_tokens"] == 50


def test_usage_accounting_is_atomic_when_metrics_are_malformed():
    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=None,
    )
    before = dict(manager.usage)

    with pytest.raises((TypeError, ValueError)):
        manager._record_usage(
            {
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": "bad",
                    "total_tokens": 20,
                }
            }
        )

    assert manager.usage == before


def test_candidate_selection_uses_latest_failure_by_step_not_node_id():
    best = make_node("m-best", "import lightgbm", 0.75, step=1)
    older_failure = make_node(
        "z-older",
        "import lightgbm",
        None,
        status="failed",
        is_buggy=True,
        step=2,
    )
    newer_failure = make_node(
        "a-newer",
        "import lightgbm",
        None,
        status="failed",
        is_buggy=True,
        step=10,
    )
    nodes = [best, older_failure, newer_failure]
    index = task_memory.build_task_method_index(nodes, lower_is_better=False)

    candidates = task_memory.select_semantic_candidates(
        "draft",
        [],
        nodes=nodes,
        index=index,
    )

    assert [node.id for node in candidates[:2]] == ["m-best", "a-newer"]


def test_manager_limits_lazy_enrichment_calls_per_render():
    calls = []

    def extract(observation):
        calls.append(observation["node_id"])
        node_id = observation["node_id"]
        return {
            "cards": [
                {
                    "node_id": node_id,
                    "method_summary": "LightGBM baseline.",
                    "strategy_tags": ["lightgbm"],
                    "change_type": "initial",
                    "changed_components": [],
                    "change_summary": "Initial draft.",
                    "lesson_disposition": "test",
                    "outcome_lesson": "Use as baseline evidence.",
                    "evidence_node_ids": [node_id],
                }
            ]
        }, {}

    nodes = [
        make_node("node-lgb", "import lightgbm", 0.70, step=1),
        make_node(
            "node-lgb-failed",
            "import lightgbm",
            None,
            status="failed",
            is_buggy=True,
            step=2,
        ),
        make_node(
            "node-cat",
            "from catboost import CatBoostClassifier",
            0.72,
            step=3,
        ),
    ]
    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    for node in nodes:
        manager.observe(card=node.experience_card, node=node)

    manager.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=nodes),
    )

    assert len(calls) == 2


def test_method_index_cache_refreshes_when_card_outcome_changes():
    node = make_node("node-a", "import lightgbm", 0.70)
    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=None,
    )
    manager.observe(card=node.experience_card, node=node)
    journal = SimpleNamespace(nodes=[node])

    first = manager.render(operator="draft", parent_nodes=[], journal=journal)
    node.experience_card["fitness"] = 0.90
    node.experience_card["status"] = "success"
    node.experience_card["is_buggy"] = False
    manager.observe(card=node.experience_card, node=node)
    second = manager.render(operator="draft", parent_nodes=[], journal=journal)

    assert "best_fitness=0.7" in first
    assert "best_fitness=0.9" in second


def test_recipe_ignores_comments_and_unused_model_imports():
    code = """
import lightgbm as lgb
import xgboost  # unused alternative

# Maybe try CatBoost and a transformer later.
model = lgb.LGBMClassifier()
"""

    recipe = task_memory.extract_deterministic_recipe(code)

    assert recipe["core_models"] == ["lightgbm"]
    assert recipe["ensemble"] is False


def test_semantic_method_summary_cannot_claim_parent_only_model():
    lightgbm_parent = make_node(
        "lgb-parent",
        "import lightgbm as lgb\nmodel = lgb.LGBMClassifier()",
        0.70,
    )
    xgboost_parent = make_node(
        "xgb-parent",
        "import xgboost as xgb\nmodel = xgb.XGBClassifier()",
        0.71,
    )
    child = make_node(
        "child",
        "import lightgbm as lgb\nmodel = lgb.LGBMClassifier()",
        0.72,
        operator="crossover",
        parents=[lightgbm_parent, xgboost_parent],
        delta=0.01,
    )
    semantic = {
        "node_id": child.id,
        "method_summary": "LightGBM and XGBoost ensemble.",
        "strategy_tags": ["lightgbm"],
        "change_type": "crossover_combine",
        "changed_components": ["ensemble"],
        "change_summary": "Combined the parent models as an ensemble.",
        "lesson_disposition": "combine",
        "outcome_lesson": "The LightGBM and XGBoost ensemble improved validation.",
        "evidence_node_ids": [child.id, lightgbm_parent.id, xgboost_parent.id],
    }

    with pytest.raises(ValueError, match="method summary.*not grounded"):
        task_memory.validate_semantic_batch({"cards": [semantic]}, [child])


def test_parent_semantic_enrichment_does_not_invalidate_child_fingerprint():
    calls = []

    def extract(observation):
        calls.append(observation["node_id"])
        operator = observation["operator"]
        return {
            "cards": [
                {
                    "node_id": observation["node_id"],
                    "method_summary": "LightGBM baseline.",
                    "strategy_tags": ["lightgbm"],
                    "change_type": (
                        "routine_debug_fix" if operator == "debug" else "initial"
                    ),
                    "changed_components": ["error handling"] if operator == "debug" else [],
                    "change_summary": (
                        "Fixed input validation." if operator == "debug" else "Initial draft."
                    ),
                    "lesson_disposition": "fix" if operator == "debug" else "test",
                    "outcome_lesson": "Use the validated LightGBM implementation.",
                    "evidence_node_ids": [observation["node_id"]],
                }
            ]
        }, {}

    parent = make_node(
        "parent",
        "import lightgbm as lgb\nmodel = lgb.LGBMClassifier()",
        0.70,
        step=1,
    )
    current = make_node(
        "current",
        "import lightgbm as lgb\nmodel = lgb.LGBMClassifier()",
        None,
        operator="debug",
        parents=[parent],
        status="failed",
        is_buggy=True,
        error_signature="shape_mismatch",
        step=2,
    )
    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    for node in (parent, current):
        manager.observe(card=node.experience_card, node=node)
    journal = SimpleNamespace(nodes=[parent, current])

    manager.render(
        operator="debug",
        parent_nodes=[current],
        current_node=current,
        journal=journal,
    )
    manager.render(
        operator="debug",
        parent_nodes=[current],
        current_node=current,
        journal=journal,
    )

    assert calls == ["current", "parent"]


def test_restore_reconsiders_budget_skipped_card_when_budget_is_available():
    calls = []

    def extract(observation):
        calls.append(observation["node_id"])
        return {
            "cards": [
                {
                    "node_id": observation["node_id"],
                    "method_summary": "LightGBM baseline.",
                    "strategy_tags": ["lightgbm"],
                    "change_type": "initial",
                    "changed_components": [],
                    "change_summary": "Initial draft.",
                    "lesson_disposition": "test",
                    "outcome_lesson": "Use as baseline evidence.",
                    "evidence_node_ids": [observation["node_id"]],
                }
            ]
        }, {}

    node = make_node("node-a", "import lightgbm", 0.70)
    fingerprint = task_memory.semantic_input_fingerprint(
        node,
        task_description="task",
    )
    node.experience_card["memory_v1"] = {
        "schema_version": task_memory.TASK_MEMORY_SCHEMA_VERSION,
        "prompt_version": task_memory.TASK_MEMORY_PROMPT_VERSION,
        "input_fingerprint": fingerprint,
        "model_id": "",
        "task_context_hash": task_memory._task_context_hash("task"),
        "max_observation_chars": 8000,
        "max_total_input_chars": 12000,
        "audit": {"valid": False, "status": "budget_skipped"},
        "total_call_count": 0,
    }
    manager = task_memory.TaskMemoryManagerV1(
        manager_config(),
        task_description="task",
        lower_is_better=False,
        extract_fn=extract,
    )
    manager.restore([node.experience_card], [node])

    manager.render(
        operator="draft",
        parent_nodes=[],
        journal=SimpleNamespace(nodes=[node]),
    )

    assert calls == ["node-a"]
    assert node.experience_card["memory_v1"]["audit"]["status"] == "ready"
