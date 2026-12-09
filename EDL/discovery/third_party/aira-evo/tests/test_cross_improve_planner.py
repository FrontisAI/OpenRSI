import os
from types import SimpleNamespace

os.environ.setdefault("LOGGING_DIR", "/tmp")

from dojo.core.solvers.utils.journal import Node
from dojo.core.solvers.utils.journal import Journal
from dojo.core.solvers.utils.metric import MetricValue
from dojo.core.solvers.operators.cross_improve_planner import cross_improve_planner_op
from dojo.core.solvers.operators.draft import draft_op
from dojo.core.solvers.operators.improve import improve_op
from dojo.solvers.evo.direction_registry import build_direction_registry
from dojo.solvers.evo import evo as evo_module
from dojo.solvers.evo.evo import Evolutionary, SolutionsDatabase
from dojo.solvers.evo.search_brain_agent import AgenticSearchBrainError
from dojo.utils.state import EvolutionaryState


LIGHTGBM_CODE = """
import os
import pandas as pd
from lightgbm import LGBMClassifier
data_dir = os.environ["DATA_DIR"]
train = pd.read_csv(os.path.join(data_dir, "train.csv"))
model = LGBMClassifier()
pd.DataFrame({"prediction": [0.5]}).to_csv("submission.csv", index=False)
"""


def proposal(action="cross_improve", parent_node_id="lgb", families=None):
    return {
        "action": action,
        "parent_node_id": parent_node_id,
        "model_families": families or ["lightgbm"],
        "target_direction": "Improve stable feature interactions.",
        "optimization_plan": "Preserve the selected family and change only leakage-safe aggregate features.",
        "changed_components": ["feature_engineering"],
        "expected_runtime_ratio": 1.1,
    }


class FakePlannerLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.outputs.pop(0), {"usage": {"total_tokens": 10}}


class CaptureLLM:
    def __init__(self):
        self.query_data = None

    def __call__(self, *, query_data):
        self.query_data = query_data
        return "plan\n```python\nprint('ok')\n```", {}


def registry():
    node = Node(
        id="lgb",
        code=LIGHTGBM_CODE,
        plan="baseline",
        metric=MetricValue(0.7, maximize=True),
        is_buggy=False,
        exec_time=10,
    )
    return build_direction_registry([node], lower_is_better=False)


def config():
    return {
        "cross_improve": {
            "enabled": True,
            "max_planner_retries": 2,
            "top_parent_directions": 8,
            "max_registry_chars": 12000,
            "max_code_chars_per_direction": 2000,
            "max_changed_components": 1,
            "max_expected_runtime_ratio": 1.5,
            "unavailable_families": ["tabnet"],
        }
    }


def test_planner_retries_fake_draft_with_deterministic_feedback():
    fake_draft = proposal(
        action="draft_new_direction",
        parent_node_id=None,
        families=["lightgbm"],
    )
    llm = FakePlannerLLM(
        [
            {"proposals": [fake_draft]},
            {"proposals": [proposal()]},
        ]
    )

    proposals, metrics = cross_improve_planner_op(
        llm,
        config(),
        task_description="binary classification",
        registry=registry(),
        expected_count=1,
        remaining_time=1000,
    )

    assert proposals[0]["action"] == "cross_improve"
    assert len(llm.calls) == 2
    assert "already covered" in llm.calls[1]["query_data"]["validation_feedback"]
    assert metrics["planner_validation_attempts"] == 2
    assert metrics["usage"]["total_tokens"] == 20


def test_planner_fails_closed_after_bounded_retries():
    repeated = {
        "proposals": [
            proposal(
                action="draft_new_direction",
                parent_node_id=None,
                families=["lightgbm"],
            )
        ]
    }
    llm = FakePlannerLLM([repeated, repeated])

    try:
        cross_improve_planner_op(
            llm,
            config(),
            task_description="binary classification",
            registry=registry(),
            expected_count=1,
            remaining_time=1000,
        )
    except RuntimeError as error:
        assert "could not produce a valid proposal batch" in str(error)
    else:
        raise AssertionError("planner should fail closed")


def test_draft_and_improve_receive_planner_guidance_without_legacy_memory():
    cfg = SimpleNamespace(
        available_packages=["pandas"],
        execution_timeout=100,
        step_limit=10,
        data_preview=False,
        experience={"enabled": False},
    )
    prompt_context = {
        "task_description": "task",
        "data_description": "data",
        "public_system_prompt": "",
        "public_user_prompt": "",
        "lower_is_better": False,
    }
    parent = Node(
        id="lgb",
        code=LIGHTGBM_CODE,
        plan="baseline",
        metric=MetricValue(0.7, maximize=True),
        is_buggy=False,
    )
    journal = Journal([parent])

    draft_llm = CaptureLLM()
    draft_op(
        draft_llm,
        cfg,
        None,
        prompt_context,
        "task",
        journal,
        1,
        100,
        planner_guidance="Try an actually new XGBoost direction.",
    )
    improve_llm = CaptureLLM()
    improve_op(
        improve_llm,
        cfg,
        None,
        prompt_context,
        "task",
        journal,
        parent,
        1,
        100,
        planner_guidance="Keep LightGBM; add leakage-safe aggregates.",
    )

    assert draft_llm.query_data["planner_guidance"].startswith("Try an actually")
    assert improve_llm.query_data["planner_guidance"].startswith("Keep LightGBM")


class SilentLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def debug(self, *args, **kwargs):
        pass

    def log(self, *args, **kwargs):
        pass


def test_enabled_search_uses_planner_batch_and_bypasses_legacy_sampler(monkeypatch):
    solver = Evolutionary.__new__(Evolutionary)
    root = Node(
        id="root",
        code="",
        plan="",
        analysis="",
        metric=MetricValue(None, maximize=True),
        is_buggy=True,
    )
    parent = Node(
        id="lgb",
        code=LIGHTGBM_CODE,
        plan="baseline",
        metric=MetricValue(0.7, maximize=True),
        is_buggy=False,
    )
    solver.root_node = root
    solver.journal = Journal([root, parent])
    solver.lower_is_better = False
    solver.logger = SilentLogger()
    solver.task_desc = "task"
    solver.state = EvolutionaryState()
    solver.state.current_generation = 1
    solver.state.current_step = 2
    solver.state.running_time = 0
    solver.cfg = SimpleNamespace(
        num_islands=1,
        max_island_size=10,
        experience={},
        initial_temp=1.0,
        final_temp=1.0,
        num_generations=2,
        individuals_per_generation=1,
        cross_improve={"enabled": True},
        time_limit_secs=1000,
        step_limit=100,
        num_generations_till_migration=999,
        migration_prob=0,
    )
    solver.linear_decay = lambda iteration: 1.0
    planned = proposal()
    solver._plan_cross_improve_generation = lambda: ([planned], {"usage": {}})
    created = Node(
        code=LIGHTGBM_CODE,
        plan="child",
        parents=[parent],
        metric=MetricValue(0.8, maximize=True),
        is_buggy=False,
        direction_proposal=planned,
    )
    solver._create_cross_improve_node = lambda proposal, database: (created, 0)
    solver.parse_eval_result = lambda node, result: None
    solver._append_evaluated_node = lambda node: solver.journal.append(node)
    solver.save_checkpoint = lambda: None
    monkeypatch.setattr(
        SolutionsDatabase,
        "sample_in_context",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("legacy sampler must not be called")),
    )

    class Task:
        def step_task(self, state, code):
            return state, {}

    _, best_code = solver.search(Task(), {})

    assert best_code == LIGHTGBM_CODE
    assert created.direction_proposal == planned
    assert "cross_improve_planner" in created.operators_used


def test_generation_retry_receives_preflight_error_feedback():
    solver = Evolutionary.__new__(Evolutionary)
    parent = Node(
        id="lgb",
        code=LIGHTGBM_CODE,
        plan="baseline",
        metric=MetricValue(0.7, maximize=True),
        is_buggy=False,
    )
    solver.journal = Journal([parent])
    solver.logger = SilentLogger()
    solver.cfg = SimpleNamespace(
        cross_improve={"max_generation_retries": 1},
    )
    guidance_calls = []
    codes = [
        LIGHTGBM_CODE.replace(
            "from lightgbm import LGBMClassifier",
            "from catboost import CatBoostClassifier",
        ).replace("LGBMClassifier", "CatBoostClassifier"),
        LIGHTGBM_CODE,
    ]

    def fake_improve(parent_node, *, planner_guidance, direction_proposal):
        guidance_calls.append(planner_guidance)
        return Node(
            code=codes.pop(0),
            plan="candidate",
            parents=[parent_node],
            metric=MetricValue(0.7, maximize=True),
            is_buggy=False,
            direction_proposal=direction_proposal,
        )

    solver._improve = fake_improve
    database = SolutionsDatabase(1, 10, False, SilentLogger())

    child, _ = solver._create_cross_improve_node(proposal(), database)

    assert child is not None
    assert len(guidance_calls) == 2
    assert "family drift" in guidance_calls[1]


def test_cross_improve_setup_creates_planner_and_disables_base_memory(monkeypatch):
    created_memory = []

    class FakeGenericLLM:
        def __init__(self, cfg):
            self.cfg = cfg

    monkeypatch.setattr(evo_module, "GenericLLM", FakeGenericLLM)
    monkeypatch.setattr(
        evo_module,
        "create_memory_op",
        lambda cfg: created_memory.append(cfg) or object(),
    )
    solver = Evolutionary.__new__(Evolutionary)
    solver.cfg = SimpleNamespace(
        operators={
            name: object()
            for name in (
                "draft",
                "improve",
                "debug",
                "crossover",
                "analyze",
                "cross_improve_planner",
            )
        },
        cross_improve={"enabled": True},
        experience={
            "enabled": True,
            "prompt_memory": {"enabled": False, "backend": "legacy"},
        },
        memory="base-memory",
        debug_memory="debug-memory",
    )
    solver.task_desc = "task"
    solver.lower_is_better = False
    solver.logger = SilentLogger()
    solver.prompt_context = {}

    solver.setup_operators()

    assert solver.memory_op is None
    assert created_memory == ["debug-memory"]
    assert solver.task_memory_manager is None
    assert solver.rich_memory_summary_fn is None
    assert solver.cross_improve_planner_fn is not None


def test_agentic_setup_creates_search_brain_and_legacy_fallback(monkeypatch):
    created_memory = []

    class FakeGenericLLM:
        def __init__(self, cfg):
            self.cfg = cfg

    monkeypatch.setattr(evo_module, "GenericLLM", FakeGenericLLM)
    monkeypatch.setattr(
        evo_module,
        "create_memory_op",
        lambda cfg: created_memory.append(cfg) or object(),
    )
    solver = Evolutionary.__new__(Evolutionary)
    solver.cfg = SimpleNamespace(
        operators={
            name: object()
            for name in (
                "draft",
                "improve",
                "debug",
                "crossover",
                "analyze",
                "search_brain",
                "cross_improve_planner",
            )
        },
        cross_improve={
            "enabled": True,
            "planner_mode": "agentic",
            "fallback_to_legacy": True,
        },
        experience={
            "enabled": True,
            "prompt_memory": {"enabled": False, "backend": "legacy"},
        },
        memory="base-memory",
        debug_memory="debug-memory",
    )
    solver.task_desc = "task"
    solver.lower_is_better = False
    solver.logger = SilentLogger()
    solver.prompt_context = {}

    solver.setup_operators()

    assert solver.search_brain_fn is not None
    assert solver.cross_improve_planner_fn is not None
    assert solver.memory_op is None
    assert created_memory == ["debug-memory"]


def test_agentic_planner_failure_falls_back_and_preserves_usage_metrics():
    solver = Evolutionary.__new__(Evolutionary)
    parent = Node(
        id="lgb",
        code=LIGHTGBM_CODE,
        plan="baseline",
        metric=MetricValue(0.7, maximize=True),
        is_buggy=False,
        exec_time=10,
    )
    solver.journal = Journal([parent])
    solver.lower_is_better = False
    solver.task_desc = "task"
    solver.state = EvolutionaryState()
    solver.state.running_time = 0
    solver.logger = SilentLogger()
    solver.cfg = SimpleNamespace(
        cross_improve={
            "enabled": True,
            "planner_mode": "agentic",
            "fallback_to_legacy": True,
            "proposals_per_generation": 1,
        },
        individuals_per_generation=1,
        time_limit_secs=1000,
    )

    def fail_agentic(**kwargs):
        raise AgenticSearchBrainError(
            "agent failed",
            metrics={
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "cumulative_num_llm_calls": 2,
                },
                "model_call_count": 2,
            },
        )

    solver.search_brain_fn = fail_agentic
    solver.cross_improve_planner_fn = lambda **kwargs: (
        [proposal()],
        {
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 30,
                "cumulative_num_llm_calls": 1,
            },
            "planner_validation_attempts": 1,
        },
    )

    planned, metrics = solver._plan_cross_improve_generation()

    assert planned == [proposal()]
    assert metrics["planner_mode"] == "legacy_fallback"
    assert metrics["agentic_failure_reason"] == "agent failed"
    assert metrics["usage"]["total_tokens"] == 45
    assert metrics["usage"]["cumulative_num_llm_calls"] == 3
    assert metrics["agentic_metrics"]["model_call_count"] == 2
