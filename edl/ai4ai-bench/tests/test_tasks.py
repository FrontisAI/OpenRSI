from __future__ import annotations

from rsi.overlay import TASK_RUNTIME_CONTRACTS
from rsi.tasks import PROTOCOL_VERSION, TASKS


def test_all_eight_tasks_have_v6_mode_and_timing_contracts() -> None:
    assert PROTOCOL_VERSION == "6.0"
    assert len(TASKS) == len(TASK_RUNTIME_CONTRACTS) == 8
    assert set(TASKS) == set(TASK_RUNTIME_CONTRACTS)
    for name, spec in TASKS.items():
        timing = spec.timing_profile()
        contract = TASK_RUNTIME_CONTRACTS[name]
        assert contract["primary_work_unit"]
        assert timing.agent_target_seconds < timing.agent_watchdog_seconds
        assert (
            timing.optimization_seconds + timing.checkpoint_reserve_seconds
            < timing.training_watchdog_seconds
        )
        assert timing.evaluation_expected_seconds <= timing.evaluation_watchdog_seconds
        assert timing.formal_optimization_seconds > timing.optimization_seconds
        assert timing.execution_mode == contract["execution_mode"]


def test_four_hour_admission_allows_each_complete_phase_to_start() -> None:
    for spec in TASKS.values():
        timing = spec.timing_profile()
        # Search policy admits a new node whenever positive global time remains,
        # then lets that already-admitted node finish after the four-hour mark.
        # Therefore cumulative expected costs are not a hard ceiling; each
        # baseline/candidate must merely be individually startable.
        assert timing.baseline_admission_seconds < 14_400, spec.name
        assert timing.candidate_admission_seconds < 14_400, spec.name
