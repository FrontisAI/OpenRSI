"""Public method-plugin API. This file is controller-owned and read-only at runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class ProtocolError(RuntimeError):
    """The method violated the fixed lifecycle contract."""


class ExternalTermination(ProtocolError):
    """The runtime received an external termination signal."""


@dataclass(frozen=True)
class Deadline:
    started_unix: float
    optimization_unix: float
    checkpoint_unix: float
    hard_unix: float

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "Deadline":
        value = cls(
            started_unix=float(payload["started_unix"]),
            optimization_unix=float(payload["optimization_deadline_unix"]),
            checkpoint_unix=float(payload["checkpoint_deadline_unix"]),
            hard_unix=float(payload["hard_deadline_unix"]),
        )
        if not (
            value.started_unix
            < value.optimization_unix
            < value.checkpoint_unix
            < value.hard_unix
        ):
            raise ProtocolError("runtime deadlines are missing or out of order")
        return value


@dataclass(frozen=True)
class TaskContext:
    task: str
    gpu: str
    assets_dir: Path
    work_dir: Path
    seed: int
    deadline: Deadline
    execution_mode: str
    primary_work_unit: str
    contract: Mapping[str, Any]


@dataclass(frozen=True)
class ExecutionPlan:
    """One long-lived task process launched exactly once by the controller.

    ``environment`` contains learning-method choices only.  The controller
    overwrites lifecycle variables such as output paths, deadlines, schedule
    ceilings and checkpoint cadence after this plan is returned.
    """

    command: tuple[str, ...]
    environment: Mapping[str, str]


class CandidateMethodContract:
    """Learning-method interface shared by the baseline and every candidate."""

    def __init__(self, context: TaskContext):
        self.context = context

    def execution_plan(self) -> ExecutionPlan:
        """Return one continuous training or finite-construction process."""

        raise NotImplementedError
