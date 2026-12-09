"""DDPO regression cases: faster candidates must not finish at 16 epochs."""
from dataclasses import replace

import pytest

from rsi.overlay import TASK_RUNTIME_CONTRACTS
from rsi.runtime_src.api import Deadline, TaskContext, ProtocolError
from rsi.runtime_src.ddpo_clock import TrainingClock, validate_clock
from rsi.runtime_src.executor import ExecutionResult, _schedule_environment
from rsi.runtime_src.protocol import _validate_runtime
from rsi.search import resolved_schedule_environment


def context(tmp_path, task='ddpo_sd15_aesthetic'):
    return TaskContext(task, '0', tmp_path, tmp_path, 43,
                       Deadline(1000, 1540, 1600, 1900), 'fixed_time_training',
                       'sampling_epoch', TASK_RUNTIME_CONTRACTS[task])


def result(clock, finished=1590):
    return ExecutionResult(1000, finished, 0, False, ('trainer',), {}, {},
                           16, 'checkpoint', '', {}, clock)


def test_ddpo_safety_ceiling_is_independent_of_schedule_hint(tmp_path):
    c = context(tmp_path)
    values = _schedule_environment(c)
    assert values == resolved_schedule_environment(dict(c.contract), 540)
    assert int(values['NUM_EPOCHS']) > 1_000_000
    assert values['RSI_SCHEDULE_NUM_EPOCHS'] == '16'
    longer = replace(c, deadline=Deadline(1000, 3400, 3580, 4000))
    assert _schedule_environment(longer)['RSI_SCHEDULE_NUM_EPOCHS'] == '54'


@pytest.mark.parametrize('last', [1425.7, 1332.8])
def test_real_early_cases_are_rejected_even_after_long_export(tmp_path, last):
    clock = dict(updates=32, last_update_unix=last, update_intervals=[2, 26, 2, 26])
    with pytest.raises(ProtocolError, match='last optimizer update ended too early'):
        _validate_runtime(result(clock), context(tmp_path))


def test_one_measured_long_unit_may_not_fit(tmp_path):
    clock = dict(updates=32, last_update_unix=1440, unit_seconds=[100],
                 update_intervals=[2, 2])
    _validate_runtime(result(clock), context(tmp_path))


def test_explicit_epoch_exhaustion_rejected_even_near_deadline(tmp_path):
    clock = dict(updates=32, last_update_unix=1538, stop_reason='epoch_ceiling')
    with pytest.raises(ProtocolError, match='exhausted an epoch ceiling'):
        _validate_runtime(result(clock), context(tmp_path))


def test_observed_updates_not_process_exit_or_waiting(tmp_path):
    with pytest.raises(ProtocolError, match='no observed optimizer update'):
        _validate_runtime(result({}), context(tmp_path))
    clock = dict(updates=224, last_update_unix=1520, update_intervals=[2.3] * 12)
    _validate_runtime(result(clock), context(tmp_path))


def test_other_tasks_keep_original_schedule_and_validator(tmp_path):
    c = context(tmp_path, 'dpo_preference_alignment')
    assert _schedule_environment(c) == {'MAX_STEPS': '512'}
    _validate_runtime(result({}, finished=1538), c)


def test_clock_measures_real_intervals_and_bounds_history():
    now = iter(range(100))
    clock = TrainingClock(lambda: next(now))
    for _ in range(100):
        clock.updated()
    data = clock.snapshot()
    assert data['updates'] == 100
    assert data['last_update_unix'] == 99
    assert data['update_intervals'] == [1] * 32


def test_nonfinite_observation_is_rejected():
    with pytest.raises(ValueError):
        validate_clock(dict(updates=1, last_update_unix=float('nan')), 1540)


def test_bootstrap_observes_real_torch_updates_without_changing_entry_semantics(tmp_path):
    import json
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import sys

    pytest.importorskip('torch')
    package = tmp_path / '_rsi_runtime'
    package.mkdir()
    (package / '__init__.py').write_text('')
    from rsi.runtime_src import ddpo_clock
    shutil.copyfile(ddpo_clock.__file__, package / 'ddpo_clock.py')
    source = tmp_path / 'algorithm.py'
    source.write_text('''import torch
from _rsi_runtime import ddpo_clock
assert ddpo_clock._clock is not None
p = torch.nn.Parameter(torch.tensor(1.0))
optimizer = torch.optim.SGD([p], lr=0.1)
for _ in range(3):
    optimizer.zero_grad()
    (p ** 2).backward()
    optimizer.step()
assert p.item() < 1.0
''')
    output = tmp_path / 'out'
    completed = subprocess.run(
        [sys.executable, '-m', '_rsi_runtime.ddpo_clock', str(source)],
        env={**os.environ, 'PYTHONPATH': str(tmp_path), 'OUTPUT_DIR': str(output)},
        capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    clock = json.loads((output / 'ddpo-training-clock.json').read_text())
    assert clock['updates'] == 3
    assert len(clock['update_intervals']) == 2
    assert clock['last_update_unix'] > 0
