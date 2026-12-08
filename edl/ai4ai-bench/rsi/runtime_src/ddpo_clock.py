"""Fixed DDPO bootstrap: observe real optimizer updates, independently of recipe logs."""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import runpy
import sys
import time


class TrainingClock:
    def __init__(self, now=time.time):
        self.now = now
        self.last_update = None
        self.updates = 0
        self.update_intervals = deque(maxlen=32)
        self.unit_seconds = deque(maxlen=8)
        self.stop_reason = None

    def updated(self, *_args, **_kwargs):
        current = self.now()
        if self.last_update is not None:
            self.update_intervals.append(current - self.last_update)
        self.last_update = current
        self.updates += 1

    def snapshot(self):
        return dict(updates=self.updates, last_update_unix=self.last_update,
                    update_intervals=list(self.update_intervals),
                    unit_seconds=list(self.unit_seconds), stop_reason=self.stop_reason)


_clock = None


def timed_epochs(first_epoch=0):
    """Deadline-only baseline loop; measure whole epochs without resetting trainer state."""
    deadline = json.loads(Path(os.environ.get(
        'RSI_DEADLINE_FILE', '/out/runtime-deadline.json')).read_text())
    stop = float(deadline['optimization_deadline_unix'])
    epoch = first_epoch
    previous = 0.0
    while time.time() + max(5.0, previous * 1.15) < stop:
        started = time.time()
        yield epoch
        previous = time.time() - started
        if _clock is not None:
            _clock.unit_seconds.append(previous)
        epoch += 1
    if _clock is not None:
        _clock.stop_reason = 'deadline'


def validate_clock(payload, optimization_deadline):
    """Do not let export/cleanup time conceal an early last optimizer update."""
    if payload.get('stop_reason') == 'epoch_ceiling':
        raise ValueError('DDPO exhausted an epoch ceiling before its deadline')
    last = payload.get('last_update_unix')
    if not isinstance(last, (int, float)) or payload.get('updates', 0) < 1:
        raise ValueError('DDPO has no observed optimizer update')
    import math
    durations = [float(v) for v in [*payload.get('unit_seconds', []),
                                  *payload.get('update_intervals', [])]
                 if isinstance(v, (int, float)) and math.isfinite(v) and v > 0]
    # A small fixed stop margin plus an actually observed complete-work interval;
    # never reuse the baseline's 180-second throughput guess as an exit allowance.
    tolerance = 30.0 + 1.25 * max(durations, default=0.0) + 5.0
    if not math.isfinite(last) or last < optimization_deadline - tolerance:
        raise ValueError('DDPO last optimizer update ended too early for the measured work interval')
    return tolerance


def main():
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook
    global _clock
    sys.modules['_rsi_runtime.ddpo_clock'] = sys.modules[__name__]
    _clock = TrainingClock()
    handle = register_optimizer_step_post_hook(_clock.updated)
    script, *arguments = sys.argv[1:]
    output = Path(os.environ['OUTPUT_DIR']) / 'ddpo-training-clock.json'
    sys.argv = [script, *arguments]
    sys.path.insert(0, str(Path(script).resolve().parent))
    try:
        runpy.run_path(script, run_name='__main__')
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        handle.remove()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(_clock.snapshot(), indent=2) + '\n')
        temporary.replace(output)


if __name__ == '__main__':
    main()
