"""Read-only progress reporting matching native TRL AsyncGRPO's stop criterion.

Use newline-delimited output for nohup logs. Never modify Trainer state, the
epoch-stop callback, scheduler, or the native optimizer-step safety ceiling.
"""
from __future__ import annotations

from dataclasses import dataclass
import time


@dataclass(frozen=True)
class Progress:
    unit: str
    done: int
    total: int
    trained_groups: int | None = None
    dropped_only_groups: int | None = None


def snapshot(trainer, state):
    """Read the same counters as upstream TRL 1.15 / 1.18 _EpochStopCallback."""
    target = getattr(trainer, "_epoch_stop_groups", None)
    if target is None:
        # Explicit --max-steps (including async-pilot) is genuinely step-driven.
        return Progress("steps", state.global_step, state.max_steps)
    trained = trainer._trained_groups
    # v1.15 counts trained groups only; v1.18 counts their union with drops.
    dropped = getattr(trainer, "_dropped_groups", set())
    before = trainer._groups_before_resume
    return Progress("groups", before + len(trained | dropped), target,
                    len(trained), len(dropped - trained))


def duration(seconds):
    n = max(0, int(seconds))
    h, rem = divmod(n, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def render(progress, *, step, elapsed, rate=None):
    percent = min(100.0, 100 * progress.done / max(1, progress.total))
    remaining = max(0, progress.total - progress.done)
    eta = ("00:00:00" if remaining == 0 else
           duration(remaining / rate) if rate and rate > 0 else "--:--:--")
    rate_text = f"{rate * 3600:.1f}/h" if rate and rate > 0 else "warming-up"
    line = (f"[MAESTRO/Async progress] {progress.unit}={progress.done}/{progress.total} "
            f"({percent:.2f}%) | step={step} | elapsed={duration(elapsed)} "
            f"| ETA={eta} | {progress.unit}_rate={rate_text}")
    if progress.trained_groups is not None:
        line += (f" | trained_groups={progress.trained_groups} "
                 f"| dropped_only_groups={progress.dropped_only_groups}")
    return line


class ProgressClock:
    """Use post-first-step throughput for ETA, not cold kernel compilation."""
    def __init__(self, started):
        self.started = started
        self.baseline = None

    def update(self, progress, step, now):
        rate = None
        if self.baseline is not None:
            count, stamp = self.baseline
            if now > stamp and progress.done > count:
                rate = (progress.done - count) / (now - stamp)
        line = render(progress, step=step, elapsed=now - self.started, rate=rate)
        if self.baseline is None and step > 0:
            self.baseline = (progress.done, now)
        return line


def add_progress_callback(trainer):
    # Imported only for actual training; the pure counter/ETA tests are CPU-only.
    from transformers import TrainerCallback

    class AsyncProgressCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                self.clock = ProgressClock(time.monotonic())
                print(self.clock.update(snapshot(trainer, state), state.global_step,
                                        time.monotonic()), flush=True)

        def on_step_end(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                print(self.clock.update(snapshot(trainer, state), state.global_step,
                                        time.monotonic()), flush=True)

    trainer.add_callback(AsyncProgressCallback())
