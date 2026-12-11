"""Stop a run early when it will not finish within the session's time budget (ADR-0007)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    """The forecast end of the run lies beyond the budget."""


@dataclass
class TimeBudget:
    """Forecast = time so far + remaining steps at the measured pace + remaining evaluations.

    ``check`` does nothing until ``warmup_steps`` steps are done, so the slow first steps
    (data-loader start, cuDNN autotuning) do not distort the pace.
    """

    limit_s: float
    total_steps: int
    warmup_steps: int = 200
    started: float = field(default_factory=time.monotonic)
    _pace_from: tuple[int, float] | None = None
    eval_seconds: list[float] = field(default_factory=list)

    def step_done(self, step: int, now: float | None = None) -> None:
        """Call after every step; ``step`` is the number of steps finished."""
        now = time.monotonic() if now is None else now
        if self._pace_from is None and step >= max(1, self.warmup_steps // 4):
            self._pace_from = (step, now)

    def eval_done(self, seconds: float) -> None:
        self.eval_seconds.append(seconds)

    def seconds_per_step(self, step: int, now: float) -> float | None:
        if self._pace_from is None or step <= self._pace_from[0]:
            return None
        first_step, first_time = self._pace_from
        return (now - first_time) / (step - first_step)

    def forecast(self, step: int, evals_left: int, now: float | None = None) -> float | None:
        """Forecast total seconds of the run, or None while the pace is unknown."""
        now = time.monotonic() if now is None else now
        pace = self.seconds_per_step(step, now)
        if pace is None:
            return None
        eval_s = max(self.eval_seconds) if self.eval_seconds else 0.0
        return (now - self.started) + pace * (self.total_steps - step) + eval_s * evals_left

    def check(self, step: int, evals_left: int, now: float | None = None) -> float | None:
        if step < self.warmup_steps:
            return None
        total = self.forecast(step, evals_left, now)
        if total is not None and total > self.limit_s:
            raise BudgetExceeded(
                f"forecast {total / 3600:.2f} h for the whole run is over the budget of "
                f"{self.limit_s / 3600:.2f} h (at step {step} of {self.total_steps})"
            )
        return total
