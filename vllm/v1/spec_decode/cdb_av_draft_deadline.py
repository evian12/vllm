# SPDX-License-Identifier: Apache-2.0
"""Deadline-aware comparison of interchangeable Draft admissions."""

from dataclasses import dataclass, field
import math
import os


@dataclass
class DraftDeadline:
    mode: str
    budget_s: float
    last_commit: dict[str, tuple[float, int]] = field(default_factory=dict)
    draft_step_s: float | None = None
    target_s: float | None = None
    target_cycle_s: float | None = None
    _target_started: float | None = None
    _last_verified: float | None = None
    objective: str = "deadline"
    service: dict[str, tuple[int, int, int]] = field(default_factory=dict)

    @staticmethod
    def from_env():
        mode = os.getenv("CDB_AV_DRAFT_DEADLINE_MODE", "off")
        if mode == "off":
            return None
        if mode not in ("shadow", "active"):
            raise ValueError("CDB_AV_DRAFT_DEADLINE_MODE must be off, shadow or active")
        try:
            budget = float(os.environ["CDB_AV_DRAFT_DEADLINE_MS"]) / 1000
        except (KeyError, ValueError) as exc:
            raise ValueError("Draft deadlines require CDB_AV_DRAFT_DEADLINE_MS") from exc
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("CDB_AV_DRAFT_DEADLINE_MS must be finite and positive")
        objective = os.getenv("CDB_AV_DRAFT_ORDER_OBJECTIVE", "deadline")
        if objective not in ("deadline", "yield", "joint"):
            raise ValueError("CDB_AV_DRAFT_ORDER_OBJECTIVE must be deadline, yield or joint")
        return DraftDeadline(mode, budget, objective=objective)

    @staticmethod
    def _mean(previous, observed):
        if observed <= 0:
            return previous
        return observed if previous is None else previous + (observed - previous) / 16

    def observe_step(self, elapsed):
        self.draft_step_s = self._mean(self.draft_step_s, elapsed)

    def begin_target(self, at):
        self._target_started = at

    def forget(self, rid):
        self.last_commit.pop(rid, None)
        self.service.pop(rid, None)

    def observe_commit(self, rid, at, proposed, generated=0):
        if self.objective != "deadline" and proposed and generated:
            calls, steps, tokens = self.service.get(rid, (0, 0, 0))
            self.service[rid] = (calls + 1, steps + proposed, tokens + generated)
        self.last_commit[rid] = (at, proposed)
        if proposed and self._target_started is not None:
            self.target_s = self._mean(self.target_s, at - self._target_started)
            self._target_started = None
            if self._last_verified is not None:
                self.target_cycle_s = self._mean(self.target_cycle_s, at - self._last_verified)
            self._last_verified = at

    def estimated_completion_time(self, rid, remaining):
        """Estimate solo completion time from prior committed service."""
        calls, drafts, output = self.service.get(rid, (0, 0, 0))
        if (calls < 3 or not drafts or output < calls
                or self.draft_step_s is None or self.target_s is None):
            return None
        return remaining * (calls * self.target_s + drafts * self.draft_step_s) / output

    def prefer_swap(self, first, second, now):
        if (self.draft_step_s is None or self.target_s is None
                or self.target_cycle_s is None or first not in self.last_commit
                or second not in self.last_commit):
            return False
        first_at, first_k = self.last_commit[first]
        second_at, second_k = self.last_commit[second]
        if first_k < 1 or second_k < 1:
            return False

        def lateness(commit_at, k, wait=0.0):
            return now + wait + self.draft_step_s * k + self.target_s - commit_at - self.budget_s

        first_now = lateness(first_at, first_k)
        second_now = lateness(second_at, second_k)
        old_misses = int(first_now > 0) + int(second_now + self.target_cycle_s > 0)
        new_misses = int(second_now > 0) + int(first_now + self.target_cycle_s > 0)
        if self.objective == "deadline":
            return new_misses < old_misses
        if first not in self.service or second not in self.service:
            return False

        def delivery_rate(rid):
            calls, steps, tokens = self.service[rid]
            return tokens / (calls * self.target_s + steps * self.draft_step_s)

        first_rate = delivery_rate(first)
        second_rate = delivery_rate(second)
        if self.objective == "yield":
            return second_rate > first_rate
        return (new_misses <= old_misses and second_rate >= first_rate
                and (new_misses < old_misses or second_rate > first_rate))
