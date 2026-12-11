# SPDX-License-Identifier: Apache-2.0
"""Deadline-aware comparison of interchangeable Draft admissions."""

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
import os
from statistics import median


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
    ttft_s: float | None = None
    first_output: dict[str, tuple[float, float, int]] = field(default_factory=dict)
    prepared: dict[str, tuple[float, tuple[bool, int]]] = field(default_factory=dict)
    ready_history: dict[tuple[bool, int], deque[tuple[float, int]]] = field(
        default_factory=lambda: defaultdict(lambda: deque(maxlen=64)))

    @staticmethod
    def from_env():
        mode = os.getenv("CDB_AV_DRAFT_DEADLINE_MODE", "off")
        if mode == "off":
            return None
        if mode not in ("shadow", "active"):
            raise ValueError("CDB_AV_DRAFT_DEADLINE_MODE must be off, shadow or active")
        objective = os.getenv("CDB_AV_DRAFT_ORDER_OBJECTIVE", "deadline")
        if objective not in ("deadline", "yield", "joint", "tpot"):
            raise ValueError("Invalid CDB_AV_DRAFT_ORDER_OBJECTIVE")
        try:
            if objective == "tpot":
                ttft, tpot = map(float, os.environ["CDB_AV_DRAFT_JOINT_SLO_S"].split(","))
                if min(ttft, tpot) <= 0 or not all(map(math.isfinite, (ttft, tpot))):
                    raise ValueError("invalid TTFT/TPOT budgets")
                return DraftDeadline(mode, tpot, objective=objective, ttft_s=ttft)
            budget = float(os.environ["CDB_AV_DRAFT_DEADLINE_MS"]) / 1000
        except (KeyError, ValueError) as exc:
            option = "CDB_AV_DRAFT_JOINT_SLO_S" if objective == "tpot" else "CDB_AV_DRAFT_DEADLINE_MS"
            raise ValueError(f"Draft deadline objective requires valid {option}") from exc
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("CDB_AV_DRAFT_DEADLINE_MS must be finite and positive")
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
        self.first_output.pop(rid, None)
        self.prepared.pop(rid, None)

    def observe_prepare(self, rid, at, reuse, query):
        self.prepared[rid] = at, (reuse, query.bit_length())

    def observe_tpot_delivery(self, rid, at, proposed, generated, ttft):
        if not proposed:
            self.first_output.setdefault(rid, (at, ttft, generated))
            return
        pending = self.prepared.pop(rid, None)
        if pending is not None and pending[0] < at:
            self.ready_history[pending[1]].append((at - pending[0], generated))

    def prefer_tpot_swap(self, first, second, now, query, first_reuse, second_reuse):
        """Compare the same two rows receiving this and the next service opportunity."""
        if self.target_cycle_s is None or self.ttft_s is None:
            return False

        def estimate(request, reuse):
            history = self.ready_history.get((reuse, query.bit_length()), ())
            initial = self.first_output.get(request.request_id)
            if len(history) < 8 or initial is None:
                return None
            start, ttft, first_tokens = initial
            suffix = request.max_tokens - first_tokens
            if suffix <= 0:
                return None
            delay = median(d for d, _ in history)
            remaining = request.max_tokens - request.num_output_tokens
            delivered = min(remaining, max(1, int(median(n for _, n in history))))
            if delivered <= 0:
                return None
            rounds = (remaining - delivered + delivered - 1) // delivered
            done = now + delay + rounds * self.target_cycle_s
            due = start + self.budget_s * suffix
            if ttft > self.ttft_s:
                due = float("-inf")
            return done, due, delivered / delay

        old = estimate(first, first_reuse)
        new = estimate(second, second_reuse)
        if old is None or new is None:
            return False
        first_done, first_due, first_yield = old
        second_done, second_due, second_yield = new
        old_passes = int(first_done <= first_due) + int(second_done + self.target_cycle_s <= second_due)
        new_passes = int(second_done <= second_due) + int(first_done + self.target_cycle_s <= first_due)
        return new_passes > old_passes and second_yield >= first_yield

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
