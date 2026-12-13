# SPDX-License-Identifier: Apache-2.0
"""Deadline-aware comparison of interchangeable Draft admissions."""

from dataclasses import dataclass, field
from itertools import combinations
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
    _target_rows: int | None = None
    _last_verified: float | None = None
    target_seconds_by_rows: dict[int, float] = field(default_factory=dict)
    objective: str = "deadline"
    service: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    last_delivery: dict[str, tuple[float, int]] = field(default_factory=dict)
    first_draft_service: dict[int, tuple[int, float, float, float, float]] = field(default_factory=dict)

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

    def observe_first_draft(self, prefix, seconds, steps, proposed, committed):
        """Learn only from a completed first Draft and its official Verify."""
        if min(seconds, steps, proposed, committed) <= 0:
            return
        band = (prefix - 1) // 128
        samples, old_s, old_steps, old_k, old_output = self.first_draft_service.get(
            band, (0, seconds, steps, proposed, committed))
        self.first_draft_service[band] = (
            samples+1, self._mean(old_s, seconds), self._mean(old_steps, steps),
            self._mean(old_k, proposed), self._mean(old_output, committed))

    def first_draft_estimate(self, prefix):
        profile = self.first_draft_service.get((prefix - 1) // 128)
        if profile is None or profile[0] < 4:
            return None
        _, seconds, steps, proposed, committed = profile
        return seconds, math.ceil(steps), math.ceil(proposed), committed

    def begin_target(self, at, rows=None):
        self._target_started = at
        self._target_rows = rows

    def forget(self, rid):
        self.last_commit.pop(rid, None)
        self.service.pop(rid, None)
        self.last_delivery.pop(rid, None)

    def observe_commit(self, rid, at, proposed, generated=0):
        if self.objective != "deadline" and proposed and generated:
            calls, steps, tokens = self.service.get(rid, (0, 0, 0))
            self.service[rid] = (calls + 1, steps + proposed, tokens + generated)
        self.last_commit[rid] = (at, proposed)
        if generated:
            self.last_delivery[rid] = (at, generated)
        if proposed and self._target_started is not None:
            elapsed = at - self._target_started
            self.target_s = self._mean(self.target_s, elapsed)
            if self._target_rows is not None and elapsed > 0:
                rows = self._target_rows
                self.target_seconds_by_rows[rows] = self._mean(
                    self.target_seconds_by_rows.get(rows), elapsed)
            self._target_started = None
            self._target_rows = None
            if self._last_verified is not None:
                self.target_cycle_s = self._mean(self.target_cycle_s, at - self._last_verified)
            self._last_verified = at

    def delivery_age(self, rid, now):
        """Seconds per token of the last committed delivery, aged to this decision."""
        delivery = self.last_delivery.get(rid)
        if delivery is None:
            return None
        at, tokens = delivery
        return max(0., now - at) / tokens

    def prefill_would_miss_from_waiting(self, wait_s, ttft_s):
        """Protect arrivals that could still reach their first-token budget."""
        return (self.target_s is not None
                and wait_s + self.target_s <= ttft_s
                and wait_s + 2 * self.target_s + (self.draft_step_s or 0.) > ttft_s)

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


@dataclass(frozen=True)
class DraftDelivery:
    request_id: str
    ready_after_s: float
    expected_tokens: float
    verify_tokens: int = 0


@dataclass
class TargetBatchCost:
    """Service costs for actual settled Target work, grouped by input shape."""

    profiles: dict[tuple[int, int, int], tuple[int, float]] = field(default_factory=dict)

    @staticmethod
    def _shape(rows, verify_inputs, prefill_inputs):
        return rows, (verify_inputs-1)//32, (prefill_inputs+127)//128

    def observe(self, rows, verify_inputs, prefill_inputs, seconds):
        shape = self._shape(rows, verify_inputs, prefill_inputs)
        count, previous = self.profiles.get(shape, (0, seconds))
        self.profiles[shape] = count+1, DraftDeadline._mean(previous, seconds)

    def estimate(self, rows, verify_inputs, prefill_inputs):
        profile = self.profiles.get(self._shape(rows, verify_inputs, prefill_inputs))
        return profile[1] if profile is not None and profile[0] >= 4 else None


@dataclass
class TargetCompositionCosts:
    profiles: dict[tuple[int, int, int, int], tuple[int, float]] = field(default_factory=dict)

    @staticmethod
    def shape(verify, prefill):
        return len(verify), len(prefill), (sum(verify)+7)//8, (sum(prefill)+127)//128

    def observe(self, verify_rows, prefill_rows, verify_inputs, prefill_inputs, elapsed):
        key = verify_rows, prefill_rows, (verify_inputs+7)//8, (prefill_inputs+127)//128
        count, previous = self.profiles.get(key, (0, elapsed))
        self.profiles[key] = count+1, DraftDeadline._mean(previous, elapsed)

    def estimate(self, verify, prefill):
        sample = self.profiles.get(self.shape(verify, prefill))
        return sample[1] if sample and sample[0] >= 4 else None


    def estimate_ordinary_mix(self, verify, prompt):
        """Use settled no-rebuild samples from the same prompt-length band."""
        shape = self.shape(verify, (prompt,))
        profile = self.profiles.get(shape)
        if profile and profile[0] >= 4:
            return profile[1]
        rows, _, verify_band, prompt_band = shape
        nearby = [(count, seconds) for (v, p, work, size), (count, seconds)
                  in self.profiles.items()
                  if (v, p, size) == (rows, 1, prompt_band) and abs(work - verify_band) <= 1]
        return max(seconds for _, seconds in nearby) if sum(n for n, _ in nearby) >= 4 else None


def price_early_prefill(*, pure, mixed, followup, releases_in, first_slack, verify_slack,
                        draining):
    """Compare first-token gain with postponing the final Verify of a full batch."""
    end = mixed + followup
    if releases_in <= end - pure:
        return False
    earliest_normal_prefill = releases_in + mixed
    if not draining and not any(mixed <= slack < earliest_normal_prefill
                                for slack in first_slack):
        return False
    delays = (mixed,) * (len(verify_slack) - 1) + (end,)
    return not any(pure <= slack < delay
                   for delay, thresholds in zip(delays, verify_slack, strict=True)
                   for slack in thresholds)


def price_target_compositions(cost, verify, prefill, *, feasible, baseline, gap,
                              verify_slack, prefill_slack):
    """Compare two Target batches that complete the same known work."""
    def quote(first_prefill):
        split = len(verify) - first_prefill
        first = cost.estimate(verify[:split], prefill[:first_prefill])
        second = cost.estimate(verify[split:], prefill[first_prefill:])
        if first is None or second is None:
            return None
        end = first + gap + second
        delays = (first,) * split + (end,) * first_prefill
        delays += (first,) * first_prefill + (end,) * (len(prefill) - first_prefill)
        return end, delays

    if baseline not in feasible:
        return None
    original = quote(baseline)
    if original is None:
        return None
    slack = (*verify_slack, *prefill_slack)
    choices = []
    for count in feasible:
        option = quote(count)
        if option is None or option[0] >= original[0]:
            continue
        if any(before <= deadline < after
               for before, after, thresholds in zip(original[1], option[1], slack, strict=True)
               for deadline in thresholds):
            continue
        choices.append((option[0], abs(count - baseline), count))
    return min(choices)[-1] if choices else None


@dataclass(frozen=True)
class TargetOrderPrice:
    mixed_seconds: float
    verify_first_seconds: float
    mixed_ttft: float
    verify_first_ttft: float
    protects_ttft: bool

    @property
    def prefer_verify_first(self):
        return not self.protects_ttft and self.verify_first_seconds < self.mixed_seconds


def price_target_orders(costs, *, second_rows, second_inputs, extra_verify_inputs,
                        prefill_inputs, immediate_mixed, immediate_verify,
                        draft_seconds, waiting_seconds, ttft_limits):
    """Compare the time to serve the same Prefill and Verify work in either order."""
    later_verify = costs.estimate(second_rows + 1, second_inputs + extra_verify_inputs, 0)
    later_prefill = costs.estimate(second_rows, second_inputs, prefill_inputs)
    if later_verify is None or later_prefill is None:
        return None
    mixed_seconds = immediate_mixed + draft_seconds + later_verify
    verify_first_seconds = draft_seconds + immediate_verify + later_prefill
    mixed_ttft = waiting_seconds + immediate_mixed
    verify_first_ttft = waiting_seconds + verify_first_seconds
    protects = any(mixed_ttft <= cutoff < verify_first_ttft for cutoff in ttft_limits)
    return TargetOrderPrice(mixed_seconds, verify_first_seconds, mixed_ttft,
                            verify_first_ttft, protects)


@dataclass
class TargetBatchObservation:
    """Only settle after the scheduler has officially applied every output row."""

    verify: tuple[str, ...]
    prefill: tuple[str, ...]
    verify_inputs: int
    prefill_inputs: int
    started: float
    received: dict[str, int] = field(default_factory=dict)

    def settle(self, costs, at):
        seconds = at-self.started
        if seconds <= 0 or self.received.keys() != set((*self.verify, *self.prefill)):
            return None
        costs.observe(len(self.verify), self.verify_inputs, self.prefill_inputs, seconds)
        return dict(verify=self.verify, prefill=self.prefill, verify_inputs=self.verify_inputs,
                    prefill_inputs=self.prefill_inputs, elapsed_ms=seconds*1000,
                    committed=sum(self.received.values()))


@dataclass(frozen=True)
class PhaseChoice:
    draft_wait_s: float
    verify_requests: tuple[str, ...]
    tokens_per_s: float


def projected_tokens(history, proposed, remaining):
    """Estimate committed output using this stream's observed accept count."""
    if history is None or proposed < 0 or remaining < 1:
        return None
    calls, candidates, tokens = history
    if calls < 1 or candidates < 1 or tokens < calls:
        return None
    accepted_per_candidate = min(1.0, (tokens - calls) / candidates)
    return min(remaining, 1.0 + accepted_per_candidate * proposed)


def prefer_draft(
    *, immediate_tokens, target_seconds, waiting_budget_seconds, spare_rows, deliveries,
    current_rows=0, target_seconds_by_rows=None, spare_verify_tokens=None,
):
    """Require a throughput gain before spending available Ready wait on Draft.

    Output estimates are per request from accepted work. Concurrent Draft rows
    become available at different times, so use the elapsed completion time of
    the latest included row. The actual scheduler still validates each row.
    """
    if (not math.isfinite(target_seconds) or target_seconds <= 0 or spare_rows <= 0
            or not math.isfinite(immediate_tokens) or immediate_tokens < 0
            or not math.isfinite(waiting_budget_seconds) or waiting_budget_seconds <= 0):
        return None
    baseline = immediate_tokens / target_seconds
    eligible = [row for row in deliveries
                if 0 < row.ready_after_s <= waiting_budget_seconds
                and math.isfinite(row.expected_tokens) and row.expected_tokens > 0]
    if len({row.request_id for row in eligible}) != len(eligible):
        raise ValueError("Draft delivery requests must be unique")
    best = None
    for wait in sorted({row.ready_after_s for row in eligible}):
        ready = sorted((row for row in eligible if row.ready_after_s <= wait),
                       key=lambda row: (-row.expected_tokens, row.request_id))
        if spare_verify_tokens is None:
            choices = (tuple(ready[:spare_rows]),)
        else:
            choices = (
                group for size in range(1, min(len(ready), spare_rows) + 1)
                for group in combinations(ready, size)
                if sum(row.verify_tokens for row in group) <= spare_verify_tokens)
        for group in choices:
            verify_seconds = target_seconds
            if target_seconds_by_rows is not None:
                verify_seconds = target_seconds_by_rows.get(current_rows + len(group))
                if verify_seconds is None or not math.isfinite(verify_seconds) or verify_seconds <= 0:
                    continue
            throughput = (immediate_tokens + sum(row.expected_tokens for row in group)) / (
                verify_seconds + wait)
            if throughput > (baseline if best is None else best.tokens_per_s):
                best = PhaseChoice(wait, tuple(row.request_id for row in group), throughput)
    return best
