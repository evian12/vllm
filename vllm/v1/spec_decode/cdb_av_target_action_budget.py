# SPDX-License-Identifier: Apache-2.0
"""Compare proved dispatch paths using request deadlines and residual service demand."""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import accumulate
from math import isfinite


@dataclass(frozen=True)
class Budget:
    ttft_s: float
    tpot_s: float
    e2e_s: float


@dataclass(frozen=True)
class Stream:
    arrived_s: float
    output_tokens: int
    delivered_tokens: int = 0
    first_at_s: float | None = None
    first_tokens: int = 0
    last_at_s: float | None = None
    completed_at_s: float | None = None

    def delivered(self, at: float, tokens: int) -> "Stream":
        if (tokens <= 0 or self.delivered_tokens + tokens > self.output_tokens
                or at < (self.last_at_s if self.last_at_s is not None else self.arrived_s)):
            raise ValueError("Delivery exceeds the request budget or precedes its stream")
        first = self.first_at_s is None
        return replace(self, delivered_tokens=self.delivered_tokens + tokens,
                       first_at_s=at if first else self.first_at_s,
                       first_tokens=tokens if first else self.first_tokens, last_at_s=at)

    def completed(self, at: float) -> "Stream":
        if self.delivered_tokens != self.output_tokens or self.last_at_s is None or at < self.last_at_s:
            raise ValueError("Completion must follow all formal output tokens")
        return replace(self, completed_at_s=at)


@dataclass(frozen=True)
class Outcome:
    end_s: float
    # Predicted formal output frames. The candidate's execution already passed
    # the resource preflight. Keep every other request in the common snapshot.
    deliveries: tuple[tuple[str, float, int], ...]


@dataclass(frozen=True)
class Evaluation:
    immediate_tok_s: float
    unattainable_output: int
    qualified_completed_output: int
    prefix_deficit_by_rate: tuple[float, ...]

    def dominates(self, other: "Evaluation") -> bool:
        if len(self.prefix_deficit_by_rate) != len(other.prefix_deficit_by_rate):
            raise ValueError("Compare action paths using the same service capacity estimates")
        lhs = (self.immediate_tok_s, self.qualified_completed_output, -self.unattainable_output,
               *(-x for x in self.prefix_deficit_by_rate))
        rhs = (other.immediate_tok_s, other.qualified_completed_output, -other.unattainable_output,
               *(-x for x in other.prefix_deficit_by_rate))
        return all(a >= b - 1e-9 for a, b in zip(lhs, rhs, strict=True)) and any(
            a > b + 1e-9 for a, b in zip(lhs, rhs, strict=True))


def _deadlines(stream: Stream, budget: Budget, now: float):
    first_due = stream.arrived_s + budget.ttft_s
    end_due = stream.arrived_s + budget.e2e_s
    remaining = stream.output_tokens - stream.delivered_tokens
    if stream.first_at_s is None:
        if now > min(first_due, end_due) or stream.output_tokens < 2:
            return None
        # Unstarted work reserves a first-token slot and one remaining claim.
        # Its latest permissible first time is optimistic until a path emits it.
        first_due = min(first_due, end_due)
        tail_due = min(end_due, first_due + budget.tpot_s * (remaining - 1))
        return [(first_due, 1), (tail_due, remaining - 1)]
    suffix = stream.output_tokens - stream.first_tokens
    if stream.first_at_s > first_due or suffix <= 0:
        return None
    if remaining:
        due = min(end_due, stream.first_at_s + budget.tpot_s * suffix)
        return None if now > due else [(due, remaining)]
    # For an observed stream use SSE completion and last content independently.
    last = stream.last_at_s
    end = stream.completed_at_s if stream.completed_at_s is not None else last
    assert last is not None and end is not None
    tpot = (last - stream.first_at_s) / suffix
    return [] if end - stream.arrived_s <= budget.e2e_s and tpot <= budget.tpot_s else None


def assess(streams: dict[str, Stream], budget: Budget, now: float, action: Outcome,
           rates_tok_s: tuple[float, ...]) -> Evaluation:
    """Measure candidate output and optimistic post-action shared-capacity pressure."""
    if (action.end_s <= now or not rates_tok_s
            or any(rate < 0 or not isfinite(rate) for rate in rates_tok_s)):
        raise ValueError("Use a nonempty action interval and finite service rates")
    projected = streams.copy()
    tokens = 0
    for rid, at, count in action.deliveries:
        if not now <= at <= action.end_s:
            raise ValueError("Candidate delivered outside its action interval")
        projected[rid] = projected[rid].delivered(at, count)
        tokens += count

    unattainable = qualified = 0
    claims = []
    for stream in projected.values():
        pending = _deadlines(stream, budget, action.end_s)
        if pending is None:
            unattainable += stream.output_tokens
        elif not pending:
            qualified += stream.output_tokens
        else:
            claims.extend(pending)
    deficits = [0.] * len(rates_tok_s)
    demand = 0
    for due, remaining in sorted(claims):
        demand += remaining
        ahead = max(0., due - action.end_s)
        for index, rate in enumerate(rates_tok_s):
            deficits[index] = max(deficits[index], demand - rate * ahead)
    return Evaluation(tokens / (action.end_s - now), unattainable, qualified, tuple(deficits))


def assess_same_end(streams, budget, now, actions, rates):
    """Score equal-duration batches, sharing the deadlines of requests they leave unchanged."""
    if not actions:
        raise ValueError("Shared scoring requires at least one action")
    end = actions[0].end_s
    if (end <= now or any(action.end_s != end for action in actions)
            or not rates or any(rate < 0 or not isfinite(rate) for rate in rates)):
        raise ValueError("Shared scoring requires an equal positive action interval and valid rates")
    claims = {rid: _deadlines(stream, budget, end) for rid, stream in streams.items()}
    unattainable = sum(streams[rid].output_tokens for rid, due in claims.items() if due is None)
    qualified = sum(streams[rid].output_tokens for rid, due in claims.items() if due == [])
    pending = Counter()
    for due in claims.values():
        for deadline, count in due or ():
            pending[deadline] += count

    changes = []
    for action in actions:
        changed = {}
        tokens = 0
        for rid, at, count in action.deliveries:
            if not now <= at <= end:
                raise ValueError("Candidate delivered outside its action interval")
            changed[rid] = changed.get(rid, streams[rid]).delivered(at, count)
            tokens += count
        late, done, deltas = unattainable, qualified, Counter()
        for rid, stream in changed.items():
            previous = claims[rid]
            current = _deadlines(stream, budget, end)
            count = stream.output_tokens
            late += count * ((current is None) - (previous is None))
            done += count * ((current == []) - (previous == []))
            for deadline, demand in previous or ():
                deltas[deadline] -= demand
            for deadline, demand in current or ():
                deltas[deadline] += demand
                pending.setdefault(deadline, 0)
        changes.append((tokens, late, done, deltas))

    deadlines = sorted(pending)
    indices = {deadline: index for index, deadline in enumerate(deadlines)}
    backlogs = list(accumulate(pending[deadline] for deadline in deadlines))
    offsets = [max(0.0, deadline - end) for deadline in deadlines]
    curves = [[demand - rate * delay for demand, delay in zip(backlogs, offsets, strict=True)]
              for rate in rates]

    result = []
    for tokens, late, done, deltas in changes:
        updates = sorted((indices[deadline], delta) for deadline, delta in deltas.items() if delta)
        deficits = []
        for curve in curves:
            start, correction, peak = 0, 0, 0.0
            for index, delta in updates:
                if index > start:
                    peak = max(peak, max(curve[start:index]) + correction)
                start, correction = index, correction + delta
            if start < len(curve):
                peak = max(peak, max(curve[start:]) + correction)
            deficits.append(peak)
        result.append(Evaluation(tokens / (end - now), late, done, tuple(deficits)))
    return result
