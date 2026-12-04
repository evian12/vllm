# SPDX-License-Identifier: Apache-2.0
"""Learn the cost and yield of continuing Draft before the next Target batch."""

from functools import partial
from math import prod
from time import monotonic, monotonic_ns, time

from vllm.v1.spec_decode.cdb_av_target_preflight import preview_target


class Samples:
    def __init__(self):
        self.values = {}

    def add(self, key, observation):
        total, count = self.values.get(key, (0.0, 0))
        self.values[key] = (total + observation, count + 1)

    def mean(self, key):
        total, count = self.values.get(key, (0.0, 0))
        return total / count if count else None

    def shape_time(self, rows, has_prefill):
        if not self.values:
            return None
        key = min(self.values, key=lambda k: (k[1] != has_prefill, abs(k[0] - rows)))
        return self.mean(key)


class PrefillCost:
    """Fit Target duration to Prefill input tokens at each observed batch width."""

    def __init__(self):
        self.points = {}

    def observe(self, rows, tokens, elapsed):
        if not tokens:
            return
        n, sx, sy, sxx, sxy, low, high, fastest = self.points.get(
            rows, (0, 0, 0.0, 0, 0.0, tokens, tokens, elapsed),
        )
        self.points[rows] = (
            n + 1, sx + tokens, sy + elapsed, sxx + tokens * tokens,
            sxy + tokens * elapsed, min(low, tokens), max(high, tokens), min(fastest, elapsed),
        )

    def estimate(self, rows, tokens):
        point = self.points.get(rows)
        if point is None:
            return None
        n, sx, sy, sxx, sxy, low, high, fastest = point
        spread = n * sxx - sx * sx
        if not spread:
            return None
        slope = max(0.0, (n * sxy - sx * sy) / spread)
        position = min(high, max(low, tokens))
        return max(fastest, sy / n + slope * (position - sx / n))


def prefer_target(now_work, now_time, next_work, next_time, draft_time):
    """Compare usable work per service time over the two possible continuations."""
    return now_work * (draft_time + next_time) >= next_work * now_time


def prefer_separate_target(now_time, future_time, together_time, holding_cost):
    """Compare two Target dispatch orders serving the same expected work."""
    return now_time + future_time <= together_time + holding_cost


class AdaptivePhase:
    def __init__(self, mode, *, match_target_selection=False, learn_prefill_cost=False,
                 compare_dispatch_orders=False, use_completion_order=False):
        self.mode = mode
        self.compare_dispatch_orders = compare_dispatch_orders
        self._preview_target = (
            partial(preview_target, match_selection=True, use_completion_order=use_completion_order)
            if match_target_selection else preview_target
        )
        self.ready_next = Samples()
        self.committed = Samples()
        self.draft_time = Samples()
        self.target_time = Samples()
        self.prefill_cost = PrefillCost() if learn_prefill_cost else None
        self.wait_time = Samples()
        self._previous = {}
        self._stage_pending = False
        self._target_start = None

    def observe_draft(self, status, admitted, elapsed_ns):
        previous = self._previous
        progress = status["progress"]
        ready = set(status["ready_req_ids"])
        advanced = [rid for rid, k in previous.items() if progress.get(rid) == k + 1]
        for rid in advanced:
            self.ready_next.add(previous[rid], rid in ready)
        # After a boundary, the next forward can also prepare a new row. Time
        # only steps whose complete input batch was visible on the prior step.
        worked = set(status["active_req_ids"]) | set(advanced)
        if previous and worked == previous.keys() and not status.get("prefill_pending"):
            self.draft_time.add((len(worked), self._stage_pending), elapsed_ns / 1e9)
        self._previous = {
            rid: progress.get(rid, 0) for rid in (*status["active_req_ids"], *admitted)
        }
        self._stage_pending = bool(admitted) or bool(status.get("prefill_pending"))

    def start_target(self, output, requests):
        rows = output.num_scheduled_tokens
        if rows:
            verify = output.scheduled_spec_decode_tokens
            prefills = tuple(requests[rid] for rid in rows
                             if rid not in verify and not requests[rid].num_output_tokens)
            prefill_tokens = (sum(rows[request.request_id] for request in prefills)
                              if self.prefill_cost is not None else 0)
            self._target_start = (monotonic_ns(), len(rows), prefills, prefill_tokens)

    def finish_target(self):
        if self._target_start is not None:
            started, rows, prefills, prefill_tokens = self._target_start
            self._target_start = None
            elapsed = (monotonic_ns() - started) / 1e9
            self.target_time.add((rows, bool(prefills)), elapsed)
            if self.prefill_cost is not None:
                self.prefill_cost.observe(rows, prefill_tokens, elapsed)
            now = time()
            for request in prefills:
                if request.num_output_tokens:
                    self.wait_time.add("prefill", max(0.0, now - request.arrival_time))

    def estimate_target(self, rows, prefill_tokens):
        if prefill_tokens and self.prefill_cost is not None:
            estimate = self.prefill_cost.estimate(rows, prefill_tokens)
            if estimate is not None:
                return estimate
        return self.target_time.shape_time(rows, bool(prefill_tokens))

    def observe_commit(self, proposed, committed, ready_at):
        self.committed.add(proposed, committed)
        self.wait_time.add("verify", max(0.0, monotonic() - ready_at))

    def choose(self, queue, status, admitted):
        active = (*status["active_req_ids"], *admitted)
        if (
            not active or status.get("prefill_pending")
            or not self.committed.values or not self.target_time.values or not self.draft_time.values
        ):
            return None
        now = self._preview_target(queue, status)
        if now is None:
            return None
        if not now:
            return False

        # Hold a feasible Verify batch fixed for this comparison. Future
        # Ready members can fill vacancies without displacing those rows.
        current = {rid for _, rid, _ in now}
        if len(current) == queue.s.max_num_running_reqs:
            return True
        progress = {rid: status["progress"].get(rid, 0) for rid in active}
        candidates = {rid: queue.max_k for rid, k in progress.items() if k < queue.max_k}
        if not candidates:
            return True
        projected = dict(
            status,
            ready_req_ids=(*status["ready_req_ids"], *candidates),
            progress={**status["progress"], **candidates},
        )
        later = self._preview_target(queue, projected)
        if later is None:
            return None
        if current - {rid for _, rid, _ in later}:
            return None
        eligible = {rid for kind, rid, _ in later if kind == "verify" and rid in candidates}
        if not eligible:
            return True

        prefill_tokens = sum(tokens for kind, _, tokens in now if kind != "verify")
        now_time = self.estimate_target(len(now), prefill_tokens)
        ready_clock = monotonic()
        prefill_clock = time()
        verify_wait = self.wait_time.mean("verify") or now_time
        prefill_wait = self.wait_time.mean("prefill") or now_time

        def committed_tokens(tokens):
            value = self.committed.mean(tokens - 1)
            if value is not None:
                return value
            nearest = min(self.committed.values, key=lambda k: abs(k - tokens + 1))
            return min(tokens, self.committed.mean(nearest))

        now_work = 0.0
        for kind, rid, tokens in now:
            request = queue.s.requests[rid]
            if kind != "verify":
                left = request.num_prompt_tokens - request.num_computed_tokens
                age = max(0.0, prefill_clock - request.arrival_time)
                now_work += min(1.0, tokens / max(left, 1)) * (1.0 + age / prefill_wait)
            else:
                record = queue.ready.get(rid)
                ready_at = record["ready_at"] if record else queue._online_ready_since.get(rid, ready_clock)
                age = max(0.0, ready_clock - ready_at)
                now_work += committed_tokens(tokens) * (1.0 + age / verify_wait)

        survival = {rid: 1.0 for rid in progress}
        extra_work = draft_time = 0.0
        for step in range(1, max(queue.max_k - progress[rid] for rid in eligible) + 1):
            draft_rows = max(1, round(sum(survival.values())))
            draft_time += self.draft_time.shape_time(
                draft_rows, step == 1 and (bool(admitted) or self._stage_pending),
            )
            for rid, initial_k in progress.items():
                k = initial_k + step
                if k > queue.max_k or survival[rid] == 0:
                    continue
                chance = 1.0 if k == queue.max_k else self.ready_next.mean(k - 1)
                if chance is None:
                    continue
                stopping = survival[rid] * chance
                survival[rid] -= stopping
                if rid in eligible:
                    extra_work += stopping * committed_tokens(k + 1)
            expected_rows = len(now) + sum(1.0 - survival[rid] for rid in eligible)
            lower = int(expected_rows)
            fraction = expected_rows - lower
            expected_time = self.estimate_target(lower, prefill_tokens)
            if fraction:
                expected_time += fraction * (
                    self.estimate_target(lower + 1, prefill_tokens) - expected_time
                )
            if self.compare_dispatch_orders:
                # These Draft rows remain Carry if Target runs now. Draft
                # service is common to both plans; delaying today's Target
                # instead charges time to its already executable work.
                chance_any = 1.0 - prod(survival[rid] for rid in eligible)
                if chance_any:
                    extra_rows = expected_rows - len(now)
                    future_rows = max(1, round(extra_rows / chance_any))
                    separate_time = chance_any * self.estimate_target(future_rows, 0)
                    holding_cost = draft_time * now_work / (now_work + extra_work)
                    if not prefer_separate_target(now_time, separate_time, expected_time, holding_cost):
                        return False
            elif not prefer_target(now_work, now_time, now_work + extra_work, expected_time, draft_time):
                return False
        return True
