# SPDX-License-Identifier: Apache-2.0
"""Experimental Verify ranking within an already admitted mixed Target batch."""

import os
from collections import defaultdict, deque
from math import isfinite
from statistics import median
from time import monotonic, time

from vllm.logger import init_logger
from vllm.v1.spec_decode.cdb_av_refill import emit
from vllm.v1.spec_decode.cdb_av_target_action_budget import (
    Budget,
    Outcome,
    Stream,
    assess_same_end,
)

logger = init_logger(__name__)


def _shape(scheduled, verify):
    return len(scheduled), len(verify), sum(scheduled.values()).bit_length()


class MixedVerifyBudget:
    @classmethod
    def from_environment(cls):
        mode = os.getenv("CDB_AV_MIXED_VERIFY_BUDGET_MODE", "off")
        if mode == "off":
            return None
        if mode not in {"shadow", "active"}:
            raise ValueError("Invalid mixed Verify budget mode")
        encoded = os.getenv("CDB_AV_MIXED_VERIFY_BUDGET_S", "")
        limits = tuple(float(value) for value in encoded.split(",")) if encoded else ()
        if len(limits) != 3 or not all(isfinite(v) and v > 0 for v in limits):
            raise ValueError("Mixed Verify needs positive TTFT, TPOT and E2E budgets")
        return cls(mode, Budget(*limits))

    def __init__(self, mode, budget):
        self.mode = mode
        self.budget = budget
        self.streams = {}
        self.yields = defaultdict(lambda: deque(maxlen=64))
        self.elapsed = defaultdict(lambda: deque(maxlen=32))
        self.deliveries = deque(maxlen=128)
        self.dispatch = None
        self.expected_target = None

    def record_gate(self, reason):
        emit("p2_mixed_verify_budget_gate", reason=reason)

    def begin_schedule(self):
        if self.expected_target is not None:
            self.expected_target = None
            emit("p2_mixed_verify_budget_not_dispatched")

    def begin(self, output, requests):
        expected, self.expected_target = self.expected_target, None
        scheduled = output.num_scheduled_tokens
        verify = output.scheduled_spec_decode_tokens
        matched = False
        if expected is not None:
            fresh = {request.req_id for request in output.scheduled_new_reqs}
            matched = (expected.scheduled == scheduled and expected.verify == verify.keys()
                       and expected.fresh == fresh)
            if matched:
                emit("p2_mixed_verify_budget_dispatch_match")
            else:
                emit("p2_mixed_verify_budget_dispatch_mismatch")
                logger.warning("[CDB_MIXED_VERIFY_DISPATCH_MISMATCH] mode=%s expected=%s actual=%s",
                               self.mode, expected.scheduled, scheduled)
        if not output.total_num_scheduled_tokens:
            self.dispatch = None
            return
        waiting = {rid: (requests[rid].arrival_time, requests[rid].max_tokens,
                         requests[rid].num_output_tokens) for rid in scheduled}
        self.dispatch = (monotonic(), _shape(scheduled, verify), scheduled, verify, waiting, matched)

    def observe(self, outputs, requests):
        if self.dispatch is None:
            return
        start, shape, scheduled, verify, waiting, matched = self.dispatch
        self.dispatch = None
        now, total = time(), 0
        delivered = set() if matched else None
        for batch in outputs.values():
            for row in batch:
                rid = row.request_id
                count = len(row.new_token_ids)
                if not count or rid not in waiting:
                    continue
                if delivered is not None:
                    delivered.add(rid)
                arrived, limit, before = waiting[rid]
                total += count
                if rid in verify:
                    self.yields[scheduled[rid]].append(count)
                if rid not in requests or row.finish_reason is not None:
                    self.streams.pop(rid, None)
                    continue
                state = self.streams.get(rid, Stream(arrived, limit))
                last = state.last_at_s if state.last_at_s is not None else arrived
                if state.delivered_tokens == before and before + count <= limit and last <= now:
                    self.streams[rid] = state.delivered(now, count)
        for rid in self.streams.keys() - requests.keys():
            del self.streams[rid]
        self.elapsed[shape].append(monotonic() - start)
        if total:
            self.deliveries.append((now, total))
        if delivered == scheduled.keys():
            emit("p2_mixed_verify_budget_committed")

    def choose(self, original, plans, requests):
        now = time()
        if len(self.deliveries) < 32:
            self.record_gate("delivery_history")
            return None
        rates = []
        recent = list(self.deliveries)
        for sample in (recent[-32:], recent):
            elapsed = now - sample[0][0]
            if elapsed <= 0:
                self.record_gate("delivery_clock")
                return None
            rates.append(sum(tokens for _, tokens in sample[1:]) / elapsed)

        states = {}
        for req in requests:
            stream = self.streams.get(req.request_id, Stream(req.arrival_time, req.max_tokens))
            last = stream.last_at_s if stream.last_at_s is not None else stream.arrived_s
            if stream.delivered_tokens != req.num_output_tokens or last > now:
                self.record_gate("stream_ledger")
                return None
            states[req.request_id] = stream
        needed = {plan.scheduled[rid] for plan in (original, *plans) for rid in plan.verify}
        if any(len(self.yields[q]) < 8 for q in needed):
            self.record_gate("verify_yield_history")
            return None
        tokens_by_query = {q: max(1, int(median(self.yields[q]))) for q in needed}

        shape = _shape(original.scheduled, original.verify)
        history = self.elapsed.get(shape, ())
        if len(history) < 8:
            self.record_gate("target_shape_history")
            return None
        end = now + median(history)
        alternatives, actions = [], []
        for plan in (original, *plans):
            if _shape(plan.scheduled, plan.verify) != shape:
                continue
            delivered = [(r, end, min(tokens_by_query[plan.scheduled[r]],
                                      states[r].output_tokens - states[r].delivered_tokens))
                         for r in plan.verify]
            if any(tokens <= 0 for _, _, tokens in delivered):
                if plan is original:
                    self.record_gate("baseline_without_output")
                    return None
                continue
            delivered.extend((r, end, 1) for r in plan.fresh)
            alternatives.append(plan)
            actions.append(Outcome(end, tuple(delivered)))

        if len(actions) < 2:
            self.record_gate("no_priced_alternative")
            return None
        best, *values = assess_same_end(states, self.budget, now, actions, rates)
        winner = None
        for alternative, value in zip(alternatives[1:], values, strict=True):
            if value.dominates(best):
                best, winner = value, alternative
        emit("p2_mixed_verify_budget_compared", mode=self.mode, choices=len(plans))
        if winner is not None:
            emit("p2_mixed_verify_budget_choice", mode=self.mode,
                 kept=sorted(winner.verify & original.verify),
                 admitted=sorted(winner.verify - original.verify),
                 deferred=sorted(original.verify - winner.verify))
            if self.mode == "active":
                emit("p2_mixed_verify_budget_reordered")
            self.expected_target = winner if self.mode == "active" else original
        return winner if self.mode == "active" else None
