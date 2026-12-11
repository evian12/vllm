# SPDX-License-Identifier: Apache-2.0
"""Observe one Draft step and the Verify rows it actually supplies."""

from collections import Counter
from dataclasses import dataclass
import json
from time import monotonic_ns

from vllm.logger import init_logger
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_joint_kv import _target_row, forecast_target, prove_batch
from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence


logger = init_logger(__name__)


def verify_offer(queue, lengths, requests, ledger):
    """Build a pure Verify offer from observed proposal lengths, without allocation."""
    free, claims, order = ledger
    scheduler = queue.s
    width = scheduler.max_num_running_reqs
    budget = scheduler.max_num_scheduled_tokens
    cap = dict(capacity=width, token_budget=budget, margin=2 * width, progress=order[0])
    selected, rejected = [], 0
    owners = {claim.request_id: claim for claim in claims}
    for rid in order:
        if len(selected) >= width:
            break
        if rid not in lengths:
            continue
        k = lengths[rid]
        req = requests[rid]
        known = queue.ready.get(rid)
        current = list(known["tokens"]) if known is not None else []
        if (req.status != RequestStatus.RUNNING or req.is_finished() or req.has_encoder_inputs
                or req.num_output_placeholders or req.num_computed_tokens != req.num_tokens - 1
                or req.spec_token_ids != current or not 1 <= k <= queue.max_k
                or req.num_computed_tokens + k + 1 >= scheduler.max_model_len):
            rejected += 1
            continue
        row = _target_row(queue, req, k + 1, owners[rid], scheduler.num_lookahead_tokens)
        if prove_batch(free, claims, (*selected, row), **cap) is None:
            rejected += 1
            continue
        selected.append(row)
    return {row.request_id: row.query_tokens for row in selected}, rejected


@dataclass(frozen=True)
class Offer:
    window: int
    step: int
    at: int
    reason: str | None
    current: dict[str, int]
    ready: dict[str, int]
    cap_rows: dict[str, int]
    after_cap: dict[str, int]
    state: tuple
    target_plans: dict | None = None


@dataclass(frozen=True)
class Prediction:
    offer: Offer
    probability: float
    samples: int


@dataclass(frozen=True)
class Acknowledged:
    prediction: Prediction
    ready: dict[str, int]
    at: int


def next_offer(queue, status, admitted, reason):
    """Project only K-1 Decode rows whose next input already fits their lease."""
    active = status["active_req_ids"]
    ready = {rid: len(row["tokens"]) for rid, row in queue.ready.items()}
    worker_ready = {rid: status["progress"][rid] for rid in status["ready_req_ids"]}
    ready.update(worker_ready)
    if (not queue.progress_kv_enabled or queue.s.use_pp or queue.s.need_mamba_block_aligned_split
            or getattr(queue.s, "is_encoder_decoder", False) or queue.inflight
            or not (active or admitted) or not ready):
        return None

    scheduler = queue.s
    requests = {req.request_id: req for req in scheduler.running}
    free = (scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
            queue.draft_pool.get_num_free_blocks())
    claims = queue._safe_kv_claims()
    order = progress_sequence(*free, claims, margin=2 * scheduler.max_num_running_reqs,
                              progress=queue._live_progress_id(claims))
    if not order or not ready.keys() <= requests.keys():
        return None
    ledger = free, claims, order
    current, blocked = verify_offer(queue, ready, requests, ledger)
    if not current:
        return None

    certain = {}
    if (not admitted and status["remaining_steps"] != 0 and not status.get("prefill_pending", False)
            and not getattr(queue, "_draft_extension_pending", None)):
        for rid in active:
            req = requests.get(rid)
            progress = status["progress"][rid]
            if req is None or progress != queue.max_k - 1:
                continue
            input_end = req.num_tokens + progress
            if (req.max_tokens - req.num_output_tokens >= queue.max_k and input_end < scheduler.max_model_len
                    and input_end <= queue.block_size * len(queue.leases.get(rid, ()))):
                certain[rid] = queue.max_k
    after, _ = verify_offer(queue, ready | certain, requests, ledger) if certain else (current, blocked)
    state = (len(current), len(active), len(after.keys() - current.keys()), bool(blocked),
             bool(admitted), bool(scheduler.waiting), bool(queue.draft_wait))
    plans = None
    if after != current:
        plans = {}
        for name, verify, pending in (("now", current, worker_ready), ("after_cap", after, worker_ready | certain)):
            plans[name] = _target_snapshot(queue, tuple(verify), pending)
            if (len(verify) == scheduler.max_num_running_reqs and scheduler.waiting
                    and getattr(queue, "_online_mix_waiting_prefill", False)):
                plans[f"{name}_mixed_alternative"] = _target_snapshot(queue, tuple(verify)[:-1], pending)
    return Offer(queue.window, queue._p3_steps, monotonic_ns(), reason, current, ready, certain, after, state, plans)


def _target_snapshot(queue, selected, pending):
    plan = forecast_target(queue, queue.s.max_num_scheduled_tokens, selected=selected, worker_ready=pending)
    return _plan_record(plan)


def _plan_record(plan):
    if plan is None:
        return None
    return dict(scheduled=plan.scheduled, verify=sorted(plan.verify), fresh=sorted(plan.fresh))


class ReadyTransferShadow:
    """Keep bounded state for exactly one-step outcomes; never set phase or membership."""

    def __init__(self):
        self.offer = None
        self.ack = None
        self.published_target = None
        self.groups = Counter()
        self.widened = Counter()
        self.samples = self.successes = 0

    def after_ack(self, queue, status, admitted, reason):
        if self.ack is not None:
            # A second Draft ACK means the older offer did not yield an immediate Target.
            if self.ack.prediction.offer.window == queue.window:
                self._record(self.ack, None)
            self.ack = None
        before = self.offer
        self.offer = None
        if (before is not None and before.offer.window == queue.window
                and before.offer.step + 1 == queue._p3_steps):
            new = {rid: status["progress"][rid] for rid in status["ready_req_ids"] if rid not in before.offer.ready}
            self.ack = Acknowledged(before, new, monotonic_ns())
        projected = next_offer(queue, status, admitted, reason)
        if projected is not None:
            samples = self.groups[projected.state]
            prior = (self.successes + 1) / (self.samples + 2)
            prediction = (self.widened[projected.state] + 8 * prior) / (samples + 8)
            self.offer = Prediction(projected, prediction, samples)

    def before_allocation(self, queue, token_budget):
        """Observe the selected, published batch while its KV ledger is still intact."""
        if not ((self.ack is not None and self.ack.prediction.offer.target_plans)
                or (self.offer is not None and self.offer.offer.target_plans)):
            return
        start = monotonic_ns()
        plan = forecast_target(queue, token_budget)
        self.published_target = {"plan": _plan_record(plan), "preflight_ns": monotonic_ns() - start}

    def dispatch(self, output):
        if self.ack is not None:
            self._record(self.ack, output)
        if self.offer is not None:
            offer = self.offer.offer
            logger.info("[CDB_DRAFT_READY_TARGET_FIRST] %s", json.dumps(dict(
                window=offer.window, step=offer.step, at_ns=offer.at, reason=offer.reason,
                state=offer.state, current=offer.current, after_cap=offer.after_cap,
                target_plans=offer.target_plans,
                published_target=self.published_target if self.ack is None else None,
                actual_target=output.num_scheduled_tokens,
                actual_verify=sorted(output.scheduled_spec_decode_tokens),
                actual_fresh=[r.req_id for r in output.scheduled_new_reqs],
                draft_continue_prediction=self.offer.probability)))
        self.ack = self.offer = None
        self.published_target = None

    def _record(self, observation, output):
        estimate = observation.prediction
        offer, ready = estimate.offer, observation.ready
        actual = {rid: output.num_scheduled_tokens[rid] for rid in output.scheduled_spec_decode_tokens} if output else {}
        chosen = {rid for rid, k in ready.items() if actual.get(rid) == k + 1}
        retained = all(actual.get(rid) == q for rid, q in offer.current.items())
        wider = bool(chosen) and retained and len(actual) > len(offer.current)
        logger.info("[CDB_DRAFT_READY_TRANSFER] %s", json.dumps(dict(
            window=offer.window, step=offer.step, at_ns=offer.at, ack_at_ns=observation.at, reason=offer.reason,
            state=offer.state, current=offer.current, cap_rows=offer.cap_rows, after_cap=offer.after_cap,
            target_plans=offer.target_plans, published_target=self.published_target if output else None,
            worker_ready=ready, actual_verify=actual,
            actual_target=output.num_scheduled_tokens if output else None,
            actual_fresh=[r.req_id for r in output.scheduled_new_reqs] if output else [],
            prediction=estimate.probability, previous_samples=estimate.samples, widened=wider)))
        self.samples += 1
        self.successes += wider
        self.groups[offer.state] += 1
        self.widened[offer.state] += wider
