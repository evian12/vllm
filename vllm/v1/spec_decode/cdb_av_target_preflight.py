# SPDX-License-Identifier: Apache-2.0
"""Read-only projection of a Target batch for the independent-KV text path."""

from dataclasses import replace

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth, select_progress_ready


class TargetBatchPreview:
    def __init__(self, free, claims, *, margin, progress, rows, tokens):
        self.free = tuple(free)
        self.claims = {claim.request_id: claim for claim in claims}
        self.margin = margin
        self.progress = progress
        self.row_limit = rows
        self.token_budget = tokens
        self.rows = []

    def add(self, request_id, kind, tokens, growth, *, newcomer=None):
        if tokens <= 0 or tokens > self.token_budget or len(self.rows) >= self.row_limit:
            return
        projected = list(self.claims.values())
        if newcomer is not None:
            projected.append(newcomer)
        if progress_after_growth(
            *self.free, projected, request_id, target=growth,
            margin=self.margin, progress=self.progress,
        ) is None:
            return
        claim = newcomer if newcomer is not None else self.claims[request_id]
        self.claims[request_id] = replace(claim, target=claim.target + growth)
        self.free = (self.free[0] - growth, self.free[1])
        self.token_budget -= tokens
        self.rows.append((kind, request_id, tokens))


def preview_target(queue, status, *, match_selection=False, use_completion_order=False):
    """Return projected rows, or None when this Scheduler profile is outside the model."""
    s = queue.s
    if (
        not queue.progress_kv_enabled
        or s.connector is not None
        or s.ec_connector is not None
        or s.kv_cache_manager.enable_caching
        or s.use_pp
        or s.need_mamba_block_aligned_split
        or s.scheduler_config.policy != "fcfs"
        or queue.inflight
    ):
        return None

    running = {req.request_id: req for req in s.running}
    if any(
        req.is_finished()
        or req.status != RequestStatus.RUNNING
        or req.has_encoder_inputs
        or req.lora_request is not None
        or req.num_output_placeholders
        for req in running.values()
    ):
        return None
    worker_ready = status["ready_req_ids"]
    if use_completion_order and "ready_in_publication_order" in status:
        observed_order = status["ready_in_publication_order"]
        observed = set(observed_order)
        # Counterfactual Ready members have no Worker timestamp yet. Publish
        # them after the actual Ready observations in their proposed order.
        worker_ready = (*observed_order, *(rid for rid in worker_ready if rid not in observed))
    if set(worker_ready) & queue.ready.keys():
        return None

    verify = {rid: len(record["tokens"]) for rid, record in queue.ready.items()}
    for rid in worker_ready:
        verify[rid] = status["progress"][rid]
    if set(verify) - running.keys() or any(not 1 <= k <= queue.max_k for k in verify.values()):
        return None

    claims = queue._safe_kv_claims()
    batch = TargetBatchPreview(
        (s.kv_cache_manager.block_pool.get_num_free_blocks(), queue.draft_pool.get_num_free_blocks()),
        claims, margin=2 * s.max_num_running_reqs, progress=queue._live_progress_id(claims),
        rows=s.max_num_running_reqs, tokens=s.max_num_scheduled_tokens,
    )

    def add_running(req, kind, tokens):
        pages = (min(req.num_computed_tokens + tokens + s.num_lookahead_tokens,
                     s.max_model_len) + queue.block_size - 1) // queue.block_size
        current = batch.claims[req.request_id].target
        batch.add(req.request_id, kind, tokens, max(0, pages - current))

    progress = batch.progress
    order = sorted(verify, key=lambda rid: rid != progress)
    if match_selection:
        if getattr(queue, "_reclaim_ready_rows", False):
            return None
        ready_costs = {rid: proposals + 1 for rid, proposals in verify.items()}
        occupied = (set(queue.leases) | set(queue.draft_wait)) - verify.keys()
        order = select_progress_ready(
            list(verify), order, occupied, batch.row_limit, costs=ready_costs,
            token_budget=batch.token_budget, progress=progress,
        )
        if (
            getattr(queue, "_online_mix_waiting_prefill", False)
            and batch.row_limit > 1 and len(order) == batch.row_limit
            and queue.online_prefill_fits(order[:-1], occupied, batch.token_budget,
                                          ready_costs=ready_costs)
        ):
            order = order[:-1]
    for rid in order:
        req = running[rid]
        ready_record = queue.ready.get(rid)
        expected = ready_record["tokens"] if ready_record else []
        if req.num_computed_tokens != req.num_tokens - 1 or req.spec_token_ids != expected:
            return None
        tokens = verify[rid] + 1
        if req.num_computed_tokens + tokens <= s.max_model_len - 1:
            add_running(req, "verify", tokens)

    for rid, req in running.items():
        if rid in verify or rid in queue.leases or rid in queue.draft_wait:
            continue
        # An ordinary decode/recompute can change the scheduling path. The
        # experiment only projects continued text Prefill with a known cursor.
        if req.num_output_tokens or req.spec_token_ids or req.num_computed_tokens <= 0:
            return None
        tokens = s.num_target_tokens_for_running_request(req, batch.token_budget)
        if tokens > 0:
            add_running(req, "continued_prefill", tokens)

    if not s.waiting or not queue.target_refill_demand_allows():
        return tuple(batch.rows)

    fresh = s.waiting.peek_request()
    if (
        fresh.status != RequestStatus.WAITING
        or fresh.num_computed_tokens
        or fresh.num_output_tokens
        or fresh.has_encoder_inputs
        or fresh.lora_request is not None
    ):
        return None
    threshold = s.scheduler_config.long_prefill_token_threshold
    tokens = min(fresh.num_tokens, threshold or fresh.num_tokens)
    if tokens > batch.token_budget and not s.scheduler_config.enable_chunked_prefill:
        return tuple(batch.rows)
    tokens = min(tokens, batch.token_budget, s.max_model_len - 1)
    if tokens <= 0:
        return tuple(batch.rows)
    claim = next(claim for claim in queue._safe_kv_claims(fresh) if claim.request_id == fresh.request_id)
    if (
        running
        and queue._preserve_prefill_kv_headroom
        and not queue._prefill_cohort_fits(
            fresh, [*batch.claims.values(), claim], *batch.free,
        )
    ):
        return tuple(batch.rows)
    pages = (tokens + queue.block_size - 1) // queue.block_size
    batch.add(fresh.request_id, "new_prefill", tokens, max(0, pages - claim.target), newcomer=claim)
    return tuple(batch.rows)
