# SPDX-License-Identifier: Apache-2.0
"""Phase decisions based on the work left after a committed model step."""

import math
import os


def online_wait_seconds(name, default_ms):
    value = float(os.getenv(name, str(default_ms)))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value / 1_000


def target_reason(
    *, draft_rows, ready_rows, capacity, ready_wait, ready_wait_limit,
    prefill_due,
):
    if not draft_rows:
        return "draft_drained"
    if ready_rows >= capacity:
        return "ready_batch"
    if ready_rows and ready_wait >= ready_wait_limit:
        return "ready_wait"
    if prefill_due and draft_rows < capacity:
        return "prefill_wait"
    return None


def shadow_target_opportunity(queue, status=None):
    """Find a possible Verify under any safe completion order, without allocating."""
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth

    scheduler = queue.s
    if (not queue.progress_kv_enabled or scheduler.use_pp
            or scheduler.need_mamba_block_aligned_split or queue.inflight):
        return "unknown"
    published = queue.ready
    worker_ready = () if status is None else status["ready_req_ids"]
    ready = {rid: len(record["tokens"]) for rid, record in published.items()}
    if status is not None:
        if ready.keys() & set(worker_ready):
            return "unknown"
        ready.update((rid, status["progress"][rid]) for rid in worker_ready)

    running = {request.request_id: request for request in scheduler.running}
    active = set(queue.leases).difference(worker_ready)
    staged = running.keys() - active - ready.keys()
    if ready.keys() - running.keys() or staged - queue.draft_wait.keys():
        return "unknown"
    capacity = scheduler.max_num_running_reqs
    if scheduler.waiting and len(active) + len(staged) < capacity:
        # Target may be able to run a fresh Prefill after this boundary.
        return "unknown"
    if not ready:
        return "no_ready"

    claims = queue._safe_kv_claims()
    held = {claim.request_id: claim.target for claim in claims}
    free = (scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
            queue.draft_pool.get_num_free_blocks())
    for rid, proposals in ready.items():
        req = running[rid]
        expected = published[rid]["tokens"] if rid in published else ()
        if (req.status != RequestStatus.RUNNING or req.is_finished()
                or req.has_encoder_inputs or req.num_output_placeholders
                or tuple(req.spec_token_ids) != tuple(expected)
                or req.num_computed_tokens != req.num_tokens - 1
                or not 1 <= proposals <= queue.max_k):
            return "unknown"
        tokens = proposals + 1
        if (tokens > scheduler.max_num_scheduled_tokens
                or req.num_computed_tokens + tokens >= scheduler.max_model_len):
            continue
        need = min(req.num_computed_tokens + tokens + scheduler.num_lookahead_tokens,
                   scheduler.max_model_len)
        pages = (need + queue.block_size - 1) // queue.block_size
        if progress_after_growth(*free, claims, rid, target=max(0, pages - held[rid]),
                                 margin=2 * capacity) is not None:
            return "verify_offer"
    return "verify_blocked"
