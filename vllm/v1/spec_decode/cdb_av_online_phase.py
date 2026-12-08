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


def target_opportunity(queue, status, admitted):
    """Find a possible Verify under any safe completion order, without allocating."""
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth

    scheduler = queue.s
    if (not queue.progress_kv_enabled or scheduler.use_pp
            or scheduler.need_mamba_block_aligned_split or queue.inflight):
        return "unknown"
    published = queue.ready
    worker_ready = set(status["ready_req_ids"])
    if published.keys() & worker_ready:
        return "unknown"
    ready = {rid: len(record["tokens"]) for rid, record in published.items()}
    ready.update((rid, status["progress"][rid]) for rid in worker_ready)

    running = {request.request_id: request for request in scheduler.running}
    active = set(status["active_req_ids"]).union(admitted)
    if (not active or active != queue.leases.keys() - worker_ready
            or active - running.keys() or active & ready.keys()):
        return "unknown"
    staged = running.keys() - active - ready.keys()
    if ready.keys() - running.keys() or staged - queue.draft_wait.keys():
        return "unknown"
    capacity = scheduler.max_num_running_reqs
    waiting_can_claim_slot = bool(scheduler.waiting) and len(active) + len(staged) < capacity

    claims = queue._safe_kv_claims() if ready else ()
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
    if waiting_can_claim_slot and not waiting_prefill_is_blocked(queue, free):
        return "unknown"
    return "verify_blocked" if ready else "no_ready"


def waiting_prefill_is_blocked(queue, free):
    """Rule out a simple waiting head using the Scheduler's actual cohort guard."""
    from vllm.v1.request import RequestStatus

    if not getattr(queue, "_preserve_prefill_kv_headroom", False):
        return False
    scheduler = queue.s
    manager = scheduler.kv_cache_manager
    if (scheduler.connector is not None or scheduler.ec_connector is not None
            or manager.enable_caching or scheduler.scheduler_config.policy != "fcfs"):
        return False
    request = scheduler.waiting.peek_request()
    if (request.status != RequestStatus.WAITING or request.is_finished()
            or request.num_computed_tokens or request.num_output_tokens
            or request.has_encoder_inputs or request.lora_request is not None
            or request.request_id in {row.request_id for row in scheduler.running}):
        return False
    # Optional mixed Prefill requires an even stronger full reservation.
    # In the ordinary WAITING pass this same cohort failure stops admission
    # at the head, leaving later waiting requests untouched.
    return not queue._prefill_cohort_fits(request, queue._safe_kv_claims(request), *free)
