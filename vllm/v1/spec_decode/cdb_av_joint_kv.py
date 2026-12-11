# SPDX-License-Identifier: Apache-2.0
"""Read-only KV proofs for one concrete Draft or Target batch."""

from dataclasses import dataclass, replace
from itertools import combinations

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


@dataclass(frozen=True)
class BatchRow:
    request_id: str
    query_tokens: int
    target_pages: int = 0
    draft_pages: int = 0


@dataclass(frozen=True)
class Reclaim:
    """Projected cache trim, complete Draft drop, or resident suspension.

    The caller checks page ownership and Worker disposition before creating an
    offer. A proof never releases pages or changes the actual completion pin.
    """

    request_id: str
    draft_pages_to_keep: int | None


def prove_batch(free, resident, rows, *, capacity, token_budget, margin,
                progress, admission=(), reclaim=None, protected=()):
    """Return a completion order for all rows and admissions on one ledger."""
    rows = tuple(rows)
    claims = tuple(resident)
    resident = {claim.request_id: claim for claim in claims}
    if (len(resident) != len(claims) or not rows or len(rows) > capacity
            or len({row.request_id for row in rows}) != len(rows)
            or sum(row.query_tokens for row in rows) > token_budget):
        return None
    scheduled = {row.request_id for row in rows}
    target_free, draft_free = free
    # A new request starts unowned; its future two-domain demand remains
    # part of the proof even when its first forward consumes only Target KV.
    for claim in admission:
        if (claim.request_id in resident or claim.request_id not in scheduled
                or claim.target != 0 or claim.draft != 0):
            return None
        resident[claim.request_id] = claim

    if reclaim is not None:
        rid = reclaim.request_id
        if rid == progress or rid in scheduled or rid in protected or rid not in resident:
            return None
        claim = resident[rid]
        keep = reclaim.draft_pages_to_keep
        if keep is None:
            target_free += claim.target
            draft_free += claim.draft
            del resident[rid]
        elif 0 <= keep < claim.draft:
            draft_free += claim.draft - keep
            resident[rid] = replace(claim, draft=keep)
        else:
            return None

    for row in rows:
        claim = resident.get(row.request_id)
        if (claim is None or row.query_tokens <= 0
                or not 0 <= row.target_pages <= claim.max_target - claim.target
                or not 0 <= row.draft_pages <= claim.max_draft - claim.draft):
            return None
        target_free -= row.target_pages
        draft_free -= row.draft_pages
        resident[row.request_id] = KVClaim(
            row.request_id, claim.target + row.target_pages, claim.draft + row.draft_pages,
            claim.max_target, claim.max_draft)

    if min(target_free, draft_free) < margin:
        return None
    return progress_sequence(target_free, draft_free, resident.values(),
                             margin=margin, progress=progress)


def forecast_verify(queue, token_budget):
    """Replay the selected Verify rows before the Scheduler commits any pages."""
    scheduler = queue.s
    if (not queue.progress_kv_enabled or not queue.online_phase_enabled
            or token_budget is None or scheduler.use_pp
            or scheduler.need_mamba_block_aligned_split or queue.inflight
            or not queue._target_selected_ready):
        return None
    cap = scheduler.max_num_running_reqs
    claims = queue._safe_kv_claims()
    held = {claim.request_id: claim for claim in claims}
    free = (scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
            queue.draft_pool.get_num_free_blocks())
    progress = queue._live_progress_id(claims)
    frozen = queue.frozen
    chosen = []
    pending = set(queue._target_selected_ready)
    remaining = token_budget
    for request in scheduler.running:
        rid = request.request_id
        if rid in frozen:
            continue
        if rid not in queue._target_selected_ready:
            # Only forecast the Verify prefix of the real running pass.
            return None if pending else frozenset(row.request_id for row in chosen)
        pending.remove(rid)
        if (request.status != RequestStatus.RUNNING or request.is_finished()
                or request.has_encoder_inputs or request.num_output_placeholders
                or request.num_computed_tokens != request.num_tokens - 1):
            return None
        proposals = queue.ready[rid]["tokens"]
        if list(request.spec_token_ids) != list(proposals):
            return None
        tokens = scheduler.num_target_tokens_for_running_request(request, remaining)
        if tokens != len(proposals) + 1:
            continue
        row = _target_row(queue, request, tokens, held[rid], scheduler.num_lookahead_tokens)
        if prove_batch(free, claims, (*chosen, row), capacity=cap,
                       token_budget=token_budget, margin=2 * cap, progress=progress) is None:
            continue
        chosen.append(row)
        remaining -= tokens
        if len(chosen) == cap or remaining == 0:
            break
    return frozenset(row.request_id for row in chosen)


@dataclass(frozen=True)
class TargetPlan:
    scheduled: dict[str, int]
    verify: frozenset[str]
    fresh: frozenset[str]


def forecast_target(queue, token_budget, *, selected=None, reclaim=None, worker_ready=None):
    """Project the complete synchronous text Target pass without allocation.

    `worker_ready` describes proposals that would be published by the next
    boundary ACK. The caller supplies the selected Verify rows for that
    state. Moving an active lease into Ready keeps its physical pages owned.
    """
    from vllm.v1.core.sched.request_queue import SchedulingPolicy

    scheduler = queue.s
    manager = scheduler.kv_cache_manager
    if (not queue.progress_kv_enabled or not queue.online_phase_enabled
            or token_budget is None or scheduler.use_pp or scheduler.is_encoder_decoder
            or scheduler.need_mamba_block_aligned_split or queue.inflight
            or scheduler.policy != SchedulingPolicy.FCFS or scheduler.lora_config
            or scheduler.connector is not None or scheduler.ec_connector is not None
            or manager.enable_caching or hasattr(scheduler, "_cdb_refill_queue")):
        return None

    capacity = scheduler.max_num_running_reqs
    cap = dict(capacity=capacity, token_budget=token_budget, margin=2 * capacity)
    claims = queue._safe_kv_claims()
    free = (manager.block_pool.get_num_free_blocks(), queue.draft_pool.get_num_free_blocks())
    progress = queue._live_progress_id(claims)
    by_id = {claim.request_id: claim for claim in claims}
    running = scheduler.running
    frozen = queue.frozen
    pending = worker_ready or {}
    ready_ids = queue.ready.keys()
    leases = queue.leases.keys()
    if pending:
        residents = {request.request_id: request for request in running}
        if (selected is None or reclaim is not None or pending.keys() & ready_ids
                or not pending.keys() <= leases & residents.keys() & by_id.keys()):
            return None
        for rid, count in pending.items():
            req = residents[rid]
            if (type(count) is not int or not 1 <= count <= queue.max_k
                    or req.status != RequestStatus.RUNNING or req.is_finished()
                    or req.has_encoder_inputs or req.num_output_placeholders or req.spec_token_ids
                    or req.num_computed_tokens != req.num_tokens - 1):
                return None
        ready_ids = ready_ids | pending.keys()
        leases = leases - pending.keys()
    if selected is not None:
        from vllm.v1.spec_decode.cdb_av_config import get_frozen_request_ids

        selected = frozenset(selected)
        frozen = set(queue.draft_wait) | get_frozen_request_ids(leases, ready_ids, selected)
        running = sorted(running, key=lambda request: request.request_id not in selected)
    if reclaim is not None:
        rid = reclaim.request_id
        owner = by_id.get(rid)
        if owner is None or rid == progress or rid in queue.preempt_protected:
            return None
        keep = reclaim.draft_pages_to_keep
        if keep is None:
            free = free[0] + owner.target, free[1] + owner.draft
            del by_id[rid]
            running = [request for request in running if request.request_id != rid]
        elif 0 <= keep < owner.draft:
            free = free[0], free[1] + owner.draft - keep
            by_id[rid] = replace(owner, draft=keep)
        else:
            return None
        claims = tuple(by_id.values())
    verified = set()
    scheduled = []
    remaining = token_budget
    for request in running:
        if not remaining or len(scheduled) == capacity:
            break
        rid = request.request_id
        if rid in frozen:
            continue
        if (request.status != RequestStatus.RUNNING or request.is_finished()
                or request.has_encoder_inputs or request.num_output_placeholders):
            return None
        if rid in pending:
            query = pending[rid] + 1
            # Published Ready is exempt from chunked Prefill sizing. A
            # partial proposal must not enter Verify when the full row cannot fit.
            if query > remaining or request.num_computed_tokens + query >= scheduler.max_model_len:
                continue
            tokens = query
        else:
            tokens = scheduler.num_target_tokens_for_running_request(request, remaining)
        if not tokens:
            continue
        ready = queue.ready.get(rid)
        if ready is not None:
            proposals = ready["tokens"]
            if (request.num_computed_tokens != request.num_tokens - 1
                    or request.spec_token_ids != list(proposals)):
                return None
            if tokens != len(proposals) + 1:
                continue
        elif rid not in pending and (request.spec_token_ids or request.num_output_tokens):
            # Preempted-request recompute needs its own forecast.
            return None

        row = _target_row(queue, request, tokens, by_id[rid], scheduler.num_lookahead_tokens)
        if prove_batch(free, claims, (*scheduled, row), progress=progress, **cap) is None:
            continue
        scheduled.append(row)
        remaining -= tokens
        if rid in ready_ids:
            verified.add(rid)

    fresh = set()
    if scheduler.waiting and remaining and len(scheduled) < capacity:
        target_free = free[0] - sum(row.target_pages for row in scheduled)
        for row in scheduled:
            claim = by_id[row.request_id]
            by_id[row.request_id] = replace(claim, target=claim.target + row.target_pages)
        resident = list(running)
        # The real WAITING pass freezes Ready rows that did not allocate.
        unfrozen = sum(req.request_id not in frozen and
                       (req.request_id not in ready_ids or req.request_id in verified)
                       for req in resident)
        for request in scheduler.waiting:
            if not remaining or len(scheduled) == capacity or unfrozen >= capacity:
                break
            if (request.status != RequestStatus.WAITING or request.is_finished()
                    or request.num_computed_tokens or request.num_output_tokens
                    or request.spec_token_ids or request.has_encoder_inputs
                    or request.num_output_placeholders or request.use_structured_output
                    or request.lora_request is not None or request.request_id in by_id):
                return None
            tokens = scheduler.bound_waiting_target_tokens(request.num_tokens, remaining)
            if not tokens or not _waiting_demand(queue, by_id, (target_free, free[1]), pending):
                break
            claim = queue._safe_kv_claims(request)[-1]
            row = _target_row(queue, request, tokens, claim, lookahead=0)
            if resident and queue._preserve_prefill_kv_headroom:
                cohort_claims = [by_id[req.request_id] for req in resident]
                cohort_claims.append(claim)
                if not queue._prefill_cohort_fits(
                        request, cohort_claims, target_free, free[1], residents=resident):
                    break
            if prove_batch((target_free, free[1]), by_id.values(), (row,),
                           progress=progress, admission=(claim,), **cap) is None:
                break
            by_id[row.request_id] = replace(claim, target=row.target_pages)
            target_free -= row.target_pages
            resident.append(request)
            fresh.add(row.request_id)
            scheduled.append(row)
            remaining -= tokens
            unfrozen += 1

    return TargetPlan({row.request_id: row.query_tokens for row in scheduled},
                      frozenset(verified), frozenset(fresh))


def _target_row(queue, request, tokens, claim, lookahead):
    upper = min(request.num_computed_tokens + tokens + lookahead, queue.s.max_model_len)
    blocks = (upper + queue.block_size - 1) // queue.block_size
    return BatchRow(request.request_id, tokens, target_pages=max(0, blocks - claim.target))


def _waiting_demand(queue, claims, free, worker_ready):
    from vllm.v1.spec_decode.cdb_av_kv_progress import (
        complete_reservations_fit,
        has_refill_demand,
    )

    capacity = queue.s.max_num_running_reqs
    active = set(queue.leases) - set(getattr(queue, "_worker_step_ready_ids", ())) - worker_ready.keys()
    staged = claims.keys() - queue.leases.keys() - queue.ready.keys() - queue.inflight.keys()
    return has_refill_demand(
        capacity, active, staged, progress=getattr(queue, "_kv_progress_request_id", None),
        fully_reserved=complete_reservations_fit(*free, claims.values(), margin=2 * capacity),
    )



def enumerate_target_batches(queue, selected, token_budget):
    """Enumerate executable subsets of the current Ready selection and FIFO Prefill.

    This projection uses the original per-request budgets and the live shared
    completion order. Only the original selection can reach the worker.
    """
    selected = tuple(selected)
    progress = getattr(queue, "_kv_progress_request_id", None)
    seen = set()
    plans = []
    for count in range(len(selected), -1, -1):
        for keep in combinations(selected, count):
            if progress in selected and progress not in keep:
                continue
            plan = forecast_target(queue, token_budget, selected=keep)
            if plan is None or not plan.scheduled:
                continue
            key = (tuple(plan.scheduled.items()), plan.verify, plan.fresh)
            if key not in seen:
                seen.add(key)
                plans.append(plan)
    return plans


def compare_target_reclaim(queue, selected, token_budget):
    """Describe scalar-cost victims that unlock extra work in a projected Target.

    No operation changes page tables or ACK state. Full suspension is considered
    only for an unprotected request and keeps the current completion witness.
    """
    base = forecast_target(queue, token_budget, selected=selected)
    if base is None:
        return []
    coverage = base.verify, base.fresh
    if len(base.scheduled) == queue.s.max_num_running_reqs:
        return []
    claims = queue._safe_kv_claims()
    candidates = []
    for claim in claims:
        rid = claim.request_id
        if rid in queue.preempt_protected or rid in base.scheduled:
            continue
        if claim.draft and rid in queue.cached_leases:
            remapped = forecast_target(queue, token_budget, selected=selected, reclaim=Reclaim(rid, 0))
            if remapped and coverage[0] <= remapped.verify and coverage[1] <= remapped.fresh and (
                    coverage != (remapped.verify, remapped.fresh)):
                request = queue.s.requests[rid]
                candidates.append((rid, "draft_cache", 0, request.num_tokens, remapped))
                continue
        if claim.target or claim.draft:
            suspended = forecast_target(queue, token_budget, selected=selected, reclaim=Reclaim(rid, None))
            if suspended and coverage[0] <= suspended.verify and coverage[1] <= suspended.fresh and (
                    coverage != (suspended.verify, suspended.fresh)):
                request = queue.s.requests[rid]
                candidates.append((rid, "suspend", request.num_tokens, request.num_tokens, suspended))
    return candidates
