# SPDX-License-Identifier: Apache-2.0
"""Read-only KV proofs for one concrete Draft or Target batch."""

from dataclasses import dataclass, replace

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
    held = {claim.request_id: claim.target for claim in claims}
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
        upper = min(scheduler.max_model_len,
                    request.num_computed_tokens + tokens + scheduler.num_lookahead_tokens)
        pages = (upper + queue.block_size - 1) // queue.block_size
        row = BatchRow(rid, tokens, target_pages=max(0, pages - held[rid]))
        if prove_batch(free, claims, (*chosen, row), capacity=cap,
                       token_budget=token_budget, margin=2 * cap, progress=progress) is None:
            continue
        chosen.append(row)
        remaining -= tokens
        if len(chosen) == cap or remaining == 0:
            break
    return frozenset(row.request_id for row in chosen)
