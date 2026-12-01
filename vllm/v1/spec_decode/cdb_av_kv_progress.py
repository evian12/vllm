# SPDX-License-Identifier: Apache-2.0
"""A stable two-domain finisher with real Target and Draft opportunities.

Residency is bounded by safe growth, not the execution batch width. The caller
must retain the selected finisher until it leaves, prioritize its Ready work,
and keep one Draft opportunity when that request is between stages.
"""
from dataclasses import replace

from vllm.v1.spec_decode.cdb_av_kv_domain_safety import domain_safe_sequence


def complete_reservations_fit(target_free, draft_free, claims, *, margin):
    """Every request can grow to its maximum simultaneously in BOTH domains."""
    if any(type(v) is not int or v < 0 for v in (target_free, draft_free, margin)):
        raise ValueError('Reservation resources must be nonnegative integers')
    claims = list(claims)
    if len({c.request_id for c in claims}) != len(claims):
        raise ValueError('Duplicate reservation claims')
    return (target_free-margin >= sum(c.max_target-c.target for c in claims)
            and draft_free-margin >= sum(c.max_draft-c.draft for c in claims))


def has_refill_demand(capacity, active_ids, staged_ids, *, progress, fully_reserved):
    """Prefill only the missing Draft work; Ready can free slots within H.

    A full Active set cannot admit another prefill even in the fully reserved
    mode. Thus leaving that mode cannot hide the pin behind four other Carry
    members. If the pin is between stages in a contested state, keep its slot.
    """
    if type(capacity) is not int or capacity < 1 or type(fully_reserved) is not bool:
        raise ValueError('Invalid Draft demand capacity or reservation mode')
    active, staged = set(active_ids), set(staged_ids)
    if active & staged or len(active) > capacity:
        raise ValueError('Invalid Draft demand membership')
    reserve = int(not fully_reserved and progress is not None
                  and progress not in active and progress not in staged)
    return len(active)+len(staged)+reserve < capacity


def progress_sequence(target_free, draft_free, claims, *, margin, progress=None):
    claims = list(claims)
    if complete_reservations_fit(target_free, draft_free, claims, margin=margin):
        order = tuple(c.request_id for c in claims)
        if progress is None:
            return order
        if progress not in order:
            raise ValueError('Progress request requires exactly one live claim')
        return (progress, *[rid for rid in order if rid != progress])
    if progress is None:
        return domain_safe_sequence(target_free, draft_free, claims, margin=margin)
    first = next((claim for claim in claims if claim.request_id == progress), None)
    if first is None:
        # Preserve the distinction between an infeasible state and an invalid
        # pin in an otherwise feasible state.
        if domain_safe_sequence(target_free, draft_free, claims, margin=margin) is None:
            return None
        raise ValueError('Progress request requires exactly one live claim')
    if (first.max_target-first.target > target_free-margin
            or first.max_draft-first.draft > draft_free-margin):
        return None
    # Finishing a feasible first request adds its holdings to both resources.
    # A complete pinned order itself proves feasibility, so solving the same
    # claims once without the pin adds no check.
    rest = domain_safe_sequence(
        target_free+first.target, draft_free+first.draft,
        [c for c in claims if c.request_id != progress], margin=margin)
    return None if rest is None else (progress, *rest)


def progress_after_growth(target_free, draft_free, claims, request_id, *,
                          target=0, draft=0, margin, progress=None):
    if any(type(v) is not int or v < 0
           for v in (target_free, draft_free, target, draft, margin)):
        raise ValueError('Progress resources must be nonnegative integers')
    claims = list(claims)
    if sum(c.request_id == request_id for c in claims) != 1:
        raise ValueError('Progress growth requires one known claim')
    projected = [replace(c, target=c.target+target, draft=c.draft+draft)
                 if c.request_id == request_id else c for c in claims]
    if target > target_free or draft > draft_free:
        return None
    return progress_sequence(target_free-target, draft_free-draft, projected,
                             margin=margin, progress=progress)


def can_refill_with_progress(capacity, active_ids, planned_ids, candidate, *, progress):
    """Use all slots with the finisher active; otherwise retain its next slot."""
    if type(capacity) is not int or capacity < 1:
        raise ValueError('Draft capacity must be a positive integer')
    active, planned = set(active_ids), set(planned_ids)
    if active & planned or len(active)+len(planned) > capacity:
        raise ValueError('Draft admission membership exceeds execution capacity')
    occupied = active | planned
    if candidate in occupied:
        raise ValueError('Draft candidate already occupies an active slot')
    limit = capacity
    if progress is not None and progress not in occupied and candidate != progress:
        limit -= 1
    return len(occupied) < limit


def select_progress_ready(running_ids, ready_ids, protected_ids, capacity, *,
                          costs, token_budget, progress):
    """Reserve actual Target selection for a published finisher, preserving FIFO otherwise."""
    from vllm.v1.spec_decode.cdb_av_config import select_ready_request_ids
    running_ids, ready_ids = list(running_ids), list(ready_ids)
    if progress in ready_ids and progress in running_ids and capacity > 0:
        ready_ids = [progress, *[rid for rid in ready_ids if rid != progress]]
        # Native prefill/recompute rows also obey the Scheduler's real per-tick
        # execution cap. Do not let their logical count suppress this Ready row.
        ready_set, protected = set(ready_ids), set(protected_ids)
        native = [rid for rid in running_ids if rid not in ready_set and rid not in protected]
        deferred = set(native[max(0, capacity-1):])
        running_ids = [rid for rid in running_ids if rid not in deferred]
    return select_ready_request_ids(running_ids, ready_ids, protected_ids, capacity,
                                    ready_token_costs=costs, token_budget=token_budget)
