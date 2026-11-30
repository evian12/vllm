# SPDX-License-Identifier: Apache-2.0
"""Independent Target/Draft resource proof; domains are never fungible.

A feasible finisher consumes its remaining claim, then returns its maximum.
Net work therefore increases by its existing allocation in EACH domain.
The caller must preserve this proof at real growth and schedule finishers.
"""
from dataclasses import replace


def _nonnegative(*values):
    if any(type(v) is not int or v < 0 for v in values):
        raise ValueError('KV domain resources must be nonnegative integers')


def domain_safe_sequence(target_free, draft_free, claims, *, margin):
    """Oldest feasible first; exact monotone two-resource completion test."""
    _nonnegative(target_free, draft_free, margin)
    pending = list(claims)
    if len({c.request_id for c in pending}) != len(pending):
        raise ValueError('Duplicate KV domain claims')
    target_work, draft_work = target_free-margin, draft_free-margin
    if min(target_work, draft_work) < 0:
        return None
    order = []
    while pending:
        index = next((i for i, c in enumerate(pending)
                      if c.max_target-c.target <= target_work
                      and c.max_draft-c.draft <= draft_work), None)
        if index is None:
            return None
        claim = pending.pop(index)
        target_work += claim.target
        draft_work += claim.draft
        order.append(claim.request_id)
    return tuple(order)


def domain_sequence_after_growth(target_free, draft_free, claims, request_id,
                                 *, target=0, draft=0, margin):
    """Project one allocation without mutating claims, pools or ownership."""
    _nonnegative(target_free, draft_free, margin, target, draft)
    claims = list(claims)
    if sum(c.request_id == request_id for c in claims) != 1:
        raise ValueError('Domain growth requires exactly one known claim')
    projected = [replace(c, target=c.target+target, draft=c.draft+draft)
                 if c.request_id == request_id else c for c in claims]
    if target > target_free or draft > draft_free:
        return None
    return domain_safe_sequence(target_free-target, draft_free-draft,
                                projected, margin=margin)
