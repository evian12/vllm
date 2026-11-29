# SPDX-License-Identifier: Apache-2.0
"""Single-pool KV safety: grant growth only if a complete finish order remains.

Claims include Target lookahead and private Draft pages through max output.
The free-page margin is never lent. A safe sequence is a resource proof, not
permission to skip per-allocation checks, ownership ACKs, or actual scheduling.
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class KVClaim:
    request_id: str
    target: int
    draft: int
    max_target: int
    max_draft: int

    def __post_init__(self):
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError('Invalid KV request ID')
        if any(type(v) is not int or v < 0 for v in
               (self.target, self.draft, self.max_target, self.max_draft)):
            raise ValueError('KV claims must be nonnegative integer pages')
        if self.target > self.max_target or self.draft > self.max_draft:
            raise ValueError('KV allocation exceeds maximum claim')

    @property
    def held(self):
        return self.target + self.draft

    @property
    def need(self):
        return self.max_target + self.max_draft - self.held


def safe_sequence(free, claims, *, margin):
    """Oldest feasible first; None means no complete finish order exists.

    After hypothetically satisfying a claim, its existing allocation is added
    to work: the newly supplied pages are also returned, so cancel out. With
    one fungible resource, this greedy completion test is exact.
    """
    if type(free) is not int or type(margin) is not int or min(free, margin) < 0:
        raise ValueError('Invalid free KV pages or margin')
    pending = list(claims)
    if len({c.request_id for c in pending}) != len(pending):
        raise ValueError('Duplicate KV claims')
    work = free - margin
    if work < 0:
        return None
    order = []
    while pending:
        index = next((i for i, c in enumerate(pending) if c.need <= work), None)
        if index is None:
            return None
        claim = pending.pop(index)
        work += claim.held
        order.append(claim.request_id)
    return tuple(order)


def sequence_after_growth(free, claims, request_id, *, target=0, draft=0, margin):
    """Project one real allocation without mutating its ledger or the pool."""
    if any(type(v) is not int or v < 0 for v in (target, draft)):
        raise ValueError('Invalid KV allocation growth')
    claims = list(claims)
    if sum(c.request_id == request_id for c in claims) != 1:
        raise ValueError('Growth requires exactly one known KV claim')
    projected = [replace(c, target=c.target+target, draft=c.draft+draft)
                 if c.request_id == request_id else c for c in claims]
    if target + draft > free:
        return None
    return safe_sequence(free-target-draft, projected, margin=margin)
