# SPDX-License-Identifier: Apache-2.0
"""Read-only KV feasibility for a proposed Target batch."""
from dataclasses import dataclass, replace

from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


@dataclass(frozen=True)
class KVBatchRow:
    request_id: str
    tokens: int
    target_pages: int
    draft_pages: int = 0
    newcomer: KVClaim | None = None


def target_batch_fits(free, claims, rows, *, row_limit, token_budget, margin,
                      progress=None, shared_page_bytes=None):
    """Prove the batch on a private ledger; the caller owns physical allocation."""
    if len(rows) > row_limit or sum(row.tokens for row in rows) > token_budget:
        return False
    current = {claim.request_id: claim for claim in claims}
    seen = set()
    target_free, draft_free = free
    for row in rows:
        if row.tokens <= 0 or min(row.target_pages, row.draft_pages) < 0:
            raise ValueError("Invalid work in a proposed Target batch")
        request_id = row.request_id
        if request_id in seen:
            raise ValueError("A proposed Target batch repeated a request")
        seen.add(request_id)
        if row.newcomer is not None:
            if request_id != row.newcomer.request_id or request_id in current or row.newcomer.held:
                raise ValueError("Invalid newcomer in a proposed Target batch")
            current[request_id] = row.newcomer
        claim = current[request_id]
        current[request_id] = replace(claim, target=claim.target + row.target_pages,
                                     draft=claim.draft + row.draft_pages)
        target_free -= row.target_pages
        draft_free -= row.draft_pages
    if shared_page_bytes is None:
        return (min(target_free, draft_free) >= margin
                and progress_sequence(target_free, draft_free, current.values(),
                                      margin=margin, progress=progress) is not None)
    target_bytes, draft_bytes = shared_page_bytes
    if min(target_bytes, draft_bytes) < 1:
        raise ValueError("Model page sizes must be positive")
    free_bytes = ((target_free - margin) * target_bytes
                  + (draft_free - margin) * draft_bytes)
    if free_bytes < 0:
        return False
    weighted = [KVClaim(claim.request_id,
                        claim.target * target_bytes + claim.draft * draft_bytes,
                        0, claim.max_target * target_bytes + claim.max_draft * draft_bytes,
                        0) for claim in current.values()]
    return progress_sequence(free_bytes, 0, weighted, margin=0, progress=progress) is not None
