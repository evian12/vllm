# SPDX-License-Identifier: Apache-2.0
"""Read-only KV feasibility for a proposed Target batch."""
from dataclasses import dataclass, replace

from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from vllm.v1.spec_decode.cdb_av_shared_kv import KVDomain, KVPageRequest, KVPoolSnapshot


@dataclass(frozen=True)
class KVBatchRow:
    request_id: str
    tokens: int
    target_pages: int
    draft_pages: int = 0
    newcomer: KVClaim | None = None


def target_batch_fits(free, claims, rows, *, row_limit, token_budget, margin,
                      progress=None, shared_page_bytes=None, shared_snapshot=None):
    """Prove the batch on a private ledger; the caller owns physical allocation."""
    if shared_page_bytes is not None:
        if shared_snapshot is not None or min(shared_page_bytes) < 1:
            raise ValueError("Specify one valid shared KV budget")
        shared_snapshot = KVPoolSnapshot(0, sum(a * b for a, b in zip(free, shared_page_bytes)),
                                         shared_page_bytes, (margin, margin))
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
    if shared_snapshot is None:
        return (min(target_free, draft_free) >= margin
                and progress_sequence(target_free, draft_free, current.values(),
                                      margin=margin, progress=progress) is not None)
    requests = (KVPageRequest(domain, row.request_id, pages)
                for row in rows for domain, pages in (
                    (KVDomain.TARGET, row.target_pages), (KVDomain.DRAFT, row.draft_pages))
                if pages)
    projected = shared_snapshot.project(requests)
    return projected is not None and projected.completion_fits(current.values(), progress=progress)
