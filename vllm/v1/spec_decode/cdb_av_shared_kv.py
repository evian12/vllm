# SPDX-License-Identifier: Apache-2.0
"""Transactional byte accounting for a shared, model-typed KV pool.

The Worker must supply physical backing and confirm when a lease is quiescent.
"""
from dataclasses import dataclass
from enum import IntEnum
from threading import Lock

from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


class KVDomain(IntEnum):
    TARGET = 0
    DRAFT = 1


@dataclass(frozen=True)
class KVPageRequest:
    domain: KVDomain
    request_id: str
    pages: int

    def __post_init__(self):
        if (not isinstance(self.domain, KVDomain)
                or not self.request_id or type(self.pages) is not int or self.pages <= 0):
            raise ValueError("KV allocation requires an owner, domain and positive pages")


@dataclass(frozen=True)
class KVLease:
    lease_id: int
    allocation: KVPageRequest


@dataclass(frozen=True)
class KVPoolSnapshot:
    revision: int
    free_bytes: int
    page_bytes: tuple[int, int]
    margin_pages: tuple[int, int]
    reservations: tuple[KVPageRequest, ...] = ()

    def _bytes(self, pages):
        return pages[0] * self.page_bytes[0] + pages[1] * self.page_bytes[1]

    @property
    def available_bytes(self):
        held = sum(row.pages * self.page_bytes[row.domain] for row in self.reservations)
        return self.free_bytes - self._bytes(self.margin_pages) - held

    def project(self, requests):
        """Charge one complete batch and consume only its owners' reservations."""
        remaining = {(row.domain, row.request_id): row.pages for row in self.reservations}
        free = self.free_bytes
        for row in requests:
            key = row.domain, row.request_id
            free -= row.pages * self.page_bytes[row.domain]
            if key in remaining:
                remaining[key] = max(0, remaining[key] - row.pages)
        reserved = tuple(KVPageRequest(domain, req, n)
                         for (domain, req), n in remaining.items() if n)
        result = KVPoolSnapshot(self.revision, free, self.page_bytes, self.margin_pages, reserved)
        return result if result.available_bytes >= 0 else None

    def completion_fits(self, claims, *, progress=None):
        """Give reserved bytes to their own claims in the completion proof."""
        free = self.available_bytes
        if free < 0:
            return False
        reserved = {(row.domain, row.request_id): row.pages for row in self.reservations}
        weighted = []
        for c in claims:
            target = min(c.max_target, c.target + reserved.get((KVDomain.TARGET, c.request_id), 0))
            draft = min(c.max_draft, c.draft + reserved.get((KVDomain.DRAFT, c.request_id), 0))
            weighted.append(KVClaim(c.request_id, self._bytes((target, draft)), 0,
                                    self._bytes((c.max_target, c.max_draft)), 0))
        return progress_sequence(free, 0, weighted, margin=0, progress=progress) is not None


class SharedKVResources:
    """Own capacity and release state; domains retain their own page tables."""

    def __init__(self, total_bytes, page_bytes, margin_pages):
        if (type(total_bytes) is not int or total_bytes <= 0
                or len(page_bytes) != 2 or any(type(n) is not int or n <= 0 for n in page_bytes)
                or len(margin_pages) != 2 or any(type(n) is not int or n < 0 for n in margin_pages)):
            raise ValueError("Invalid shared KV budget")
        self._state = KVPoolSnapshot(0, total_bytes, tuple(page_bytes), tuple(margin_pages))
        if self._state.available_bytes < 0:
            raise ValueError("KV budget cannot protect both domains")
        self._lock = Lock()
        self._allocated: dict[int, KVLease] = {}
        self._releasing: set[int] = set()
        self._next_lease = 0

    def snapshot(self):
        with self._lock:
            return self._state

    def _publish(self, state):
        self._state = KVPoolSnapshot(self._state.revision + 1, state.free_bytes,
                                     state.page_bytes, state.margin_pages, state.reservations)

    def set_reservation(self, request, *, revision, clear=False):
        """Set or remove the caller's unallocated progress commitment."""
        with self._lock:
            if revision != self._state.revision:
                return False
            old = self._state
            existing = tuple(row for row in old.reservations
                             if (row.domain, row.request_id) != (request.domain, request.request_id))
            updated = KVPoolSnapshot(revision, old.free_bytes, old.page_bytes, old.margin_pages,
                                     existing if clear else (*existing, request))
            if updated.available_bytes < 0:
                return False
            self._publish(updated)
            return True

    def allocate(self, requests, *, revision):
        """Commit capacity for all rows at the observed revision, or none."""
        requests = tuple(requests)
        with self._lock:
            if revision != self._state.revision:
                return None
            proposed = self._state.project(requests)
            if proposed is None:
                return None
            if not requests:
                return ()
            leases = tuple(KVLease(self._next_lease + i, row) for i, row in enumerate(requests))
            self._allocated.update((lease.lease_id, lease) for lease in leases)
            self._next_lease += len(leases)
            self._publish(proposed)
            return leases

    def _validate_lease(self, lease):
        if self._allocated.get(lease.lease_id) is not lease:
            raise ValueError("Foreign or released KV lease")

    def defer_release(self, lease):
        """Mark a lease awaiting Worker release confirmation."""
        with self._lock:
            self._validate_lease(lease)
            self._releasing.add(lease.lease_id)

    def confirm_release(self, lease):
        """Make bytes available after the Worker definitively releases them."""
        with self._lock:
            self._validate_lease(lease)
            if lease.lease_id not in self._releasing:
                raise ValueError("KV lease was not marked for release")
            state = self._state
            row = lease.allocation
            free = state.free_bytes + row.pages * state.page_bytes[row.domain]
            self._releasing.remove(lease.lease_id)
            del self._allocated[lease.lease_id]
            self._publish(KVPoolSnapshot(state.revision, free, state.page_bytes,
                                         state.margin_pages, state.reservations))
