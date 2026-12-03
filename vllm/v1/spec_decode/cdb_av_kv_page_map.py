# SPDX-License-Identifier: Apache-2.0
"""Physical page IDs for a BF16 Target/Draft shared arena pilot."""
from dataclasses import dataclass
from threading import Lock

from vllm.v1.spec_decode.cdb_av_shared_kv import KVDomain, KVLease, KVPageRequest, SharedKVResources


@dataclass(frozen=True)
class PhysicalLease:
    lease: KVLease
    block_ids: tuple[int, ...]


@dataclass(frozen=True)
class PhysicalPlan:
    revision: int
    requests: tuple[KVPageRequest, ...]
    block_ids: tuple[tuple[int, ...], ...]


class SharedKVPageMap:
    """Map typed block IDs to one common address space, with Worker ACKs."""

    def __init__(self, *, total_bytes, page_bytes, margin_pages):
        target, draft = page_bytes
        if min(target, draft) <= 0 or target % draft or total_bytes % target:
            raise ValueError("Physical sharing requires integral KV page sizes")
        self.units_per_target = target // draft
        self.units = total_bytes // draft
        # The initial region holds null block IDs and never belongs to a lease.
        self._free = set(range(self.units_per_target, self.units))
        self._budget = SharedKVResources(total_bytes - target, page_bytes, margin_pages)
        self._pending: dict[int, PhysicalLease] = {}
        self._live: dict[int, PhysicalLease] = {}
        self._versions = Lock()
        self._available_revision = -1
        self._available = (0, 0)

    def snapshot(self):
        return self._budget.snapshot()

    def set_reservation(self, request, *, revision, clear=False):
        with self._versions:
            state = self.snapshot()
            key = request.domain, request.request_id
            pending = tuple(row for row in state.reservations
                            if (row.domain, row.request_id) != key)
            if not clear:
                pending = (*pending, request)
            if not self._holds_reservations(self._free, state.margin_pages, pending):
                return False
            return self._budget.set_reservation(request, revision=revision, clear=clear)

    def _target_groups(self, free):
        ratio = self.units_per_target
        return sorted(start // ratio for start in free if start % ratio == 0
                      and all(unit in free for unit in range(start + 1, start + ratio)))

    def _holds_reservations(self, free, margins, reservations):
        needed = list(margins)
        for row in reservations:
            needed[row.domain] += row.pages
        return (len(free) >= needed[KVDomain.TARGET] * self.units_per_target + needed[KVDomain.DRAFT]
                and len(self._target_groups(free)) >= needed[KVDomain.TARGET])

    def _take_units(self, domain, ids):
        ratio = self.units_per_target
        if domain == KVDomain.TARGET:
            return (unit for block in ids for unit in range(block * ratio, (block + 1) * ratio))
        return iter(ids)

    def _plan(self, requests, state):
        projected = state.project(requests)
        if projected is None:
            return None
        selected = [()] * len(requests)
        free = self._free.copy()
        for domain in KVDomain:
            for i, request in enumerate(requests):
                if request.domain != domain:
                    continue
                groups = self._target_groups(free)
                if domain == KVDomain.TARGET:
                    ids = tuple(groups[:request.pages])
                else:
                    # Fill fragments first so a Draft row does not strand an
                    # otherwise usable Target region unnecessarily.
                    full = set(groups)
                    ratio = self.units_per_target
                    ordered = sorted(free, key=lambda unit: (unit // ratio in full, -unit))
                    ids = tuple(ordered[:request.pages])
                if len(ids) != request.pages:
                    return None
                free.difference_update(self._take_units(domain, ids))
                selected[i] = ids
        if not self._holds_reservations(free, projected.margin_pages, projected.reservations):
            return None
        return PhysicalPlan(state.revision, requests, tuple(selected))

    def capacity_fits(self, target, draft):
        state = self.snapshot()
        target += state.margin_pages[0]
        draft += state.margin_pages[1]
        if state.reservations:
            return False
        return (len(self._free) >= target * self.units_per_target + draft
                and self.addresses_available(KVDomain.TARGET) >= target - state.margin_pages[0])

    def addresses_available(self, domain):
        """Unreserved, immediately allocatable pages for one typed domain."""
        state = self.snapshot()
        if self._available_revision != state.revision:
            protected = list(state.margin_pages)
            for row in state.reservations:
                protected[row.domain] += row.pages
            target, draft = protected
            ratio = self.units_per_target
            units = len(self._free) - target * ratio - draft
            aligned = len(self._target_groups(self._free)) - target
            self._available = max(0, min(aligned, units // ratio)), max(0, units)
            self._available_revision = state.revision
        return self._available[domain]

    def completion_order(self, claims, *, progress, plan):
        """Retain the complete, physically reachable finish order after growth."""
        state = self.snapshot()
        if state.revision != plan.revision or state.reservations:
            return None
        pending = list(claims)
        if not plan.requests and self.capacity_fits(
                sum(c.max_target - c.target for c in pending),
                sum(c.max_draft - c.draft for c in pending)):
            order = tuple(c.request_id for c in pending)
            return order if progress is None else (progress, *(rid for rid in order if rid != progress))
        held = {}
        for physical in self._live.values():
            row = physical.lease.allocation
            held.setdefault(row.request_id, []).extend(self._take_units(row.domain, physical.block_ids))
        free = self._free.copy()
        for row, ids in zip(plan.requests, plan.block_ids, strict=True):
            units = list(self._take_units(row.domain, ids))
            held.setdefault(row.request_id, []).extend(units)
            free.difference_update(units)
        if progress is not None:
            index = next(i for i, claim in enumerate(pending) if claim.request_id == progress)
            pending.insert(0, pending.pop(index))
        order = []
        while pending:
            aligned = len(self._target_groups(free))
            possible = []
            for index, claim in enumerate(pending):
                target = claim.max_target - claim.target + state.margin_pages[0]
                draft = claim.max_draft - claim.draft + state.margin_pages[1]
                if aligned >= target and len(free) >= target * self.units_per_target + draft:
                    possible.append(index)
            if not possible or (not order and progress is not None and possible[0] != 0):
                return None
            row = pending.pop(possible[0])
            order.append(row.request_id)
            free.update(held.get(row.request_id, ()))
        return tuple(order)

    def prepare(self, requests, *, revision):
        """Preflight typed addresses and existing reservations for the whole batch."""
        with self._versions:
            state = self.snapshot()
            return self._plan(tuple(requests), state) if state.revision == revision else None

    def prepare_target(self, rows, claims, *, row_limit, token_budget, progress=None):
        """Check Target batch work, claim progress, and aligned addresses."""
        from vllm.v1.spec_decode.cdb_av_kv_batch import target_batch_fits

        state = self.snapshot()
        if not target_batch_fits((0, 0), claims, rows, row_limit=row_limit,
                                 token_budget=token_budget, margin=0, progress=progress,
                                 shared_snapshot=state):
            return None
        requests = tuple(KVPageRequest(domain, row.request_id, pages)
                         for row in rows for domain, pages in (
                             (KVDomain.TARGET, row.target_pages), (KVDomain.DRAFT, row.draft_pages))
                         if pages)
        return self.prepare(requests, revision=state.revision)

    def commit(self, plan):
        with self._versions:
            state = self.snapshot()
            if state.revision != plan.revision or self._plan(plan.requests, state) != plan:
                return None
            leases = self._budget.allocate(plan.requests, revision=plan.revision)
            assert leases is not None
            physical = tuple(PhysicalLease(lease, ids) for lease, ids in zip(leases, plan.block_ids))
            for item in physical:
                self._free.difference_update(self._take_units(item.lease.allocation.domain, item.block_ids))
                self._live[item.lease.lease_id] = item
            return physical

    def defer_release(self, lease):
        with self._versions:
            if self._live.get(lease.lease.lease_id) is not lease:
                raise ValueError("Foreign or released physical KV lease")
            self._budget.defer_release(lease.lease)
            self._pending[lease.lease.lease_id] = lease

    def confirm_release(self, lease, *, worker_block_ids):
        with self._versions:
            lease_id = lease.lease.lease_id
            if self._pending.get(lease_id) is not lease or tuple(worker_block_ids) != lease.block_ids:
                raise ValueError("Worker did not confirm the physical KV lease")
            self._budget.confirm_release(lease.lease)
            self._free.update(self._take_units(lease.lease.allocation.domain, lease.block_ids))
            del self._pending[lease_id]
            del self._live[lease_id]
