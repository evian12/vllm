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

    def __init__(self, *, total_bytes, page_bytes, margin_pages, exercise_reuse=False):
        target, draft = page_bytes
        if min(target, draft) <= 0 or target % draft or total_bytes % target:
            raise ValueError("Physical sharing requires integral KV page sizes")
        self.units_per_target = target // draft
        self.units = total_bytes // draft
        # The initial region holds null block IDs and never belongs to a lease.
        self._free = set(range(self.units_per_target, self.units))
        self._full = set(range(1, self.units // self.units_per_target))
        self._budget = SharedKVResources(total_bytes - target, page_bytes, margin_pages)
        self._pending: dict[int, PhysicalLease] = {}
        self._live: dict[int, PhysicalLease] = {}
        self._versions = Lock()
        self._last_nonempty_plan = None
        self._confirmed_domain = {} if exercise_reuse else None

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
            if not self._holds_reservations(len(self._free), len(self._full), state.margin_pages, pending):
                return False
            return self._budget.set_reservation(request, revision=revision, clear=clear)

    def _group_is_full(self, group, free):
        ratio = self.units_per_target
        return all(unit in free for unit in range(group * ratio, (group + 1) * ratio))

    def _holds_reservations(self, free_count, full_count, margins, reservations):
        needed = list(margins)
        for row in reservations:
            needed[row.domain] += row.pages
        return (free_count >= needed[KVDomain.TARGET] * self.units_per_target + needed[KVDomain.DRAFT]
                and full_count >= needed[KVDomain.TARGET])

    def _take_units(self, domain, ids):
        ratio = self.units_per_target
        if domain == KVDomain.TARGET:
            return (unit for block in ids for unit in range(block * ratio, (block + 1) * ratio))
        return iter(ids)

    def _plan(self, requests, state):
        projected = state.project(requests)
        if projected is None:
            return None
        if not requests:
            if self._holds_reservations(len(self._free), len(self._full),
                                         projected.margin_pages, projected.reservations):
                return PhysicalPlan(state.revision, (), ())
            return None
        selected = [()] * len(requests)
        free, full = self._free.copy(), self._full.copy()
        for domain in KVDomain:
            for i, request in enumerate(requests):
                if request.domain != domain:
                    continue
                previous = self._confirmed_domain
                if domain == KVDomain.TARGET:
                    if previous is None:
                        ordered = sorted(full)
                    else:
                        # A diagnostic preference among equally sized aligned groups.
                        groups_with_prior_draft = {unit // self.units_per_target for unit, old in previous.items()
                                                   if old == KVDomain.DRAFT}
                        ordered = sorted(full, key=lambda group: (group not in groups_with_prior_draft, group))
                else:
                    # Preserve the usual fragmentation priority in both modes.
                    ratio = self.units_per_target
                    if previous is None:
                        ordered = sorted(free, key=lambda unit: (unit // ratio in full, -unit))
                    else:
                        groups_with_prior_target = {unit // ratio for unit, old in previous.items()
                                                    if old == KVDomain.TARGET}
                        ordered = sorted(free, key=lambda unit: (unit // ratio in full,
                                                                 unit // ratio not in groups_with_prior_target,
                                                                 -unit))
                ids = tuple(ordered[:request.pages])
                if len(ids) != request.pages:
                    return None
                units = tuple(self._take_units(domain, ids))
                free.difference_update(units)
                full.difference_update(unit // self.units_per_target for unit in units)
                selected[i] = ids
        if not self._holds_reservations(len(free), len(full), projected.margin_pages, projected.reservations):
            return None
        return PhysicalPlan(state.revision, requests, tuple(selected))

    def capacity_fits(self, target, draft):
        state = self.snapshot()
        target += state.margin_pages[0]
        draft += state.margin_pages[1]
        if state.reservations:
            return False
        return (len(self._free) >= target * self.units_per_target + draft
                and self.addresses_available(KVDomain.TARGET) >= target)

    def addresses_available(self, domain):
        state = self.snapshot()
        units = len(self._free)
        if domain == KVDomain.TARGET:
            return max(0, min(len(self._full), (units - state.margin_pages[1]) // self.units_per_target))
        return max(0, units - state.margin_pages[0] * self.units_per_target)

    def completion_order(self, claims, *, progress, plan):
        """Retain the complete, physically reachable finish order after growth."""
        state = self.snapshot()
        if state.revision != plan.revision or state.reservations:
            return None
        pending = list(claims)
        staged = [(row.request_id, tuple(self._take_units(row.domain, ids)))
                  for row, ids in zip(plan.requests, plan.block_ids, strict=True)]
        taken = {unit for _, units in staged for unit in units}
        taken_groups = {unit // self.units_per_target for unit in taken}
        available_units = len(self._free) - len(taken)
        available_groups = len(self._full) - len(self._full.intersection(taken_groups))
        target = state.margin_pages[0] + sum(c.max_target - c.target for c in pending)
        draft = state.margin_pages[1] + sum(c.max_draft - c.draft for c in pending)
        if available_groups >= target and available_units >= target * self.units_per_target + draft:
            order = tuple(c.request_id for c in pending)
            return order if progress is None else (progress, *(rid for rid in order if rid != progress))
        held = {}
        for physical in self._live.values():
            row = physical.lease.allocation
            held.setdefault(row.request_id, []).extend(self._take_units(row.domain, physical.block_ids))
        free = self._free.difference(taken)
        for request_id, units in staged:
            held.setdefault(request_id, []).extend(units)
        if progress is not None:
            index = next(i for i, claim in enumerate(pending) if claim.request_id == progress)
            pending.insert(0, pending.pop(index))
        order = []
        while pending:
            aligned = available_groups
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
            released = held.get(row.request_id, ())
            groups = {unit // self.units_per_target for unit in released}
            available_groups -= sum(self._group_is_full(group, free) for group in groups)
            free.update(released)
            available_groups += sum(self._group_is_full(group, free) for group in groups)
        return tuple(order)

    def _prepare(self, requests, state):
        if not requests:
            return self._plan(requests, state)
        key = state.revision, requests
        if self._last_nonempty_plan is not None and self._last_nonempty_plan[0] == key:
            return self._last_nonempty_plan[1]
        plan = self._plan(requests, state)
        self._last_nonempty_plan = key, plan
        return plan

    def prepare(self, requests, *, revision):
        """Preflight typed addresses and existing reservations for the whole batch."""
        with self._versions:
            state = self.snapshot()
            return self._prepare(tuple(requests), state) if state.revision == revision else None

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
            if state.revision != plan.revision or self._prepare(plan.requests, state) != plan:
                return None
            leases = self._budget.allocate(plan.requests, revision=plan.revision)
            assert leases is not None
            physical = tuple(PhysicalLease(lease, ids) for lease, ids in zip(leases, plan.block_ids))
            for item in physical:
                units = tuple(self._take_units(item.lease.allocation.domain, item.block_ids))
                self._free.difference_update(units)
                self._full.difference_update(unit // self.units_per_target for unit in units)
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
            units = tuple(self._take_units(lease.lease.allocation.domain, lease.block_ids))
            self._free.update(units)
            if self._confirmed_domain is not None:
                self._confirmed_domain.update((unit, lease.lease.allocation.domain) for unit in units)
            touched = {unit // self.units_per_target for unit in units}
            self._full.update(group for group in touched if self._group_is_full(group, self._free))
            del self._pending[lease_id]
            del self._live[lease_id]
