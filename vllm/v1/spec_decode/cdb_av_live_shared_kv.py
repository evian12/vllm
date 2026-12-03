# SPDX-License-Identifier: Apache-2.0
"""Request leases and Worker publication for the synchronous CDB KV pilot."""
from collections import defaultdict
from dataclasses import replace

from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_page_map import SharedKVPageMap
from vllm.v1.spec_decode.cdb_av_shared_kv import KVDomain, KVPageRequest


class LiveSharedKV:
    def __init__(self, queue, ack):
        self.queue = queue
        self.arena = SharedKVPageMap(total_bytes=ack["storage_bytes"],
                                    page_bytes=tuple(ack["page_bytes"]),
                                    margin_pages=(2 * queue.s.max_num_running_reqs,) * 2)
        manager = queue.s.kv_cache_manager
        if manager.block_pool.get_usage() or len(manager.coordinator.single_type_managers) != 1:
            raise RuntimeError("Shared KV must attach to an empty full-attention manager")
        count = ack["physical_block_counts"]
        self.target, self.draft = [DomainBlocks(self, domain, count[domain], queue.block_size)
                                   for domain in KVDomain]
        manager.block_pool = manager.coordinator.block_pool = self.target
        native, = manager.coordinator.single_type_managers
        native.block_pool = self.target
        native._null_block = self.target.null_block
        self.pending = []
        self.sequence = 0

    def fit(self, claims, request=None, *, domain=None, pages=0, progress=None):
        state = self.arena.snapshot()
        change = (KVPageRequest(domain, request, pages),) if pages else ()
        plan = self.arena.prepare(change, revision=state.revision)
        if plan is None:
            return None
        if pages:
            field = "target" if domain == KVDomain.TARGET else "draft"
            claims = [replace(c, **{field: getattr(c, field) + pages}) if c.request_id == request else c
                      for c in claims]
        return self.arena.completion_order(claims, progress=progress, plan=plan)

    def complete_fit(self, claims):
        return self.arena.capacity_fits(sum(c.max_target - c.target for c in claims),
                                        sum(c.max_draft - c.draft for c in claims))

    def preflight_target(self, output, claims, *, progress, row_limit, token_budget):
        from vllm.v1.spec_decode.cdb_av_kv_batch import KVBatchRow, target_batch_fits

        if not output.num_scheduled_tokens:
            return
        rows = [KVBatchRow(request, tokens, 0) for request, tokens in output.num_scheduled_tokens.items()]
        snapshot = self.arena.snapshot()
        if (not target_batch_fits((0, 0), claims, rows, row_limit=row_limit,
                                  token_budget=token_budget, margin=0, progress=progress,
                                  shared_snapshot=snapshot)
                or self.fit(claims, progress=progress) is None
                or any(request not in {claim.request_id for claim in claims}
                       for request in output.num_scheduled_tokens)):
            raise RuntimeError("Shared KV complete Target batch proof failed before publication")

    def begin_publication(self, releases=()):
        if not self.pending and not releases:
            return None
        self.sequence += 1
        return {"sequence": self.sequence, "add": self.pending,
                "release": [mapping for _, mapping in releases]}

    def acknowledge_publication(self, payload, result):
        if (not isinstance(result, dict) or result.get("sequence") != self.sequence
                or result.get("released") != payload["release"]):
            raise RuntimeError("Shared KV Worker publication ACK mismatch")
        self.pending = []

    def publish(self, releases=()):
        releases = tuple(releases)
        payload = self.begin_publication(releases)
        if payload is None:
            return
        self.acknowledge_publication(payload, self.queue.rpc("kv_changes", payload))
        for lease, mapping in releases:
            self.arena.confirm_release(lease, worker_block_ids=mapping["physical"])


class DomainBlocks(DraftDomainBlockPool):
    """Keep native domain Block IDs independent of the manager's physical IDs."""

    def __init__(self, shared, domain, count, block_size):
        super().__init__(count, False, block_size)
        self.shared, self.domain = shared, domain
        self.owned = {}

    def get_num_free_blocks(self):
        return min(super().get_num_free_blocks(), self.shared.arena.addresses_available(self.domain))

    def get_new_blocks(self, num_blocks, *, request_id=None):
        if not num_blocks:
            return []
        if request_id is None or num_blocks > super().get_num_free_blocks():
            raise RuntimeError("Shared KV requires an owner and enough logical IDs")
        arena = self.shared.arena
        request = KVPageRequest(self.domain, request_id, num_blocks)
        plan = arena.prepare((request,), revision=arena.snapshot().revision)
        if plan is None:
            raise RuntimeError("Shared KV allocation disagreed with its capacity check")
        lease, = arena.commit(plan)
        blocks = self.free_block_queue.popleft_n(num_blocks)
        logical = tuple(block.block_id for block in blocks)
        mapping = {"domain": int(self.domain), "owner": request_id, "logical": logical,
                   "physical": lease.block_ids, "lease": lease.lease.lease_id}
        self.shared.pending.append(mapping)
        for block in blocks:
            assert block.ref_cnt == 0
            block.ref_cnt = 1
            self.owned[block.block_id] = lease, mapping
        return blocks

    def free_blocks(self, ordered_blocks):
        blocks = self.validate_owned(ordered_blocks)
        batches = defaultdict(list)
        for block in blocks:
            lease, mapping = self.owned[block.block_id]
            batches[lease.lease.lease_id].append(block.block_id)
        releasing = []
        for ids in batches.values():
            lease, mapping = self.owned[ids[0]]
            if set(ids) != set(mapping["logical"]):
                raise RuntimeError("Shared KV full-attention lease was partially freed")
            releasing.append((lease, mapping))
        for lease, _ in releasing:
            self.shared.arena.defer_release(lease)
        self.shared.publish(releasing)
        super().free_blocks(blocks)
        for block in blocks:
            del self.owned[block.block_id]
