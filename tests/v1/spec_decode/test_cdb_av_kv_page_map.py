# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm.v1.spec_decode.cdb_av_kv_batch import KVBatchRow
from vllm.v1.spec_decode.cdb_av_kv_page_map import SharedKVPageMap
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from vllm.v1.spec_decode.cdb_av_page_major_kv import LayerPage, shared_address_views
from vllm.v1.spec_decode.cdb_av_shared_kv import KVDomain, KVPageRequest


def test_physical_ids_are_disjoint_and_late_ack_cannot_release_a_new_lease():
    arena = SharedKVPageMap(total_bytes=16, page_bytes=(4, 1), margin_pages=(1, 0))
    page = KVPageRequest(KVDomain.TARGET, "t", 1)
    plan = arena.prepare([page], revision=0)
    target, = arena.commit(plan)
    assert arena.commit(plan) is None
    same_bytes = KVPageRequest(KVDomain.DRAFT, "d", 4)
    other, = arena.commit(arena.prepare([same_bytes], revision=arena.snapshot().revision))
    assert set(other.block_ids).isdisjoint(range(target.block_ids[0] * 4, target.block_ids[0] * 4 + 4))
    arena.defer_release(target)
    assert arena.prepare([page], revision=arena.snapshot().revision) is None
    with pytest.raises(ValueError, match="did not confirm"):
        arena.confirm_release(target, worker_block_ids=[0])
    arena.confirm_release(target, worker_block_ids=target.block_ids)
    replacement, = arena.commit(arena.prepare([page], revision=arena.snapshot().revision))
    assert replacement.block_ids == target.block_ids
    with pytest.raises(ValueError, match="did not confirm"):
        arena.confirm_release(target, worker_block_ids=target.block_ids)


def test_target_preflight_reuses_batch_proof_and_protects_draft_commitment():
    arena = SharedKVPageMap(total_bytes=24, page_bytes=(4, 1), margin_pages=(1, 4))
    assert arena.set_reservation(KVPageRequest(KVDomain.DRAFT, "carry", 4), revision=0)
    claims = [KVClaim("carry", 0, 0, 0, 4), KVClaim("new", 0, 0, 3, 0)]
    settings = dict(row_limit=2, token_budget=8, progress="carry")
    assert arena.prepare_target([KVBatchRow("new", 9, 1)], claims, **settings) is None
    assert arena.prepare_target([KVBatchRow("new", 8, 3)], claims, **settings) is None
    ready, = arena.commit(arena.prepare_target([KVBatchRow("new", 8, 2)],
                                              [claims[0], KVClaim("new", 0, 0, 2, 0)], **settings))
    assert len(ready.block_ids) == 2
    assert arena.snapshot().reservations[0].request_id == "carry"


def test_typed_views_can_reuse_one_released_physical_address():
    backing = torch.zeros(256, dtype=torch.bfloat16)
    layouts = shared_address_views(backing, [LayerPage("target", False, 2, 4),
                                             LayerPage("draft", True, 1, 4)], block_tokens=2)
    target, draft = layouts["target"], layouts["draft"]
    target[:, 1].fill_(42)
    assert torch.all(draft[:, 2:4] == 42)
    assert torch.all(draft[:, 0:2] == 0)


def test_diagnostic_reuse_prefers_opposite_confirmed_physical_units():
    arena = SharedKVPageMap(total_bytes=44, page_bytes=(4, 1), margin_pages=(1, 1),
                            exercise_reuse=True)
    target = KVPageRequest(KVDomain.TARGET, "target", 1)
    draft = KVPageRequest(KVDomain.DRAFT, "draft", 4)

    def allocate(row):
        plan = arena.prepare([row], revision=arena.snapshot().revision)
        lease, = arena.commit(plan)
        return lease

    def retire(lease):
        arena.defer_release(lease)
        arena.confirm_release(lease, worker_block_ids=lease.block_ids)

    original = allocate(target)
    retire(original)
    middle = allocate(draft)
    group, = original.block_ids
    assert set(middle.block_ids) == set(range(group * 4, (group + 1) * 4))
    retire(middle)
    assert allocate(target).block_ids == original.block_ids
