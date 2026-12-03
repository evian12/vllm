# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from vllm.v1.spec_decode.cdb_av_kv_page_map import SharedKVPageMap
from vllm.v1.spec_decode.cdb_av_live_shared_kv import DomainBlocks, LiveSharedKV
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from vllm.v1.spec_decode.cdb_av_persistent import worker_rpc
from vllm.v1.spec_decode.cdb_av_shared_kv import KVDomain, KVPageRequest
from vllm.v1.spec_decode.cdb_av_shared_kv_worker import LiveKVWorker


def test_shared_worker_maps_independent_logical_ids_and_rejects_stale_publication():
    worker = LiveKVWorker("cpu", 24, (4, 1), 4)
    target = dict(domain=0, owner="a", logical=(4,), physical=(3,), lease=7)
    receiver = dict(domain=1, owner="b", logical=(1,), physical=(12,), lease=8)
    worker.apply(dict(sequence=1, add=[target], release=[]))
    assert worker.translate(KVDomain.TARGET, [4], "a") == [3]
    with pytest.raises(RuntimeError, match="Overlapping"):
        worker.apply(dict(sequence=2, add=[receiver], release=[]))
    with pytest.raises(RuntimeError, match="Stale"):
        worker.apply(dict(sequence=1, add=[], release=[]))
    with pytest.raises(RuntimeError, match="did not receive"):
        worker.translate(KVDomain.DRAFT, [1], "b", generations=[8])


def test_domain_release_does_not_credit_pages_until_worker_ack():
    arena = SharedKVPageMap(total_bytes=16, page_bytes=(4, 1), margin_pages=(0, 0))
    shared = SimpleNamespace(arena=arena, pending=[])
    pool = DomainBlocks(shared, KVDomain.TARGET, 4, 16)
    blocks = pool.get_new_blocks(2, request_id="a")
    assert len(blocks) == 2
    with pytest.raises(RuntimeError, match="partially"):
        pool.free_blocks(blocks[:1])
    start = arena.snapshot().free_bytes

    def ack(releases):
        assert arena.snapshot().free_bytes == start
        for lease, mapping in releases:
            arena.confirm_release(lease, worker_block_ids=mapping["physical"])

    shared.publish = ack
    pool.free_blocks(blocks)
    assert arena.snapshot().free_bytes == start + 8


def test_finish_proof_releases_known_addresses_and_preserves_the_pin():
    arena = SharedKVPageMap(total_bytes=16, page_bytes=(4, 1), margin_pages=(0, 0))
    req = KVPageRequest(KVDomain.TARGET, "a", 2)
    arena.commit(arena.prepare([req], revision=0))
    plan = arena.prepare([], revision=arena.snapshot().revision)
    claims = [KVClaim("b", 0, 0, 3, 0), KVClaim("a", 2, 0, 2, 0)]
    assert arena.completion_order(claims, progress=None, plan=plan) == ("a", "b")
    assert arena.completion_order(claims, progress="b", plan=plan) is None


def test_draft_translation_rejects_absent_owner_foreign_owner_and_stale_generation():
    worker = LiveKVWorker("cpu", 24, (4, 1), 4)
    lease = dict(domain=1, owner="a", logical=(4,), physical=(9,), lease=7)
    worker.apply(dict(sequence=1, add=[lease], release=[]))
    with pytest.raises(RuntimeError, match="owner and generations"):
        worker.translate(KVDomain.DRAFT, [4])
    with pytest.raises(RuntimeError, match="did not receive"):
        worker.translate(KVDomain.DRAFT, [4], "b", generations=[7])
    with pytest.raises(RuntimeError, match="did not receive"):
        worker.translate(KVDomain.DRAFT, [4], "a", generations=[6])
    with pytest.raises(RuntimeError, match="did not receive"):
        worker.translate(KVDomain.DRAFT, [4], "a", generations=[None])
    assert worker.translate(KVDomain.DRAFT, [4], "a", generations=[7]) == [9]


def test_draft_prepare_combines_mapping_apply_without_weakening_worker_ack():
    worker = LiveKVWorker("cpu", 24, (4, 1), 4)
    arena = LiveSharedKV.__new__(LiveSharedKV)
    arena.pending = [dict(domain=1, owner="a", logical=(1,), physical=(5,), lease=4)]
    arena.sequence = 0
    plan = dict(req_id="a", blocks=[1], kv_generations=[4])
    payload = arena.begin_publication()
    assert arena.pending

    def prepare(plans, requests):
        assert worker.translate(KVDomain.DRAFT, [1], "a", generations=[4]) == [5]
        return {"prepared": [item["req_id"] for item in plans]}

    runner = SimpleNamespace(_cdb_live_kv=worker,
                             _cdb_persistent_session=SimpleNamespace(prepare=prepare), requests={})
    ack = worker_rpc(runner, "p2_prepare", {"plans": [plan], "kv_publication": payload})
    with pytest.raises(RuntimeError, match="ACK mismatch"):
        arena.acknowledge_publication(payload, {"sequence": 0, "released": []})
    assert arena.pending
    arena.acknowledge_publication(payload, ack["kv_ack"])
    assert not arena.pending and ack["prepared"] == ["a"]
