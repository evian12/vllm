from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.spec_decode.cdb_av_host_kv import HostKVPageStore, host_trim_metadata
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftSession
from vllm.v1.spec_decode.cdb_av_persistent import worker_rpc


def make_worker(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    store = HostKVPageStore.__new__(HostKVPageStore)
    store.capacity, store.layout = 1, {"num_blocks": 10}
    store.handlers = dict.fromkeys(("Target", "Draft"), NS(
        gpu_to_cpu_handler=object(), cpu_to_gpu_handler=object()))
    store.free = {"Target": {0}, "Draft": {0}}
    store.snapshots = {}
    store._transfer = Mock()
    p = ReuseDraftSession.__new__(ReuseDraftSession)
    p.p, p.block_size = NS(device="cuda:0"), 16
    p.members, p.suspended, p.active = {}, {}, set()
    p.cached = {"request": dict(ready=True, fingerprint="fp", tokens=[2, 3], prefix=[1] * 16,
                                kv_inputs=[1] * 16 + [2], blocks=[1, 2])}
    runner = NS(_cdb_host_page_store=store, _cdb_persistent_session=p,
                kv_cache_config=NS(kv_cache_groups=[NS(kv_cache_spec=NS(block_size=16))]),
                input_batch=NS(req_id_to_index={}),
                requests={"request": NS(block_ids=([1, 2],)), "peer": NS(block_ids=([3],))})
    return runner, store


@pytest.mark.parametrize("domain", ["Target", "Draft"])
def test_trim_ack_follows_copy_and_restore_uses_only_own_domain(monkeypatch, domain):
    runner, store = make_worker(monkeypatch)
    if domain == "Target":
        operation = "p2_trim_target_suffix_for_prefill"
        payload = dict(request="request", serial=1, pages=[1, 2], keep=1)
    else:
        operation = "p2_trim_ready_pages"
        payload = dict(request="request", fingerprint="fp", candidates=[2, 3], blocks=[1, 2], keep=1)

    def blocks():
        if domain == "Target":
            return runner.requests["request"].block_ids[0]
        return runner._cdb_persistent_session.cached["request"]["blocks"]

    payload["host"] = dict(ticket=1, deficit=0, valid_inputs=17)
    with pytest.raises(ValueError, match="Invalid CDB host KV trim"):
        worker_rpc(runner, operation, payload)
    assert blocks() == [1, 2] and not store._transfer.called
    payload["host"]["deficit"] = 1

    def assert_still_owned_when_storing(handler, source, target):
        assert blocks() == [1, 2]
        assert source.block_ids.tolist() == [2]
        assert target.block_ids.tolist() == [0]

    store._transfer.side_effect = assert_still_owned_when_storing
    ack = worker_rpc(runner, operation, payload)
    assert blocks() == [1]
    assert ack["released"] == [2]
    assert ack["host"] == dict(ticket=1, positions=[1], valid_inputs=17)
    assert worker_rpc(runner, operation, payload) == ack
    store._transfer.assert_called_once()
    store._transfer.side_effect = None

    args = dict(domain=domain, request="request", ticket=1, positions=[1], destination=[1])
    assert worker_rpc(runner, "p2_restore_host_kv", args) == {"restored": False}
    other = "Draft" if domain == "Target" else "Target"
    assert worker_rpc(runner, "p2_restore_host_kv", args | {"domain": other}) == {"restored": False}
    assert worker_rpc(runner, "p2_restore_host_kv", args | {"destination": [4]})["restored"]
    assert store._transfer.call_count == 2
    assert store._transfer.call_args.args[2].block_ids.tolist() == [4]
    assert worker_rpc(runner, "p2_drop_host_kv", args) == {"dropped": True}
    assert worker_rpc(runner, "p2_restore_host_kv", args) == {"restored": False}
    assert store.free[domain] == {0}


def test_host_trim_saves_valid_pages_only_and_declines_full_store(monkeypatch):
    runner, store = make_worker(monkeypatch)
    payload = dict(request="request", serial=1, pages=[1, 2, 4], keep=1,
                   host=dict(ticket=1, deficit=2, valid_inputs=17))
    runner.requests["request"].block_ids = ([1, 2, 4],)
    assert host_trim_metadata(payload["host"], 16, 1, 3)["positions"] == [1]
    store.free["Target"].clear()
    assert worker_rpc(runner, "p2_trim_target_suffix_for_prefill", payload) == {
        "declined": True, "serial": 1}
    assert runner.requests["request"].block_ids == ([1, 2, 4],)
    assert not store._transfer.called
    store.free["Target"].add(0)
    ack = worker_rpc(runner, "p2_trim_target_suffix_for_prefill", payload)
    assert ack["released"] == [2, 4]
    assert store._transfer.call_args.args[1].block_ids.tolist() == [2]


@pytest.mark.parametrize("host_declines", [True, False])
def test_target_host_prefix_restore_keeps_fallback_query(monkeypatch, host_declines):
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue

    runner, store = make_worker(monkeypatch)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.block_size = 16
    queue._target_host = {}
    queue._verify_temporary = {}
    queue._host_target_prefill = True
    row = NS(request_id="request", num_tokens=18, num_computed_tokens=17)
    queue.ready = {"request": {"tokens": [7, 8]}}
    pool = BlockPool(10, False, 16)
    owned = pool.get_new_blocks(2)
    peer, = pool.get_new_blocks(1)
    filler = pool.get_new_blocks(pool.get_num_free_blocks())
    initial = [block.block_id for block in owned]
    runner.requests["request"].block_ids = (initial.copy(),)
    runner.requests["peer"].block_ids = ([peer.block_id],)
    queue._exact_reclaim_deficit = True
    manager = NS(block_pool=pool, coordinator=NS(get_blocks=lambda rid: (owned,)),
                 get_block_ids=lambda rid: ([block.block_id for block in owned],))
    queue.s = NS(requests={"request": row}, kv_cache_manager=manager)
    queue.rpc = lambda operation, data: worker_rpc(runner, "p2_" + operation, data)
    if host_declines:
        store.free["Target"].clear()
    assert queue._transfer_target_prefill_pages(
        "head", {"request": 1}, {"request": (17, owned, 1)}, 1, 0, 100)
    assert row.num_computed_tokens == 16 and len(owned) == 1
    assert (row.request_id in queue._target_host) is not host_declines
    head, = pool.get_new_blocks(1)
    assert head.block_id == initial[-1]
    runner.requests["head"] = NS(block_ids=([head.block_id],))
    pool.free_blocks(filler)
    owned.extend(pool.get_new_blocks(1))
    count = 1 + 2 + 1
    restored = queue.materialize_target_ready_prefix(row, count)
    assert restored == int(not host_declines)
    assert not queue._target_host and not store.snapshots
    assert row.num_computed_tokens + count - restored == 20
    assert queue.ready[row.request_id]["target_rebuild"] == int(host_declines)


@pytest.mark.parametrize(
    ("free", "phase", "physical", "funded", "host_full"),
    [(0, "first", False, True, False), (0, "continuation", False, True, False),
     (0, "alone", False, False, False), (1, "continuation", False, False, False),
     (0, "alone", True, True, False), (1, "alone", True, False, False),
     (0, "alone", True, True, True)],
)
def test_draft_host_uses_only_idle_confirmed_cache_at_real_deficit(
        monkeypatch, free, phase, physical, funded, host_full):
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_fingerprint import token_fingerprint
    from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    runner, store = make_worker(monkeypatch)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.block_size, queue.max_k = 16, 8
    queue._exact_reclaim_deficit = queue._uses_mixed_prefill = queue._host_draft_cached = True
    queue._kv_reservation_policy, queue._kv_progress_request_id = "domain_refill", "pin"
    queue._draft_host = {}
    queue.ready, queue.inflight, queue.leases = {}, {}, {}
    donor = NS(request_id="request", status=RequestStatus.RUNNING, is_finished=lambda: False,
               prompt_token_ids=[1]*16, output_token_ids=[2, 3, 4], spec_token_ids=[])
    receiver = NS(request_id="receiver", num_computed_tokens=16, num_tokens=17)
    queue.s = NS(requests={"request": donor, "receiver": receiver}, max_model_len=256,
                 running=[donor, receiver], max_num_running_reqs=4, max_num_scheduled_tokens=64,
                 kv_cache_manager=NS(block_pool=NS(get_num_free_blocks=lambda: 0 if physical else 2)))
    queue.window = 1
    queue._physical_only_admission = physical
    pool = DraftDomainBlockPool(10, False, 16)
    queue._model_domain_pool = pool
    owned = pool.get_new_blocks(2)
    filler = pool.get_new_blocks(pool.get_num_free_blocks() - free)
    queue.cached_leases = {"request": owned}
    record = runner._cdb_persistent_session.cached["request"]
    record["fingerprint"] = token_fingerprint(record["prefix"])
    commit = dict(source_fp=record["fingerprint"], old_prefix=record["prefix"],
                  drafts=[2, 3], generated=[2, 3, 4])
    queue.commits = {"request": commit}
    queue._safe_kv_claims = lambda: [
        KVClaim("pin", 1, 1, 1, 1), KVClaim("request", 2, len(owned), 3, 3),
        KVClaim("receiver", 1, 0, 2, 1),
    ]
    queue.rpc = lambda operation, data: worker_rpc(runner, "p2_" + operation, data)
    if host_full:
        store.free["Draft"].clear()
    assert queue._fund_blocked_resident_draft(
        receiver, 1, 8, first_draft=phase == "first", continuation_prefill=phase == "continuation",
    ) is funded
    if not funded:
        assert not store._transfer.called and len(owned) == 2
        return
    if host_full:
        assert commit["kv_valid_upto"] == 16
        assert commit["packed_ready_recovery"]
        assert not queue._draft_host and not store._transfer.called
        assert queue.draft_pool.get_num_free_blocks() == 1
        return
    assert commit["kv_valid_upto"] == 16 and list(queue._draft_host) == ["request"]
    assert len(owned) == 1 and pool.get_num_free_blocks() == 1
    reused, = pool.get_new_blocks(1)
    assert reused.block_id == 2
    pool.free_blocks(filler)
    new, = pool.get_new_blocks(1)
    plan = dict(req_id="request", blocks=[owned[0].block_id, new.block_id], commit=commit,
                prefix=donor.prompt_token_ids + donor.output_token_ids)
    assert queue._restore_draft_host_for_plan(plan, 16) == 17
    assert record["blocks"] == plan["blocks"] and record["kv_valid_upto"] == 17
    assert not queue._draft_host and not store.snapshots
    assert commit["kv_valid_upto"] == 17



def test_target_host_snapshot_extends_by_the_new_deficit_and_restores_both(monkeypatch):
    runner, store = make_worker(monkeypatch)
    store.capacity = 2
    store.free["Target"] = {0, 1}
    runner.requests["request"].block_ids = ([1, 2, 4],)
    operation = "p2_trim_target_suffix_for_prefill"
    payload = dict(request="request", serial=1, pages=[1, 2, 4], keep=2,
                   host=dict(ticket=1, deficit=1, valid_inputs=47))
    first = worker_rpc(runner, operation, payload)
    assert first["host"] == dict(ticket=1, positions=[2], valid_inputs=47)
    extension = dict(request="request", serial=2, pages=[1, 2], keep=1,
                     host=dict(ticket=1, deficit=1, valid_inputs=32, previous=first["host"]))
    with pytest.raises(ValueError, match="extension"):
        stale = extension | {"host": extension["host"] | {"previous": first["host"] | {"positions": [3]}}}
        worker_rpc(runner, operation, stale)
    assert runner.requests["request"].block_ids == ([1, 2],)
    assert store._transfer.call_count == 1
    second = worker_rpc(runner, operation, extension)
    assert second["released"] == [2] and second["host"] == dict(ticket=1, positions=[1, 2], valid_inputs=47)
    assert worker_rpc(runner, operation, extension) == second
    assert runner.requests["request"].block_ids == ([1],)
    assert store._transfer.call_count == 2
    assert store._transfer.call_args.args[1].block_ids.tolist() == [2]
    args = dict(domain="Target", request="request", ticket=1, positions=[1, 2], destination=[2, 4])
    assert worker_rpc(runner, "p2_restore_host_kv", args)["restored"]
    assert store._transfer.call_args.args[1].block_ids.tolist() == [1, 0]
    assert worker_rpc(runner, "p2_drop_host_kv", args) == {"dropped": True}
    assert store.free["Target"] == {0, 1}
