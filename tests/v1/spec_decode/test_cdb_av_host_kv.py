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
