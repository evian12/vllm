# SPDX-License-Identifier: Apache-2.0
"""Exercise READY Draft page ownership and real post-Verify Prepare."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.spec_decode.cdb_av_fingerprint import token_fingerprint
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue, ReuseDraftSession
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from vllm.v1.spec_decode.cdb_av_persistent import worker_rpc


def ready_pair(monkeypatch, prefix_length=25):
    prefix = list(range(prefix_length))
    tokens = list(range(30, 38))
    fingerprint = token_fingerprint(prefix)
    pool = DraftDomainBlockPool(24, False, 16)
    valid_inputs = len(prefix) + len(tokens) - 1
    pages = pool.get_new_blocks((valid_inputs + 15) // 16)
    initial_free = pool.get_num_free_blocks()

    worker = ReuseDraftSession.__new__(ReuseDraftSession)
    worker.p = SimpleNamespace(device="test")
    worker.capacity = 4
    worker.block_size = 16
    worker.max_k = 8
    worker.window = 1
    worker.horizon = None
    worker.members = {}
    worker.suspended = {}
    worker.active = []
    worker.pending_prefill = []
    worker.counters = Counter()
    worker.cached = {"r": {"ready": True, "fingerprint": fingerprint, "prefix": prefix,
                           "tokens": tokens, "kv_inputs": prefix + tokens[:-1],
                           "blocks": [p.block_id for p in pages]}}
    runner = SimpleNamespace(_cdb_persistent_session=worker, requests={})
    sync = []

    def synchronize(device):
        sync.append(device)
        assert pool.get_num_free_blocks() == initial_free
        assert all(page.ref_cnt == 1 for page in pages)

    monkeypatch.setattr("torch.cuda.synchronize", synchronize)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue._uses_mixed_prefill = True
    queue._kv_reservation_policy = "domain_refill"
    queue._kv_progress_request_id = "pin"
    queue._model_domain_pool = pool
    queue.s = SimpleNamespace(max_num_running_reqs=4, kv_cache_manager=SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: 23)))
    queue.block_size = 16
    queue.target_epoch = 1
    queue.audit_leases, queue.leases, queue.inflight, queue.commits = {}, {}, {}, {}
    queue.cached_leases = {"r": pages}
    queue.ready = {"r": {"fingerprint": fingerprint, "tokens": tokens,
                         "context_tokens": len(prefix), "window": 1}}
    queue._safe_kv_claims = lambda: [
        KVClaim("pin", 2, 0, 4, 4), KVClaim("r", 2, len(queue.cached_leases["r"]), 8, 7)
    ]

    def rpc(operation, payload):
        return worker_rpc(runner, "p2_" + operation, payload)

    queue.rpc = rpc
    return queue, worker, runner, pages, prefix, tokens, sync


@pytest.mark.parametrize("keep,budget,expected_forwards", [(0, 64, 1), (1, 64, 1), (1, 8, 2)])
def test_ready_trim_preserves_candidates_and_reuses_only_retained_kv(
        monkeypatch, keep, budget, expected_forwards):
    queue, worker, runner, pages, prefix, tokens, sync = ready_pair(monkeypatch)
    free = queue.draft_pool.get_num_free_blocks()
    ack = queue.trim_ready_draft_pages("r", keep, free + 1)
    assert ack["released"] == [page.block_id for page in pages[keep:]]
    assert sync == ["test"] and queue.draft_pool.get_num_free_blocks() == free + 2 - keep
    assert queue.ready["r"]["tokens"] == worker.cached["r"]["tokens"] == tokens
    assert queue.cached_leases["r"] == pages[:keep]
    assert worker.cached["r"]["blocks"] == [page.block_id for page in pages[:keep]]

    # Verify still uses the original READY payload. The actual commit creates
    # a certificate for only the confirmed next prefix.
    queue.inflight["r"] = {**queue.ready.pop("r"), "old_prefix": prefix}
    generated = [*tokens[:4], 90]
    req = SimpleNamespace(request_id="r", is_finished=lambda: False,
                          sampling_params=SimpleNamespace(extra_args={}))
    queue.committed(req, tokens, generated)
    cert = queue.commits["r"]
    assert cert["kv_valid_upto"] == 16 * keep

    runner.requests["r"] = SimpleNamespace(prompt_token_ids=prefix[:-1],
                                          output_token_ids=[prefix[-1], *generated])
    new_prefix = prefix + generated
    leases = pages[:keep] + queue.draft_pool.get_new_blocks(3 - keep)
    plan = {"req_id": "r", "blocks": [b.block_id for b in leases],
            "prefix": new_prefix, "fingerprint": token_fingerprint(new_prefix),
            "cap": 8, "commit": cert, "reuse": bool(keep)}
    assert worker_rpc(runner, "p2_prepare", {"plans": [plan]}) == {"prepared": ["r"]}
    assert worker.pending_prefill == [
        (new_prefix, 16 * keep, 30, plan["blocks"], "r",
         "reuse_incremental" if keep else "reuse_full")
    ]
    assert worker.members["r"]["kv_inputs"] == new_prefix[:16 * keep]
    assert worker.members["r"]["stale_kv_end"] == 16 * keep

    # Exercise the actual packed input and proposal transition. The stub
    # substitutes model logits, leaving the real mixed/chunked scheduling intact.
    monkeypatch.setenv("CDB_AV_CHUNKED_DRAFT_PREFILL", "1")
    worker.p.device = "cpu"
    worker.p.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(
        max_num_batched_tokens=budget))
    worker.initialized, worker.done, worker.steps_completed = True, False, 0
    worker._draft_stage_pending = None
    worker.policy, worker.threshold = "hf_confidence", 0.8
    unrelated_page, = queue.draft_pool.get_new_blocks(1)
    worker.active = ["peer"]
    worker.members["peer"] = {
        "blocks": [unrelated_page.block_id], "ready": False,
        "next_position": 1, "next_token": 91, "kv_inputs": [0],
        "progress": 0, "tokens": [], "cap": 8,
    }
    forwards = []

    def forward(ids, positions, metadata, last_indices, members, phase):
        assert len(ids) <= budget
        offsets = metadata.query_start_loc_cpu.tolist()
        forwards.append((phase, offsets, list(members)))
        for i, member in enumerate(members):
            span = slice(offsets[i], offsets[i + 1])
            if member == "r":
                assert ids[span].tolist() == [new_prefix[pos] for pos in positions[span].tolist()]
        return None if last_indices is None else torch.tensor([[0.0, 10.0]] * len(members))

    worker._forward = forward
    for cycle in range(expected_forwards):
        progress = worker_rpc(runner, "p2_step", {})
        assert progress["progress"]["r"] == int(cycle == expected_forwards - 1)
    assert len(forwards) == expected_forwards
    assert forwards[-1][0] == "mixed_prefill_decode"
    assert forwards[-1][-1] == ["peer", "r"]
    assert worker.members["r"]["tokens"] == [1]
    assert worker.members["r"]["kv_inputs"] == new_prefix


def test_ready_trim_keeps_cpu_ownership_until_matching_ack(monkeypatch):
    queue, worker, _, pages, _, _, sync = ready_pair(monkeypatch)
    free = queue.draft_pool.get_num_free_blocks()
    genuine_rpc = queue.rpc

    def partial_ack(operation, payload):
        ack = genuine_rpc(operation, payload)
        return {**ack, "released": []}

    queue.rpc = partial_ack
    with pytest.raises(RuntimeError, match="acknowledgement mismatch"):
        queue.trim_ready_draft_pages("r", 1, free + 1)
    assert sync == ["test"]
    assert queue.cached_leases["r"] == pages
    assert queue.draft_pool.get_num_free_blocks() == free
    assert "kv_valid_upto" not in queue.ready["r"]
    assert worker.cached["r"]["blocks"] == [pages[0].block_id]

    queue.rpc = genuine_rpc
    assert queue.trim_ready_draft_pages("r", 1, free + 1)["released"] == [pages[1].block_id]
    assert sync == ["test"]
    assert queue.draft_pool.get_num_free_blocks() == free + 1


def test_ready_trim_skips_absent_shortage_or_protected_owner(monkeypatch):
    queue, worker, _, pages, _, _, sync = ready_pair(monkeypatch)
    free = queue.draft_pool.get_num_free_blocks()
    assert queue.trim_ready_draft_pages("r", 1, free) is None
    queue._kv_progress_request_id = "r"
    assert queue.trim_ready_draft_pages("r", 1, free + 1) is None
    assert sync == []
    assert queue.cached_leases["r"] == pages
    assert worker.cached["r"]["blocks"] == [page.block_id for page in pages]


def test_physical_ready_ack_uses_only_actual_remaining_draft_deficit(monkeypatch):
    queue, worker, _, pages, _, tokens, sync = ready_pair(monkeypatch)
    free = queue.draft_pool.get_num_free_blocks()
    queue.s.kv_cache_manager.block_pool.get_num_free_blocks = lambda: 0
    assert queue.trim_ready_draft_pages("r", 1, free + 1) is None

    queue._physical_only_admission = True
    assert queue.trim_ready_draft_pages("r", 1, free) is None
    assert queue.trim_ready_draft_pages("r", 0, free + 1) is None
    assert sync == []
    # One donor may contribute only part of the receiver's shortfall.
    assert queue.trim_ready_draft_pages("r", 1, free + 2)["released"] == [pages[1].block_id]
    assert sync == ["test"]
    assert queue.draft_pool.get_num_free_blocks() == free + 1
    assert worker.cached["r"]["tokens"] == tokens


def test_physical_ready_can_donate_again_after_new_shortage(monkeypatch):
    queue, worker, _, pages, _, tokens, sync = ready_pair(monkeypatch)
    queue._physical_only_admission = True
    queue.s.kv_cache_manager.block_pool.get_num_free_blocks = lambda: 0
    free = queue.draft_pool.get_num_free_blocks()
    assert queue.trim_ready_draft_pages("r", 1, free + 1)["valid_inputs"] == 16
    assert queue.trim_ready_draft_pages("r", 0, free + 1) is None
    used = queue.draft_pool.get_new_blocks(free + 1)
    assert pages[1] in used
    monkeypatch.setattr("torch.cuda.synchronize", lambda device: sync.append(device))
    genuine_rpc = queue.rpc

    def stale(operation, payload):
        with pytest.raises(RuntimeError, match="Stale or repeated"):
            genuine_rpc(operation, {**payload, "prior_valid_inputs": 24})
        return genuine_rpc(operation, payload)

    queue.rpc = stale
    ack = queue.trim_ready_draft_pages("r", 0, 1)
    assert ack["released"] == [pages[0].block_id] and ack["valid_inputs"] == 0
    assert sync == ["test", "test"] and all(page.ref_cnt == 1 for page in used)
    assert worker.cached["r"]["tokens"] == queue.ready["r"]["tokens"] == tokens
    assert worker.cached["r"]["blocks"] == [] and queue.cached_leases["r"] == []



@pytest.mark.parametrize("decline", [False, True])
def test_physical_ready_save_keeps_only_confirmed_draft_inputs(monkeypatch, decline):
    from vllm.v1.spec_decode.cdb_av_host_kv import HostKVPageStore

    queue, worker, runner, pages, prefix, tokens, sync = ready_pair(monkeypatch, prefix_length=33)
    queue._physical_only_admission = queue._host_draft_cached = True
    queue._draft_host = {}
    store = HostKVPageStore.__new__(HostKVPageStore)
    store.capacity, store.layout = 2, {"num_blocks": 24}
    store.handlers = {"Draft": SimpleNamespace(
        gpu_to_cpu_handler=object(), cpu_to_gpu_handler=object())}
    store.free = {"Draft": set() if decline else {0, 1}}
    store.snapshots = {}
    store._transfer = Mock()
    runner._cdb_host_page_store = store

    free = queue.draft_pool.get_num_free_blocks()
    ack = queue.trim_ready_draft_pages("r", 1, free + 2)
    assert sync == ["test"]
    assert ack["valid_inputs"] == 16
    assert queue.draft_pool.get_num_free_blocks() == free + 2
    assert worker.cached["r"]["tokens"] == tokens
    if decline:
        assert "host" not in ack and not queue._draft_host and not store._transfer.called
        return

    assert ack["host"] == dict(ticket=1, positions=[1, 2], valid_inputs=len(prefix))
    assert store._transfer.call_args.args[1].block_ids.tolist() == [p.block_id for p in pages[1:]]
    queue.inflight["r"] = {**queue.ready.pop("r"), "old_prefix": prefix}
    sampled = [tokens[0], 90]
    req = SimpleNamespace(request_id="r", is_finished=lambda: False,
                          sampling_params=SimpleNamespace(extra_args={}))
    queue.committed(req, tokens, sampled)
    runner.requests["r"] = SimpleNamespace(prompt_token_ids=prefix[:-1],
                                          output_token_ids=[prefix[-1], *sampled])
    leases = pages[:1] + queue.draft_pool.get_new_blocks(2)
    plan = dict(req_id="r", prefix=prefix+sampled, blocks=[b.block_id for b in leases],
                commit=queue.commits["r"])
    assert queue._restore_draft_host_for_plan(plan, 16) == len(prefix)
    assert not queue._draft_host and not store.snapshots
    assert worker.cached["r"]["kv_valid_upto"] == len(prefix)
    assert worker.cached["r"]["tokens"] == tokens


@pytest.mark.parametrize("capacity", [3, 4])
def test_staged_idle_donor_funds_pinned_draft_at_zero_free_pages(monkeypatch, capacity):
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_host_kv import HostKVPageStore

    queue, worker, runner, pages, prefix, tokens, _ = ready_pair(monkeypatch, prefix_length=65)
    queue._physical_only_admission = queue._host_draft_cached = True
    queue._draft_host = {}
    store = HostKVPageStore.__new__(HostKVPageStore)
    store.capacity, store.layout = capacity, {"num_blocks": 24}
    store.handlers = {"Draft": SimpleNamespace(
        gpu_to_cpu_handler=object(), cpu_to_gpu_handler=object())}
    store.free = {"Draft": set(range(capacity))}
    store.snapshots = {}
    store._transfer = Mock()
    runner._cdb_host_page_store = store

    pool = queue.draft_pool
    original = queue.trim_ready_draft_pages("r", 2, pool.get_num_free_blocks() + 3)
    assert original["host"] == dict(ticket=1, positions=[2, 3, 4], valid_inputs=65)
    queue.inflight["r"] = {**queue.ready.pop("r"), "old_prefix": prefix}
    generated = [tokens[0], 90]
    donor = SimpleNamespace(request_id="r", is_finished=lambda: False,
                            sampling_params=SimpleNamespace(extra_args={}),
                            status=RequestStatus.RUNNING, prompt_token_ids=prefix,
                            output_token_ids=generated, spec_token_ids=[])
    queue.committed(donor, tokens, generated)

    pin = SimpleNamespace(request_id="pin")
    queue.s.requests = {"r": donor, "pin": pin}
    queue.s.max_num_scheduled_tokens = 128
    queue.s.kv_cache_manager.block_pool.get_num_free_blocks = lambda: 0
    queue._live_progress_id = lambda _: "pin"
    queue._ready_reclaim_urgency = lambda *_: 0.
    pool.get_new_blocks(pool.get_num_free_blocks())

    real_rpc = queue.rpc
    def check_ack(operation, payload):
        assert pool.get_num_free_blocks() == 0
        ack = real_rpc(operation, payload)
        if not ack.get("declined", False):
            assert real_rpc(operation, payload) == ack
        assert pool.get_num_free_blocks() == 0
        return ack

    queue.rpc = check_ack
    monkeypatch.setattr("torch.cuda.synchronize", lambda _: None)
    assert queue._fund_draft_from_host_snapshot(pin, 1, 1)
    assert pool.get_num_free_blocks() == 1
    assert queue.cached_leases["r"] == pages[:1]
    assert worker.cached["r"]["blocks"] == [pages[0].block_id]
    assert queue.commits["r"]["kv_valid_upto"] == worker.cached["r"]["kv_valid_upto"] == 16
    if capacity == 4:
        assert queue._draft_host["r"] == dict(ticket=1, positions=[1, 2, 3, 4], valid_inputs=65)
        assert store.snapshots["Draft", "r", 1].positions == (1, 2, 3, 4)
        assert store._transfer.call_count == 2
    else:
        assert not queue._draft_host and not store.snapshots
        assert store._transfer.call_count == 1
        assert queue.commits["r"]["packed_ready_recovery"]
