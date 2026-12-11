# SPDX-License-Identifier: Apache-2.0
"""Compare the pure Verify offer to an actual Scheduler dispatch."""

import json

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode import cdb_av_ready_transfer
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_joint_kv import forecast_target
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_ready_transfer import Acknowledged, Prediction, ReadyTransferShadow, next_offer


@pytest.mark.parametrize("fresh_waiting,extra_ready,mix,early_stop", [
    (False, 0, False, False), (True, 0, False, False), (True, 2, False, False),
    (True, 2, True, False), (True, 0, False, True),
])
def test_verify_expansion_is_read_only_until_worker_ready(tmp_path, monkeypatch, fresh_waiting, extra_ready, mix,
                                                        early_stop):
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(model=str(tmp_path), max_num_seqs=4,
                                 max_num_batched_tokens=128, max_model_len=512,
                                 num_blocks=128, skip_tokenizer_init=True)
    scheduler.num_spec_tokens = 8
    original, carry = create_requests(num_requests=2, num_tokens=16, max_tokens=32,
                                      req_ids=["original", "carry"])
    others = create_requests(num_requests=extra_ready, num_tokens=16, max_tokens=32,
                             req_ids=[f"ready{i}" for i in range(extra_ready)])
    early = create_requests(num_requests=1, num_tokens=16, max_tokens=32, req_ids=["early"]) if early_stop else []
    published = (original, *others)
    for request in (*published, carry, *early):
        scheduler.kv_cache_manager.allocate_slots(request, 16)
        request.num_computed_tokens = 16
        request.status = RequestStatus.RUNNING
        request.append_output_token_ids([42])
        scheduler.requests[request.request_id] = request
        scheduler.running.append(request)
    for request in published:
        request.spec_token_ids = [7, 8]
    if fresh_waiting:
        fresh, = create_requests(num_requests=1, num_tokens=16, max_tokens=32, req_ids=["fresh"])
        scheduler.add_request(fresh)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s, queue.window, queue.target_epoch, queue._p3_steps = scheduler, 1, 0, 1
    queue.block_size, queue.max_k, queue.online_phase_enabled = 16, 8, True
    queue._kv_reservation_policy = "domain_refill"
    queue._model_domain_pool = DraftDomainBlockPool(128, False, 16)
    queue._kv_progress_request_id = "original"
    queue._preserve_prefill_kv_headroom = True
    queue._online_mix_waiting_prefill = mix
    queue._online_prefill_wait = 0.
    queue.leases = {r.request_id: queue.draft_pool.get_new_blocks(2) for r in (carry, *early)}
    queue.cached_leases = {r.request_id: queue.draft_pool.get_new_blocks(2) for r in published}
    queue.inflight, queue.draft_wait = {}, {}
    queue.ready = {r.request_id: {"tokens": [7, 8], "ready_at": 1.0} for r in published}
    scheduler._cdb_p2 = queue
    state = {"active_req_ids": ["carry"], "ready_req_ids": [], "progress": {"carry": 7}, "remaining_steps": 1}
    if early_stop:
        state["active_req_ids"].append("early")
        state["progress"]["early"] = 3
    def ledger():
        return (scheduler.kv_cache_manager.block_pool.get_num_free_blocks(), queue.draft_pool.get_num_free_blocks(),
                tuple(queue._safe_kv_claims()), dict(queue.ready), dict(queue.leases), tuple(carry.spec_token_ids),
                tuple(scheduler.running), tuple(scheduler.waiting))

    initial = ledger()
    prediction = next_offer(queue, state, (), None)
    assert prediction.current == dict.fromkeys(queue.ready, 3)
    assert prediction.after_cap == prediction.current | {"carry": 9}
    assert prediction.target_plans["now"]["fresh"] == (["fresh"] if fresh_waiting else [])
    assert prediction.target_plans["after_cap"]["fresh"] == (["fresh"] if fresh_waiting and not extra_ready else [])
    if mix:
        assert prediction.target_plans["after_cap_mixed_alternative"]["fresh"] == ["fresh"]
    clipped = forecast_target(queue, 3, selected=("carry",), worker_ready={"carry": 8})
    assert "carry" not in clipped.verify and "carry" not in clipped.scheduled
    assert forecast_target(queue, 128, selected=("carry",), worker_ready={"carry": 9}) is None
    assert forecast_target(queue, 128, selected=("original",), worker_ready={"original": 2}) is None
    assert initial == ledger()

    events = []
    monkeypatch.setattr(cdb_av_ready_transfer.logger, "info", lambda _, payload: events.append(json.loads(payload)))
    observer = ReadyTransferShadow()
    queue._draft_ready_transfer = observer
    observer.after_ack(queue, state, (), None)
    target_first = ReadyTransferShadow()
    target_first.after_ack(queue, state, (), "ready_wait")
    queue._p3_steps = 2
    worker = {"active_req_ids": [], "ready_req_ids": ["carry"], "progress": {"carry": 8}, "remaining_steps": 1}
    if early_stop:
        worker["ready_req_ids"].append("early")
        worker["progress"]["early"] = 4
    observer.after_ack(queue, worker, (), "draft_drained")
    # Publish the ACK, as the normal Draft boundary would do.
    for req in (carry, *early):
        rid = req.request_id
        req.spec_token_ids = [9] * worker["progress"][rid]
        queue.ready[rid] = {"tokens": req.spec_token_ids, "ready_at": 1.0}
        queue.cached_leases[rid] = queue.leases.pop(rid)
    actual = scheduler.schedule()
    observer.dispatch(actual)
    original_plan = prediction.target_plans["after_cap_mixed_alternative" if mix else "after_cap"]
    plan = events[0]["published_target"]["plan"]
    assert events[0]["published_target"]["preflight_ns"] >= 0
    if early_stop:
        assert "early" not in original_plan["verify"] and "early" in plan["verify"]
    else:
        assert plan == original_plan
    assert actual.num_scheduled_tokens == plan["scheduled"]
    assert sorted(r.req_id for r in actual.scheduled_new_reqs) == plan["fresh"]
    assert events[0]["widened"] is not mix and events[0]["worker_ready"] == worker["progress"]
    assert sorted(events[0]["actual_verify"]) == plan["verify"]
    assert events[0]["target_plans"] == prediction.target_plans
    assert events[0]["prediction"] == .5
    target_first.dispatch(actual)
    assert events[-1]["draft_continue_prediction"] == .5
    assert target_first.samples == 0

    # A further Draft ACK with no intervening Target makes the prior offer
    # a negative one-step observation even if it already produced Ready work.
    observer.ack = Acknowledged(Prediction(prediction, .5, 0), {"carry": 8}, 4)
    observer.after_ack(queue, worker, (), "draft_drained")
    assert not events[-1]["widened"] and events[-1]["actual_target"] is None
    assert observer.samples == 2 and observer.successes == (0 if mix else 1)
