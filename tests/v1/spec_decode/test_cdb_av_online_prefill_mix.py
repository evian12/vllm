# SPDX-License-Identifier: Apache-2.0

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue


@pytest.mark.parametrize(
    ("case", "plans_mix"),
    [("safe_aged", True), ("recent", False), ("no_demand", False),
     ("kv_denied", False), ("too_large", False), ("disabled", False)],
)
def test_online_target_mixes_first_prefill_with_verify(tmp_path, monkeypatch, case, plans_mix):
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.time", lambda: 10.0)
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=64,
        max_model_len=512, skip_tokenizer_init=True,
    )
    rows = create_requests(num_requests=4, num_tokens=8, max_tokens=16)
    for request in rows:
        request.append_output_token_ids([42])
        request.num_computed_tokens = 8
        request.spec_token_ids = [2, 3]
        request.status = RequestStatus.RUNNING
        scheduler.requests[request.request_id] = request
        scheduler.running.append(request)
    fresh, = create_requests(num_requests=1, num_tokens=56 if case == "too_large" else 16,
                             max_tokens=64, req_ids=["fresh"])
    fresh.arrival_time = 9.999 if case == "recent" else 9.0
    scheduler.add_request(fresh)

    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = scheduler
    queue.window = 1
    queue.online_phase_enabled = True
    queue._online_mix_waiting_prefill = case != "disabled"
    queue._online_prefill_wait = 0.1
    queue._kv_reservation_policy = "domain_refill"
    queue._kv_progress_request_id = rows[-1].request_id
    queue._safe_kv_order = lambda: {r.request_id: i for i, r in enumerate(rows[::-1])}
    queue.target_refill_demand_allows = lambda: case != "no_demand"
    queue.leases, queue.inflight, queue.draft_wait = {}, {}, {}
    queue.ready = {r.request_id: {"tokens": [2, 3], "ready_at": 1.0} for r in rows}
    checked = []

    def fits(request, n, *, computed=None, lookahead=None, require_complete_reservation=False):
        if request is fresh:
            checked.append((n, computed, lookahead, require_complete_reservation))
            return case != "kv_denied"
        return True

    queue.target_allocation_fits_kv = fits
    scheduler._cdb_p2 = queue
    batch = scheduler.schedule()
    assert rows[-1].request_id in batch.scheduled_spec_decode_tokens
    assert len(batch.scheduled_spec_decode_tokens) == (3 if plans_mix else 4)
    assert len(batch.num_scheduled_tokens) == 4
    assert bool(batch.scheduled_new_reqs) == plans_mix
    if plans_mix:
        assert batch.num_scheduled_tokens["fresh"] == 16
        assert checked == [(16, 0, 0, True), (16, 0, 0, False)]
        assert rows[-2].request_id in queue.ready
        assert rows[-2].request_id not in batch.scheduled_spec_decode_tokens
    elif case == "kv_denied":
        assert checked == [(16, 0, 0, True)]
    else:
        assert not checked


@pytest.mark.parametrize(
    ("target_blocks", "draft_blocks", "should_mix"),
    [(40, 40, True), (24, 40, False), (40, 20, False)],
)
def test_full_verify_batch_cedes_row_only_with_both_complete_reservations(
    tmp_path, target_blocks, draft_blocks, should_mix,
):
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=64,
        max_model_len=512, num_blocks=target_blocks, skip_tokenizer_init=True,
    )
    scheduler.num_lookahead_tokens = 8
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = scheduler
    queue.window = 1
    queue.block_size = 16
    queue.max_k = 8
    queue.online_phase_enabled = True
    queue._online_mix_waiting_prefill = True
    queue._online_prefill_wait = 0.1
    queue._kv_reservation_policy = "domain_refill"
    queue._preserve_prefill_kv_headroom = True
    queue._model_domain_pool = DraftDomainBlockPool(draft_blocks, False, 16)
    queue.leases, queue.inflight, queue.draft_wait = {}, {}, {}
    queue.cached_leases, queue.ready = {}, {}
    rows = create_requests(num_requests=4, num_tokens=8, max_tokens=16)
    for request in rows:
        scheduler.kv_cache_manager.allocate_slots(request, 8, num_lookahead_tokens=8)
        request.append_output_token_ids([42])
        request.num_computed_tokens = 8
        request.spec_token_ids = [2, 3]
        request.status = RequestStatus.RUNNING
        scheduler.requests[request.request_id] = request
        scheduler.running.append(request)
        queue.cached_leases[request.request_id] = queue.draft_pool.get_new_blocks(1)
        queue.ready[request.request_id] = {"tokens": [2, 3], "ready_at": 1.0}
    queue._kv_progress_request_id = rows[-1].request_id

    fresh, = create_requests(num_requests=1, num_tokens=16, max_tokens=64, req_ids=["fresh"])
    fresh.arrival_time = 1.0
    scheduler.add_request(fresh)
    scheduler._cdb_p2 = queue
    assert queue.target_allocation_fits_kv(fresh, 16, computed=0, lookahead=0)
    assert queue.target_allocation_fits_kv(
        fresh, 16, computed=0, lookahead=0, require_complete_reservation=True,
    ) is should_mix

    batch = scheduler.schedule()
    assert len(batch.num_scheduled_tokens) == 4
    assert rows[-1].request_id in batch.scheduled_spec_decode_tokens
    assert len(batch.scheduled_spec_decode_tokens) == (3 if should_mix else 4)
    assert [req.req_id for req in batch.scheduled_new_reqs] == (["fresh"] if should_mix else [])


@pytest.mark.parametrize("case, offered", [
    ("full_cadence", True), ("aged_peer", False), ("no_history", False),
    ("one_token_not_enough", False), ("no_measured_cost", False),
    ("already_extra_resident", False), ("no_waiter", False), ("disabled", False),
])
def test_paced_prefill_uses_one_successor_only_when_all_live_streams_have_slack(
    monkeypatch, case, offered,
):
    from types import SimpleNamespace as NS

    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.monotonic", lambda: 10.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._delivery_slack_tpot_s = None if case == "disabled" else .020
    q._draft_deadline = NS(target_s=None if case == "no_measured_cost" else .010)
    q.target_epoch = 42
    q._delivery_last_batch = {"keep": (9.99, 2), "peer": (9.97, 3)}
    if case == "aged_peer":
        q._delivery_last_batch["peer"] = (9.94, 3)
    if case == "no_history":
        del q._delivery_last_batch["peer"]
    if case == "one_token_not_enough":
        q._delivery_last_batch["peer"] = (9.97, 1)
    rows = [NS(request_id=rid, num_output_tokens=10) for rid in ("keep", "peer")]
    if case == "already_extra_resident":
        rows.append(NS(request_id="beyond", num_output_tokens=1))
    q.s = NS(running=rows,
             waiting=None if case == "no_waiter" else NS(peek_request=lambda: NS(request_id="head")))
    assert q._has_delivery_slack_for_successor(2) is offered
    if offered:
        epoch, rid, remaining, cost = q._delivery_slack_offer
        assert (epoch, rid) == (42, "head")
        assert remaining == pytest.approx(.030)
        assert cost == .010
