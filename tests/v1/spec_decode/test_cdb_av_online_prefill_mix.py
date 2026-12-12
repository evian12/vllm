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


@pytest.mark.parametrize("case, continued", [
    ("actual_release", True), ("no_release", False), ("not_finished", False),
    ("head_replaced", False), ("full_batch", False), ("needs_target_page", False),
    ("first_draft_denied", False), ("no_ready", False), ("whole_prompt_denied", False),
])
def test_finish_refill_uses_actual_pages_in_a_vacant_verify_row(case, continued):
    from types import SimpleNamespace as NS

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    head = NS(request_id="head", num_prompt_tokens=32, max_tokens=16)
    ready = NS(request_id="ready", num_computed_tokens=13 if case != "needs_target_page" else 15)
    release = 4 if case != "no_release" else 0
    requests = {"ready": ready, "head": head}
    if case == "not_finished":
        requests["finished"] = NS()
    manager = NS(block_pool=NS(get_num_free_blocks=lambda: 8 + release),
                 coordinator=NS(get_blocks=lambda rid: ([object()],)))
    waiting = [head]
    q.s = NS(requests=requests, waiting=NS(peek_request=lambda: waiting[0]),
             max_num_running_reqs=4 if case != "full_batch" else 1,
             max_num_scheduled_tokens=64, kv_cache_manager=manager,
             scheduler_config=NS(long_prefill_token_threshold=16 if case == "whole_prompt_denied" else 0))
    q._settled_finish_refill = True
    q.target_epoch = 3
    q.block_size = 16
    q.ready = {"ready": {"tokens": [2]}} if case != "no_ready" else {}
    q.leases, q.inflight, q.draft_wait, q._target_page_wait = {}, {}, {}, {}
    q._online_target_verify_rows = 0
    q._durable_verify_batch = lambda ready, budget: list(ready)
    q.online_prefill_fits = lambda *args, **kwargs: kwargs == {"funded_idle_row": True}
    q._first_draft_fits = lambda *args, **kwargs: case != "first_draft_denied"

    q.note_target_pages_available(8, ["finished"])
    if case == "head_replaced":
        waiting[0] = NS(request_id="later")
    assert q.online_continue_target() is continued
    assert not q.online_continue_target()
    if continued:
        assert q._settled_finish_mix[:4] == ("head", ("ready",), ("finished",), 4)
    else:
        assert "_settled_finish_mix" not in q.__dict__
