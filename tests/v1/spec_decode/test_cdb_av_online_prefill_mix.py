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


@pytest.mark.parametrize("case, expected", [
    ("two_overdue_owned", True), ("missing_second_owned_page", False),
    ("resolved_witness", False), ("witness_was_not_verified", False),
    ("already_borrowed_phase", False), ("second_peer_within_delivery_budget", False),
    ("rebuild_needed", False), ("short_token_budget", False),
])
def test_owned_ready_phase_retains_witness_and_uses_only_real_pages(monkeypatch, case, expected):
    from types import SimpleNamespace as NS

    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.monotonic", lambda: 2.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.window = 8
    q.block_size = 16
    q._kv_reservation_policy = "domain_refill"
    q._urgent_owned_verify_tpot = .020
    q._kv_progress_request_id = "pin"
    q._urgent_owned_last_verified = () if case == "witness_was_not_verified" else ("pin",)
    q._urgent_owned_last_window = 8 if case == "already_borrowed_phase" else 7
    q._urgent_owned_verify_outputs = {"a": 2, "b": 3}
    starts = {"a": (1.90, 4), "b": (1.98 if case == "second_peer_within_delivery_budget" else 1.91, 4)}
    q._draft_deadline = NS(last_commit=starts)
    q._verify_cache_debt = {"b": 1} if case == "rebuild_needed" else {}
    q.ready = {"a": {"tokens": [3, 4]}, "b": {"tokens": [7, 8]}}
    if case == "resolved_witness":
        q.ready["pin"] = {"tokens": [1]}
    request_ids = ("pin", "b", "a")
    requests = {rid: NS(request_id=rid, num_output_placeholders=0,
                        num_computed_tokens=14 if rid == "b" and case == "missing_second_owned_page" else 13,
                        is_finished=lambda: False)
                for rid in request_ids}
    q.s = NS(requests=requests, running=list(requests.values()), max_model_len=128,
             max_num_scheduled_tokens=5 if case == "short_token_budget" else 64,
             max_num_running_reqs=4, kv_cache_manager=NS(get_block_ids=lambda _: ([1],)))
    assert q._offer_urgent_owned_verify() is expected
    assert q._kv_progress_request_id == "pin"
    if expected:
        assert q.select_target_ready(request_ids, ("a", "b"), {"pin"}, 64) == ("a", "b")
        assert [request.request_id for request in q.s.running] == ["a", "b", "pin"]
        assert q._urgent_owned_verify_dispatch == ("pin", ("a", "b"))
        assert q._kv_progress_request_id == "pin"


@pytest.mark.parametrize("can_settle, expected", [(True, True), (False, False)])
def test_owned_ready_phase_can_offer_one_already_payable_temporary_peer(monkeypatch, can_settle, expected):
    from types import SimpleNamespace as NS

    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.monotonic", lambda: 2.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.window, q.block_size = 8, 16
    q._urgent_owned_verify_tpot = .020
    q._urgent_settled_verify_page = True
    q._kv_progress_request_id = "pin"
    q._urgent_owned_last_verified = ("pin",)
    q._urgent_owned_verify_outputs = {"a": 2, "b": 2, "c": 2}
    q._draft_deadline = NS(last_commit={rid: (1.90, 5) for rid in ("a", "b", "c")})
    q._verify_cache_debt = {}
    q.ready = {rid: {"tokens": [3, 4]} for rid in ("a", "b", "c")}
    requests = {rid: NS(request_id=rid, num_output_placeholders=0,
                        num_computed_tokens=13 if rid == "a" else 14, is_finished=lambda: False)
                for rid in ("pin", "a", "b", "c")}
    q.s = NS(requests=requests, max_model_len=128, max_num_scheduled_tokens=64, max_num_running_reqs=4,
             kv_cache_manager=NS(get_block_ids=lambda _: ([1],)))
    offered = []

    def preview(request, count):
        offered.append((request.request_id, count))
        return 1 if can_settle else None

    q._temporary_verify_page_floor = preview
    assert q._offer_urgent_owned_verify() is expected
    assert offered == ([("c", 3)] if can_settle else [("c", 3), ("b", 3)])
    if can_settle:
        assert q._urgent_owned_verify_offer == ("pin", ("a", "c"))


def test_a_release_without_a_waiting_recipient_allows_an_owned_ready_batch(monkeypatch):
    from unittest.mock import Mock
    from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue

    monkeypatch.setattr(PersistentDraftQueue, "online_continue_target", lambda _: False)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._coordinate_verify_recovery = True
    q._online_target_verify_rows = 1
    q.ready = {"a": {}, "b": {}}
    q._target_page_wait = {"already_gone": 100}
    q._target_release_at = 200
    q._verify_cache_debt = {}
    q._offer_urgent_owned_verify = Mock(return_value=True)
    assert q.online_continue_target()
    q._offer_urgent_owned_verify.assert_called_once_with()
    assert q._target_release_at == 200


@pytest.mark.parametrize("urgent, mode, expected", [(True, True, True), (False, True, False), (True, False, False)])
def test_urgent_phase_fills_with_an_already_owned_peer_after_witness_change(
    monkeypatch, urgent, mode, expected,
):
    from types import SimpleNamespace as NS

    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.monotonic", lambda: 2.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.window, q.block_size = 8, 16
    q._urgent_owned_verify_tpot = .020
    q._urgent_use_ready_peers = mode
    q._kv_progress_request_id = "pin"
    q._urgent_owned_last_verified = ("previous",)
    q._urgent_owned_verify_outputs = {"a": 2, "b": 2}
    q._draft_deadline = NS(last_commit={"a": (1.90 if urgent else 1.99, 5), "b": (1.99, 5)})
    q._verify_cache_debt = {}
    q.ready = {rid: {"tokens": [3, 4]} for rid in ("a", "b")}
    requests = {rid: NS(request_id=rid, num_output_placeholders=0,
                        num_computed_tokens=13, is_finished=lambda: False)
                for rid in ("pin", "a", "b")}
    q.s = NS(requests=requests, max_model_len=128, max_num_scheduled_tokens=64, max_num_running_reqs=4,
             kv_cache_manager=NS(get_block_ids=lambda _: ([1],)))
    assert q._offer_urgent_owned_verify() is expected
    if expected:
        assert q._urgent_owned_verify_offer == ("pin", ("a", "b"))
