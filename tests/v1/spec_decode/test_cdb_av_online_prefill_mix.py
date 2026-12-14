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
     ("kv_denied", False), ("too_large", False), ("disabled", False),
     ("two_calls", True), ("extra_call", False), ("no_chunk", False),
     ("deferred", False), ("reserve_denied", False), ("terminal", False),
     ("fits_alone", False), ("three_calls", True),
     ("finish", True), ("not_final", False), ("protected", False), ("finish_denied", False)],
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
    prompt = {"two_calls": 80, "extra_call": 100, "no_chunk": 80, "deferred": 80,
              "reserve_denied": 80, "terminal": 80, "fits_alone": 56, "three_calls": 129}
    continuing = case in ("finish", "not_final", "protected", "finish_denied")
    if continuing:
        prompt[case] = 115 if case == "not_final" else 80
    fresh, = create_requests(num_requests=1, num_tokens=prompt.get(case, 56 if case == "too_large" else 16),
                             max_tokens=64, req_ids=["fresh"])
    fresh.arrival_time = 9.999 if case == "recent" else 9.0
    if continuing:
        fresh.status = RequestStatus.RUNNING
        scheduler.requests["fresh"] = fresh
        scheduler.running.append(fresh)
        assert scheduler.kv_cache_manager.allocate_slots(fresh, 55) is not None
        fresh.num_computed_tokens = 55
    else:
        scheduler.add_request(fresh)

    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = scheduler
    queue.window = 1
    queue.online_phase_enabled = True
    queue._online_mix_waiting_prefill = case != "disabled"
    queue._online_prefill_wait = 0.1
    queue._kv_reservation_policy = "domain_refill"
    queue._kv_progress_request_id = rows[-1].request_id
    queue._safe_kv_order = lambda: {r.request_id: i for i, r in enumerate([*rows[::-1], fresh])}
    queue.target_refill_demand_allows = lambda: case != "no_demand"
    queue.leases, queue.inflight, queue.draft_wait = {}, {}, {}
    queue.ready = {r.request_id: {"tokens": [2, 3], "ready_at": 1.0} for r in rows}
    checked = []
    if case in prompt:
        queue.max_k = 8
        queue._mixed_prefill_budgets = ((.1, .01), (.2, .02), (.3, .03))
        queue._draft_deadline = type("Clock", (), {"target_cycle_s": None})()
        queue._mixed_prefill_awaiting_verify = set(queue.ready) if case in ("deferred", "protected") else set()
        scheduler.scheduler_config.enable_chunked_prefill = case != "no_chunk"
        if case == "terminal":
            rows[-2].max_tokens = 4

    def fits(request, n, *, computed=None, lookahead=None, require_complete_reservation=False):
        if request is fresh:
            checked.append((n, computed, lookahead, require_complete_reservation))
            return case not in ("kv_denied", "reserve_denied", "finish_denied")
        return True

    queue.target_allocation_fits_kv = fits
    scheduler._cdb_p2 = queue
    batch = scheduler.schedule()
    assert rows[-1].request_id in batch.scheduled_spec_decode_tokens
    assert len(batch.scheduled_spec_decode_tokens) == (3 if plans_mix else 4)
    assert len(batch.num_scheduled_tokens) == 4
    assert bool(batch.scheduled_new_reqs) == (plans_mix and not continuing)
    if continuing:
        assert ("fresh" in batch.num_scheduled_tokens) == plans_mix
        if plans_mix:
            assert batch.num_scheduled_tokens["fresh"] == 25
            assert queue._chunk_offer["offset"] == 55
            assert checked == [(25, None, None, True), (25, None, None, False)]
        elif case == "finish_denied":
            assert checked == [(25, None, None, True)]
        else:
            assert not checked
    elif plans_mix:
        first = 55 if case in prompt else 16
        assert batch.num_scheduled_tokens["fresh"] == first
        assert checked == [(first, 0, 0, True), (first, 0, 0, False)]
        if case in prompt:
            assert queue._chunk_offer["calls"] == (prompt[case]+63)//64
            assert sum(batch.num_scheduled_tokens.values()) == 64
        assert rows[-2].request_id in queue.ready
        assert rows[-2].request_id not in batch.scheduled_spec_decode_tokens
    elif case in ("kv_denied", "reserve_denied"):
        assert checked == [(55 if case in prompt else 16, 0, 0, True)]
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


@pytest.mark.parametrize("case", ["crossing", "no_history", "no_crossing", "protect_output", "pending_verify", "no_kv",
                                  "cheaper_peer", "late_peer", "terminal_peer", "progress_peer", "competing_peer"])
def test_deadline_mixed_prefill_reuses_the_fourth_target_row(tmp_path, monkeypatch, case):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.time", lambda: 10.)
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.monotonic", lambda: 10.)
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(model=str(tmp_path), max_num_seqs=4,
                                 max_num_batched_tokens=64, max_model_len=512, skip_tokenizer_init=True)
    rows = create_requests(num_requests=4, num_tokens=8, max_tokens=64)
    for request in rows:
        request.append_output_token_ids([42] * 8)
        request.num_computed_tokens = 15
        request.spec_token_ids = [2, 3]
        request.status = RequestStatus.RUNNING
        scheduler.requests[request.request_id] = request
        scheduler.running.append(request)
    head, = create_requests(num_requests=1, num_tokens=16, max_tokens=64, req_ids=["head"])
    head.arrival_time = 9.91 if case == "no_crossing" else 9.93
    scheduler.add_request(head)

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.s, q.window = scheduler, 1
    q.online_phase_enabled = q._online_mix_waiting_prefill = True
    q._kv_reservation_policy = "domain_refill"
    q._online_prefill_wait, q._online_ready_wait = .1, .05
    q._kv_progress_request_id = rows[0].request_id
    q._safe_kv_order = lambda: {row.request_id: index for index, row in enumerate(rows)}
    q._draft_deadline = NS(target_cycle_s=.025, target_s=.015, draft_step_s=.004, service={})
    q._mixed_prefill_budgets = ((.060, .020), (.100, .030), (.140, .040))
    q._mixed_prefill_cost = {(3, 0): (8, .020)} if case != "no_history" else {}
    q._mixed_prefill_first = {rows[-1].request_id: (9.86, .020, [])} if case == "protect_output" else {}
    q._mixed_prefill_awaiting_verify = {rows[-1].request_id} if case == "pending_verify" else set()
    q.target_refill_demand_allows = lambda: True
    q.leases, q.inflight, q.draft_wait = {}, {}, {}
    q.ready = {r.request_id: {"tokens": [2, 3], "ready_at": 9.99} for r in rows}
    if case in ("protect_output", "pending_verify"):
        q._mixed_prefill_awaiting_verify.update(r.request_id for r in rows[1:-1])
    if case.endswith("_peer"):
        peer = rows[0] if case == "progress_peer" else rows[1]
        q._draft_deadline.service[peer.request_id] = (3, 6, 3)
        if case == "late_peer":
            q._mixed_prefill_first[peer.request_id] = (9.80, .020, [])
        if case == "competing_peer":
            # 80ms of current slack covers the 45ms quote alone. At 20ms
            # per token a fifth stream consumes the remaining headroom.
            q._mixed_prefill_first[peer.request_id] = (9.94, .020, [(9.94, 5), (10., 8)])
        if case == "terminal_peer":
            peer.max_tokens = peer.num_output_tokens + 3
    q._durable_verify_batch = lambda ids, budget: list(ids)
    q.target_allocation_fits_kv = Mock(side_effect=lambda req, *a, **kw: req is not head or case != "no_kv")
    scheduler._cdb_p2 = q
    batch = scheduler.schedule()
    assert len(batch.num_scheduled_tokens) == 4
    assert rows[0].request_id in batch.scheduled_spec_decode_tokens
    should_mix = case == "crossing" or case.endswith("_peer")
    assert len(batch.scheduled_spec_decode_tokens) == (3 if should_mix else 4)
    assert (head.request_id in batch.num_scheduled_tokens) is should_mix
    if should_mix:
        deferred = rows[1] if case == "cheaper_peer" else rows[-1]
        assert deferred.request_id not in batch.scheduled_spec_decode_tokens
        assert q._mixed_prefill_quote["displaced"] == deferred.request_id


@pytest.mark.parametrize("live,new_limit,expected_cost", [
    (3, 101, 0.), (4, 101, .100), (4, 3, .010), (4, 1, 0.),
])
def test_mixed_delivery_uses_only_overlapping_continuation(live, new_limit, expected_cost):
    from types import SimpleNamespace as NS

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.s = NS(max_num_running_reqs=4)
    victim = NS(request_id="old", num_output_tokens=11, max_tokens=31)
    q._mixed_prefill_first = {"old": (9.86, .020, [(9.90, 7), (9.98, 11)])}
    slack, cost = q._mixed_delivery_slack(victim, NS(max_tokens=new_limit), 10., live)
    assert cost == pytest.approx(expected_cost)
    assert slack == pytest.approx(.060 - expected_cost)


def test_mixed_delivery_never_spends_future_credit():
    from types import SimpleNamespace as NS

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.s = NS(max_num_running_reqs=4)
    victim = NS(request_id="old", num_output_tokens=11, max_tokens=31)
    q._mixed_prefill_first = {"old": (9.75, .020, [(9.94, 7), (9.98, 11)])}
    slack, cost = q._mixed_delivery_slack(victim, NS(max_tokens=101), 10., 4)
    assert cost == 0.
    assert slack == pytest.approx(-.050)


@pytest.mark.parametrize("case", [
    "advance", "time_left", "terminal", "pending", "pinned", "no_history", "out_of_pages",
    "out_of_tokens", "late_peer", "ttft_missed", "no_contention",
])
def test_first_delivery_order_only_spends_available_slack(monkeypatch, case):
    from types import SimpleNamespace as NS

    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.monotonic", lambda: 10.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    rows = [NS(request_id=rid, num_output_tokens=11, num_tokens=30, max_tokens=64)
            for rid in ("keep", "peer", "next", "head")]
    head = rows[-1]
    head.num_output_tokens = 1
    q.s = NS(running=rows, max_num_running_reqs=4)
    q.max_k, q.block_size = 8, 16
    q._model_domain_pool = NS(get_num_free_blocks=lambda: 1 if case == "out_of_pages" else 2)
    q._kv_reservation_policy = "domain_refill"
    q.draft_wait_enabled = True
    q._cdb_admit_limit = 4 if case == "no_contention" else 2
    q._cdb_admit_token_limit = 31 if case == "out_of_tokens" else 32
    q._deadline_admission_cost = lambda peer: 2
    q._mixed_prefill_first = {"head": (9.99 if case == "time_left" else 9.90, .02, [])}
    q._mixed_prefill_awaiting_verify = {"peer"} if case == "pending" else set()
    q._draft_deadline = NS(target_cycle_s=.030, target_s=.020,
                           service={} if case == "no_history" else {"peer": (2, 10, 8)})
    if case == "terminal":
        rows[1].max_tokens = 20
    if case == "pinned":
        q._kv_progress_request_id = "peer"
    if case == "late_peer":
        q._mixed_prefill_first["peer"] = (9.82, .02, [])
    if case == "ttft_missed":
        q._mixed_prefill_first.clear()
    expected = [rows[0], head, *rows[1:3]] if case == "advance" else rows
    result = q._first_delivery_order(rows)
    assert result == expected
    assert (result is rows) == (case != "advance")


def test_first_delivery_requires_worker_progress(monkeypatch):
    from unittest.mock import Mock

    info = Mock()
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.logger.info", info)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.window = 2
    q._first_delivery_moves = {"head": "peer"}
    q._mixed_prefill_awaiting_verify = set()
    q._mixed_prefill_first = {"head": (1., .02, [])}
    q._observe_first_delivery_step({"progress": {"head": 0, "peer": 3}})
    info.assert_not_called()
    q._observe_first_delivery_step({"progress": {"head": 1}})
    q._observe_first_delivery_step({"progress": {"head": 2}})
    info.assert_called_once()
    assert not q._first_delivery_moves
    assert q._mixed_prefill_awaiting_verify == {"peer"}


@pytest.mark.parametrize("side", ["draft", "ready"])
@pytest.mark.parametrize("case", [
    "exchange", "protect", "pinned", "recent", "healthy", "terminal", "lower_yield",
    "no_history", "pending", "needs_page", "trimmed", "ready_wait", "stale",
])
def test_continuation_exchange(monkeypatch, side, case):
    from types import SimpleNamespace as NS

    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.monotonic", lambda: 10.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    ids = ("old", "new")
    rows = {rid: NS(request_id=rid, num_output_tokens=11, num_tokens=30, max_tokens=61) for rid in ids}
    q.s = NS(requests=rows)
    q.max_k, q.block_size, q.window = 8, 16, 3
    q._draft_on_demand = True
    q._online_ready_wait = .1
    q.ready = {rid: dict(ready_at=9.98, tokens=[1, 2, 3]) for rid in ids}
    q.cached_leases = {rid: [1, 2] for rid in ids}
    q.commits = {rid: dict(old_prefix=[1]*28, drafts=[2, 3], accepted=1) for rid in ids}
    q._draft_deadline = NS(target_cycle_s=.04, service={"old": (2, 6, 4), "new": (2, 6, 6)})
    q._mixed_prefill_first = {"new": (9.58, .02, [(9.74, 6), (9.81, 8), (9.90, 11)])}
    q._mixed_prefill_awaiting_verify = set()
    if case == "recent":
        q._mixed_prefill_first["new"] = (9.58, .02, [(9.83, 6), (9.98, 11)])
    if case == "healthy":
        q._mixed_prefill_first["new"] = (9.8, .04, [(9.83, 6), (9.90, 11)])
    if case == "protect":
        q._mixed_prefill_first["old"] = (9.7, .02, [(9.73, 6), (9.90, 11)])
    if case == "pinned":
        q._kv_progress_request_id = "old"
    if case == "pending":
        q._mixed_prefill_awaiting_verify.add("old")
    if case == "lower_yield":
        q._draft_deadline.service["old"] = (2, 6, 8)
    if case == "no_history":
        q._draft_deadline.service.clear()
    if case == "terminal":
        rows["old"].max_tokens = 20
    if case == "needs_page":
        q.cached_leases["new"].pop()
    if case == "trimmed":
        q.commits["new"]["kv_valid_upto"] = 16
    if case == "ready_wait":
        q.ready["old"]["ready_at"] = 9.9
    if case == "stale":
        rows["new"].num_output_tokens += 1
    ready = side == "ready"
    offer = q._continuation_swap(["old"], ["new"], ready=ready)
    eligible = (case == "exchange" or (ready and case in ("needs_page", "trimmed"))
                or (not ready and case == "ready_wait"))
    assert bool(offer) == eligible
    if eligible:
        assert offer["id"] == "new" and offer["displaced"] == "old"
        assert offer["side"] == side and offer["output"] >= offer["cost"]
        assert not q._mixed_prefill_awaiting_verify
        q._confirm_continuation(offer)
        assert q._continuation_swap(["old"], ["new"], ready=ready) is None


@pytest.mark.parametrize("case", [
    "second_tail", "both_critical", "critical_ready", "second_no_history",
    "overhang", "balanced", "tie", "selected", "waiting", "no_history", "prefill",
    "spare", "protected", "same_output", "lower_output", "paid_tail",
    "expensive", "tiny_gap", "one_sample", "protected_tail", "more_inputs",
    "ready_tail", "larger_query", "rebuild", "prefer_productive",
])
def test_remaining_service_balances_only_contended_rows(monkeypatch, case):
    from types import SimpleNamespace as NS

    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.monotonic", lambda: 10.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    ids = ["old", "b", "c", "d", "lead"]
    rows = {rid: NS(request_id=rid, num_output_tokens=11, num_tokens=30, max_tokens=71) for rid in ids}
    if case != "balanced":
        rows["lead"].max_tokens = 211
    if case == "tie":
        rows["b"].max_tokens = 211
    if case == "prefill":
        rows["b"].num_output_tokens = 0
    if case == "spare":
        rows.pop("d")
    q.s = NS(requests=rows, running=list(rows.values()), waiting=case == "waiting", max_num_running_reqs=4)
    q.max_k, q.block_size, q.window = 8, 16, 2
    q._draft_on_demand = True
    q._mixed_prefill_budgets = ((.06, .02), (.09, .03), (.12, .04))
    q._mixed_prefill_first = {}
    q._mixed_prefill_awaiting_verify = set()
    q.cached_leases = {rid: [1, 2] for rid in ids}
    q.commits = {rid: dict(old_prefix=[1]*28, drafts=[2, 3], accepted=1) for rid in ids}
    service = {rid: (4, 12, 10) for rid in ids}
    if case == "no_history":
        del service["lead"]
    if case == "protected":
        q._mixed_prefill_awaiting_verify.add("old")
    if case in ("lower_output", "paid_tail", "expensive", "tiny_gap", "one_sample",
                "protected_tail", "more_inputs", "ready_tail", "larger_query", "rebuild",
                "prefer_productive"):
        service["lead"] = (5, 12, 10)
    if case == "expensive":
        service["lead"] = (5, 40, 10)
    if case == "tiny_gap":
        rows["lead"].max_tokens = 78
    if case == "one_sample":
        service["lead"] = (1, 2, 2)
    if case == "protected_tail":
        q._mixed_prefill_awaiting_verify.add("old")
    if case == "more_inputs":
        q.commits["lead"]["kv_valid_upto"] = 28
    if case == "prefer_productive":
        service["b"] = (5, 12, 10)
    if case == "overhang":
        service["old"] = (5, 12, 10)
    q._draft_deadline = NS(target_cycle_s=.04, service=service, last_delivery={"lead": (9.98, 2)})
    waiting = ["b"] if case == "selected" else ["lead"]
    if case != "lower_output":
        q._draft_deadline.draft_step_s = .008
    ready = case in ("ready_tail", "larger_query", "rebuild")
    if ready:
        q._online_ready_wait = .1
        q.ready = {rid: dict(ready_at=9.98, tokens=[1, 2, 3]) for rid in ids}
        q.target_rebuild_inputs = lambda rid, row: int(case == "rebuild" and rid == "lead")
        if case == "larger_query":
            q.ready["lead"]["tokens"].append(4)
            service["lead"] = (5, 20, 10)
    if case in ("second_tail", "both_critical", "critical_ready", "second_no_history"):
        # The heaviest row already runs. The next one also needs more
        # than a quarter of all remaining visits, and can replace only old.
        rows["b"].max_tokens = 250
        if case == "second_no_history":
            del service["lead"]
        ready = case == "critical_ready"
        if ready:
            q._online_ready_wait = .1
            q.ready = {rid: dict(ready_at=9.98, tokens=[1, 2, 3]) for rid in ids}
        selected = ["b"] if case == "both_critical" else ["old", "b"]
        offer = q._continuation_swap(selected, ["lead"], ready=ready)
        if case in ("both_critical", "second_no_history"):
            assert offer is None
        else:
            assert offer["id"] == "lead" and offer["displaced"] == "old"
            assert offer["critical_rows"] == 2
        return
    if case == "tiny_gap":
        assert 0 < q._remaining_service(waiting)[1] < .2
    selected = ["old", "b"] if case == "prefer_productive" else ["old"]
    offer = q._continuation_swap(selected, waiting, ready=ready)
    if case == "prefer_productive":
        assert offer["displaced"] == "b" and offer["tail_gain_s"] is None
        return
    assert bool(offer) == (case in ("overhang", "same_output", "paid_tail", "ready_tail"))
    if case in ("paid_tail", "ready_tail"):
        assert offer["output"] < offer["cost"] and offer["tail_gain_s"] > 0.
    if offer:
        assert offer["excess_visits"] > 0 and offer["slack"] is None
        assert offer["id"] == "lead" and offer["displaced"] == "old"


@pytest.mark.parametrize("age,ready,best,first,expected", [
    (.56, True, .01, .020, None),
    (.59, True, .01, .020, .020),
    (.59, False, .01, .020, .020),
    (.62, True, .01, .020, .020),
    (.90, True, .01, .020, None),
    (1.10, True, .01, .020, .030),
    (1.60, False, .01, .020, .040),
    (1.90, True, .01, .020, None),
    (.59, True, .01, .030, None),
    (.59, True, .01, .040, None),
])
def test_delivery_tiers_use_only_remaining_work(age, ready, best, first, expected):
    from types import SimpleNamespace as NS

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.s = NS(requests={"r": NS(max_tokens=51)})
    q._mixed_prefill_budgets = ((.06, .020), (.09, .030), (.12, .040))
    q._best_delivery_pace = {"r": best}
    q._draft_deadline = NS(target_s=.02)
    # 28 delivered. The next delivery is estimated at three tokens.
    # The remaining 20 then cost .36s at the recent pace or .20s at best.
    samples = [(9.6+i*.036, 12+i*2) for i in range(9)]
    q._mixed_prefill_first = {"r": (10.-age, first, samples)}
    result = q._delivery_opportunity("r", 10., ready, (3., -1., .036, .112), .04)
    if expected is None:
        assert result is None
    else:
        assert result["budget"] == expected
        assert result["optimistic"] >= 0 and result["slack"] < .04
        assert result["slack"] == pytest.approx(50*expected-age-(.02 if ready else .04)-.36)


@pytest.mark.parametrize("case", [
    "retain", "tail", "early", "no_profile", "slow_verify", "ample_slack",
    "no_risk", "already_served", "kv", "no_quote", "not_dispatched", "stale",
])
def test_retention_prices_overdue_prefill_against_actual_verify(monkeypatch, case):
    from types import SimpleNamespace as NS

    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.time", lambda: 10.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    head = NS(request_id="fresh", num_prompt_tokens=16,
              arrival_time=9.91 if case == "early" else 9.85)
    q.s = NS(waiting=NS(peek_request=lambda: head))
    q.window = 1
    ids = ("a", "b", "c", "d")
    owner = "d" if case == "tail" else "b"
    q._best_delivery_pace = {owner: .015}
    q._mixed_prefill_budgets = ((.06, .02), (.09, .03), (.12, .04))
    q._draft_deadline = NS(target_cycle_s=.040,
                           target_seconds_by_rows={4: .050 if case == "slow_verify" else .020})
    q._mixed_prefill_cost = {(3, 0): (3 if case == "no_profile" else 4, .025)}
    q._retained_for = ("fresh", {owner}) if case == "already_served" else (None, set())
    q._continuation_quote = lambda key, *_: None if case == "no_quote" else (3., .01, .03, .02)
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.monotonic", lambda: 10.)
    # 28 delivered, 3 now, 20 more at 18 ms/token. Four Verify cost 20 ms.
    age = {"no_risk": 1.1, "ample_slack": .600, "tail": .600}.get(case, .617)
    q.s.requests = {owner: NS(max_tokens=51)}
    q._mixed_prefill_first = {owner: (10.-age, .020, [(9.65, 12), (9.938, 28)])}
    q._durable_verify_batch = lambda selected, budget: selected[:-1] if case == "kv" else selected
    chosen = q._retain_delivery_batch(ids, 64)
    assert chosen == (case in ("retain", "tail", "not_dispatched", "stale"))
    if chosen:
        assert q._retained_for == (None, set())
        if case == "stale":
            q.window += 1
        q._record_retained_verify(ids[:-1] if case == "not_dispatched" else ids, set())
        if case in ("not_dispatched", "stale"):
            assert q._retained_for == (None, set())
        else:
            assert q._retained_for == ("fresh", {owner})
            assert not q._retain_delivery_batch(ids, 64)


def test_frozen_delivery_observes_only_pure_verify_costs(monkeypatch):
    from types import SimpleNamespace as NS
    from vllm.v1.spec_decode.cdb_av_draft_deadline import DraftDeadline

    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.monotonic", lambda: 10.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._mixed_prefill_budgets = ((.060, .02), (.090, .03), (.120, .04))
    clock = q._draft_deadline = DraftDeadline("shadow", .04)
    ids = dict.fromkeys("abcd", 2)
    q._observe_target_shape(NS(scheduled_spec_decode_tokens=ids, num_scheduled_tokens=ids))
    clock.observe_commit("a", 10.020, 1, 2)
    assert clock.target_seconds_by_rows == {4: pytest.approx(.020)}
    q._observe_target_shape(NS(scheduled_spec_decode_tokens=dict.fromkeys("abc", 2),
                               num_scheduled_tokens=ids))
    clock.observe_commit("a", 10.100, 1, 2)
    assert clock.target_seconds_by_rows == {4: pytest.approx(.020)}


@pytest.mark.parametrize("case", ["split", "missing", "stale", "out_of_order"])
def test_delivery_domains_need_a_matching_prepare_and_ready(case):
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.max_k, q.target_epoch, q._online_last_target = 8, 8, 1.08
    q._delivery_cost = {}
    q._delivery_ack = {} if case == "missing" else {"x": (1.008, 1.01, 8 if case == "stale" else 5)}
    q._observe_delivery_cost("x", 1., dict(ready_at=.99 if case == "out_of_order" else 1.05), 1.10, 4)
    assert not q._delivery_ack
    cost = q._delivery_cost["x"]
    if case == "split":
        assert cost["seconds"] == pytest.approx([.008, .002, .04, .03, .02])
        assert cost["peers"] == 2 and cost["count"] == 1 and cost["output"] == 4
        assert not cost["missed"]
    else:
        assert cost["missed"] == 1 and not cost["recent"] and not cost["count"]


@pytest.mark.parametrize("ready", [False, True])
def test_service_estimate_prices_only_observed_queue_exposure(ready):
    from types import SimpleNamespace as NS

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._draft_deadline = NS(target_s=.021)
    q.max_k = 8
    q._delivery_cost = {"x": dict(recent=[((.01, .003, .037, .03, .02), 4)] * 8)}
    operation, room = q._delivery_service_estimate("x", ready, .040, 20)
    assert operation == pytest.approx(.021 if ready else .09)
    assert room == pytest.approx(.20)
    q._delivery_cost["x"]["recent"].pop()
    assert q._delivery_service_estimate("x", ready, .040, 20) == (.021 if ready else .040, None)


def test_queue_credit_cannot_subtract_worker_compute_from_deadline():
    from types import SimpleNamespace as NS

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._draft_deadline = NS(target_s=.02)
    q.max_k = 8
    q._mixed_prefill_budgets = ((.06, .020), (.09, .030), (.12, .040))
    q._best_delivery_pace = {"x": .010}
    q._mixed_prefill_first = {"x": (9.30, .020, [(9.6, 12), (9.888, 28)])}
    q.s = NS(requests={"x": NS(max_tokens=51)})
    q._delivery_cost = {"x": dict(recent=[((0., .010, .006, 0., .02), 2)] * 8)}
    # A 1.08s forecast cannot reach 1s by eliminating zero wait.
    assert q._delivery_opportunity("x", 10., True, (3., 0., .036, .112), .04) is None
    q._delivery_cost["x"]["recent"] = [((.005, .002, .004, .005, .020), 2)] * 8
    result = q._delivery_opportunity("x", 10., True, (3., 0., .036, .112), .04)
    assert result["budget"] == .020
    assert result["optimistic"] == pytest.approx(.02)


@pytest.mark.parametrize("age,first,delay,expected", [
    (.617, .020, .005, .020),  # A small change decides the strict tier.
    (.617, .030, .005, None),  # Already missed the strict first token.
    (.615, .020, .004, None),  # Both choices meet the same tier.
    (.621, .020, .005, None),  # Both miss, even if barely.
    (1.028, .020, .005, None),  # More than 400 ms behind, no optimistic credit.
    (1.117, .020, .005, .030),  # The medium tier can still be saved.
    (1.117, .040, .005, None),
    (1.617, .020, .005, .040),
    (1.621, .020, .040, None),
    (.617, .020, 0., None),
])
def test_retention_depends_on_actual_batch_time(age, first, delay, expected):
    from types import SimpleNamespace as NS

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._mixed_prefill_budgets = ((.06, .020), (.09, .030), (.12, .040))
    q._mixed_prefill_first = {"x": (10.-age, first, [(9.65, 12), (9.938, 28)])}
    q.s = NS(requests={"x": NS(max_tokens=51)})
    margin = q._retention_margin("x", 10., 3., .020, delay)
    if expected is None:
        assert margin is None
    else:
        tier, slack = margin
        assert tier == expected and slack == pytest.approx(.003)
        assert 0 <= slack < delay


@pytest.mark.parametrize("case", [
    "crossing", "draft_short", "target_short", "no_profile", "larger_profile",
    "draft_margin", "target_margin", "exact_fit",
    "already_late", "can_wait", "deferred", "terminal", "protect_tier", "missed_both", "legacy",
])
def test_mixed_prefill_preserves_live_progress_without_total_reservation(tmp_path, monkeypatch, case):
    from types import SimpleNamespace as NS

    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.time", lambda: 10.)
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.monotonic", lambda: 10.)
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    # At the first completion the pin takes 9 pages, the other three
    # residents and the head take 3 each. Each pool has one null block.
    target_blocks = {"target_short": 21, "exact_fit": 22, "target_margin": 27}.get(case, 34)
    draft_blocks = {"draft_short": 21, "exact_fit": 22, "draft_margin": 23}.get(case, 35)
    scheduler = create_scheduler(model=str(tmp_path), max_num_seqs=4,
                                 max_num_batched_tokens=64, max_model_len=512,
                                 num_blocks=target_blocks,
                                 skip_tokenizer_init=True)
    scheduler.num_lookahead_tokens = 8
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.s, q.window, q.block_size, q.max_k = scheduler, 1, 16, 8
    q._online_mix_waiting_prefill = q.online_phase_enabled = True
    q._online_prefill_wait = .1
    q._kv_reservation_policy = "domain_refill"
    q._coordinate_verify_recovery = q._preserve_prefill_kv_headroom = True
    q._exact_reclaim_deficit = case != "legacy"
    q._model_domain_pool = DraftDomainBlockPool(draft_blocks, False, 16)
    q.leases, q.inflight, q.draft_wait, q._target_page_wait = {}, {}, {}, {}
    q.cached_leases, q.ready = {}, {}
    rows = create_requests(num_requests=4, num_tokens=8, max_tokens=128)
    for idx, req in enumerate(rows):
        count = 118 if not idx else 8
        if idx == 3 and case == "terminal":
            count = 125
        scheduler.kv_cache_manager.allocate_slots(req, 7 + count)
        req.append_output_token_ids([42] * count)
        req.num_computed_tokens = 7 + count
        req.spec_token_ids = [2, 3]
        req.status = RequestStatus.RUNNING
        scheduler.requests[req.request_id] = req
        scheduler.running.append(req)
        q.cached_leases[req.request_id] = q.draft_pool.get_new_blocks((count + 22) // 16)
        q.ready[req.request_id] = dict(tokens=[2, 3], ready_at=9.99)
    head, = create_requests(num_requests=1, num_tokens=16, max_tokens=128, req_ids=["head"])
    head.arrival_time = {"already_late": 7., "can_wait": 9.7}.get(case, 9.)
    scheduler.add_request(head)
    q._kv_progress_request_id = rows[0].request_id
    q._mixed_prefill_budgets = ((1.2, .02), (1.8, .03), (2.4, .04))
    q._mixed_prefill_cost = {} if case == "no_profile" else {
        (3, int(case == "larger_profile")): (5, .020)}
    q._mixed_prefill_first = {}
    peer = rows[-1].request_id
    q._mixed_prefill_awaiting_verify = {peer} if case == "deferred" else set()
    q._draft_deadline = NS(target_cycle_s=.040, target_s=.015, draft_step_s=.004,
                           service={r.request_id: (4, 8, 4) for r in rows},
                           target_seconds_by_rows={4: .015})
    if case in ("protect_tier", "missed_both"):
        # One token now, 119 left at 20 ms. Pure costs 15 ms and the
        # next Target cycle costs 40 ms. Budget is 127 * 20 ms.
        first = 9.88 if case == "protect_tier" else 9.83
        q._mixed_prefill_first[peer] = (first, .020, [(9.89, 4), (9.97, 8)])
        assert 2.54 - (10. - first + .015 + 119 * .02) == pytest.approx(
            .025 if case == "protect_tier" else -.025)
    scheduler._cdb_p2 = q
    assert not q.target_allocation_fits_kv(head, 16, computed=0, lookahead=0,
                                          require_complete_reservation=True)
    before = q.draft_pool.get_num_free_blocks()
    batch = scheduler.schedule()
    mixed = case in ("crossing", "larger_profile", "missed_both",
                     "draft_margin", "target_margin", "exact_fit")
    assert len(batch.num_scheduled_tokens) == 4
    assert len(batch.scheduled_spec_decode_tokens) == (3 if mixed else 4)
    assert ("head" in batch.num_scheduled_tokens) == mixed
    assert rows[0].request_id in batch.scheduled_spec_decode_tokens
    assert q.draft_pool.get_num_free_blocks() == before
    if mixed:
        assert q._cohort_offer["displaced"] == peer
        assert q._cohort_offer["verify_growth"] == 2
        assert q._cohort_offer["draft_pages"] == 2
        assert q._cohort_offer["target_pages"] == 1
        assert peer not in batch.scheduled_spec_decode_tokens


@pytest.mark.parametrize("case", [
    "tight", "draft", "spare", "head_due", "no_alternative", "committed_trade",
    "just_started", "stale", "few", "no_cycle", "past_tier", "terminal", "expired",
])
def test_refill_prices_live_demand_only_when_another_step_can_run(monkeypatch, case):
    from types import SimpleNamespace as NS

    monkeypatch.setattr("time.monotonic", lambda: 10.)
    monkeypatch.setattr("time.time", lambda: 30.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    head = NS(request_id="head", status=RequestStatus.WAITING, max_tokens=101,
              num_output_tokens=0, num_computed_tokens=0, arrival_time=29.)
    rows = [NS(request_id=str(i), max_tokens=101, num_output_tokens=51)
            for i in range(3 if case == "few" else 4)]
    q.s = NS(max_num_running_reqs=4, running=rows, waiting=NS(peek_request=lambda: head))
    q.window = 10
    q._mixed_prefill_budgets = ((3., .02), (4.5, .03), (6., .04))
    q._best_delivery_pace = {}
    q._draft_deadline = NS(target_cycle_s=None if case == "no_cycle" else .04)
    q._p3_window_open = case == "draft"
    q._target_selected_ready = set() if case in ("no_alternative", "draft") else {"0"}
    q._complete_domain_reservations_fit = lambda: True
    q.ready = {str(i): {} for i in range(4 if case == "committed_trade" else 1)}
    q.leases = {"1": [0]} if case == "draft" else {}
    q.inflight = {}
    q._mixed_prefill_first = {}
    for row in rows:
        elapsed = .1 if case == "spare" else .2
        q._mixed_prefill_first[row.request_id] = (9., .02, [(10. - elapsed, 41), (10., 51)])
    if case == "head_due":
        head.arrival_time = 27.5
    if case == "expired":
        head.arrival_time = 20.
    if case == "past_tier":
        q._best_delivery_pace = {str(i): .021 for i in range(4)}
    if case == "just_started":
        q._mixed_prefill_first["1"] = (10., .02, [(10., 51)])
    if case == "terminal":
        rows[0].max_tokens = 51
    if case == "stale":
        rows[0].num_output_tokens = 52
    assert q.target_refill_demand_allows() is (case not in ("tight", "draft"))
    assert head.num_output_tokens == 0 and not q.inflight


@pytest.mark.parametrize("target,draft,expected", [
    (32, 32, None), (25, 32, (0, 5)), (32, 25, (0, 5)), (22, 22, (2, 8)),
])
def test_overlap_prices_marginal_pressure_after_first_completion(target, draft, expected):
    from types import SimpleNamespace as NS
    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size = 16
    # The first resident ends after one token. Four peers will still be
    # active and all reach page six together after another 79 tokens.
    rows = [NS(request_id=str(i), num_prompt_tokens=15, num_output_tokens=1,
               max_tokens=2 if i == 0 else 81) for i in range(5)]
    q.s = NS(max_num_running_reqs=4, running=rows)
    claims = [KVClaim(r.request_id, 1, 1, 6, 6) for r in rows]
    claims.append(KVClaim("head", 0, 0, 9, 9))
    head = NS(num_prompt_tokens=16, max_tokens=128)
    out = q._mixed_overlap_pressure(head, target - 5, draft - 5, claims)
    if expected is None:
        assert out is None
    else:
        assert (out["before"], out["after"]) == expected
        assert out["horizon"] == 80 and out["peers"] == 4
        assert out["serial_tokens"] == (expected[1] - expected[0]) * 4
    head.max_tokens = 4
    assert q._mixed_overlap_pressure(head, target - 5, draft - 5, claims) is None
    assert sum(c.target for c in claims) == sum(c.draft for c in claims) == 5


@pytest.mark.parametrize("k,free,measured,defer", [
    (16, 13, 3, False), (16, 14, 3, False), (8, 14, 3, True),
    (16, 13, 0, False), (16, 14, 4, True), (16, 15, 4, False),
    (16, 18, 3, False), (8, 19, 3, False), (16, 20, 4, False),
])
def test_late_refill_prices_the_arriving_row_without_claiming_a_release(k, free, measured, defer):
    from types import SimpleNamespace as NS
    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size, q.max_k, q.window, q._exact_reclaim_deficit = 16, k, 9, True
    head = NS(request_id="head", num_prompt_tokens=16, max_tokens=128)
    rows = [NS(request_id=str(i), num_prompt_tokens=15, num_output_tokens=1,
               max_tokens=2 if i == 0 else 81) for i in range(4)]
    claims = [KVClaim(r.request_id, 1, 1, 6, 6) for r in rows] + [KVClaim("head", 0, 0, 9, 9)]
    q.s = NS(running=rows, max_num_running_reqs=4,
             kv_cache_manager=NS(block_pool=NS(get_num_free_blocks=lambda: free)))
    q._model_domain_pool = NS(get_num_free_blocks=lambda: free)
    q._safe_kv_claims = lambda h: list(claims)
    q._draft_deadline = NS(service={r.request_id: (3, 6, 6) for r in rows[:measured]})
    q._p3_window_open, q._target_selected_ready = False, {"0", "1"}
    # The first departure fits. At the next horizon three survivors and
    # the new row need 24 pages. An on-time Verify trade stays unchanged.
    assert q._mixed_overlap_pressure(head, free, free, claims) is None
    quote = q._mixed_overlap_pressure(head, free, free, claims, include_head=True)
    # One row would be idle from token 1 through token 80. No rounding
    # to whole pages: a single uncovered position can change the price.
    prior = max(0, 18 - (free + 4))
    net = (24 - (free + 4) - prior) * q.block_size - 79
    if net <= 0:
        assert quote is None
    else:
        assert quote["before"] == prior
        assert quote["vacant_tokens"] == 79
        assert quote["serial_tokens"] == net / 3
    assert q._prefer_release_before_refill(head, .04) is defer
    assert getattr(q, "_late_pressure_head", None) == ("head" if defer else None)
    assert sum(c.target for c in claims) == sum(c.draft for c in claims) == 4
    assert len(q._draft_deadline.service) == measured


def test_late_refill_compares_net_pressure_at_each_departure():
    from types import SimpleNamespace as NS
    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size = 16
    rows = [NS(request_id=str(i), num_prompt_tokens=15 if i else 127,
               num_output_tokens=1, max_tokens=81 if i else 33) for i in range(4)]
    claims = [KVClaim("0", 8, 8, 11, 11)] + [KVClaim(str(i), 1, 1, 7, 7) for i in range(1, 4)]
    head = NS(num_prompt_tokens=16, max_tokens=128)
    q.s = NS(running=rows, max_num_running_reqs=4)
    # At 32 tokens the full group needs 22 pages. At 80 tokens raw
    # demand is 24, but the head could use 48 otherwise idle positions.
    for free in ((10, 15), (15, 10)):
        out = q._mixed_overlap_pressure(head, *free, claims, include_head=True)
        assert (out["horizon"], out["peers"], out["vacant_tokens"]) == (32, 4, 0)
        assert out["serial_tokens"] == 4


@pytest.mark.parametrize("case", [
    "late", "draft", "can_wait", "no_history", "no_work", "target_short",
    "draft_short", "new_prefill", "last_cohort", "plenty", "slower_release",
])
def test_late_refill_competes_only_with_work_in_progress(monkeypatch, case):
    from types import SimpleNamespace as NS
    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    monkeypatch.setattr("time.time", lambda: 20.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size, q.window, q._exact_reclaim_deficit = 16, 10, True
    head = NS(request_id="head", status=RequestStatus.WAITING, max_tokens=128,
              num_prompt_tokens=16, num_computed_tokens=0, num_output_tokens=0,
              arrival_time=19. if case == "can_wait" else 1.)
    rows = [NS(request_id=str(i), num_prompt_tokens=15, num_output_tokens=1,
               max_tokens=2 if i == 0 else 81) for i in range(5)]
    if case == "last_cohort":
        rows.pop()
    if case == "new_prefill":
        rows[1].num_output_tokens = 0
    if case == "slower_release":
        rows[0].max_tokens = 51
    free = 50 if case == "plenty" else 22
    target = 0 if case == "target_short" else free
    draft = 0 if case == "draft_short" else free
    q.s = NS(running=rows, max_num_running_reqs=4, waiting=NS(peek_request=lambda: head),
             kv_cache_manager=NS(block_pool=NS(get_num_free_blocks=lambda: target)))
    q._model_domain_pool = NS(get_num_free_blocks=lambda: draft)
    q._safe_kv_claims = lambda h: [KVClaim(r.request_id, 1, 1, 6, 6) for r in rows] + [
        KVClaim(h.request_id, 0, 0, 9, 9)]
    q._complete_domain_reservations_fit = lambda: True
    q._mixed_prefill_budgets = ((3., .02), (4.5, .03), (6., .04))
    q._mixed_prefill_first = {}
    q._draft_deadline = NS(target_cycle_s=.04, service={r.request_id: (3, 6, 6) for r in rows})
    if case == "no_history":
        q._draft_deadline.service.clear()
    q._p3_window_open = case == "draft"
    q._target_selected_ready = set() if case in ("no_work", "draft") else {"0", "1"}
    q.ready = {"0": {}, "1": {}}
    q.leases = {"2": [1]} if case == "draft" else {}
    q.inflight = {}
    assert q.target_refill_demand_allows() is (case not in ("late", "draft"))
    assert q.draft_pool.get_num_free_blocks() == draft
    assert q.s.kv_cache_manager.block_pool.get_num_free_blocks() == target


@pytest.mark.parametrize("case", [
    "target", "draft", "full", "full_kv", "room", "already_lost", "no_work",
    "spare", "stale", "no_history", "no_overlap", "ending", "has_tier", "before_first",
    "late_at_delivery", "still_fits", "late_full", "fits_full", "unknown_service",
])
def test_late_prefill_competes_with_attainable_live_delivery(monkeypatch, case):
    from types import SimpleNamespace as NS

    monkeypatch.setattr("time.time", lambda: 30.)
    monkeypatch.setattr("time.monotonic", lambda: 10.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.window, q.max_k = 7, 8
    head = NS(request_id="head", max_tokens=1 if case == "no_overlap" else 101,
              arrival_time=29.95 if case == "has_tier" else 29., num_prompt_tokens=8,
              num_output_tokens=0, num_computed_tokens=0, status=RequestStatus.WAITING)
    rows = [NS(request_id=str(i), max_tokens=101, num_output_tokens=51)
            for i in range(3 if case == "spare" else 4)]
    if case == "before_first":
        rows[-1].num_output_tokens = 0
    if case == "ending":
        rows[-1].max_tokens = 52
    q.s = NS(running=rows, requests={r.request_id: r for r in rows},
             waiting=NS(peek_request=lambda: head), max_num_running_reqs=4)
    q._mixed_prefill_budgets = ((.06, .02), (.09, .03), (.12, .04))
    q._draft_deadline = NS(service={"0": (8, 16, 16)}, target_cycle_s=.04, target_s=.02,
                           target_seconds_by_rows={})
    q._mixed_prefill_cost = {}
    if case in ("late_at_delivery", "still_fits", "late_full", "fits_full", "unknown_service"):
        head.arrival_time = 29.895
        if case == "unknown_service":
            q._draft_deadline.target_s = None
        else:
            price = .010 if case in ("still_fits", "fits_full") else .030
            q._mixed_prefill_cost = {(1, 0): (2, price), (3, 1): (2, price), (3, 2): (2, .04)}
    q._best_delivery_pace = {"0": .015}
    # 50 remaining at 18 ms each.  Four residents share up to 50 more
    # tokens, costing 225 ms. A peer about to finish costs only 4.5 ms.
    age = {"room": .75, "already_lost": 3.6}.get(case, 1.)
    q._mixed_prefill_first = {"0": (10.-age, .02, [(9.712, 35), (10., 51)])}
    q._delivery_cost = {"0": dict(recent=[((.005, .002, .01, .005, .014), 2)] * 8)}
    if case == "stale":
        rows[0].num_output_tokens += 1
    if case == "no_history":
        q._delivery_cost["0"]["recent"].pop()
    q._p3_window_open = case == "draft"
    q._complete_domain_reservations_fit = lambda: True
    q.ready = {"0": {"tokens": [1, 2]}}
    q.inflight = {}
    q._target_selected_ready = set() if case in ("draft", "no_work") else {"0"}
    q.leases = {"1": [1]} if case == "draft" else {}
    protected = case in ("draft", "target", "full", "late_at_delivery", "late_full")
    if case in ("full", "full_kv", "late_full", "fits_full"):
        q.ready = {k: {"tokens": [1, 2]} for k in q.s.requests}
        q._durable_verify_batch = lambda ids, budget: ids[:-1] if case == "full_kv" else ids
        assert q._retain_delivery_batch(tuple(q.ready), 64) is protected
        assert q.target_refill_demand_allows()  # never undo an offered trade
    else:
        assert q.target_refill_demand_allows() is not protected
    assert getattr(q, "_late_risk_head", None) == ("head" if protected else None)


@pytest.mark.parametrize("case", [
    "carry", "mix", "published", "full", "already_due", "drains_soon", "headroom",
    "pending", "admitted", "no_service", "no_lengths", "budget", "blocked",
    "verify_blocked", "chunk", "existing", "next_tier", "ready_due", "preparing",
    "cohort", "cohort_full_mix", "cohort_stale", "cohort_over", "cohort_kv",
    "cohort_verify", "cohort_early", "cohort_demand", "cohort_drain",
])
def test_arrival_prices_remaining_draft_against_first_token(monkeypatch, case):
    from types import SimpleNamespace as NS
    from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue

    monkeypatch.setattr("time.time", lambda: 30.)
    monkeypatch.setattr("time.monotonic", lambda: 10.)
    monkeypatch.setattr(PersistentDraftQueue, "online_target_reason",
                        lambda *args: "ready_wait" if case == "existing" else None)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.window, q._online_ready_wait = 7, .05
    head = NS(request_id="h", num_prompt_tokens=16, status=RequestStatus.WAITING,
              num_output_tokens=0, num_computed_tokens=0, has_encoder_inputs=False,
              lora_request=None, arrival_time=30.-{"headroom": .005, "next_tier": .055,
                                                  "already_due": .130}.get(case, .025))
    q._draft_deadline = NS(draft_step_s=.005, target_s=None if case == "no_service" else .020)
    q._mixed_prefill_budgets = ((.060, .02), (.090, .030), (.120, .040))
    q._mixed_prefill_cost = {(0, 0): (7, .020), (1, 0): (4, .021)}
    q._observed_draft_lengths = {} if case == "no_lengths" else {1: 100, 3: 1, 7: 3}
    fresh = ["b"] if case in ("mix", "ready_due", "verify_blocked") else []
    q._online_ready_since = {"b": 9.951 if case == "ready_due" else 9.99}
    q.ready = {"b": {"ready_at": 9.99}} if case == "published" else {}
    q.s = NS(max_num_running_reqs=4, max_num_scheduled_tokens=15 if case == "budget" else 64,
             waiting=NS(peek_request=lambda: head),
             scheduler_config=NS(long_prefill_token_threshold=8 if case == "chunk" else 0),
             running=[NS(num_output_tokens=int(case != "preparing")) for _ in
                      range(4 if case == "full" else 1 + len(q.ready) + len(fresh))])
    q.target_refill_demand_allows = lambda: case != "cohort_demand"
    q.target_allocation_fits_kv = lambda *a, **kw: case not in ("blocked", "cohort_kv")
    def preview(ready, budget, worker_ready):
        assert budget == 48 and worker_ready == {k: 2 for k in fresh}
        return [] if case in ("verify_blocked", "cohort_verify") else ready
    q._durable_verify_batch = preview
    status = dict(active_req_ids=["a"], ready_req_ids=fresh, prefill_pending=case == "pending",
                  progress={"a": 6 if case == "drains_soon" else 2, "b": 2})
    if case.startswith("cohort"):
        q.s.running = [NS(request_id=k, num_output_tokens=1) for k in
                       ("abcde" if case == "cohort_over" else "abcd")]
        fresh = list("bcd" if case == "cohort_full_mix" else "b")
        active = ["a"] if len(fresh) == 3 else list("ace" if case == "cohort_stale" else "acd")
        q._online_ready_since = {k: 9.99 for k in fresh}
        if case == "cohort_early":
            head.arrival_time = 29.995
        progress = {k: 6 if case == "cohort_drain" and k in active else 2
                    for k in fresh + active}
        status.update(active_req_ids=active, ready_req_ids=fresh, progress=progress)
    result = q.online_target_reason(status, ["n"] if case == "admitted" else [])
    if case in ("carry", "mix", "published", "next_tier", "cohort", "cohort_full_mix"):
        assert result == "arrival_before_drain"
        quote = q._arrival_turn
        assert quote["steps"] == 4
        assert quote["soon"] <= quote["tier"] < quote["later"]
        assert quote["tier"] == (.090 if case == "next_tier" else .060)
        assert quote["full_cohort"] == case.startswith("cohort")
        assert quote["planned"] == tuple(q.ready) + tuple(fresh)
    else:
        assert result == ("ready_wait" if case == "existing" else None)
        assert not hasattr(q, "_arrival_turn")
