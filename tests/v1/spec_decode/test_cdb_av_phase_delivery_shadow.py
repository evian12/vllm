from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm.v1.spec_decode.cdb_av_draft_deadline import DraftDeadline, DraftDelivery, prefer_draft
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue


def test_expanded_verify_time_changes_the_phase_price():
    offers = [DraftDelivery("a", .003, 5)]
    low = prefer_draft(immediate_tokens=6, target_seconds=.010, waiting_budget_seconds=.040,
                       spare_rows=2, deliveries=offers, current_rows=2,
                       target_seconds_by_rows={2:.010, 3:.014})
    assert low is not None and low.verify_requests == ("a",)
    high = prefer_draft(immediate_tokens=6, target_seconds=.010, waiting_budget_seconds=.040,
                        spare_rows=2, deliveries=offers, current_rows=2,
                        target_seconds_by_rows={2:.010, 3:.030})
    assert high is None


@pytest.mark.parametrize("owned_pages, observed", [(2, True), (1, False)])
def test_phase_shadow_requires_a_funded_followup_and_changes_no_allocation(
    monkeypatch, owned_pages, observed,
):
    monkeypatch.setattr("time.monotonic", lambda: 10)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._online_ready_wait = .050
    q.block_size = 16
    q.ready = {"a": {"ready_at": 9.990, "tokens": [1, 2, 3, 4]}}
    q.carry = {"b": {"progress": 3, "cap": 8, "next_position": 15}}
    q.leases = {"b": [0] * owned_pages}
    q.s = NS(max_num_running_reqs=4, max_model_len=100,
             requests={r: NS(num_tokens=17, max_tokens=65, num_output_tokens=1)
                       for r in ("a", "b")},
             kv_cache_manager=NS(get_block_ids=lambda rid: ([0] * owned_pages,)))
    q._draft_deadline = DraftDeadline("shadow", .040, objective="joint")
    q._draft_deadline.target_seconds_by_rows = {1:.010, 2:.012}
    q._draft_deadline.draft_step_s = .002
    q._draft_deadline.service = {"a": (2, 8, 8), "b": (2, 8, 8)}
    q._draft_deadline.last_commit = {"b": (9.90, 4)}
    logs = []
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.logger.info",
                        lambda *args: logs.append(args))
    q._observe_phase_delivery(["a"], True)
    assert bool(logs) is observed
    assert len(q.leases["b"]) == owned_pages
    if observed:
        assert '"draft_next_verify": ["b"]' in logs[0][1]


def test_target_service_is_binned_by_observed_verify_width():
    d = DraftDeadline("shadow", .04)
    d.begin_target(1.0, 3)
    d.observe_commit("r", 1.016, 3, 4)
    d.observe_commit("s", 1.017, 4, 5)
    d.begin_target(2.0)
    d.observe_commit("r", 2.030, 3, 4)
    assert set(d.target_seconds_by_rows) == {3}
    assert d.target_seconds_by_rows[3] == pytest.approx(.016)


def test_extra_ready_rows_compete_for_verify_tokens():
    common = dict(immediate_tokens=6, target_seconds=.010, waiting_budget_seconds=.040,
                  spare_rows=2, current_rows=2, target_seconds_by_rows={2:.010, 3:.012, 4:.013})
    offers = [DraftDelivery("long", .002, 9, 11), DraftDelivery("short", .002, 4, 4)]
    choice = prefer_draft(**common, deliveries=offers, spare_verify_tokens=4)
    assert choice is not None and choice.verify_requests == ("short",)
    assert prefer_draft(**common, deliveries=offers, spare_verify_tokens=3) is None


@pytest.mark.parametrize("reason", [None, "prefill_wait"])
def test_draft_boundary_prices_worker_ready_before_publication(monkeypatch, reason):
    monkeypatch.setattr("time.monotonic", lambda: 10)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._online_ready_wait = .05
    q._online_ready_since = {"a": 9.99}
    q.block_size = 16
    q.max_k = 8
    q.window, q._p3_steps = 3, 2
    q.ready = {}
    q.leases = {"b": [0, 1]}
    q.s = NS(max_num_running_reqs=4, max_num_scheduled_tokens=16, max_model_len=100,
             requests={r: NS(num_tokens=17, num_computed_tokens=16,
                             max_tokens=65, num_output_tokens=1)
                       for r in ("a", "b")},
             kv_cache_manager=NS(get_block_ids=lambda rid: ([0, 1],)))
    q._durable_verify_batch = Mock(return_value=["a"])
    q._draft_deadline = DraftDeadline("shadow", .04, objective="joint")
    q._draft_deadline.target_seconds_by_rows = {1: .010, 2: .012}
    q._draft_deadline.draft_step_s = .002
    q._draft_deadline.service = {"a": (2, 8, 8), "b": (2, 8, 8)}
    q._draft_deadline.last_commit = {"b": (9.90, 4)}
    status = {"progress": {"a": 4, "b": 3}, "ready_req_ids": ["a"],
              "delivery_active": {"b": (8, 15)}, "remaining_steps": None}
    logger = Mock()
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.logger.info", logger)
    q._observe_draft_boundary_delivery(status, reason)
    q._durable_verify_batch.assert_called_once_with(("a",), 16, worker_ready={"a": 4})
    assert '"draft_next_verify": ["b"]' in logger.call_args.args[1]
    assert q.ready == {} and q.leases == {"b": [0, 1]}
    assert q._draft_delivery_priced == (3, 2)


def test_draft_boundary_matches_last_priced_step_after_worker_seals(monkeypatch):
    monkeypatch.setattr(ReuseDraftQueue.__mro__[1], "finish_window", Mock())
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._joint_draft_boundary_shadow = True
    q.window, q._p3_steps = 3, 4
    q._online_end_reason = "ready_full"
    q._draft_delivery_priced = (3, 2)
    q.finish_window()
    assert q._draft_delivery_boundary == (3, 2, 4, "ready_full")
    assert "_draft_delivery_priced" not in vars(q)
    q.window = 4
    q.finish_window()
    assert "_draft_delivery_boundary" not in vars(q)


def test_prefill_yields_once_to_backed_overdue_incumbent(monkeypatch):
    monkeypatch.setattr("time.monotonic", lambda: 10)
    monkeypatch.setattr("time.time", lambda: 100)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._joint_prefill_delivery = True
    q._joint_prefill_ttft, q._joint_prefill_tpot = .066, .018
    q._joint_prefill_deferred = set()
    q.window = 3
    waiting = NS(request_id="new", arrival_time=99.95)
    queue = Mock()
    queue.peek_request.return_value = waiting
    q.s = NS(waiting=queue)
    q._draft_deadline = history = DraftDeadline("shadow", .04, objective="joint")
    history.target_s = .01
    history.observe_commit("old", 9.9, 4, 4)
    history.observe_commit("old", 9.999, 0)
    assert q._prefill_incumbent(("old",)) is None  # protects a feasible TTFT
    waiting.arrival_time = 99.
    assert q._prefill_incumbent(()) is None
    incumbent = q._prefill_incumbent(("old",))
    assert incumbent[:2] == ("new", "old")
    q._defer_prefill_for(incumbent, "durable_verify")
    assert q._prefill_incumbent(("old",)) is None
    waiting.request_id = "next"
    assert q._prefill_incumbent(("old",))[:2] == ("next", "old")


@pytest.mark.parametrize("draft_pages,target_pages,token_budget,expected", [
    (2, 2, 20, ("carry",)),
    (1, 2, 20, ()),
    (2, 1, 20, ()),
    (2, 2, 5, ()),
])
def test_prefill_draft_alternative_needs_owned_pages_and_verify_budget(
    draft_pages, target_pages, token_budget, expected,
):
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._joint_prefill_delivery = True
    q.block_size = 16
    q.ready = {"ready": {"tokens": [1, 2]}}
    q.leases = {"carry": [0] * draft_pages}
    q.carry = {"carry": {"progress": 3, "cap": 8, "next_position": 16}}
    q._draft_deadline = DraftDeadline("shadow", .04)
    q._draft_deadline.observe_commit("carry", 0., 4, 2)
    q.s = NS(max_num_running_reqs=2, max_model_len=100,
             requests={"carry": NS(num_tokens=17, num_computed_tokens=16)},
             kv_cache_manager=NS(get_block_ids=lambda rid: ([0] * target_pages,)))
    assert q._prefill_draft_successors(("ready",), token_budget) == expected


@pytest.mark.parametrize("verify,draft_free,active,prefill_open,expected", [
    (("v1", "v2"), 16, {}, False, True),
    (("v1", "v2", "v3"), 16, {"v1": [0]}, False, True),
    (("v1", "v2", "v3"), 16, {"v4": [0]}, False, False),
    (("v1", "v2"), 10, {}, False, False),
    (("v1", "v2"), 16, {}, True, False),
])
def test_prefill_requires_successor_slot_and_real_first_draft_pages(
    monkeypatch, verify, draft_free, active, prefill_open, expected,
):
    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    monkeypatch.delenv("CDB_AV_INITIAL_ADMIT", raising=False)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._p3_window_open = prefill_open
    q.block_size, q.max_k = 16, 8
    q.carry = {}
    q.leases = active
    q.draft_wait = {}
    q._safe_kv_claims = lambda _: [KVClaim("new", 0, 0, 4, 4)]
    q._live_progress_id = lambda _: None
    q._model_domain_pool = NS(get_num_free_blocks=lambda: draft_free)
    q.s = NS(max_num_running_reqs=4, max_model_len=128, max_num_scheduled_tokens=64,
             kv_cache_manager=NS(block_pool=NS(get_num_free_blocks=lambda: 16)))
    request = NS(request_id="new", num_prompt_tokens=32)
    assert q._first_draft_fits(request, verify, first_target_pending=True) is expected


def test_first_draft_handoff_uses_only_confirmed_target_commit(monkeypatch):
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._prefill_draft_handoff = True
    q.window = 8
    q._first_target_commit = {"not_confirmed": 88, "confirmed": 99}
    req = NS(request_id="confirmed")
    q.refresh_draft_wait = Mock()
    q.draft_wait = {"confirmed": {"request": req}}
    q._first_draft_fits = Mock(return_value=True)
    logger = Mock()
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.logger.info", logger)
    assert q._handoff_first_draft()
    q._first_draft_fits.assert_called_once_with(req)
    assert q._prefill_draft_priority == "confirmed"
    assert '"first_commit_at_ns": 99' in logger.call_args.args[1]


@pytest.mark.parametrize("replaces,waiting_commit,backed,expected", [
    (False, True, False, True),
    (True, False, False, True),
    (True, True, False, False),
    (True, True, True, True),
])
def test_balanced_prefill_can_fill_idle_row_with_pending_first_draft(
    replaces, waiting_commit, backed, expected,
):
    from vllm.v1.request import RequestStatus

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._prefill_draft_handoff = q._balanced_prefill_draft = True
    q._first_target_commit = {"incumbent": 100} if waiting_commit else {}
    q.window = 1
    q._online_prefill_wait = .05
    q.ready = {"v": {"tokens": [1, 2]}}
    waiting = Mock()
    waiting.peek_request.return_value = NS(
        request_id="head", status=RequestStatus.WAITING, num_prompt_tokens=12, max_tokens=20,
        has_encoder_inputs=False, lora_request=None, arrival_time=0.,
        num_computed_tokens=0, num_output_tokens=0)
    q.s = NS(waiting=waiting, running=[],
             scheduler_config=NS(long_prefill_token_threshold=0))
    q.target_refill_demand_allows = Mock(return_value=True)
    q.target_allocation_fits_kv = Mock(return_value=True)
    q._first_draft_fits = Mock(return_value=backed)
    assert q.online_prefill_fits(("v",), set(), 32, replacing_verify=replaces) is expected
    assert q._first_draft_fits.call_count == int(replaces)


def test_first_draft_price_requires_observed_verified_samples():
    history = DraftDeadline("shadow", .04)
    for _ in range(3):
        history.observe_first_draft(100, .012, 2, 2, 3)
    history.observe_first_draft(100, .012, 2, 2, 0)
    assert history.first_draft_estimate(100) is None
    history.observe_first_draft(112, .012, 2, 2, 3)
    assert history.first_draft_estimate(100) == (.012, 2, 2, 3)
    assert history.first_draft_estimate(129) is None


@pytest.mark.parametrize("mix_ms,rows_fit,ready_age,expected", [
    (3, True, .002, True),
    (38, True, .002, False),
    (3, False, .002, False),
    (3, True, .049, False),
])
def test_priced_handoff_preserves_rows_and_pays_for_real_hold(
    monkeypatch, mix_ms, rows_fit, ready_age, expected,
):
    monkeypatch.setattr("time.monotonic", lambda: 10.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._priced_prefill_draft = True
    q.window, q.block_size = 8, 16
    q._online_ready_wait = .050
    q.ready = {"old": {"ready_at": 10.-ready_age, "tokens": [1, 2]}}
    q._first_target_commit = {"first": 1}
    req = NS(num_tokens=30, max_tokens=90, num_output_tokens=1)
    q.s = NS(requests={"old": req})
    q.refresh_draft_wait = Mock()
    q.draft_wait = {"first": {"request": req}}
    q._first_draft_fits = Mock(return_value=True)
    q.resolve_k_cap = Mock(return_value=(8, "hf_confidence"))
    q._durable_verify_batch = Mock(return_value=["old", "first"] if rows_fit else ["old"])
    q._draft_deadline = history = DraftDeadline("shadow", .04)
    history.service["old"] = (1, 2, 2)
    history.target_seconds_by_rows = {1: .020, 2: .022}
    for _ in range(4):
        history.observe_first_draft(30, mix_ms/1000, 2, 2, 3)
    assert q._price_first_draft(["old"], 512) is expected
    if expected:
        assert q._prefill_draft_priority == "first"
        assert q._priced_draft_episode == (9, 2, "first")


def test_settled_target_service_uses_real_inputs_and_complete_official_outputs():
    from vllm.v1.spec_decode.cdb_av_draft_deadline import TargetBatchCost, TargetBatchObservation

    costs = TargetBatchCost()
    for _ in range(4):
        obs = TargetBatchObservation(("verify",), ("fresh",), 9, 150, 10.)
        obs.received["verify"] = 3
        assert obs.settle(costs, 10.040) is None
        obs.received["fresh"] = 1
        assert obs.settle(costs, 10.040)["committed"] == 4
    assert costs.estimate(1, 9, 170) == pytest.approx(.040)
    assert costs.estimate(1, 9, 75) is None
    assert costs.estimate(1, 9, 0) is None
    assert costs.estimate(1, 33, 170) is None


@pytest.mark.parametrize("mixed_ms,first_wait,draft_ms,expected", [
    (60, 2., 0, True),
    (60, .010, 0, False),
    (12, 2., 0, False),
    (25, 2., 10, False),
])
def test_mixed_target_price_charges_prefill_and_waits_once(
    monkeypatch, mixed_ms, first_wait, draft_ms, expected,
):
    from vllm.v1.spec_decode.cdb_av_draft_deadline import TargetBatchCost

    monkeypatch.setattr("time.time", lambda: 10.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.window = 7
    q._mixed_price_ttft = .080
    q._mixed_price_deferred = set()
    q._target_batch_cost = TargetBatchCost()
    q._draft_deadline = DraftDeadline("shadow", .04)
    q.ready = {r: {"tokens": [1, 2, 3]} for r in ("a", "b", "c", "d")}
    waiting = Mock()
    waiting.peek_request.return_value = NS(
        request_id="new", num_prompt_tokens=140, arrival_time=10.-first_wait)
    q.s = NS(waiting=waiting, requests={r: NS(max_tokens=128, num_output_tokens=9) for r in q.ready},
             scheduler_config=NS(long_prefill_token_threshold=0))
    q._draft_deadline.service = {r: (1, 3, 3) for r in q.ready}
    for _ in range(4):
        q._target_batch_cost.observe(3, 12, 140, mixed_ms/1000)
        q._target_batch_cost.observe(4, 16, 0, .020)
    assert q._prefer_priced_target(("a","b","c"), ("a","b","c","d"), {}, draft_ms/1000) is expected
    if expected:
        assert not q._prefer_priced_target(("a","b","c"), ("a","b","c","d"), {}, 0.)


@pytest.mark.parametrize("owned_pages,complete_verify,expected", [
    (2, True, True), (1, True, False), (2, False, False),
])
def test_mixed_target_can_wait_only_for_a_backed_full_carry_batch(
    monkeypatch, owned_pages, complete_verify, expected,
):
    monkeypatch.setattr("time.monotonic", lambda: 10.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.window, q.block_size, q._online_ready_wait = 7, 16, .050
    q._target_batch_cost = Mock()
    q._draft_deadline = DraftDeadline("shadow", .04)
    q._draft_deadline.draft_step_s = .004
    q._draft_deadline.last_commit["d"] = 9.95, 3
    q.ready = {r: {"ready_at": 9.99} for r in ("a", "b", "c")}
    q.carry = {"d": {"progress": 1, "cap": 8, "next_position": 16}}
    q.leases = {"d": [0] * owned_pages}
    q.s = NS(max_num_running_reqs=4, requests={"d": NS(num_tokens=15)},
             kv_cache_manager=NS(get_block_ids=lambda _: ([0,1],)))
    q._durable_verify_batch = Mock(return_value=["a","b","c","d"] if complete_verify else ["a","b","c"])
    q._prefer_priced_target = Mock(return_value=True)
    assert q._prefer_backed_carry_to_mix(["a","b","c"], 128) is expected
    assert q._prefer_priced_target.call_count == int(expected)
    if expected:
        assert q._mixed_price_episode == (8, 2, {"d"})


@pytest.mark.parametrize("prefill_ms,wait_ms,has_followup,selected,protected", [
    (50, 200, True, False, False),
    (20, 200, True, True, False),
    (20, 65, True, False, True),
    (20, 200, False, None, None),
])
def test_target_order_counts_deferred_work_and_all_frozen_ttft_tiers(
        prefill_ms, wait_ms, has_followup, selected, protected):
    from vllm.v1.spec_decode.cdb_av_draft_deadline import TargetBatchCost, price_target_orders

    costs = TargetBatchCost()
    for _ in range(4):
        costs.observe(2, 9, 0, .025)
        if has_followup:
            costs.observe(1, 4, 140, prefill_ms / 1000)
    price = price_target_orders(
        costs, second_rows=1, second_inputs=4, extra_verify_inputs=5, prefill_inputs=140,
        immediate_mixed=.030, immediate_verify=.012, draft_seconds=.006,
        waiting_seconds=wait_ms / 1000, ttft_limits=(.060, .100, .120))
    if selected is None:
        assert price is None
        return
    assert price.prefer_verify_first is selected
    assert price.protects_ttft is protected
    assert price.mixed_seconds == pytest.approx(.061)
    assert price.verify_first_seconds == pytest.approx(.018 + prefill_ms / 1000)


def test_two_target_order_quotes_only_physically_backed_followup(monkeypatch, caplog):
    from vllm.v1.spec_decode.cdb_av_draft_deadline import TargetBatchCost, TargetBatchObservation

    monkeypatch.setattr("time.time", lambda: 10.)
    monkeypatch.setattr("time.monotonic_ns", lambda: 10_000_000_000)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.window, queue.block_size = 7, 16
    queue._mixed_price_ttft = .060
    queue._two_target_order_pricing = True
    queue._mixed_price_deferred, queue._target_orders_pending = set(), {}
    queue._target_batch_cost = TargetBatchCost()
    queue.ready = {rid: {"tokens": [1, 2, 3]} for rid in ("a", "b", "c", "d", "backed", "short")}
    requests = {rid: NS(num_computed_tokens=16, is_finished=lambda: False) for rid in queue.ready}
    waiting = Mock()
    waiting.peek_request.return_value = NS(request_id="head", num_prompt_tokens=140, arrival_time=9.8)
    queue.s = NS(requests=requests, waiting=waiting, max_num_scheduled_tokens=256,
                 max_model_len=256, max_num_running_reqs=4,
                 scheduler_config=NS(long_prefill_token_threshold=0),
                 kv_cache_manager=NS(get_block_ids=lambda rid: ([1, 2] if rid == "backed" else [1],)))
    for _ in range(4):
        for rows, verify, prefill, elapsed in ((3, 12, 140, .050), (4, 16, 0, .020),
                                               (2, 8, 0, .025), (1, 4, 140, .020)):
            queue._target_batch_cost.observe(rows, verify, prefill, elapsed)

    common, pure = ("a", "b", "c"), ("a", "b", "c", "d")
    assert queue._prefer_priced_target(common, pure, {}, 0.)
    assert queue._target_order_quote["second_rows"] == ["backed"]
    queue._record_target_order_dispatch(common, ("head",))
    assert not queue._target_orders_pending
    queue._mixed_price_deferred.clear()
    assert queue._prefer_priced_target(common, pure, {}, 0.)
    queue._record_target_order_dispatch(pure, ())
    assert "head" in queue._target_orders_pending
    queue._target_forward_settled_ns = 10_015_000_000
    first = TargetBatchObservation(pure, (), 16, 0, 10., dict.fromkeys(pure, 3))
    queue._settle_target_order_quotes(first, 12)
    middle = TargetBatchObservation((), ("head",), 0, 140, 10.015, {"head": 0})
    queue._settle_target_order_quotes(middle, 0)
    assert "head" in queue._target_orders_pending
    queue._target_forward_settled_ns = 10_050_000_000
    later = TargetBatchObservation(("backed",), ("head",), 4, 140, 10.04,
                                   {"head": 1, "backed": 3})
    with caplog.at_level("INFO"):
        queue._settle_target_order_quotes(later, 4)
    assert not queue._target_orders_pending
    assert '"closure_ms": 50.0' in caplog.text and '"observed_output": 16' in caplog.text


@pytest.mark.parametrize("change,should_continue", [
    ("unchanged", True), ("target_page", False), ("draft_page", False),
    ("first_token_head", False), ("published_token_count", False),
    ("new_worker_ready", False), ("wait_threshold", False),
    ("draft_needs_page", False), ("target_forward", False),
    ("admitted_draft", False), ("pending_prefill", False),
])
def test_repeat_empty_target_requires_same_state_and_a_backed_next_draft(
        monkeypatch, change, should_continue):
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    monkeypatch.setattr("time.monotonic", lambda: 10.)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.window, queue.target_epoch, queue.block_size = 7, 3, 16
    queue._kv_reservation_policy = "domain_refill"
    queue._online_ready_wait = .050
    queue._online_end_reason = "ready_wait"
    queue._target_release_at = None
    queue._kv_progress_request_id = "carry"
    queue._online_ready_since, queue._window_ready_trims = {}, {}
    queue._target_page_wait, queue.draft_wait = {"ready": 9.95}, {}
    queue._verify_cache_debt = {}
    queue.ready = {"ready": {"tokens": [9, 10], "ready_at": 9.97}}
    carry = NS(request_id="carry", num_tokens=10, num_computed_tokens=9, num_output_tokens=2)
    ready = NS(request_id="ready", num_tokens=12, num_computed_tokens=11, num_output_tokens=2)
    head = NS(request_id="head", num_prompt_tokens=30, status=RequestStatus.WAITING,
              max_tokens=14, has_encoder_inputs=False, lora_request=None,
              num_computed_tokens=0, num_output_tokens=0)
    pool = NS(get_num_free_blocks=Mock(return_value=8))
    queue.s = NS(requests={"carry": carry, "ready": ready}, running=[carry, ready],
                 waiting=NS(peek_request=lambda: head), kv_cache_manager=NS(block_pool=pool))
    queue.leases = {"carry": [object()]}
    queue._model_domain_pool = NS(get_num_free_blocks=Mock(return_value=9))
    queue._safe_kv_claims = lambda: [KVClaim("carry", 1, 1, 2, 2), KVClaim("ready", 1, 1, 2, 2)]
    queue._remember_empty_target(NS(total_num_scheduled_tokens=0))
    assert queue._last_empty_target_state is not None
    status = dict(active_req_ids=["carry"], ready_req_ids=[], progress={"carry": 3})
    admitted = []
    if change == "target_page":
        pool.get_num_free_blocks.return_value += 1
    if change == "draft_page":
        queue.draft_pool.get_num_free_blocks.return_value += 1
    if change == "first_token_head":
        head.request_id = "another_head"
    if change == "published_token_count":
        queue.ready["ready"]["tokens"].append(11)
    if change == "wait_threshold":
        monkeypatch.setattr("time.monotonic", lambda: 10.06)
    if change == "draft_needs_page":
        status["progress"]["carry"] = 7
    if change == "new_worker_ready":
        status["ready_req_ids"] = ["another"]
        status["progress"]["another"] = 1
    if change == "target_forward":
        queue._remember_empty_target(NS(total_num_scheduled_tokens=9))
    if change == "admitted_draft":
        admitted = ["new"]
    if change == "pending_prefill":
        status["prefill_pending"] = True
    assert queue._can_continue_after_empty_target(status, admitted) is should_continue


@pytest.mark.parametrize("reason,expected", [
    ("ready_wait", None), ("ready_batch", None), ("prefill_wait", None), ("draft_drained", "draft_drained"),
])
def test_repeat_empty_target_preserves_draft_drain_boundary(monkeypatch, reason, expected):
    from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue

    monkeypatch.setattr(PersistentDraftQueue, "online_target_reason", lambda *args: reason)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.window = 8
    queue._skip_repeat_empty_target = True
    queue._can_continue_after_empty_target = Mock(return_value=True)
    assert queue.online_target_reason({}, []) == expected
    assert queue._can_continue_after_empty_target.called == (expected is None)


@pytest.mark.parametrize('running, backlog, ownership, verify, expected', [
    (1, 1, True, None, 'light_prefill'), (2, 1, True, None, 'light_prefill'),
    (3, 1, True, None, None), (1, 2, True, None, None), (2, 1, False, None, None),
    (2, 1, True, 'funded', 'light_prefill'), (2, 1, True, 'missing', None),
    (2, 1, True, 'unfunded', None),
])
def test_light_prefill_preserves_high_load_and_real_kv_checks(
        monkeypatch, running, backlog, ownership, verify, expected):
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue

    monkeypatch.setattr(PersistentDraftQueue, 'online_target_reason', lambda *args: None)
    monkeypatch.setattr('time.monotonic', lambda: 10.)
    monkeypatch.setattr('time.time', lambda: 20.)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue._online_last_target = 9.98
    queue._light_prefill_wait = .008
    queue.max_k = 8
    head = NS(request_id='new', arrival_time=19.98, num_prompt_tokens=34,
              num_computed_tokens=0, num_output_tokens=0, has_encoder_inputs=False,
              lora_request=None, status=RequestStatus.WAITING)
    waiting = Mock()
    waiting = type('Waiting', (list,), {'peek_request': lambda self: self[0]})([head] * backlog)
    queue.s = NS(running=[NS(num_output_tokens=1)] * running, waiting=waiting,
                 max_num_running_reqs=4, max_num_scheduled_tokens=64)
    queue.target_allocation_fits_kv = Mock(return_value=ownership)
    queue.ready = {}
    queue._light_prefill_verify_only = verify is not None
    queue._durable_verify_batch = Mock(return_value=['peer'] if verify == 'funded' else [])
    may_verify = verify in ('funded', 'unfunded')
    status = {'active_req_ids': ['backed'], 'prefill_pending': False,
              'ready_req_ids': ['peer'] if may_verify else [], 'progress': {'peer': 2}}
    assert queue.online_target_reason(status, []) == expected
    if may_verify:
        queue._durable_verify_batch.assert_called_once_with(('peer',), 30, worker_ready={'peer': 2})
    else:
        queue._durable_verify_batch.assert_not_called()
    if expected:
        assert queue._light_prefill_candidate[0] == 'new'
        queue.target_allocation_fits_kv.assert_called_once_with(
            head, 34, computed=0, lookahead=0, require_complete_reservation=True)


@pytest.mark.parametrize('ready, fitted, needs_draft, allowed', [
    (2, 2, True, True), (3, 2, True, False), (4, 3, True, False),
    (1, 1, False, False), (0, 0, True, False),
])
def test_prefill_burst_uses_a_spare_target_row_without_evicting_ready(
        monkeypatch, ready, fitted, needs_draft, allowed):
    from vllm.v1.request import RequestStatus

    class Waiting(list):
        def peek_request(self):
            return self[0]

    monkeypatch.setattr('time.monotonic', lambda: 10.)
    monkeypatch.setattr('time.time', lambda: 20.)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue._online_last_target = 9.97
    queue._light_prefill_wait = .008
    queue._light_prefill_use_spare_rows = True
    queue.max_k = 8
    head = NS(request_id='new', arrival_time=19.97, num_prompt_tokens=34,
              num_computed_tokens=0, num_output_tokens=0, has_encoder_inputs=False,
              lora_request=None, status=RequestStatus.WAITING)
    queue.s = NS(running=[NS(num_output_tokens=3)] * 4, waiting=Waiting([head]),
                 max_num_running_reqs=4, max_num_scheduled_tokens=128)
    queue.ready = {str(i): {} for i in range(ready)}
    queue.target_allocation_fits_kv = Mock(return_value=True)
    queue._durable_verify_batch = Mock(return_value=list(queue.ready)[:fitted])
    queue.target_refill_demand_allows = Mock(return_value=needs_draft)
    status = {'active_req_ids': ['carry'], 'ready_req_ids': [], 'progress': {}}
    assert queue._light_prefill_can_run(status) is allowed
    if allowed:
        assert queue._light_prefill_candidate[0] == 'new'
        queue._durable_verify_batch.assert_called_once_with(tuple(queue.ready), 94, worker_ready={})


@pytest.mark.parametrize('age, running, next_id, funded, expected', [
    (.030, 1, 'head', True, True), (.030, 2, 'head', True, True),
    (.010, 2, 'head', True, False), (.040, 3, 'head', True, False),
    (.040, 2, 'other', True, False), (.040, 2, 'head', False, False),
])
def test_post_target_prefill_needs_the_arriving_head_and_actual_kv(
        monkeypatch, age, running, next_id, funded, expected):
    from vllm.v1.request import RequestStatus

    class Waiting(list):
        def peek_request(self):
            return self[0]

    monkeypatch.setattr('time.time', lambda: 20.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._post_target_prefill_age_s = .018
    q.ready = {}
    head = NS(request_id=next_id, arrival_time=20-age, status=RequestStatus.WAITING,
              num_output_tokens=0, num_computed_tokens=0, has_encoder_inputs=False,
              lora_request=None, num_prompt_tokens=26)
    q.s = NS(waiting=Waiting([head]), running=[NS(num_output_tokens=5)] * running,
             max_num_running_reqs=4, max_num_scheduled_tokens=64)
    q.target_refill_demand_allows = Mock(return_value=True)
    q.target_allocation_fits_kv = Mock(return_value=funded)
    assert q.prefill_before_next_draft('head') is expected
    if expected:
        assert q._post_target_prefill_candidate[0] == 'head'
        q.target_allocation_fits_kv.assert_called_once_with(
            head, 26, computed=0, lookahead=0, require_complete_reservation=True)


@pytest.mark.parametrize('age, materialized, available_cost, existing_ready, deferred', [
    (.018, True, True, False, True), (.051, True, True, False, False),
    (.018, False, True, False, False), (.018, True, False, False, False),
    (.018, True, True, True, False),
])
def test_light_prefill_spends_at_most_one_existing_draft_step_inside_ttft(
    age, materialized, available_cost, existing_ready, deferred,
):
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._paced_light_prefill_ttft = .061
    q._draft_deadline = NS(draft_step_s=.006)
    q._paced_light_prefill_cost = NS(estimate=Mock(return_value=.024 if available_cost else None))
    q.block_size = 16
    q.leases, q.ready = {'continuing': [object()]}, {'candidate': {}} if existing_ready else {}
    q.s = NS(requests={'continuing': NS(num_tokens=14 if materialized else 16)})
    status = dict(active_req_ids=['continuing'], ready_req_ids=[], progress={'continuing': 2})
    head = NS(request_id='head', num_prompt_tokens=64)
    assert q._wait_one_draft_before_light_prefill(head, age, status) is deferred
    assert not q._wait_one_draft_before_light_prefill(head, age, status)


@pytest.mark.parametrize("age, queued, cost, peers, funded, expected", [
    (.012, False, .044, 0, True, True), (.012, False, .015, 0, True, False),
    (.012, False, .058, 0, True, False), (.012, False, .044, 1, True, False),
    (.012, False, .044, 0, False, False), (.021, True, .025, 0, True, True),
    (.021, True, .010, 0, True, False), (.021, True, .050, 0, True, False),
    (.021, True, .025, 1, True, False), (.021, True, .025, 0, False, False),
])
def test_post_target_prefill_advances_only_if_one_cycle_would_miss_ttft(
    monkeypatch, age, queued, cost, peers, funded, expected,
):
    from vllm.v1.request import RequestStatus

    class Waiting(list):
        def peek_request(self):
            return self[0]

    monkeypatch.setattr('time.time', lambda: 20.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._post_target_prefill_age_s = .018
    q._paced_light_prefill_ttft = .061
    q._draft_deadline = NS(draft_step_s=.006, target_s=.017)
    q._paced_light_prefill_cost = NS(estimate=Mock(return_value=cost))
    q.ready = {str(i): {'tokens': [7, 8]} for i in range(peers)}
    head = NS(request_id='head', arrival_time=20.-age, status=RequestStatus.WAITING,
              num_output_tokens=0, num_computed_tokens=0, has_encoder_inputs=False,
              lora_request=None, num_prompt_tokens=26)
    q.s = NS(waiting=Waiting([head]), running=[NS(num_output_tokens=5)],
             max_num_running_reqs=4, max_num_scheduled_tokens=64)
    q.target_refill_demand_allows = Mock(return_value=True)
    q.target_allocation_fits_kv = Mock(return_value=funded)
    assert q.prefill_before_next_draft(None if queued else 'head') is expected
    if expected:
        rid, _, deadline_advanced, already_waiting = q._post_target_prefill_candidate
        assert rid == 'head' and deadline_advanced and already_waiting is queued
