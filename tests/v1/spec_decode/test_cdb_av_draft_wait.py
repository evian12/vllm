from types import SimpleNamespace

import pytest

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue


class Request:
    def __init__(self, rid):
        self.request_id = rid
        self.prompt_token_ids = [1, 2]
        self.output_token_ids = [3]
        self.spec_token_ids = []
        self.num_computed_tokens = 2
        self.status = RequestStatus.RUNNING
        self.sampling_params = SimpleNamespace(temperature=0, prompt_logprobs=None, extra_args=None)
        self.prompt_embeds = self.lora_request = self.structured_output_request = None
        self.mm_features = []
        self.has_encoder_inputs = False
        self.max_tokens = 128
        self.finished = False

    @property
    def num_tokens(self):
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def num_output_tokens(self):
        return len(self.output_token_ids)

    def is_finished(self):
        return self.finished


class Pool:
    def __init__(self):
        self.free = 100
        self.allocations = []

    def get_num_free_blocks(self):
        return self.free

    def get_new_blocks(self, n):
        blocks = [SimpleNamespace(block_id=len(self.allocations)+i+1, ref_cnt=1, is_null=False) for i in range(n)]
        self.free -= n
        self.allocations.extend(blocks)
        return blocks


@pytest.fixture
def queue(monkeypatch):
    monkeypatch.setenv('CDB_AV_OUTPUT_BUDGET_CAP', '0')
    q = PersistentDraftQueue.__new__(PersistentDraftQueue)
    q.draft_wait_enabled = True
    q.draft_wait = {}
    q._draft_wait_fallbacks = {}
    q.leases, q.contexts, q.carry, q.ready, q.inflight = {}, {}, {}, {}, {}
    q.acceptance_replay = q.request_average = None
    q._cdb_admit_limit = q._cdb_admit_token_limit = None
    q._uses_mixed_prefill = False
    q._target_selected_ready = set()
    q._p3_window_open = False
    q.window = 1
    q.block_size = 16
    q.max_k = 8
    q.s = SimpleNamespace(running=[], requests={}, max_num_running_reqs=4,
        max_num_scheduled_tokens=1024, max_model_len=1024,
        kv_cache_manager=SimpleNamespace(block_pool=Pool()))
    return q


def add(q, *ids):
    for rid in ids:
        req = Request(rid)
        q.s.running.append(req)
        q.s.requests[rid] = req


def test_prefill_completion_enrolls_without_allocating_draft_pages(queue):
    add(queue, 'a')
    req = queue.s.requests['a']
    req.output_token_ids.clear()
    queue.refresh_draft_wait()
    assert queue.draft_wait == {}
    req.output_token_ids.append(3)
    queue.refresh_draft_wait()
    assert list(queue.draft_wait) == ['a']
    assert queue.frozen == {'a'}
    assert not queue.s.kv_cache_manager.block_pool.allocations


def test_full_draft_capacity_keeps_fifo_waiters_frozen(queue):
    add(queue, 'a', 'b', 'c')
    queue.refresh_draft_wait()
    # Running order changes must not reorder already-enqueued requests.
    queue.s.running.reverse()
    queue._cdb_admit_limit = 0
    assert queue.plans() == []
    assert list(queue.draft_wait) == ['a', 'b', 'c']
    queue._cdb_admit_limit = 1
    assert [p['req_id'] for p in queue.plans()] == ['a']
    assert list(queue.draft_wait) == ['b', 'c']
    assert set(queue.leases) == {'a'}
    assert queue.frozen == {'a', 'b', 'c'}


def test_waiters_do_not_reserve_target_slots_ahead_of_ready(queue):
    add(queue, 'a', 'b', 'c', 'r')
    queue.ready['r'] = dict(tokens=[7], window=1)
    queue.begin_target_schedule()
    assert queue._target_selected_ready == {'r'}
    assert queue.frozen == {'a', 'b', 'c'}
    assert queue.preempt_protected == {'r'}


@pytest.mark.parametrize('change', ['token', 'computed'])
def test_wait_context_cannot_advance_silently(queue, change):
    add(queue, 'a')
    queue.refresh_draft_wait()
    req = queue.s.requests['a']
    if change == 'token':
        req.output_token_ids[0] = 99
    else:
        req.num_computed_tokens += 1
    with pytest.raises(RuntimeError, match='advanced a Draft-wait context'):
        queue.refresh_draft_wait()


@pytest.mark.parametrize('state', ['cancel', 'preempt', 'missing', 'replace'])
def test_invalid_waiter_does_not_hold_a_queue_slot_or_draft_pages(queue, state):
    add(queue, 'a')
    queue.refresh_draft_wait()
    req = queue.s.requests['a']
    if state == 'cancel':
        req.finished = True
    elif state == 'preempt':
        req.status = RequestStatus.PREEMPTED
    elif state == 'missing':
        del queue.s.requests['a']
        queue.s.running.clear()
    else:
        queue.s.requests['a'] = Request('a')
        queue.s.running = [queue.s.requests['a']]
    queue.refresh_draft_wait(enroll=False)
    assert not queue.draft_wait
    assert not queue.leases
    assert queue.s.kv_cache_manager.block_pool.free == 100


@pytest.mark.parametrize('reason', ['kv_resource', 'model_length', 'non_greedy_sampling', 'target_verify_budget'])
def test_only_explicit_resource_or_support_limits_release_to_native(queue, reason):
    add(queue, 'a')
    queue.refresh_draft_wait()
    if reason == 'kv_resource':
        queue.s.kv_cache_manager.block_pool.free = 0
    elif reason == 'model_length':
        queue.s.max_model_len = 8
    elif reason == 'non_greedy_sampling':
        queue.s.requests['a'].sampling_params.temperature = .7
    else:
        queue.s.max_num_scheduled_tokens = 4
    queue.refresh_draft_wait()
    assert not queue.draft_wait
    assert queue._draft_wait_fallbacks['a'][0] == reason
    assert 'a' not in queue.frozen


def test_oversized_mixed_prefill_resumes_target_when_reuse_is_lost(queue):
    add(queue, 'a')
    queue._uses_mixed_prefill = True
    queue.s.max_model_len = 4096
    req = queue.s.requests['a']
    req.prompt_token_ids = [1] * 1100
    req.num_computed_tokens = req.num_tokens - 1
    queue.cached_leases = {'a': [object()]}
    queue.refresh_draft_wait()
    assert 'a' in queue.frozen

    queue.cached_leases.clear()
    queue.refresh_draft_wait()
    assert 'a' not in queue.frozen
    assert queue._draft_wait_fallbacks['a'][0] == 'draft_prefill_token_budget'
    queue.refresh_draft_wait()
    assert 'a' not in queue.draft_wait


def test_validation_after_target_selection_does_not_enroll_new_ar_rows(queue):
    add(queue, 'a')
    queue.refresh_draft_wait(enroll=False)
    assert not queue.draft_wait


def test_legacy_off_keeps_running_scan_and_ar_eligibility(queue):
    queue.draft_wait_enabled = False
    add(queue, 'a')
    queue.refresh_draft_wait()
    assert not queue.frozen
    assert [p['req_id'] for p in queue.plans()] == ['a']


def test_all_waiting_can_open_draft_window_without_target_forward(queue):
    add(queue, 'a')
    queue.horizon = 8
    queue.target_epoch = 1
    queue.refresh_draft_wait()
    queue.reconcile = lambda: None
    queue.rpc = lambda op, payload: (dict(opened=True, window=payload['window'], horizon=8, capacity=4, max_k=8)
        if op == 'open' else dict(prepared=[p['req_id'] for p in payload['plans']]))
    assert queue.begin_window(model_executed=False)
    assert queue._p3_window_open
    assert 'a' in queue.leases
    assert not queue.draft_wait


def test_reset_clears_waiters_only_after_worker_acknowledges(queue):
    add(queue, 'a')
    queue.refresh_draft_wait()
    queue.target_epoch = 1
    queue._worker_boundary_ready_ids = set()
    queue.rpc = lambda op, payload: dict(reset=False)
    with pytest.raises(RuntimeError, match='Worker reset failed'):
        queue.reset()
    assert 'a' in queue.draft_wait
    queue.rpc = lambda op, payload: dict(reset=True, dropped=[])
    queue.reset()
    assert not queue.draft_wait
    assert queue.s.kv_cache_manager.block_pool.free == 100


def test_waiting_and_owned_partitions_cannot_overlap(queue):
    add(queue, 'a')
    queue.refresh_draft_wait()
    queue.leases['a'] = []
    with pytest.raises(RuntimeError, match='overlaps an owned candidate'):
        queue.refresh_draft_wait()


@pytest.mark.parametrize('cached', [False, True])
def test_kv_reuse_planner_performs_the_same_fifo_wait_to_lease_transfer(queue, cached):
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
    reuse = ReuseDraftQueue.__new__(ReuseDraftQueue)
    reuse.__dict__.update(queue.__dict__)
    reuse.cached_leases, reuse.audit_leases, reuse.commits = {}, {}, {}
    reuse.history_pages = set()
    reuse.pending_allocations = []
    reuse._uses_mixed_prefill = True
    add(reuse, 'a', 'b')
    if cached:
        reuse.cached_leases['a'] = reuse.s.kv_cache_manager.block_pool.get_new_blocks(1)
    reuse.refresh_draft_wait()
    reuse.s.running.reverse()
    reuse._cdb_admit_limit = 1
    plans = reuse.plans()
    assert [p['req_id'] for p in plans] == ['a']
    assert plans[0]['reuse'] == cached
    assert list(reuse.draft_wait) == ['b']
    assert set(reuse.leases) == {'a'}
    reuse.refresh_draft_wait(enroll=False)
    assert reuse.frozen == {'a', 'b'}


def test_cached_pages_reduce_required_new_kv_resource(queue):
    add(queue, 'a')
    queue.cached_leases = {'a': [object()]}
    queue.s.kv_cache_manager.block_pool.free = 8
    queue.refresh_draft_wait()
    assert 'a' in queue.draft_wait


@pytest.mark.parametrize("case", ["owned", "growth", "contested", "audit", "not_on_demand", "bad"])
def test_complete_draft_transfer_only_reuses_unchanged_proof(queue, monkeypatch, case):
    from unittest.mock import Mock
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.__dict__.update(queue.__dict__)
    q._kv_reservation_policy = "domain_refill"
    q._model_domain_pool = Pool()
    q._uses_mixed_prefill = q._packed_ready_recovery = True
    q._draft_on_demand = case != "not_on_demand"
    q._exact_reclaim_deficit = True
    q.cached_leases, q.audit_leases, q.commits = {}, {}, {}
    q.history_pages, q.pending_allocations = set(), []
    q._kv_progress_request_id = "a"
    add(q, "a")
    q.s.requests["a"].num_prompt_tokens = len(q.s.requests["a"].prompt_token_ids)
    q.s.num_lookahead_tokens = 8
    q.s.kv_cache_manager.get_blocks = lambda rid: SimpleNamespace(blocks=([1],))
    if case != "growth":
        q.cached_leases["a"] = q.draft_pool.get_new_blocks(1)
    if case == "bad":
        q.cached_leases["a"][0].ref_cnt = 2
    if case == "contested":
        q._complete_domain_reservations_fit = lambda: False
    monkeypatch.setenv("CDB_AV_REUSE_VALIDATE", "1" if case == "audit" else "0")
    q.draft_allocation_fits_kv = Mock(wraps=q.draft_allocation_fits_kv)
    if case == "bad":
        with pytest.raises(RuntimeError, match="not exclusive"):
            q.plans()
        assert "a" in q.cached_leases and not q.leases
        return
    plan, = q.plans()
    assert plan["req_id"] == "a" and len(q.leases["a"]) == 1
    assert q.draft_allocation_fits_kv.call_count == int(case != "owned")
    assert len(q.draft_pool.allocations) == 1 + int(case == "audit")


def test_step_cost_uses_observed_packed_output_without_reading_device(monkeypatch):
    import json
    from unittest.mock import Mock
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftSession

    s = ReuseDraftSession.__new__(ReuseDraftSession)
    s.p = SimpleNamespace(_cdb_decode_graphs={(4, 2048): {}, (5, 4096, 4, "dynamic8"): {}})
    s._shape_calls, s._shape_costs, s.graph_query_bound = 2045, {}, 8
    log = Mock()
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.logger.info", log)
    s._step_shape = 4, 5, 4096, 2
    s._draft_graph_packed = object()
    s._record_shape(130)
    s._draft_graph_packed = None
    s._record_shape(250)
    assert not log.called
    s._step_shape = 4, 512, 4096, 509
    s._record_shape(900)
    event = json.loads(log.call_args.args[1])
    assert event["ragged_keys"] == 1
    assert event["shapes"] == [["eager", 4, 5, 4096, 1, 250],
                                ["long", 4, 0, 4096, 1, 900],
                                ["packed", 4, 5, 4096, 1, 130]]


@pytest.mark.parametrize("case", [
    "pack", "extra_steps", "fewer_tokens", "edge_lost", "edge_tie", "no_depth",
    "peer_slo", "peer_deferred", "pinned", "no_queue", "partial", "more_inputs",
    "trimmed", "page", "terminal", "ready", "first_token", "already_pure",
    "long_productive", "no_clock", "one_sample", "more_output_but_slower",
])
def test_continuation_launch_and_verify_order(case):
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    ids = ["one", "two", "lead"]
    rows = {rid: SimpleNamespace(request_id=rid, num_tokens=30, num_output_tokens=20, max_tokens=60)
            for rid in ids}
    q.s = SimpleNamespace(requests=rows, running=list(rows.values()),
                          waiting=case != "no_queue", max_num_running_reqs=4)
    q.carry = {"a": {}, "b": {}} if case != "partial" else {"a": {}}
    q.window, q.block_size, q.max_k, q._draft_on_demand = 2, 16, 8, True
    q._verified_depths = {"lead": [1, 2], "two": [4, 6]}
    q._mixed_prefill_budgets = ((.1, .01), (.2, .02), (.3, .03))
    q._mixed_prefill_awaiting_verify = {"two"} if case == "peer_deferred" else set()
    q._mixed_prefill_first = {"two": ()} if case == "peer_slo" else {}
    q._kv_progress_request_id = "two" if case == "pinned" else None
    q.cached_leases = {rid: [1, 2] for rid in ids}
    q.commits = {rid: dict(old_prefix=[1]*28, drafts=[2, 3], accepted=1) for rid in ids}
    q.commits["two"]["drafts"] = [2]
    service = {"lead": (4, 14, 14), "two": (4, 16, 13)}
    q._draft_deadline = SimpleNamespace(service=service, target_cycle_s=.04,
                                        draft_step_s=.004, target_s=.020)
    if case == "no_clock":
        q._draft_deadline.draft_step_s = None
    if case == "one_sample":
        service["lead"] = (1, 3, 4)
    if case in ("long_productive", "more_output_but_slower"):
        q._verified_depths["lead"] = [8, 8]
        service["lead"] = (4, 32, 36 if case == "long_productive" else 22)
    if case == "extra_steps":
        service["lead"] = (4, 32, 14)
    if case == "fewer_tokens":
        service["lead"] = (4, 14, 12)
    if case == "edge_lost":
        q._verified_depths["lead"] = [8]
    if case == "edge_tie":
        q._verified_depths["lead"] = [6]
        service["lead"] = (4, 20, 14)
    if case == "no_depth":
        del q._verified_depths["lead"]
    if case == "more_inputs":
        q.commits["one"]["drafts"] = [2]
    if case == "trimmed":
        q.commits["lead"]["kv_valid_upto"] = 28
    if case == "page":
        q.cached_leases["lead"].pop()
    if case == "terminal":
        rows["two"].max_tokens = 27
    if case == "first_token":
        del q.commits["lead"]
    if case == "already_pure":
        q.commits["two"]["drafts"] = [2, 3]
    quote = q._continuation_swap(["one", "two"], ["lead"], ready=case == "ready")
    assert bool(quote) == (case in ("pack", "already_pure", "more_inputs", "long_productive"))
    if quote:
        assert quote["id"] == "lead" and quote["displaced"] == "two"
        assert quote["input_delta"] == (0 if case == "already_pure" else -1)
        assert quote["service_gain"] > 0
        if case == "long_productive":
            assert quote["ready_edge"] == -1.
            assert quote["service_gain"] == pytest.approx(9 / .072 - 3.25 / .036)
        q._verify_order = []
        q._confirm_continuation(quote)
        assert q._continuation_swap(["one", "two"], ["lead"], ready=False) is None
        q.target_epoch = 10
        q._observe_verify_order({"lead"})
        assert q._verify_order == [[2, "lead", "two", 10, None]]
        del rows["lead"]
        q.target_epoch = 11
        q._observe_verify_order({"two"})
        assert q._verify_order == []


def test_draft_step_head_start_gives_no_credit_for_equal_ready_time():
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._verified_depths = {"x": [1, 2, 3, 4], "y": [2]}
    assert q._draft_ready_edge("x", "y") == .25
    assert q._draft_ready_edge("x", "missing") is None
    q._verify_order = [[3, "x", "missing", None, None]]
    q.s = SimpleNamespace(requests={"x": object()})
    q.target_epoch = 7
    q._observe_verify_order({"x"})
    assert not q._verify_order


@pytest.mark.parametrize("case", [
    "rescue", "slower", "too_expensive", "deferred", "pinned", "stale", "missed",
    "no_step", "warmup", "early", "no_room", "cannot_catch", "late_ready",
    "needs_page", "larger", "wrong_tier", "terminal", "no_output", "busy_peer",
])
def test_admission_prices_actual_service_and_queue(case):
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.max_k, q.block_size, q.window = 8, 16, 3
    q._mixed_prefill_budgets = ((.1, .02), (.2, .03), (.3, .04))
    q._mixed_prefill_first = {"lead": (9.3, .02, [(9.96, 31)]),
                              "peer": (9.5, .02, [(9.999, 41)])}
    q._draft_deadline = SimpleNamespace(draft_step_s=.004, target_cycle_s=.05)
    q._mixed_prefill_awaiting_verify = set()
    q._verified_depths = {"lead": [2, 3], "peer": [4, 5]}
    q._delivery_cost = {
        "lead": dict(output=30, count=10, missed=0, seconds=[.3, .01, .1, .04, .2]),
        "peer": dict(output=40, count=10, missed=0, seconds=[.1, .01, .25, .04, .2]),
    }
    q.s = SimpleNamespace(requests={
        "lead": SimpleNamespace(num_output_tokens=31, max_tokens=61, num_tokens=62),
        "peer": SimpleNamespace(num_output_tokens=41, max_tokens=81, num_tokens=62)})
    q._draft_on_demand = True
    q.cached_leases = {r: [1, 2, 3, 4] for r in q.s.requests}
    q.commits = {r: dict(old_prefix=[1]*60, drafts=[2, 3], accepted=1) for r in q.s.requests}
    if case == "slower":
        q._delivery_cost["lead"]["seconds"][2] = .15
    if case == "too_expensive":
        q._verified_depths["lead"] = [4, 7]
    if case == "deferred":
        q._mixed_prefill_awaiting_verify.add("peer")
    if case == "pinned":
        q._kv_progress_request_id = "peer"
    if case == "stale":
        q.s.requests["lead"].num_output_tokens += 1
    if case == "missed":
        q._delivery_cost["lead"]["missed"] = 1
    if case == "no_step":
        q._draft_deadline.draft_step_s = None
    if case == "warmup":
        q._delivery_cost["lead"]["count"] = 7
    if case == "early":
        q._mixed_prefill_first["lead"] = (9.3, .02, [(9.99, 31)])
    if case == "no_room":
        q._mixed_prefill_first["peer"] = (9., .02, [(9.999, 41)])
    if case == "cannot_catch":
        q._mixed_prefill_first["lead"] = (7., .02, [(9.96, 31)])
    if case == "late_ready":
        q._verified_depths["lead"] = [8]
    if case == "needs_page":
        q.cached_leases["lead"].pop()
    if case == "larger":
        q.commits["lead"]["drafts"] = [2]
    if case == "wrong_tier":
        q._mixed_prefill_first["lead"] = (8.7, .03, [(9.96, 31)])
    if case == "terminal":
        q.s.requests["peer"].max_tokens = 50
    if case == "no_output":
        q._delivery_cost["lead"]["output"] = 0
    if case == "busy_peer":
        q._mixed_prefill_first["peer"] = (9.5, .02, [(9.93, 41)])
    quote = q._admission_exchange(["peer"], ["lead"], 10., .05)
    assert bool(quote) == (case == "rescue")
    if quote:
        assert quote["opportunity"]["allowance"] == pytest.approx(.019)
        assert quote["opportunity"]["service"] == pytest.approx(.035)
        assert quote["admission_credit"] == pytest.approx(.0275)
        assert quote["peer_pace"]["slack"] == pytest.approx(.51)
        assert quote["output"] < quote["cost"]
        assert not q._mixed_prefill_awaiting_verify


@pytest.mark.parametrize("case", [
    "owed", "not_verified", "already_served", "unprotected", "next_page",
    "large_rebuild", "pinned", "first", "no_contention", "cancelled",
])
def test_deferred_turn_follows_execution_and_keeps_first_rights(queue, case):
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.__dict__.update(queue.__dict__)
    q._kv_reservation_policy = "domain_refill"
    q._safe_kv_order = lambda: {"normal": 0, "owed": 1}
    q._kv_progress_request_id = "normal" if case == "pinned" else None
    if case == "first":
        q._prefill_draft_priority = "normal"
    q.refresh_draft_wait = lambda: None
    q.draft_wait = {k: dict(request=Request(k)) for k in ("normal", "owed")}
    q._mixed_prefill_awaiting_verify = set() if case == "unprotected" else {"owed"}
    q._verify_order = [[3, "lead", "owed", None if case == "not_verified" else 17,
                        16 if case == "already_served" else None]]
    q._cdb_admit_limit = 2 if case == "no_contention" else 1
    q._continuation_inputs = lambda rid: {"next_page": None, "large_rebuild": 25}.get(case, 2)
    if case == "cancelled":
        del q.draft_wait["owed"]
    rows = q.draft_plan_requests()
    assert rows[0].request_id == ("owed" if case == "owed" else "normal")
    assert bool(getattr(q, "_draft_turn_offer", None)) == (case == "owed")
    assert q.s.kv_cache_manager.block_pool.allocations == []


@pytest.mark.parametrize("case", ["owed", "expired", "pinned", "unconfirmed", "released"])
def test_verify_repayment_retains_urgent_or_already_funded_rows(queue, monkeypatch, case):
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.monotonic", lambda: 20.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.__dict__.update(queue.__dict__)
    q._kv_reservation_policy = "domain_refill"
    q._online_ready_wait = .05
    q._mixed_prefill_awaiting_verify = {"e"}
    q._verify_order = [[8, "lead", "e", None if case == "unconfirmed" else 17, None]]
    q._kv_progress_request_id = "d" if case == "pinned" else None
    q.ready = {k: dict(tokens=[1], ready_at=19.99) for k in "abcde"}
    if case == "expired":
        for k in "abcd":
            q.ready[k]["ready_at"] = 19.9
    if case == "released":
        q._target_released_batch = tuple("abcd"), "a", 19.998
    selected = q.select_target_ready(list(q.ready), list(q.ready), set(), 128)
    assert len(selected) == 4
    assert ("e" in selected) == (case in ("owed", "pinned"))
    if case == "pinned":
        assert selected[0] == "d"
