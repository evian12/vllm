from types import SimpleNamespace as NS
from unittest.mock import Mock

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_draft_deadline import DraftDeadline
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue


def make_queue(monkeypatch):
    monkeypatch.setattr('time.monotonic', lambda: 100.)
    monkeypatch.setattr('time.time', lambda: 1000.)
    requests = [NS(request_id=rid, arrival_time=999.9, num_output_tokens=4)
                for rid in ('carry', 'slack', 'urgent', 'middle', 'late')]
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.s = NS(running=requests, waiting=[], max_num_running_reqs=4,
             scheduler_config=NS(long_prefill_token_threshold=0))
    q._simple_carry, q._simple_ttft = True, .080
    q._simple_stream = {}
    q._online_ready_wait = .050
    q._draft_deadline = DraftDeadline("shadow", .010)
    q._draft_deadline.draft_step_s, q._draft_deadline.target_s = .003, .004
    q._draft_deadline.last_delivery = {
        "carry": (99.995, 3), "slack": (99.998, 2), "urgent": (99.985, 1),
        "middle": (99.995, 2), "late": (99.997, 3),
    }
    q.carry = {"carry": {"progress": 1}}
    q.ready, q._online_ready_since = {}, {}
    q._kv_progress_request_id = None
    q._complete_domain_reservations_fit = Mock(return_value=True)
    q.refresh_draft_wait = Mock()
    q.target_refill_demand_allows = Mock(return_value=True)
    return q


def test_simple_carry_keeps_healthy_continuation_and_yields_for_deadline(monkeypatch):
    q = make_queue(monkeypatch)
    status = {"active_req_ids": ["carry"], "ready_req_ids": ["slack"]}
    assert q.online_target_reason(status, []) is None
    assert q.online_target_reason(status | {"ready_req_ids": ["urgent"]}, []) is None
    q._online_ready_since["urgent"] = 99.94
    assert q.online_target_reason(status | {"ready_req_ids": ["urgent"]}, []) == "simple_ready_wait"
    assert q.online_target_reason(status | {"active_req_ids": []}, []) == "draft_drained"
    assert q.online_target_reason(status | {"page_limited_ready": ["other"]}, []) == "draft_page_limit"
    assert [r.request_id for r in q.draft_plan_requests()][:4] == ["carry", "urgent", "middle", "slack"]


def test_simple_ready_rank_and_due_prefill_share_target_batch(monkeypatch):
    q = make_queue(monkeypatch)
    ready = ["slack", "late", "urgent", "middle"]
    q.ready = {rid: {"tokens": [1], "ready_at": 99.} for rid in ready}
    assert q._simple_target_ready(ready, ready, 64) == ("urgent", "middle", "slack", "late")

    head = NS(request_id="head", arrival_time=999.920, num_prompt_tokens=32, num_computed_tokens=0,
              num_output_tokens=0, has_encoder_inputs=False, lora_request=None,
              status=RequestStatus.WAITING)
    q.s.waiting = NS(peek_request=lambda: head)
    q.target_allocation_fits_kv = Mock(return_value=False)
    assert q._simple_target_ready(ready, ready, 64) == ("urgent", "middle", "slack", "late")
    q.target_allocation_fits_kv.return_value = True
    assert q._simple_target_ready(ready, ready, 64) == ("urgent", "middle", "slack")
    status = {"active_req_ids": ["carry"], "ready_req_ids": []}
    assert q.online_target_reason(status, []) == "simple_ready_batch"
    published, q.ready = q.ready, {}
    assert q.online_target_reason(status, []) is None
    head.arrival_time = 999.929
    assert q.online_target_reason(status, []) == "simple_ttft"
    q.ready = published
    head.arrival_time = 999.920
    assert q._simple_target_ready(ready, ready, 32) == ("urgent", "middle", "slack", "late")

    q._complete_domain_reservations_fit.return_value = False
    q._kv_progress_request_id = "late"
    assert q._simple_target_ready(ready, ready, 64) == ("late", "urgent", "middle")


def test_simple_cumulative_tpot_uses_real_deliveries_and_ready_limit(monkeypatch):
    q = make_queue(monkeypatch)
    status = {"active_req_ids": ["carry"], "ready_req_ids": ["slack"]}
    q.ready["slack"] = {"tokens": [1], "ready_at": 100.}
    q._draft_deadline.last_delivery["slack"] = (99.96, 5)
    q._simple_stream["slack"] = (99.75, 29)
    assert abs(q._simple_tpot_deadline("slack", 100.) - 100.06) < 1e-9
    assert q.online_target_reason(status, []) is None

    q._draft_deadline.last_delivery["slack"] = (99.999, 5)
    q._simple_stream["slack"] = (99.7545, 23)
    assert abs(q._simple_tpot_deadline("slack", 100.) - 100.0045) < 1e-9
    assert q.online_target_reason(status, []) == "simple_tpot"

    # Worker READY counts are visible before publication and cap the projection.
    del q.ready["slack"]
    assert q.online_target_reason(status | {"progress": {"slack": 1}}, []) == "simple_tpot"
    assert q.online_target_reason(status | {"progress": {"slack": 4}}, []) is None

def test_expired_ttft_does_not_terminate_carry_but_drain_still_serves(monkeypatch):
    q = make_queue(monkeypatch)
    request = q.s.running[-1]
    request.num_output_tokens = 0
    status = {"active_req_ids": ["carry"], "ready_req_ids": []}
    for arrival, decision in ((999.905, None), (999.929, "simple_ttft"), (999.973, None)):
        request.arrival_time = arrival
        assert q.online_target_reason(status, []) == decision

    request.arrival_time = 999.905
    assert q.online_target_reason(status | {"active_req_ids": []}, []) == "draft_drained"

def test_draft_refill_can_use_physical_pages_with_an_executable_new_witness(monkeypatch):
    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    q = make_queue(monkeypatch)
    q._model_domain_pool = NS(get_num_free_blocks=lambda: 2)
    q._kv_reservation_policy = "domain_refill"
    q._kv_progress_request_id = "pin"
    q._exact_reclaim_deficit = True
    q.s.kv_cache_manager = NS(block_pool=NS(get_num_free_blocks=lambda: 1))
    q.s.requests = {
        rid: NS(request_id=rid, num_output_tokens=5, max_tokens=15, is_finished=lambda: False)
        for rid in ("pin", "peer", "candidate")
    }
    q._safe_kv_claims = lambda: [
        KVClaim("pin", 1, 1, 2, 3), KVClaim("peer", 1, 3, 2, 3),
        KVClaim("candidate", 1, 0, 2, 2),
    ]
    q.inflight = {}
    pending = q.s.requests["candidate"]
    assert not q.draft_allocation_fits_kv(pending, 1)
    assert q._draft_refill_progress_witness(pending, 1, {"peer"}, []) == "peer"
    assert q._draft_refill_progress_witness(pending, 3, {"peer"}, []) is None
    assert q._draft_refill_progress_witness(pending, 1, set(), []) is None
    assert q._kv_progress_request_id == "pin"

def test_physical_admission_has_no_future_completion_gate(monkeypatch):
    q = make_queue(monkeypatch)
    q._physical_only_admission = True
    q._model_domain_pool = NS(get_num_free_blocks=lambda: 2)
    q._kv_reservation_policy = "domain_refill"
    q.s.max_model_len = 64
    q.block_size = 16
    q.s.kv_cache_manager = NS(
        block_pool=NS(get_num_free_blocks=lambda: 1), get_block_ids=lambda rid: ([1],),
    )
    q._safe_kv_claims = Mock(side_effect=AssertionError("completion claims consulted"))
    request = q.s.running[0]
    request.num_computed_tokens = 16
    assert q.target_allocation_fits_kv(request, 16, lookahead=0)
    assert not q.target_allocation_fits_kv(request, 17, lookahead=0)
    assert q.draft_allocation_fits_kv(request, 2)
    assert not q.draft_allocation_fits_kv(request, 3)
    del q._kv_progress_request_id
    assert list(q._safe_kv_order()) == [req.request_id for req in q.s.running]
    assert q._kv_progress_request_id is None


def test_physical_prefill_pressure_preserves_resident_supply_until_slot_opens(monkeypatch):
    q = make_queue(monkeypatch)
    del q.target_refill_demand_allows
    q.window = 1
    q._physical_only_admission = True
    q._combined_prefill_reclaim = q._post_forward_reclaim = True
    q._fund_prefill_after_target_commit = Mock(return_value=True)
    q.leases = q.inflight = {}
    q.s.running = [NS(request_id=rid, max_tokens=8, num_output_tokens=7) for rid in ("r", "s", "t", "u")]
    q.ready = {req.request_id: {} for req in q.s.running}
    head = NS(status=RequestStatus.WAITING, num_computed_tokens=0, num_output_tokens=0,
              has_encoder_inputs=False, lora_request=None, num_prompt_tokens=5)
    assert q.target_refill_demand_allows()
    assert q.fund_target_prefill(head, 5, {})
    q._fund_prefill_after_target_commit.reset_mock()
    q._note_physical_refill_pressure("Target")
    assert not q.target_refill_demand_allows()
    assert not q.fund_target_prefill(head, 5, {})
    q._fund_prefill_after_target_commit.assert_not_called()
    ended = q.s.running.pop()
    q.ready.pop(ended.request_id)
    assert q.target_refill_demand_allows()
    assert q.fund_target_prefill(head, 5, {})

    # The next new request fills the released row, rather than restoring the
    # unbounded admission policy while demand and resident work still exist.
    q.s.running.append(NS(request_id="new", max_tokens=8, num_output_tokens=7))
    q.ready["new"] = {}
    assert not q.target_refill_demand_allows()
    assert not q.fund_target_prefill(head, 5, {})


def test_sustained_physical_pressure_keeps_the_closest_known_completion(monkeypatch):
    q = make_queue(monkeypatch)
    q.window = 1
    q._physical_only_admission = q._physical_refill_pressure = True
    q._safe_kv_claims = Mock(side_effect=AssertionError("future claims consulted"))
    first = NS(request_id="a", num_output_tokens=5, max_tokens=100, is_finished=lambda: False)
    second = NS(request_id="b", num_output_tokens=90, max_tokens=100, is_finished=lambda: False)
    q.s.running = [first, second]
    assert list(q._safe_kv_order()) == ["b", "a"]
    first.num_output_tokens = 99
    assert list(q._safe_kv_order()) == ["b", "a"]
    q.s.running.remove(second)
    assert list(q._safe_kv_order()) == ["a"]
    assert q._kv_progress_request_id == "a"



def test_physical_prefill_counts_live_verify_successors_as_draft_supply(monkeypatch):
    q = make_queue(monkeypatch)
    del q.target_refill_demand_allows
    q._physical_only_admission = True
    q.leases, q.inflight = {}, {}
    q.s.running = [NS(request_id=rid, num_output_tokens=4, max_tokens=8)
                   for rid in ("ready_a", "ready_b", "ready_c", "fresh")]
    q.ready = {req.request_id: {} for req in q.s.running[:3]}
    assert not q.target_refill_demand_allows()
    q.s.running[0].num_output_tokens = 7
    assert q.target_refill_demand_allows()
    q.ready.pop("ready_b")
    q.inflight["ready_b"] = {}
    q.s.running[0].num_output_tokens = 4
    assert not q.target_refill_demand_allows()
