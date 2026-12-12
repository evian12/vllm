from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue, ReuseDraftSession
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


@pytest.mark.parametrize("prefix,held,limit",[(25,2,8),(26,2,7),(32,2,1),(33,2,0)])
def test_existing_page_uses_last_position_without_materializing_last_candidate(prefix,held,limit):
    q=ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size=16
    assert q._draft_cap_on_retained_pages(prefix,held,8)==limit


@pytest.mark.parametrize('published,ack_step,pages,cap,expected', [
    (True, 0, 2, 8, 'finish'), (False, 7, 2, 8, 'finish'),
    (False, 6, 2, 8, None), (True, 0, 1, 8, None), (True, 0, 2, 6, None),
])
def test_ready_witness_lends_slot_only_for_a_backed_hard_stop(published, ack_step, pages, cap, expected):
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size, q.window, q._p3_steps = 16, 2, 7
    q._exact_reclaim_deficit = q._same_window_ready_funding = True
    q._window_ready_trims = {}
    q._window_ready_counts = 2, ack_step, {'pin': 4}
    q.ready = {'pin': {}} if published else {}
    q.contexts = {'finish': {'cap': cap}, 'pin': {'context': {'context_tokens': 18}}}
    q._demand_draft_progress = 2, {'finish': 7}
    q.leases = {'finish': [object()] * pages, 'pin': [object()]}
    q.s = NS(max_num_running_reqs=4, requests={'finish': NS(num_tokens=10)})
    assert q._next_ready_peer_for_pinned_slot('pin', {'first', 'second', 'finish'}) == expected


@pytest.mark.parametrize("can_allocate,can_reclaim,new,expect_donor", [
    (True,False,19,False),(False,True,19,True),(False,False,None,True)])
def test_boundary_grows_only_at_next_real_input_or_stops(can_allocate,can_reclaim,new,expect_donor):
    q=ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size,q.max_k,q.window=16,8,2
    q._demand_draft_progress=(2,{"waiting":7,"local":6})
    q.leases={rid:[NS(block_id=page)] for rid,page in [("local",4),("waiting",3)]}
    q.s=NS(requests={rid:NS(num_tokens=10) for rid in q.leases})
    q._model_domain_pool=NS(get_num_free_blocks=lambda:1,get_new_blocks=Mock(return_value=[NS(block_id=19)]))
    q.history_pages=set()
    q.draft_allocation_fits_kv=Mock(return_value=can_allocate)
    q._fund_blocked_resident_draft=Mock(return_value=can_reclaim)
    assert q._prepare_next_draft_pages() == [("waiting",16,[3],new)]
    assert q._fund_blocked_resident_draft.called==expect_donor
    assert len(q.leases["local"])==1
    assert q.draft_pool.get_new_blocks.call_count==int(new is not None)


@pytest.mark.parametrize("new", [19,None])
def test_worker_retains_sampled_ids_at_page_boundary(new):
    session=ReuseDraftSession.__new__(ReuseDraftSession)
    session.window,session.steps_completed,session.block_size=2,7,16
    member=dict(blocks=[3],draft_on_demand=True,ready=False,progress=7,next_position=16,
                tokens=list(range(7)),fingerprint="fp",cap=8)
    session.members={"r":member}
    session.cached={"other":dict(blocks=[8])}
    session.suspended={};session.active=["r"]
    plan=dict(window=2,step=7,rows=[("r",16,[3],new)])
    with pytest.raises(RuntimeError,match="Invalid next-input"):
        session._apply_draft_page_plan(dict(plan,rows=[("r",16,[3],8)]))
    assert member["blocks"]==[3] and not member["ready"]
    assert session._apply_draft_page_plan(plan)==(["r"] if new is None else [])
    assert member["tokens"]==list(range(7))
    assert member["ready"]==(new is None)
    assert member["blocks"]==([3,19] if new is not None else [3])


def test_materialized_tail_is_available_only_with_enough_one_forward_room():
    q=ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size=16
    q.s=NS(max_num_scheduled_tokens=40,max_num_running_reqs=4)
    q._packed_ready_recovery=True
    # Full accept grows prefix 44->53. Retaining one page leaves 37 inputs.
    assert q._packed_ready_keep_floor(44,8,3,False)==1
    # One extra input cannot be recovered in the same four-row forward.
    assert q._packed_ready_keep_floor(45,8,4,False)==2
    assert q._packed_ready_keep_floor(45,8,4,True)==0


@pytest.mark.parametrize("has_peer,bad_ack", [(True, False), (False, False), (True, True)])
def test_same_window_ready_funds_an_existing_forward_only_after_ack(
        monkeypatch, has_peer, bad_ack):
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.block_size, queue.max_k, queue.window, queue._p3_steps = 16, 8, 2, 7
    queue._kv_reservation_policy = "domain_refill"
    queue._uses_mixed_prefill = True
    queue._kv_progress_request_id = "peer"
    queue._same_window_ready_funding = queue._packed_ready_recovery = True
    queue._window_ready_trims, queue._verify_cache_debt = {}, {}
    queue._model_domain_pool = DraftDomainBlockPool(14, False, 16)
    pool = queue.draft_pool
    queue.leases = {"receiver": pool.get_new_blocks(1), "peer": pool.get_new_blocks(1),
                    "donor": pool.get_new_blocks(3)}
    queue.cached_leases, queue.ready, queue.inflight, queue.audit_leases = {}, {}, {}, {}
    queue.contexts = {"donor": {"context": {"context_tokens": 26, "fingerprint": "fp"}}}
    queue.history_pages = set()
    queue._window_ready_counts = (2, 7, {"donor": 8})
    queue._demand_draft_progress = (2, {"receiver": 7, **({"peer": 6} if has_peer else {})})

    def request(rid, length):
        return NS(request_id=rid, num_tokens=length, num_computed_tokens=length - 1,
                  num_output_tokens=1, max_tokens=15, is_finished=lambda: False)

    queue.s = NS(requests={"receiver": request("receiver", 10), "peer": request("peer", 10),
                           "donor": request("donor", 26)},
                 num_lookahead_tokens=8, max_model_len=256, max_num_running_reqs=4,
                 max_num_scheduled_tokens=40,
                 kv_cache_manager=NS(block_pool=NS(get_num_free_blocks=lambda: 30)))
    queue._safe_kv_claims = lambda: [
        KVClaim(rid, target, len(queue.leases[rid]), 5, draft_max)
        for rid, target, draft_max in (("receiver", 1, 2), ("donor", 3, 3), ("peer", 1, 1))]
    session = ReuseDraftSession.__new__(ReuseDraftSession)
    session.window, session.steps_completed, session.block_size = 2, 7, 16
    session.cached, session.suspended, session.p = {}, {}, NS(device="test")
    session.active = list(queue._demand_draft_progress[1])
    prefix, tokens = list(range(26)), list(range(26, 34))
    blocks = [block.block_id for block in queue.leases["donor"]]
    session.members = {"donor": dict(ready=True, fingerprint="fp", blocks=blocks,
                                    prefix=prefix, tokens=tokens, kv_inputs=prefix + tokens[:-1])}
    synchronizes = Mock()
    monkeypatch.setattr("torch.cuda.synchronize", synchronizes)

    def trim(operation, payload):
        assert operation == "trim_ready_pages"
        assert pool.get_num_free_blocks() == 8
        ack = session.trim_ready_pages(**payload)
        return ack | {"released": [999]} if bad_ack else ack

    queue.rpc = Mock(side_effect=trim)
    if bad_ack:
        with pytest.raises(RuntimeError, match="acknowledgement mismatch"):
            queue._prepare_next_draft_pages()
        assert pool.get_num_free_blocks() == 8
        assert len(queue.leases["donor"]) == 3
        assert not queue._window_ready_trims
        return

    row, = queue._prepare_next_draft_pages()
    assert row[:3] == ("receiver", 16, [queue.leases["receiver"][0].block_id])
    assert pool.get_num_free_blocks() == 8
    if not has_peer:
        assert row[-1] is None
        queue.rpc.assert_not_called()
        return
    assert row[-1] == queue.leases["receiver"][-1].block_id
    assert session.members["donor"]["blocks"] == blocks[:2]
    assert len(queue.leases["donor"]) == 2 and session.members["donor"]["tokens"] == tokens
    synchronizes.assert_called_once_with("test")
    record = {"req_id": "donor", "tokens": tokens, "fingerprint": "fp", "context_tokens": 26}
    with pytest.raises(RuntimeError, match="changed acknowledged"):
        queue._publish_window_ready_trims({"records": [record | {"tokens": tokens[:-1]}]})
    queue._publish_window_ready_trims({"records": [record]})
    assert record["kv_valid_upto"] == 32 and record["packed_ready_recovery"]


def test_live_donor_must_be_ready_in_current_worker_step(monkeypatch):
    session = ReuseDraftSession.__new__(ReuseDraftSession)
    session.window, session.steps_completed = 2, 7
    session.active, session.cached, session.suspended = ["r"], {}, {}
    sync = Mock()
    monkeypatch.setattr("torch.cuda.synchronize", sync)
    for step in (6, 7):
        with pytest.raises(RuntimeError, match="Stale or active"):
            session.trim_ready_pages("r", "fp", None, [3], 0,
                                     window=2, step=step, candidate_count=2)
    sync.assert_not_called()


@pytest.mark.parametrize("has_peer,target_fits,bad_ack", [
    (True, True, False), (True, True, True), (True, False, False), (False, True, False)])
def test_temporary_page_is_returned_before_another_operation(has_peer, target_fits, bad_ack):
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue._model_domain_pool = DraftDomainBlockPool(11, False, 16)
    queue._kv_reservation_policy = "domain_refill"
    pool = queue.draft_pool
    receiver, peer = pool.get_new_blocks(2)
    queue.leases = {"receiver": [receiver], "peer": [peer]}
    queue.block_size, queue.max_k, queue.window, queue._p3_steps = 16, 8, 3, 3
    queue._demand_draft_progress = (3, {"receiver": 3, **({"peer": 3} if has_peer else {})})
    queue._verify_cache_debt = {"receiver": 1}
    context = {"context_tokens": 14, "fingerprint": "fp"}
    queue.contexts = {"receiver": {"context": context}}
    queue._window_ready_trims, queue.history_pages = {}, set()
    request = NS(num_tokens=14, max_tokens=32, num_output_tokens=4, num_computed_tokens=12)
    queue.s = NS(requests={"receiver": request, "peer": NS(num_tokens=10)}, max_model_len=128,
                 max_num_running_reqs=4, max_num_scheduled_tokens=24)
    queue.draft_allocation_fits_kv = Mock(return_value=False)
    queue._fund_blocked_resident_draft = Mock(return_value=False)
    queue.target_allocation_fits_kv = Mock(return_value=target_fits)
    temporary = {}
    row, = queue._prepare_next_draft_pages(temporary)
    if not (has_peer and target_fits):
        assert row == ("receiver", 16, [receiver.block_id], None)
        assert not temporary and pool.get_num_free_blocks() == 8
        return
    queue.target_allocation_fits_kv.assert_called_once_with(request, 6, lookahead=0)
    assert temporary == {"request": "receiver", "page": row[-1], "kv_valid_upto": 16, "count": 4}
    assert pool.get_num_free_blocks() == 7
    tokens = [17, 18, 19, 20]
    status = {"window": 3, "steps_completed": 4, "ready_req_ids": ["receiver"],
              "active_req_ids": ["peer"], "progress": {"receiver": 4},
              "temporary_draft_ack": {"request": "receiver", "page": row[-1],
                                      "kv_valid_upto": 16, "fingerprint": "fp", "tokens": tokens}}
    if bad_ack:
        status["temporary_draft_ack"]["page"] += 1
        with pytest.raises(RuntimeError, match="ownership acknowledgement"):
            queue._settle_temporary_draft_page(temporary, status)
        assert pool.get_num_free_blocks() == 7 and len(queue.leases["receiver"]) == 2
        return
    queue._settle_temporary_draft_page(temporary, status)
    assert pool.get_num_free_blocks() == 8 and queue.leases["receiver"] == [receiver]
    record = {"req_id": "receiver", **context, "tokens": tokens}
    queue._publish_window_ready_trims({"records": [record]})
    assert record["kv_valid_upto"] == 16 and record["packed_ready_recovery"]


def test_worker_temporary_page_writes_once_and_becomes_ready(monkeypatch):
    session = ReuseDraftSession.__new__(ReuseDraftSession)
    session.window, session.steps_completed, session.block_size = 3, 3, 16
    session.p = NS(device=torch.device("cpu"))
    session.horizon, session.capacity = None, 4
    session.initialized, session.done = True, False
    session.policy, session._draft_stage_pending = "manual", None
    session.cached, session.suspended, session.pending_prefill = {}, {}, []
    session.active = ["receiver", "peer"]
    session.members = {}
    for rid, length, page in (("receiver", 14, 3), ("peer", 10, 4)):
        prefix, tokens = list(range(length)), [17, 18, 19]
        session.members[rid] = dict(
            req_id=rid, context_tokens=length, prefix=prefix, cap=8, source="target_first",
            fingerprint="fp", blocks=[page], draft_on_demand=True, ready=False, progress=3,
            next_position=length + 2, next_token=19, tokens=tokens,
            kv_inputs=prefix + tokens[:-1])
    monkeypatch.setattr("torch.cuda.current_stream", Mock(return_value=Mock()))
    session._metadata = Mock(return_value=NS())
    session._forward = Mock(return_value=torch.tensor([[0., 1.], [1., 0.]]))
    plan = dict(window=3, step=3, rows=[("receiver", 16, [3], 5)], temporary="receiver")
    session.pending_prefill = [object()]
    with pytest.raises(RuntimeError, match="requires another backed Decode row"):
        session.step(draft_page_plan=plan)
    assert session.members["receiver"]["blocks"] == [3]
    session.pending_prefill = []
    status = session.step(draft_page_plan=plan)
    assert status["ready_req_ids"] == status["newly_completed_req_ids"] == ["receiver"]
    assert status["active_req_ids"] == ["peer"] and status["page_limited_ready"] == ["receiver"]
    assert status["temporary_draft_ack"] == {
        "request": "receiver", "page": 5, "kv_valid_upto": 16, "fingerprint": "fp",
        "tokens": [17, 18, 19, 1]}
    assert session.members["receiver"]["blocks"] == [3]
    assert session._forward.call_count == 1


def test_physical_draft_deficit_prioritizes_short_receiver_without_moving_backed_work():
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._exact_reclaim_deficit = True
    q._model_domain_pool = NS(get_num_free_blocks=Mock(return_value=0))
    q.block_size = 16
    q.ready, q.leases, q.inflight = {"donor": {}}, {}, {}
    q.commits = dict.fromkeys(("pin", "long", "short", "backed", "two_pages"))
    q.cached_leases = dict.fromkeys(q.commits, [object()])

    def row(rid, length, remaining):
        return NS(request_id=rid, num_tokens=length, num_computed_tokens=length-1,
                  max_tokens=2048, num_output_tokens=2048-remaining,
                  status=RequestStatus.RUNNING, is_finished=lambda: False, spec_token_ids=[])

    requests = [row("pin", 18, 1900), row("long", 18, 1783), row("backed", 16, 20),
                row("short", 17, 35), row("two_pages", 33, 10)]
    new = q._order_draft_reclaim_receivers(requests, "pin")
    assert [request.request_id for request in new] == ["pin", "short", "backed", "long", "two_pages"]
    q._model_domain_pool.get_num_free_blocks.return_value = 1
    assert q._order_draft_reclaim_receivers(requests, "pin") is requests


def test_prefill_can_pack_only_with_current_materialized_decode_inputs():
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size, q.window = 16, 5
    q.carry = {"live": {"progress": 1}, "partial": {"progress": 1, "prefill_cursor": 8}}
    q.leases = {"live": [object()], "partial": [object()], "new_ready": [object()]}
    q.s = NS(requests={rid: NS(num_tokens=15) for rid in q.leases})
    q._demand_draft_progress = 4, {"new_ready": 2}

    def backed():
        return [rid for rid, _, position, pages in q._draft_decode_page_positions()
                if position < len(pages) * q.block_size]

    assert backed() == ["live"]
    q._demand_draft_progress = 5, {"new_ready": 2}
    assert backed() == []
    q._demand_draft_progress = 5, {"new_ready": 1}
    assert backed() == ["new_ready"]


@pytest.mark.parametrize("case, expected", [
    ("backed", True), ("draft_page_short", False), ("long_recovery", False),
    ("pin_target_page_short", False), ("borrower_target_page_short", False),
    ("borrower_target_rebuild", False), ("pin_target_rebuild", False),
    ("short_token_budget", False),
])
def test_last_draft_row_returns_after_one_owned_page_forward(case, expected):
    from types import SimpleNamespace as NS

    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size = 16
    borrower = NS(request_id="borrower",
                  num_computed_tokens=15 if case == "borrower_target_page_short" else 14)
    pin = NS(request_id="pin",
             num_computed_tokens=14 if case == "pin_target_page_short" else 13)
    q.s = NS(requests={"pin": pin}, max_model_len=256,
             max_num_scheduled_tokens=4 if case == "short_token_budget" else 64)
    q._safe_kv_claims = lambda: [KVClaim(rid, 1, 1, 4, 3) for rid in ("pin", "borrower")]
    q.ready = {"pin": {"tokens": [4, 5]}}
    q._verify_cache_debt = ({"borrower": 1} if case == "borrower_target_rebuild"
                            else {"pin": 1} if case == "pin_target_rebuild" else {})
    q._draft_decode_page_positions = lambda: [
        ("peer", 1, 16 if case == "draft_page_short" else 15, [object()])
    ]
    prefill = 3 if case == "long_recovery" else 2
    assert q._can_finish_on_ready_witness_slot(borrower, "pin", prefill) is expected


@pytest.mark.parametrize("step, owner_exists, trimmed, accepted", [
    (3, True, False, True), (2, True, False, False), (3, False, False, False),
    (3, True, True, False),
])
def test_current_ready_offer_requires_the_latest_worker_ack_and_pages(
    step, owner_exists, trimmed, accepted,
):
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.window, q._p3_steps = 2, 3
    q._window_ready_counts = 2, step, {"pin": 4}
    q.contexts = {"pin": {"context": {"context_tokens": 17, "fingerprint": "confirmed"}}}
    q.leases = {"pin": [object()]} if owner_exists else {}
    q._window_ready_trims = {"pin": {}} if trimmed else {}
    offers = q._window_ready_offers()
    assert bool(offers) is accepted
    if accepted:
        assert offers["pin"] == {"context_tokens": 17, "fingerprint": "confirmed", "candidate_count": 4}
