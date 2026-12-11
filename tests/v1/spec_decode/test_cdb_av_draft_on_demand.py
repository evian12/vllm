from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue, ReuseDraftSession
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


@pytest.mark.parametrize("prefix,held,limit",[(25,2,8),(26,2,7),(32,2,1),(33,2,0)])
def test_existing_page_uses_last_position_without_materializing_last_candidate(prefix,held,limit):
    q=ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size=16
    assert q._draft_cap_on_retained_pages(prefix,held,8)==limit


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
