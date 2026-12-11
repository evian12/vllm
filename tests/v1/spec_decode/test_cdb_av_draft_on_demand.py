from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue, ReuseDraftSession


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
