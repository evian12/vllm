from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from vllm.v1.spec_decode.cdb_av_persistent import trim_target_suffix_for_prefill


def test_materialized_target_trim_is_acknowledged_and_idempotent(monkeypatch):
    monkeypatch.setattr(torch.cuda,"synchronize",Mock())
    worker=NS(requests={"d":NS(block_ids=([1,2,3],))},input_batch=NS(req_id_to_index={}))
    payload=dict(request="d", serial=1, pages=[1,2,3], keep=1)
    ack=trim_target_suffix_for_prefill(worker,payload)
    assert ack==dict(serial=1,request="d",released=[2,3])
    assert worker.requests["d"].block_ids==([1],)
    assert trim_target_suffix_for_prefill(worker,payload)==ack


@pytest.mark.parametrize("left,free,passed",[(1,3,True),(2,3,False),(1,4,False)])
def test_target_trim_for_real_prefill_deficit_with_ending_verify(left,free,passed):
    q=ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._combined_prefill_reclaim=True;q.block_size=16;q.max_k=8
    head=NS(request_id="new",status=RequestStatus.WAITING,num_prompt_tokens=64,num_computed_tokens=0,
            num_output_tokens=0,has_encoder_inputs=False,lora_request=None)
    donor=NS(request_id="donor",status=RequestStatus.RUNNING,num_computed_tokens=35,num_tokens=36,
             has_encoder_inputs=False,lora_request=None,num_output_placeholders=0,is_finished=lambda:False)
    pin=NS(request_id="done",max_tokens=100,num_output_tokens=100-left)
    q.ready={"donor":{"tokens":[1,2,3]},"done":{"tokens":[4]}}
    q.leases={};q.inflight={};q._kv_progress_request_id="done"
    owned=[NS(block_id=i,is_null=False,ref_cnt=1) for i in (11,12,13)]
    pool=NS(get_num_free_blocks=lambda:free,free_blocks=Mock())
    dpool=NS(get_num_free_blocks=lambda:16)
    q._model_domain_pool=dpool
    q.s=NS(max_model_len=256,max_num_scheduled_tokens=128,max_num_running_reqs=4,
           requests={"done":pin,"donor":donor},
           kv_cache_manager=NS(block_pool=pool,coordinator=NS(get_blocks=lambda rid:(owned,))))
    q._safe_kv_claims=lambda req:[KVClaim("done",12,10,14,12),KVClaim("donor",3,2,6,6),KVClaim("new",0,0,7,7)]
    q.rpc=Mock(return_value={"serial":1,"request":"donor","released":[13]})
    assert q.fund_target_prefill(head,64,{"done":[4]})==passed
    assert q.rpc.called==passed
    assert donor.num_computed_tokens==(32 if passed else 35)
    assert len(owned)==(2 if passed else 3)
    assert q.ready["donor"]["tokens"]==[1,2,3]
    if passed:
        assert q.ready["donor"]["target_rebuild"]==3
        assert pool.free_blocks.call_args.args[0][0].block_id==13


@pytest.mark.parametrize("release_before_decision, reclaims", [(0, True), (1, False)])
def test_post_forward_prefill_uses_actual_balances_and_no_unfinished_terminal_credit(
    release_before_decision, reclaims,
):
    pool = BlockPool(48, False, 16)
    owned = pool.get_new_blocks(12)
    filler = pool.get_new_blocks(pool.get_num_free_blocks() - 3)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._combined_prefill_reclaim = True
    q._post_forward_reclaim = True
    q.block_size, q.max_k, q._kv_progress_request_id = 16, 8, "pin"
    q.leases, q.inflight, q._target_page_wait = {}, {}, {}
    head = NS(request_id="head", status=RequestStatus.WAITING, num_prompt_tokens=64,
              num_output_tokens=0, num_computed_tokens=0, has_encoder_inputs=False,
              lora_request=None)
    donor = NS(status=RequestStatus.RUNNING, num_tokens=160, num_computed_tokens=159,
               num_output_placeholders=0, has_encoder_inputs=False, lora_request=None,
               is_finished=lambda:False)
    q.ready = {"donor": {"tokens":[1,2,3]}}
    q._model_domain_pool = NS(get_num_free_blocks=lambda:16)
    q.s = NS(max_model_len=256, max_num_scheduled_tokens=128, max_num_running_reqs=4,
             requests={"donor":donor}, kv_cache_manager=NS(block_pool=pool,
             coordinator=NS(get_blocks=lambda rid:(owned,))))
    q._safe_kv_claims = lambda _: [
        KVClaim("pin",12,1,12,1), KVClaim("donor",len(owned),1,16,6),
        KVClaim("head",0,0,8,8),
    ]
    q.rpc = Mock(side_effect=lambda _, p: dict(
        serial=p["serial"], request=p["request"], released=p["pages"][p["keep"]:]))
    assert not q.fund_target_prefill(head, 64, {"pin":[1]})
    assert not q.rpc.called
    free = pool.get_num_free_blocks()
    if release_before_decision:
        pool.free_blocks(filler[:release_before_decision])
    q.note_target_pages_available(free)
    assert q.fund_target_prefill(head, 64, {}) == reclaims
    if reclaims:
        assert q.rpc.call_count == 1 and len(owned) == 3
        assert pool.get_num_free_blocks() == 12
        assert donor.num_computed_tokens == 48
        assert q.ready["donor"]["target_rebuild"] == 111
    else:
        assert not q.rpc.called


@pytest.mark.parametrize("decline_second", [False, True])
def test_joint_prefill_combines_tails_and_keeps_acknowledged_ownership(decline_second):
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size = 16
    pool = BlockPool(44, False, 16)
    holds = {name: pool.get_new_blocks(6) for name in ("a", "b")}
    pool.get_new_blocks(pool.get_num_free_blocks() - 3)
    computed = {"a": 79, "b": 47}
    original = {rid: [b.block_id for b in blocks] for rid, blocks in holds.items()}
    q.ready = {rid: {"tokens": [1, 2, 3]} for rid in holds}
    q.s = NS(max_num_running_reqs=4, requests={rid: NS(num_computed_tokens=n)
                                              for rid, n in computed.items()},
             kv_cache_manager=NS(block_pool=pool,
                                 coordinator=NS(get_blocks=lambda rid: (holds[rid],))))
    acks = []

    def rpc(operation, payload):
        if decline_second and acks:
            return {"declined": True, "serial": payload["serial"]}
        released = payload["pages"][payload["keep"]:]
        acks.append((payload["request"], released))
        return {"serial": payload["serial"], "request": payload["request"], "released": released}

    q.rpc = rpc
    claims = {"head": KVClaim("head", 4, 5, 8, 8), "pin": KVClaim("pin", 12, 1, 12, 1)}
    claims.update({rid: KVClaim(rid, 6, 1, 9, 6) for rid in holds})
    offers = [(rid, computed[rid], owned, 5) for rid, owned in holds.items()]
    success = q._fund_prefill_from_ready_tails("head", offers, claims, "pin", 3, 11, 4, 1)
    assert success is not decline_second
    assert len(acks) == (1 if decline_second else 2)
    assert pool.get_num_free_blocks() == 3 + sum(len(pages) for _, pages in acks)
    if success:
        assert pool.get_num_free_blocks() == 12
    for rid, pages in acks:
        assert pages == original[rid][len(holds[rid]):]
        assert q.ready[rid]["target_rebuild"] == computed[rid] - min(computed[rid], len(holds[rid]) * 16)


@pytest.mark.parametrize("ending_in_batch, expected", [(False, True), (True, False)])
def test_exact_profile_prefill_reclaims_one_page_only_after_settlement(ending_in_batch, expected):
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._exact_reclaim_deficit = q._combined_prefill_reclaim = q._post_forward_reclaim = True
    q.block_size, q.max_k, q._kv_progress_request_id = 16, 8, "pin"
    q.leases, q.inflight, q._target_page_wait = {}, {}, {}
    q.ready = {"donor": {"tokens": [1, 2, 3]}}
    pool = BlockPool(48, False, 16)
    owned = pool.get_new_blocks(3)
    pin_owned = pool.get_new_blocks(12)
    pool.get_new_blocks(pool.get_num_free_blocks() - 3)
    pin = NS(request_id="pin", max_tokens=100, num_output_tokens=99)
    donor = NS(status=RequestStatus.RUNNING, num_tokens=36, num_computed_tokens=35,
               num_output_placeholders=0, has_encoder_inputs=False, lora_request=None,
               is_finished=lambda: False)
    head = NS(request_id="head", status=RequestStatus.WAITING, num_prompt_tokens=64,
              num_output_tokens=0, num_computed_tokens=0, has_encoder_inputs=False, lora_request=None)
    holders = {"pin": pin_owned, "donor": owned}
    q._model_domain_pool = NS(get_num_free_blocks=lambda: 16)
    q.s = NS(max_model_len=256, max_num_scheduled_tokens=128, max_num_running_reqs=4,
             requests={"donor": donor, "pin": pin}, kv_cache_manager=NS(
                 block_pool=pool, coordinator=NS(get_blocks=lambda rid: (holders[rid],)),
                 get_block_ids=lambda rid: ([p.block_id for p in holders[rid]],)))
    q._safe_kv_claims = lambda _: [
        KVClaim("pin", 12, 1, 12, 1), KVClaim("donor", len(owned), 1, 6, 6),
        KVClaim("head", 0, 0, 8, 8)]
    q.rpc = Mock(side_effect=lambda _, p: dict(
        serial=p["serial"], request=p["request"], released=p["pages"][p["keep"]:]))
    verify = {"pin": [1]} if ending_in_batch else {}
    assert not q.fund_target_prefill(head, 64, verify)
    q.note_target_pages_available(3)
    assert q.fund_target_prefill(head, 64, verify) is expected
    assert q.rpc.call_count == int(expected)
    assert len(owned) == 3 - int(expected)
    assert pool.get_num_free_blocks() == 3 + int(expected)
    if expected:
        assert q.ready["donor"]["target_rebuild"] == 3


@pytest.mark.parametrize("free, ready, next_write, reason", [
    (3, [], 5, None),
    (4, [], 5, "prefill_wait"),
    (3, ["verify"], 5, "prefill_wait"),
    (3, [], 16, "prefill_wait"),
])
def test_only_unfunded_prefill_yields_to_draft_that_has_a_page(
    monkeypatch, free, ready, next_write, reason,
):
    from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue

    monkeypatch.setattr(PersistentDraftQueue, "online_target_reason", lambda *_: "prefill_wait")
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue._exact_reclaim_deficit = True
    queue.window, queue.block_size = 1, 16
    draft = NS(num_tokens=next_write, num_output_tokens=1)
    head = NS(status=RequestStatus.WAITING, num_computed_tokens=0, num_output_tokens=0,
              has_encoder_inputs=False, lora_request=None, num_prompt_tokens=64)
    queue.leases, queue.ready = {"draft": [object()]}, {}
    queue.s = NS(
        waiting=NS(peek_request=lambda: head), running=[draft], requests={"draft": draft},
        max_num_scheduled_tokens=128, scheduler_config=NS(long_prefill_token_threshold=0),
        kv_cache_manager=NS(block_pool=NS(get_num_free_blocks=lambda: free)))
    status = {"active_req_ids": ["draft"], "ready_req_ids": ready,
              "progress": {"draft": 1}}
    assert queue.online_target_reason(status, []) == reason
