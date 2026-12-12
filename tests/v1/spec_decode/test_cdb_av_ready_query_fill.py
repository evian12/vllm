from time import monotonic
from types import SimpleNamespace as NS
import pytest
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_draft_deadline import DraftDeadline
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

@pytest.mark.parametrize("held,dfree,budget,maximum,success", [(2,14,2,7,True),(1,14,2,7,False),
                                                       (2,13,2,7,False),(2,14,1,7,False),(2,14,2,2,False)])
def test_preserve_query_and_successor(held,dfree,budget,maximum,success):
    queue=ReuseDraftQueue.__new__(ReuseDraftQueue)
    req=NS(request_id="r",status=RequestStatus.RUNNING,is_finished=lambda:False,
           num_output_placeholders=0,has_encoder_inputs=False,lora_request=None,
           spec_token_ids=[7],num_computed_tokens=30,num_tokens=31)
    claimed=[KVClaim("pin",2,2,7,7),KVClaim("r",held,2,7,maximum)]
    calls=[]
    def allocate(req,count,num_lookahead_tokens):
        calls.append((req.request_id,count,num_lookahead_tokens))
        return object()
    manager=NS(block_pool=NS(get_num_free_blocks=lambda:16),allocate_slots=allocate)
    queue.s=NS(max_num_running_reqs=4,max_model_len=256,kv_cache_manager=manager)
    queue._model_domain_pool=NS(get_num_free_blocks=lambda:dfree)
    queue._safe_kv_claims=lambda:claimed
    queue._kv_progress_request_id="pin"
    queue.ready={"r":{"tokens":[7]}}
    queue.leases,queue.inflight={},{}
    queue.block_size,queue.max_k=16,8
    queue._target_selected_ready={"pin"}
    assert (queue.try_ready_query_fill([(req,2)],budget) is not None)==success
    assert calls==([("r",2,0)] if success else [])
    assert queue._target_selected_ready==({"pin","r"} if success else {"pin"})
    assert req.spec_token_ids==[7]


@pytest.mark.parametrize("draft_free, age, expected", [
    (13, .030, True),
    (13, .020, False),
    (12, .030, False),
    (13, None, False),
])
def test_owned_urgent_verify_waits_for_real_draft_growth(draft_free, age, expected):
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._owned_verify_defer_draft_s = .025
    q._draft_deadline = DraftDeadline("shadow", .025)
    if age is not None:
        q._draft_deadline.observe_commit("peer", monotonic() - age, 1, 2)
    request = NS(request_id="peer", status=RequestStatus.RUNNING, is_finished=lambda: False,
                 num_output_placeholders=0, has_encoder_inputs=False, lora_request=None,
                 spec_token_ids=[7], num_computed_tokens=30, num_tokens=31)
    claims = [KVClaim("pin", 2, 2, 7, 7), KVClaim("peer", 2, 2, 7, 7)]
    calls = []

    def allocate(req, count, num_lookahead_tokens):
        calls.append((req.request_id, count, num_lookahead_tokens))
        return object()

    manager = NS(block_pool=NS(get_num_free_blocks=lambda: 16), allocate_slots=allocate)
    q.s = NS(max_num_running_reqs=4, max_model_len=256, kv_cache_manager=manager)
    q._model_domain_pool = NS(get_num_free_blocks=lambda: draft_free)
    q._safe_kv_claims = lambda: claims
    q._kv_progress_request_id = "pin"
    q.ready = {"peer": {"tokens": [7]}}
    q.leases, q.inflight = {}, {}
    q.block_size, q.max_k = 16, 8
    q._target_selected_ready = {"pin"}

    extra = q.try_ready_query_fill([(request, 2)], 2)
    assert (extra is not None) is expected
    assert q._kv_progress_request_id == "pin"
    assert q.draft_pool.get_num_free_blocks() == draft_free
    assert calls == ([("peer", 2, 0)] if expected else [])
