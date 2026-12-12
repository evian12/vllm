from types import SimpleNamespace as NS
import pytest
from vllm.v1.request import RequestStatus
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
    assert bool(queue.fill_ready_queries([(req,2)],budget))==success
    assert calls==([("r",2,0)] if success else [])
    assert queue._target_selected_ready==({"pin","r"} if success else {"pin"})
    assert req.spec_token_ids==[7]


@pytest.mark.parametrize("draft_free, token_room, row_room, expected", [
    (15, 4, 2, ["first", "second"]),
    (14, 4, 2, ["first"]),
    (15, 3, 2, ["first"]),
    (15, 4, 1, ["first"]),
])
def test_fill_spare_rows_with_one_joint_successor_budget(
    draft_free, token_room, row_room, expected,
):
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    requests = [
        NS(request_id=rid, status=RequestStatus.RUNNING, is_finished=lambda: False,
           num_output_placeholders=0, has_encoder_inputs=False, lora_request=None,
           spec_token_ids=[7], num_computed_tokens=30, num_tokens=31)
        for rid in ("first", "second")
    ]
    calls = []

    def allocate(request, count, num_lookahead_tokens):
        calls.append((request.request_id, count, num_lookahead_tokens))
        return object()

    manager = NS(block_pool=NS(get_num_free_blocks=lambda: 30), allocate_slots=allocate)
    queue.s = NS(max_num_running_reqs=4, max_model_len=256, kv_cache_manager=manager)
    queue._model_domain_pool = NS(get_num_free_blocks=lambda: draft_free)
    queue._safe_kv_claims = lambda: [
        KVClaim(rid, 2, 2, 7, 7) for rid in ("pin", "first", "second")
    ]
    queue._kv_progress_request_id = "pin"
    queue.ready = {request.request_id: {"tokens": [7]} for request in requests}
    queue.leases, queue.inflight = {}, {}
    queue.block_size, queue.max_k = 16, 8
    queue._target_selected_ready = {"pin"}

    rows = queue.fill_ready_queries(
        [(request, 2) for request in requests], token_room, row_room)
    assert [request.request_id for request, _, _ in rows] == expected
    assert calls == [(rid, 2, 0) for rid in expected]
    assert queue._target_selected_ready == {"pin", *expected}


def actual_local_fill_schedule(model, wide):
    from transformers import OPTConfig
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool

    OPTConfig(max_position_embeddings=256).save_pretrained(model)
    scheduler = create_scheduler(
        model=str(model), max_num_seqs=4, max_num_batched_tokens=128,
        max_model_len=256, num_blocks=22, skip_tokenizer_init=True,
        num_speculative_tokens=8)
    scheduler.num_lookahead_tokens = 8
    request_ids = ["pin", "first", "second"]
    requests = [
        create_requests(1, num_tokens=30, max_tokens=max_tokens, req_ids=[rid])[0]
        for rid, max_tokens in zip(request_ids, (2, 24, 24))
    ]
    for request in requests:
        scheduler.add_request(request)
    assert scheduler.schedule().num_scheduled_tokens == dict.fromkeys(request_ids, 30)
    for request in requests:
        request.append_output_token_ids(42)
        request.spec_token_ids = [43]

    target_pool = scheduler.kv_cache_manager.block_pool
    target_pool.get_new_blocks(target_pool.get_num_free_blocks() - 9)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue._kv_reservation_policy = "domain_refill"
    queue.ready_query_fill = True
    queue.ready_query_wide_fill = wide
    queue.s = scheduler
    queue.block_size, queue.max_k, queue.window = 16, 8, 1
    queue._model_domain_pool = DraftDomainBlockPool(40, False, 16)
    queue._kv_progress_request_id = "pin"
    queue.ready = {rid: {"tokens": [43]} for rid in request_ids}
    queue.inflight, queue.leases, queue.draft_wait, queue.cached_leases = {}, {}, {}, {}
    queue.refresh_draft_wait = lambda: None
    scheduler._cdb_p2 = queue

    batch = scheduler.schedule()
    assert not batch.preempted_req_ids
    assert target_pool.get_num_free_blocks() == 8
    assert queue.draft_pool.get_num_free_blocks() == 39
    assert list(batch.scheduled_spec_decode_tokens) == request_ids[:3 if wide else 2]
    assert batch.num_scheduled_tokens == {
        rid: 2 for rid in batch.scheduled_spec_decode_tokens
    }
    assert batch.scheduled_spec_decode_tokens == {
        rid: [43] for rid in batch.num_scheduled_tokens
    }
    return scheduler, batch


@pytest.mark.parametrize("wide", [False, True])
def test_actual_schedule_fills_multiple_ready_queries_in_one_target(tmp_path, wide):
    scheduler, batch = actual_local_fill_schedule(tmp_path, wide)
    assert scheduler._cdb_p2._target_selected_ready == set(batch.num_scheduled_tokens)
