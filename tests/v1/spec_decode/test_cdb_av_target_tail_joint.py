from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
import torch
from vllm.v1.spec_decode.cdb_av_persistent import trim_target_tail
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

@pytest.mark.parametrize("resident", [True,False])
def test_worker_detaches_tail_once_and_retries_exact_receipt(monkeypatch,resident):
    monkeypatch.setattr(torch.cuda,"synchronize",Mock())
    state=NS(block_ids=([8,9],))
    table=NS(use_hybrid_blocks=False,num_blocks_per_row=[2],
             block_table=NS(np=np.array([[8,9]])), add_row=Mock(),commit_block_table=Mock())
    runner=NS(requests={"d":state},input_batch=NS(req_id_to_index={"d":0} if resident else {},
              num_reqs=1,block_table=NS(block_tables=[table])))
    payload=dict(request="d",serial=1,pages=[8,9])
    ack=trim_target_tail(runner,payload)
    assert ack==dict(serial=1,request="d",page=9) and state.block_ids==([8],)
    assert trim_target_tail(runner,payload)==ack
    assert table.add_row.call_count==int(resident)
    assert trim_target_tail(runner,dict(payload,serial=2))["declined"]

@pytest.mark.parametrize("decline,valid,success",[(False,16,True),(True,16,False),(False,17,False)])
def test_scheduler_waits_for_ack_and_keeps_prefix(decline,valid,success):
    q=ReuseDraftQueue.__new__(ReuseDraftQueue)
    pool=NS(free=13)
    pool.get_num_free_blocks=lambda:pool.free
    def free(blocks):
        assert [b.block_id for b in blocks]==[12]
        pool.free+=1
    pool.free_blocks=free
    pages=[NS(block_id=i,is_null=False,ref_cnt=1) for i in (11,12)]
    donor=NS(request_id="d",is_finished=lambda:False,num_output_tokens=1,num_tokens=valid+1,num_computed_tokens=valid)
    request=NS(request_id="r",num_computed_tokens=15)
    def allocate(req,count,num_lookahead_tokens):
        assert pool.free==14 and num_lookahead_tokens==8
        pool.free-=1
        return "funded"
    manager=NS(block_pool=pool,coordinator=NS(get_blocks=lambda rid:(pages,)),allocate_slots=allocate)
    q.s=NS(kv_cache_manager=manager,max_model_len=256,max_num_running_reqs=4,num_lookahead_tokens=8,running=[donor])
    q.block_size=16
    q.ready={"r":{}}; q.inflight={}; q._target_trim_serial=0
    def ack(op,payload):
        assert op=="trim_target_tail" and pool.free==13 and len(pages)==2
        return {"serial":1,"declined":True} if decline else {"serial":1,"request":"d","page":12}
    q.rpc=ack
    claims=[KVClaim("pin",2,2,7,7),KVClaim("d",2,2,6,6),KVClaim("r",1,2,6,6)]
    result=q._fund_normal_ready_query(request,2,claims,(13,18),"pin",0)
    assert bool(result)==success and len(pages)==(1 if success else 2)
    assert pool.free==13
