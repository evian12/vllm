from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest

from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


@pytest.mark.parametrize("free,expected,trim", [(15,"one",False),(13,"one",True),(12,None,False)])
def test_charge_full_query_and_draft_successor_before_funding(free,expected,trim):
    q=ReuseDraftQueue.__new__(ReuseDraftQueue)
    pages=[NS(block_id=i,is_null=False,ref_cnt=1) for i in (1,2)]
    pool=NS(n=free)
    pool.get_num_free_blocks=lambda:pool.n
    def release(blocks):
        assert [b.block_id for b in blocks]==[2]
        pool.n+=1
    pool.free_blocks=release
    def allocate(req,count,num_lookahead_tokens):
        assert count==9 and num_lookahead_tokens==7
        pool.n-=1
        return "one"
    manager=NS(block_pool=pool, allocate_slots=Mock(side_effect=allocate),coordinator=NS(get_blocks=lambda rid:(pages,)))
    donor=NS(request_id="d",is_finished=lambda:False,num_output_tokens=1,num_tokens=17,num_computed_tokens=16)
    q.s=NS(kv_cache_manager=manager,max_model_len=256,max_num_running_reqs=4,num_lookahead_tokens=8,running=[donor])
    q.block_size=16;q.ready={"r":{}};q.inflight={};q._target_trim_serial=0
    q.rpc=Mock(return_value={"serial":1,"request":"d","page":2})
    claims=[KVClaim("pin",2,2,7,7),KVClaim("d",2,2,6,6),KVClaim("r",1,2,6,6)]
    req=NS(request_id="r",num_computed_tokens=16)
    assert q._fund_normal_ready_query(req,9,claims,(free,18),"pin",1)==expected
    assert q.rpc.call_count==int(trim)
    assert pool.n==free-int(expected is not None and not trim)
    assert len(pages)==2-int(trim)
