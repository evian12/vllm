from types import SimpleNamespace as NS

import pytest

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


@pytest.mark.parametrize("draft_free, budget, result", [
    (20, 128, ("a","b","c")),
    (8, 128, None),
    (20, 64, None),
])
def test_rechecks_joint_pages_after_release(draft_free, budget, result):
    q=ReuseDraftQueue.__new__(ReuseDraftQueue)
    req=NS(request_id="head",num_prompt_tokens=64,num_output_tokens=0,
           num_computed_tokens=0,has_encoder_inputs=False,lora_request=None,
           status=RequestStatus.WAITING)
    rids=["a","b","c","d"]
    running=[NS(request_id=rid,num_output_tokens=200,num_computed_tokens=32) for rid in rids]
    pool=NS(get_num_free_blocks=lambda:22)
    q.s=NS(waiting=NS(peek_request=lambda:req),running=running,
           requests={r.request_id:r for r in running},max_model_len=256,
           scheduler_config=NS(long_prefill_token_threshold=0),
           kv_cache_manager=NS(block_pool=pool),max_num_running_reqs=4,
           num_lookahead_tokens=8)
    q.block_size,q.max_k,q.window=16,8,1
    q._model_domain_pool=NS(get_num_free_blocks=lambda:draft_free)
    q._kv_progress_request_id="a"
    q._safe_kv_claims=lambda request: [KVClaim(r,2,2,7,6) for r in rids]+[KVClaim("head",0,0,10,7)]
    q.ready={rid:{"tokens":[1]*8} for rid in rids}
    q.leases={};q.inflight={}
    assert q._offer_prefill_after_release(tuple(rids),budget) is None
    q._ack_prefill_ready=("finished","head",0)
    assert q._offer_prefill_after_release(tuple(rids),budget)==result
    assert q._offer_prefill_after_release(tuple(rids),budget) is None
    assert q.ack_prefill_matches(req,64,0,0)==bool(result)
    assert not q.ack_prefill_matches(req,48,0,0)


def test_draft_page_release_requires_matching_worker_ack():
    q=ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._ack_prefill=True
    q._kv_progress_request_id="done"
    q.s=NS(waiting=NS(peek_request=lambda:NS(request_id="head")))
    q.cached_leases={"done":[NS(ref_cnt=1,is_null=False,block_id=3)]}
    q.window=1;q.commits={}
    q._model_domain_pool=NS(free_blocks=lambda blocks: None)
    q.mark_target_finisher_freed("done")
    assert not hasattr(q,"_ack_prefill_ready")
    q.rpc=lambda *args: {"dropped":[]}
    with pytest.raises(RuntimeError,match="acknowledgement mismatch"):
        q.discard_cached(["done"],"ended")
    assert not hasattr(q,"_ack_prefill_ready") and "done" in q.cached_leases
    q.rpc=lambda *args: {"dropped":["done"]}
    q.discard_cached(["done"],"ended")
    assert q._ack_prefill_ready[:2]==("done","head")
    assert "done" not in q.cached_leases
