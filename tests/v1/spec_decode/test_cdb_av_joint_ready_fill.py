from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


@pytest.mark.parametrize("draft_free,token_room,row_room,chosen", [
    (14,6,3,["first","second","third"]),
    (13,6,3,["first","second"]),
    (12,6,3,[]),
    (14,4,2,["first","second"]),
    (14,3,3,[]),
])
def test_joint_ready_accounts_for_all_added_draft_growth(draft_free,token_room,row_room,chosen):
    q=ReuseDraftQueue.__new__(ReuseDraftQueue)
    manager=NS(block_pool=NS(get_num_free_blocks=lambda:20),allocate_slots=Mock(return_value=object()))
    q.s=NS(kv_cache_manager=manager,max_model_len=256,max_num_running_reqs=4)
    q._model_domain_pool=NS(get_num_free_blocks=lambda:draft_free)
    q._kv_progress_request_id="pin"
    def row(rid):
        return NS(request_id=rid,status=RequestStatus.RUNNING,is_finished=lambda:False,
                  num_output_placeholders=0,has_encoder_inputs=False,lora_request=None,
                  spec_token_ids=[7],num_computed_tokens=30,num_tokens=31)
    rows=[row(rid) for rid in ("first","second","third")]
    q.ready={r.request_id:{"tokens":[7]} for r in rows}
    q.leases,q.inflight,q._target_selected_ready={},{},{"pin"}
    q.block_size,q.max_k=16,8
    q._safe_kv_claims=lambda:[KVClaim("pin",2,2,4,5)]+[KVClaim(r.request_id,2,2,7,7) for r in rows]
    selected=q.try_fill_ready_batch([(r,2) for r in rows],token_room,row_room)
    assert [r.request_id for r,_,_ in selected]==chosen
    assert [call.args[0].request_id for call in manager.allocate_slots.call_args_list]==chosen
    assert all(call.kwargs=={"num_lookahead_tokens":0} for call in manager.allocate_slots.call_args_list)
    assert q._target_selected_ready=={"pin",*chosen}
