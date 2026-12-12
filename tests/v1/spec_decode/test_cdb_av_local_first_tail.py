from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


@pytest.mark.parametrize("with_local", [False, True])
def test_query_on_existing_pages_precedes_any_transfer(with_local):
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.target_tail_joint = True
    manager = NS(block_pool=NS(get_num_free_blocks=lambda: 18), allocate_slots=Mock(return_value="local"))
    q.s = NS(kv_cache_manager=manager, max_model_len=256, max_num_running_reqs=4)
    q._model_domain_pool = NS(get_num_free_blocks=lambda: 18)
    q._kv_progress_request_id = "pin"
    def request(rid):
        return NS(request_id=rid, status=RequestStatus.RUNNING, is_finished=lambda:False,
                  num_output_placeholders=0, has_encoder_inputs=False, lora_request=None,
                  spec_token_ids=[7], num_computed_tokens=30, num_tokens=31)
    remote, local = request("remote"), request("local")
    q.ready = {r.request_id: {"tokens": [7]} for r in (remote, local)}
    q.leases, q.inflight, q._target_selected_ready = {}, {}, {"pin"}
    q.block_size, q.max_k = 16, 8
    q._safe_kv_claims = lambda: [KVClaim("pin",2,2,7,7), KVClaim("remote",1,2,7,7), KVClaim("local",2,2,7,7)]
    q._fund_normal_ready_query = Mock(return_value="funded")
    denied = [(remote,2)]
    if with_local:
        denied.append((local,2))
    result = q.fill_ready_queries(denied,2)
    if with_local:
        assert result == [(local,2,"local")]
        manager.allocate_slots.assert_called_once_with(local,2,num_lookahead_tokens=0)
        q._fund_normal_ready_query.assert_not_called()
    else:
        assert result == [(remote,2,"funded")]
        q._fund_normal_ready_query.assert_called_once()
        manager.allocate_slots.assert_not_called()
