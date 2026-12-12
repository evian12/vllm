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
    result = q.try_ready_query_fill(denied,2)
    if with_local:
        assert result == (local,2,"local")
        manager.allocate_slots.assert_called_once_with(local,2,num_lookahead_tokens=0)
        q._fund_normal_ready_query.assert_not_called()
    else:
        assert result == (remote,2,"funded")
        q._fund_normal_ready_query.assert_called_once()
        manager.allocate_slots.assert_not_called()


def protected_prefill_schedule(tmp_path, enabled, already_deferred):
    from transformers import OPTConfig
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool

    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=512,
        max_model_len=512, skip_tokenizer_init=True, num_speculative_tokens=8,
    )
    requests = {}
    for rid, length in (("owner", 254), ("head", 208), ("alternate", 57), ("third", 33)):
        request, = create_requests(num_requests=1, num_tokens=length, max_tokens=44, req_ids=[rid])
        request.sampling_params.temperature = 0
        requests[rid] = request
    owner = requests["owner"]
    scheduler.add_request(owner)
    assert scheduler.schedule().num_scheduled_tokens == {"owner": 254}
    owner.append_output_token_ids(42)
    owner.spec_token_ids = [43, 44]
    for rid in ("head", "alternate", "third"):
        scheduler.add_request(requests[rid])

    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue._kv_reservation_policy = "domain_refill"
    queue._model_domain_pool = DraftDomainBlockPool(40, False, 16)
    queue._kv_progress_request_id = "owner"
    queue.cached_leases = {"owner": queue.draft_pool.get_new_blocks(16)}
    queue.s = scheduler
    queue.block_size, queue.max_k, queue.window = 16, 8, 1
    queue.ready = {"owner": {"tokens": [43, 44]}}
    queue.inflight, queue.leases, queue.draft_wait = {}, {}, {}
    queue.online_phase_enabled = True
    queue.protected_prefill_backfill = enabled
    queue.refresh_draft_wait = lambda: None
    scheduler._cdb_p2 = queue

    if already_deferred:
        requests["head"]._cdb_prefill_backfilled = True
    ordinary_fits = queue.target_allocation_fits_kv
    queue.target_allocation_fits_kv = lambda req, *args, **kwargs: (
        req.request_id != "head" and ordinary_fits(req, *args, **kwargs)
    )
    original_draft_free = queue.draft_pool.get_num_free_blocks()
    result = scheduler.schedule()
    return result, scheduler, queue, original_draft_free


@pytest.mark.parametrize(
    "enabled,already_deferred,expected",
    [(False, False, ["owner"]), (True, False, ["owner", "alternate"]), (True, True, ["owner"])],
)
def test_protected_prefill_joins_verify_and_restores_waiting_head(
    tmp_path, enabled, already_deferred, expected,
):
    result, scheduler, queue, original_draft_free = protected_prefill_schedule(
        tmp_path, enabled, already_deferred)
    assert list(result.num_scheduled_tokens) == expected
    assert result.scheduled_spec_decode_tokens == {"owner": [43, 44]}
    pending = [req.request_id for req in scheduler.waiting]
    assert pending == (["head", "third"] if len(expected) == 2 else ["head", "alternate", "third"])
    assert queue.draft_pool.get_num_free_blocks() == original_draft_free
    assert not result.preempted_req_ids
