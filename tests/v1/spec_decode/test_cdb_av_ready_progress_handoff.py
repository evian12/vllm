# SPDX-License-Identifier: Apache-2.0

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_progress import (
    ReadyVerifyGrowth, blocked_ready_progress_handoff,
)
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


def test_handoff_proves_combined_pages_and_token_budget():
    claims = [KVClaim('pin', 5, 6, 9, 10), KVClaim('a', 5, 5, 8, 7),
              KVClaim('b', 5, 5, 7, 7)]
    offers = [ReadyVerifyGrowth('a', 6, 1, 12), ReadyVerifyGrowth('b', 7, 1, 20)]
    kwargs = dict(margin=2, progress='pin', remaining_output_tokens=30)
    assert blocked_ready_progress_handoff((6, 7), claims, offers, token_budget=13, **kwargs) == ('a', 'b')
    assert blocked_ready_progress_handoff((6, 7), claims, offers, token_budget=7, **kwargs) == ('a',)
    assert blocked_ready_progress_handoff((6, 7), claims, offers, token_budget=5, **kwargs) == ()
    assert blocked_ready_progress_handoff((7, 7), claims, offers, token_budget=13, **kwargs) == ()
    assert [claim.target for claim in claims] == [5, 5, 5]


@pytest.mark.parametrize('enabled', [False, True])
def test_real_scheduler_installs_witness_only_for_blocked_verify_batch(tmp_path, enabled):
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=64,
        max_model_len=512, num_blocks=23, skip_tokenizer_init=True,
    )
    scheduler.num_lookahead_tokens = 8
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = scheduler
    queue.window = 1
    queue.block_size = 16
    queue.max_k = 8
    queue.online_phase_enabled = True
    queue._kv_reservation_policy = 'domain_refill'
    queue._ready_progress_handoff_enabled = enabled
    queue._model_domain_pool = DraftDomainBlockPool(23, False, 16)
    queue.leases, queue.inflight, queue.draft_wait = {}, {}, {}
    queue.cached_leases, queue.ready = {}, {}
    scheduler._cdb_p2 = queue

    pin, = create_requests(num_requests=1, num_tokens=16, max_tokens=96, req_ids=['pin'])
    ready = create_requests(num_requests=3, num_tokens=16, max_tokens=48, req_ids=['a', 'b', 'c'])
    queue._kv_progress_request_id = pin.request_id
    for request in (pin, *ready):
        scheduler.kv_cache_manager.allocate_slots(request, 32)
        draft_blocks = queue.draft_pool.get_new_blocks(2)
        request.append_output_token_ids([42] * (1 if request is pin else 16))
        request.num_computed_tokens = request.num_tokens - 1
        request.status = RequestStatus.RUNNING
        scheduler.requests[request.request_id] = request
        scheduler.running.append(request)
        if request is pin:
            queue.leases[request.request_id] = draft_blocks
        else:
            request.spec_token_ids = [2, 3]
            queue.ready[request.request_id] = {'tokens': [2, 3], 'ready_at': 1.0}
            queue.cached_leases[request.request_id] = draft_blocks
    assert all(not queue.target_allocation_fits_kv(request, 3) for request in ready)
    assert queue._kv_progress_request_id == 'pin'

    batch = scheduler.schedule()
    assert list(batch.scheduled_spec_decode_tokens) == (['a', 'b', 'c'] if enabled else [])
    assert list(batch.num_scheduled_tokens) == (['a', 'b', 'c'] if enabled else [])
    assert queue._kv_progress_request_id == ('a' if enabled else 'pin')
    assert len(queue.leases[pin.request_id]) == 2 and not batch.preempted_req_ids
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == (11 if enabled else 14)
    assert queue.draft_pool.get_num_free_blocks() == 14


@pytest.mark.parametrize('mode', ['native', 'cdb_reference', 'cdb_exact'])
@pytest.mark.parametrize('kind', ['verify', 'continued_prefill'])
def test_target_lookahead_only_reserves_pages_outside_actual_queries(tmp_path, mode, kind):
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=64,
        max_model_len=512, num_blocks=64, skip_tokenizer_init=True,
    )
    scheduler.num_lookahead_tokens = 8
    verify = kind == 'verify'
    request, = create_requests(num_requests=1, num_tokens=23 if verify else 32,
                               max_tokens=49, req_ids=['row'])
    proposals = list(range(1, 9)) if verify else []
    if verify:
        request.append_output_token_ids([42])
        request.spec_token_ids = proposals.copy()
    manager = scheduler.kv_cache_manager
    assert manager.allocate_slots(request, 23)
    request.num_computed_tokens = 23
    request.status = RequestStatus.RUNNING
    scheduler.requests[request.request_id] = request
    scheduler.running.append(request)
    exact = mode == 'cdb_exact'
    if mode != 'native':
        queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
        queue.s = scheduler
        queue.window, queue.block_size, queue.max_k = 1, 16, 8
        queue.online_phase_enabled = True
        queue._kv_reservation_policy = 'domain_refill'
        queue._kv_progress_request_id = request.request_id
        queue._zero_target_lookahead = exact
        queue._model_domain_pool = DraftDomainBlockPool(64, False, 16)
        queue.leases, queue.inflight, queue.draft_wait = {}, {}, {}
        queue.cached_leases, queue.ready = {}, {}
        if verify:
            queue.ready['row'] = {'tokens': proposals.copy(), 'ready_at': 1.0}
            queue.cached_leases['row'] = queue.draft_pool.get_new_blocks(2)
        scheduler._cdb_p2 = queue
        draft_before = queue.draft_pool.get_num_free_blocks()
        claim, = queue._safe_kv_claims()
        maximum = (request.num_prompt_tokens + request.max_tokens + 8 + (0 if exact else 8) + 15) // 16
        assert claim.max_target == maximum
        assert queue.target_allocation_fits_kv(request, 9)
        assert len(manager.get_block_ids('row')[0]) == 2
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {'row': 9}
    assert output.scheduled_spec_decode_tokens == ({'row': proposals} if verify else {})
    assert not output.preempted_req_ids
    assert len(manager.get_block_ids('row')[0]) == (2 if exact else 3)
    assert scheduler.num_lookahead_tokens == 8
    if mode != 'native':
        assert queue.draft_pool.get_num_free_blocks() == draft_before
        assert queue._kv_progress_request_id == request.request_id
