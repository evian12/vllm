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
    assert blocked_ready_progress_handoff(
        (6, 7), claims, offers, token_budget=13, margin=2, progress='pin',
        remaining_output_tokens=12,
    ) == ()
    assert [claim.target for claim in claims] == [5, 5, 5]


@pytest.mark.parametrize(('enabled', 'live_handoff'), [
    (False, False), (True, False), (True, True),
])
def test_real_scheduler_installs_witness_only_for_blocked_verify_batch(
    tmp_path, monkeypatch, enabled, live_handoff,
):
    events = []
    monkeypatch.setattr('vllm.v1.spec_decode.cdb_av_kv_reuse.emit',
                        lambda event, **_: events.append(event))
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
    if live_handoff:
        queue._ready_progress_handoff = pin.request_id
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
    assert events.count('p2_ready_progress_repeat_handoff') == int(live_handoff)
