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


@pytest.mark.parametrize(('mode', 'prior', 'waiting', 'approved', 'expected'), [
    ('off', 'gone', True, True, 'long'),
    ('shadow', 'gone', True, True, 'long'),
    ('on', 'gone', True, True, 'short'),
    ('on', 'long', True, True, 'long'),
    ('on', 'gone', False, True, 'long'),
    ('on', 'gone', True, False, 'long'),
])
def test_natural_finisher_choice_on_real_kv_ledger(tmp_path, mode, prior,
                                                 waiting, approved, expected):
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
    queue._kv_reservation_policy = 'domain_refill'
    queue._natural_finisher_choice = mode
    queue._kv_progress_request_id = prior
    queue._model_domain_pool = DraftDomainBlockPool(23, False, 16)
    queue.leases, queue.cached_leases, queue.ready, queue.carry = {}, {}, {}, {}

    long, = create_requests(num_requests=1, num_tokens=16, max_tokens=96, req_ids=['long'])
    other = create_requests(num_requests=3, num_tokens=16, max_tokens=48, req_ids=['short', 'b', 'c'])
    for request in (long, *other):
        scheduler.kv_cache_manager.allocate_slots(request, 32)
        blocks = queue.draft_pool.get_new_blocks(2)
        request.append_output_token_ids([42] * (1 if request is long else 16))
        request.num_computed_tokens = request.num_tokens - 1
        request.status = RequestStatus.RUNNING
        scheduler.requests[request.request_id] = request
        scheduler.running.append(request)
        queue.leases[request.request_id] = blocks
    if approved:
        queue.carry['short'] = {'progress': 1}
    if waiting:
        fresh, = create_requests(num_requests=1, num_tokens=16, max_tokens=16, req_ids=['waiting'])
        scheduler.add_request(fresh)

    claims = queue._safe_kv_claims()
    assert queue._safe_kv_order()[expected] == 0
    assert queue._kv_progress_request_id == expected
    assert queue._safe_kv_claims() == claims
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 14
    assert queue.draft_pool.get_num_free_blocks() == 14
    queue.carry['b'] = {'progress': 1}
    assert queue._safe_kv_order()[expected] == 0


@pytest.mark.parametrize(('profile', 'enabled', 'expected'), [
    ('empty', False, {}),
    ('empty', True, {'e': 3}),
    ('waiting_blocked', False, {}),
    ('waiting_blocked', True, {'e': 3}),
    ('waiting_runnable', False, {'fresh': 16}),
    ('waiting_runnable', True, {'fresh': 16}),
    ('continued_prefill', True, {'continued': 4}),
    ('preferred_verify', True, {'a': 3}),
    ('no_alternate', True, {}),
])
def test_real_scheduler_recovers_only_empty_target_ready_selection(tmp_path, monkeypatch,
                                                              profile, enabled, expected):
    from unittest.mock import patch

    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    monkeypatch.setattr('vllm.transformers_utils.model_arch_config_convertor.try_get_safetensors_metadata',
                        lambda *args, **kwargs: None)
    extra = profile in ('waiting_runnable', 'continued_prefill')
    target_pages = 27 if not extra else 32 + (profile == 'continued_prefill')
    scheduler = create_scheduler(model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=64,
                                 max_model_len=512, num_blocks=target_pages, skip_tokenizer_init=True)
    scheduler.num_lookahead_tokens = 8
    manager = scheduler.kv_cache_manager
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = scheduler
    queue.window, queue.block_size, queue.max_k = 1, 16, 8
    queue.online_phase_enabled = True
    queue._kv_reservation_policy = 'domain_refill'
    queue._ready_progress_handoff_enabled = True
    queue._kv_progress_request_id = 'pin'
    queue._ready_progress_handoff = 'pin'
    queue._empty_target_ready_alternate = enabled
    queue._preserve_prefill_kv_headroom = profile == 'waiting_blocked'
    queue._model_domain_pool = DraftDomainBlockPool(40, False, 16)
    queue.leases, queue.inflight, queue.draft_wait, queue.cached_leases, queue.ready = {}, {}, {}, {}, {}
    scheduler._cdb_p2 = queue
    for rid in ('pin', 'a', 'b', 'c', 'd', 'e'):
        request, = create_requests(num_requests=1, num_tokens=16, max_tokens=96 if rid == 'pin' else 64,
                                   req_ids=[rid])
        no_growth = ((rid == 'e' and profile != 'no_alternate') or
                     (rid == 'a' and profile == 'preferred_verify'))
        wide_blocked = extra and rid in 'abcd'
        assert manager.allocate_slots(request, 48 if wide_blocked else 32)
        output_count = 33 if wide_blocked else 1 if rid == 'pin' or no_growth else 16
        request.append_output_token_ids([42] * output_count)
        request.num_computed_tokens = request.num_tokens - 1
        request.status = RequestStatus.RUNNING
        scheduler.requests[rid] = request
        scheduler.running.append(request)
        draft_blocks = queue.draft_pool.get_new_blocks(4 if wide_blocked else 2)
        if rid == 'pin':
            queue.leases[rid] = draft_blocks
        else:
            spec = list(range(1, 9 if wide_blocked else 3))
            request.spec_token_ids = spec.copy()
            queue.ready[rid] = {'tokens': spec, 'ready_at': 1.0, 'window': 1}
            queue.cached_leases[rid] = draft_blocks
    if profile.startswith('waiting'):
        waiting, = create_requests(num_requests=1, num_tokens=16 if extra else 64,
                                   max_tokens=16, req_ids=['fresh'])
        scheduler.add_request(waiting)
    if profile == 'continued_prefill':
        continuation, = create_requests(num_requests=1, num_tokens=16, max_tokens=16, req_ids=['continued'])
        assert manager.allocate_slots(continuation, 12)
        continuation.num_computed_tokens = 12
        continuation.status = RequestStatus.RUNNING
        scheduler.requests['continued'] = continuation
        scheduler.running.append(continuation)

    claimed = {claim.request_id: claim for claim in queue._safe_kv_claims()}
    free = (manager.block_pool.get_num_free_blocks(), queue.draft_pool.get_num_free_blocks())
    proposals = {rid: request.spec_token_ids.copy() for rid, request in scheduler.requests.items()}
    with (patch.object(manager, 'allocate_slots', side_effect=AssertionError('mutated during preview')),
          patch.object(manager, 'free', side_effect=AssertionError('released during preview')),
          patch.object(queue.draft_pool, 'get_new_blocks', side_effect=AssertionError('allocated during preview'))):
        queue.begin_target_schedule(scheduler.max_num_scheduled_tokens)
    assert {claim.request_id: claim for claim in queue._safe_kv_claims()} == claimed
    assert (manager.block_pool.get_num_free_blocks(), queue.draft_pool.get_num_free_blocks()) == free
    assert {rid: req.spec_token_ids for rid, req in scheduler.requests.items()} == proposals
    assert getattr(queue, '_alternate_ready_row', None) == ('e' if expected == {'e': 3} else None)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == expected
    assert output.scheduled_spec_decode_tokens == {rid: proposals[rid] for rid in expected if proposals[rid]}
    assert queue._kv_progress_request_id == 'pin' and not output.preempted_req_ids
    assert queue.draft_pool.get_num_free_blocks() == free[1]
    assert len(queue.leases['pin']) == 2
