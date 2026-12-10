# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_fingerprint import token_fingerprint
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue


@pytest.mark.parametrize(('profile', 'expected'), [
    ('eligible', ('old', 'common')),
    ('disabled', ('preferred', 'common')),
    ('open_window', ('preferred', 'common')),
    ('partial_reservation', ('preferred', 'common')),
    ('witness_required', ('preferred', 'common')),
    ('extra_page', ('preferred', 'common')),
    ('query_mismatch', ('preferred', 'common')),
    ('uncached_matching', ('old', 'common')),
    ('three_row_rotation', ('old', 'common', 'second_old')),
])
def test_fifo_refill_uses_real_plans_without_changing_shape(tmp_path,
                                                          monkeypatch,
                                                          profile,
                                                          expected):
    monkeypatch.setenv('CDB_AV_K_POLICY', 'hf_confidence')
    monkeypatch.setenv('CDB_AV_OUTPUT_BUDGET_CAP', '0')
    monkeypatch.setenv('CDB_AV_REUSE_VALIDATE', '0')
    monkeypatch.setattr('vllm.transformers_utils.model_arch_config_convertor.try_get_safetensors_metadata',
                        lambda *args, **kwargs: None)
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    pages = 36 if profile == 'partial_reservation' else 80
    scheduler = create_scheduler(model=str(tmp_path), max_num_seqs=4,
                                 max_num_batched_tokens=64,
                                 max_model_len=512, num_blocks=pages,
                                 skip_tokenizer_init=True)
    scheduler.num_lookahead_tokens = 8
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.s = scheduler
    q.block_size, q.max_k, q._progress_headroom = 16, 8, 6
    q.window, q._kv_reservation_policy = 3, 'domain_refill'
    q.online_phase_enabled = q.draft_wait_enabled = q._uses_mixed_prefill = True
    q._model_domain_pool = DraftDomainBlockPool(pages, False, 16)
    q.lease_count = 0
    q.leases, q.ready, q.inflight, q.cached_leases, q.commits, q.carry = {}, {}, {}, {}, {}, {}
    q.draft_wait, q._draft_wait_fallbacks, q.contexts = {}, {}, {}
    q.pending_allocations, q.history_pages = [], set()
    q.acceptance_replay = q.request_average = None
    q._draft_wait_fifo_refill = profile != 'disabled'
    q._kv_progress_request_id = 'preferred' if profile == 'witness_required' else 'anchor'
    q._cdb_admit_limit = 3 if profile == 'three_row_rotation' else 2
    active = ('anchor',) if profile == 'three_row_rotation' else ('anchor', 'active')
    q._cdb_admit_token_limit = 64 - len(active)
    if profile != 'open_window':
        q._draft_admission_active_ids = frozenset(active)
    for rid in (*active, 'common', 'old', 'preferred', 'second_old', 'second_preferred'):
        req, = create_requests(num_requests=1, num_tokens=24, max_tokens=96, req_ids=[rid])
        req.sampling_params.temperature = 0.0
        prefix = list(req.prompt_token_ids) + [41]
        drafts = [42, 43]
        generated = [42, 44]
        if profile == 'query_mismatch' and rid == 'old':
            generated = [42, 43, 44]
        uncached = profile == 'uncached_matching' and rid in ('old', 'preferred')
        req.append_output_token_ids([41] if uncached else [41, *generated])
        computed = req.num_tokens - 1
        assert scheduler.kv_cache_manager.allocate_slots(req, computed)
        req.num_computed_tokens = computed
        req.status = RequestStatus.RUNNING
        scheduler.running.append(req)
        scheduler.requests[rid] = req
        if uncached:
            continue
        blocks = q.draft_pool.get_new_blocks(2 if profile == 'extra_page' and rid == 'old' else 3)
        if rid in active:
            q.leases[rid] = blocks
        else:
            q.cached_leases[rid] = blocks
            q.commits[rid] = dict(old_prefix=prefix, drafts=drafts, generated=generated,
                                  source_fp=token_fingerprint(prefix), accepted=len(generated) - 1)
    q.refresh_draft_wait()
    assert tuple(q.draft_wait)[:3] == ('common', 'old', 'preferred')
    rank = ('anchor', 'active', 'preferred', 'common', 'second_preferred', 'old', 'second_old')
    scheduler.running.sort(key=lambda req: rank.index(req.request_id))
    if profile == 'three_row_rotation':
        # The original third slot is a returning request. An earlier waiting
        # request can take it along with the other vacated slot.
        q.draft_wait['preferred'] = q.draft_wait.pop('preferred')
    assert q._complete_domain_reservations_fit() == (profile != 'partial_reservation')
    initial = [req.request_id for req in q.draft_plan_requests()]
    assert initial[:2] == ['preferred', 'common']
    before = q.draft_pool.get_num_free_blocks()
    target_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    starting_pages = {rid: tuple(block.block_id for block in blocks)
                      for rid, blocks in q.cached_leases.items()}
    old_count = len(q.draft_wait)
    planned = q.plans()
    assert tuple(plan['req_id'] for plan in planned) == expected
    assert all(plan['cap'] == 8 for plan in planned)
    assert len(q.draft_wait) == old_count - len(planned)
    assert set(q.leases) == {*active, *expected}
    for plan in planned:
        rid = plan['req_id']
        if rid in starting_pages:
            assert tuple(plan['blocks']) == starting_pages[rid]
        assert rid not in q.draft_wait
    used = 3 if profile == 'uncached_matching' else 0
    assert q.draft_pool.get_num_free_blocks() == before - used
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == target_before


def test_fifo_preview_does_not_use_allocator(tmp_path, monkeypatch):
    # The supported branch above proves through actual plans. Here the same
    # method is called with mutation guards to cover its read-only contract.
    original = ReuseDraftQueue._fifo_refill_preview

    def guarded(queue, requests):
        before = queue.draft_pool.get_num_free_blocks()
        with (patch.object(queue.draft_pool, 'get_new_blocks', side_effect=AssertionError('allocating preview')),
              patch.object(queue.draft_pool, 'free_blocks', side_effect=AssertionError('freeing preview')),
              patch.object(queue, 'discard_cached', side_effect=AssertionError('discarding preview'))):
            ordered, details = original(queue, requests)
        assert queue.draft_pool.get_num_free_blocks() == before and details
        return ordered, details

    monkeypatch.setattr(ReuseDraftQueue, '_fifo_refill_preview', guarded)
    test_fifo_refill_uses_real_plans_without_changing_shape(tmp_path, monkeypatch, 'eligible', ('old', 'common'))
