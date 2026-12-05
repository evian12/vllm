# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from vllm.v1.spec_decode.cdb_av_online_phase import CarryVerifyTimings
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue


def test_joint_widen_compares_the_same_rows_and_requires_samples():
    timings = CarryVerifyTimings()
    assert not timings.should_widen(3, 1, 1)
    timings.observe_draft({'active_req_ids': [], 'newly_completed_req_ids': ['d'],
                          'progress': {'d': 8}}, 4)
    for width, elapsed in ((1, 18), (3, 21), (4, 22)):
        timings.observe_verify(width, elapsed)
    assert timings.should_widen(3, 1, 1)
    timings.observe_verify(4, 62)
    assert not timings.should_widen(3, 1, 1)


@pytest.mark.parametrize('case, defer', [
    ('valid', True), ('token', False), ('pages', False), ('prefill', False),
    ('not_at_cap', False), ('draft_wait', False), ('extension', False),
    ('cap_subset', True), ('cap_subset_union_pages', False),
])
def test_only_jointly_feasible_carry_and_ready_defer_target(monkeypatch, case, defer):
    monkeypatch.setattr(PersistentDraftQueue, 'online_target_reason', lambda *args: 'ready_wait')
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.window = 4
    queue.max_k = 8
    queue.block_size = 16
    queue._carry_verify_deferred_window = None
    queue._carry_verify_timings = CarryVerifyTimings()
    queue._carry_verify_timings.draft = {1: (4, 1), 2: (4, 1)}
    queue._carry_verify_timings.verify = {1: (18, 1), 3: (21, 1), 4: (22, 1)}
    queue._online_mix_waiting_prefill = False
    queue.ready = {'a': {'tokens': [1, 2]}}
    active = ['d', 'e'] if case.startswith('cap_subset') else ['d']
    queue.leases = {rid: [] for rid in ('b', 'c', *active)}
    queue.draft_wait = {'e': None} if case == 'draft_wait' else {}
    queue._draft_extension_pending = object() if case == 'extension' else None
    queue.inflight = {}
    target_free = {'pages': 8, 'cap_subset_union_pages': 12}.get(case, 50)
    pool = SimpleNamespace(get_num_free_blocks=lambda: target_free)
    requests = [SimpleNamespace(
        request_id=rid, status=RequestStatus.RUNNING, is_finished=lambda: False,
        has_encoder_inputs=False, num_output_placeholders=0, num_computed_tokens=15,
        num_tokens=16, spec_token_ids=[1, 2] if rid == 'a' else [],
    ) for rid in ('a', 'b', 'c', *active)]
    new = SimpleNamespace(status=RequestStatus.WAITING, num_computed_tokens=0, num_tokens=32,
                          has_encoder_inputs=False, lora_request=None)
    queue.s = SimpleNamespace(
        running=requests, max_num_running_reqs=4,
        max_num_scheduled_tokens=16 if case == 'token' else 1024,
        max_model_len=4096, num_lookahead_tokens=8, use_pp=False,
        need_mamba_block_aligned_split=False, kv_cache_manager=SimpleNamespace(block_pool=pool),
        waiting=SimpleNamespace(peek_request=lambda: new) if case == 'prefill' else [],
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
    )
    queue._model_domain_pool = pool
    queue._safe_kv_claims = lambda: [KVClaim(req.request_id, 1, 2, 4, 4) for req in requests]
    queue.target_refill_demand_allows = lambda: True
    queue.target_allocation_fits_kv = lambda *args, **kwargs: True
    status = {'active_req_ids': active, 'ready_req_ids': ['b', 'c'],
              'progress': {'b': 2, 'c': 4, 'd': 6 if case == 'not_at_cap' else 7, 'e': 5}}
    assert (queue.online_target_reason(status, []) is None) is defer
    assert queue.online_target_reason(status, []) == 'ready_wait'
    assert set(queue.ready) == {'a'} and set(queue.leases) == {'b', 'c', *active}
