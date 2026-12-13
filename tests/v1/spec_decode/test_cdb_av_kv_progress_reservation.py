"""Check the reserved shared-KV capacity boundary on the real queue class."""

from types import SimpleNamespace as State

import torch

from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue


def test_kv_progress_reservation_boundaries():
    req_a = State(request_id='a', num_prompt_tokens=1024, max_tokens=1536)
    req_b = State(request_id='b', num_prompt_tokens=256, max_tokens=1792)
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=32, dtype=torch.bfloat16)
    physical = {'a': [None] * 96}
    free = 0
    manager = State(enable_caching=False, block_pool=State(get_num_free_blocks=lambda: free),
                    kv_cache_config=State(kv_cache_groups=[State(kv_cache_spec=spec)]),
                    get_blocks=lambda rid: State(blocks=(physical.get(rid, ()),)))
    scheduler = State(kv_cache_manager=manager, connector=None, running=[req_a],
                      max_model_len=4096, num_lookahead_tokens=8, max_num_running_reqs=4)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s, queue.block_size, queue.max_k = scheduler, 16, 8
    queue.leases, queue.cached_leases = {'a':[None] * 90}, {}
    required = 8 + (161-96) + (161-90) + 129 + 129
    free = required - 1
    assert not queue.target_admission_fits_kv(req_b)
    free = required
    assert queue.target_admission_fits_kv(req_b)
    queue.cached_leases = queue.leases
    queue.leases = {}
    assert queue.target_admission_fits_kv(req_b)
    scheduler.running = []
    free = 8+129+129
    assert queue.target_admission_fits_kv(req_b)
    free -= 1
    try:
        queue.target_admission_fits_kv(req_b)
    except RuntimeError as exc:
        assert 'cannot fit one request' in str(exc)
    else:
        raise AssertionError('A request entered an insufficient empty KV pool')
    manager.enable_caching = True
    try:
        queue.target_admission_fits_kv(req_b)
    except RuntimeError as exc:
        assert 'full-attention KV pool' in str(exc)
    else:
        raise AssertionError('An unsupported KV allocation profile was accepted')
    print('KV reservation accepts the exact free-page boundary and waits one page below it')


def test_value_claims_read_both_live_pools_and_all_limits():
    import pytest
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinatorNoPrefixCache
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    a = State(request_id="a", num_prompt_tokens=48, max_tokens=16)
    b = State(request_id="b", num_prompt_tokens=8, max_tokens=24)
    manager = KVCacheManager.__new__(KVCacheManager)
    coordinator = KVCacheCoordinatorNoPrefixCache.__new__(KVCacheCoordinatorNoPrefixCache)
    owner = State(req_to_blocks={"a": [1, 2], "b": [3]})
    coordinator.single_type_managers = (owner,)
    manager.coordinator = coordinator
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.s = State(kv_cache_manager=manager, running=[a], max_model_len=128,
                num_lookahead_tokens=16)
    q._exact_reclaim_deficit = True
    q.block_size, q.max_k = 16, 8
    q.leases, q.cached_leases = {"a": [4, 5]}, {"b": [6]}
    first, = q._safe_kv_claims()
    assert first == KVClaim("a", 2, 2, 5, 5)
    assert q._safe_kv_claims()[0] is first
    owner.req_to_blocks["b"].append(owner.req_to_blocks["a"].pop())
    q.cached_leases["b"].append(q.leases["a"].pop())
    assert q._safe_kv_claims(b) == [KVClaim("a", 1, 1, 5, 5), KVClaim("b", 2, 2, 3, 3)]
    assert first == KVClaim("a", 2, 2, 5, 5)
    q._exact_reclaim_deficit = False
    assert q._safe_kv_claims()[0].max_target == 6
    q.s.max_model_len = 64
    assert q._safe_kv_claims() == [KVClaim("a", 1, 1, 4, 4)]
    q.s.max_model_len = 128
    q.block_size = 8
    assert q._safe_kv_claims() == [KVClaim("a", 1, 1, 11, 9)]
    with pytest.raises(RuntimeError, match="identity mismatch"):
        q._safe_kv_claims(State(request_id="a"))
    owner.req_to_blocks = {"a": list(range(12))}
    with pytest.raises(ValueError, match="exceeds maximum"):
        q._safe_kv_claims()


def test_value_claims_use_public_accessor_for_other_managers():
    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    a = State(request_id="old", num_prompt_tokens=24, max_tokens=8)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.s = State(running=[a], max_model_len=128, num_lookahead_tokens=0,
                kv_cache_manager=State(get_blocks=lambda rid: State(blocks=([1],))))
    q.block_size, q.max_k = 16, 8
    q.leases, q.cached_leases = {}, {"old": [1, 2]}
    assert q._safe_kv_claims() == [KVClaim("old", 1, 2, 3, 3)]
    a.max_tokens = 40
    q.leases = {"old": [1]}
    assert q._safe_kv_claims() == [KVClaim("old", 1, 1, 5, 5)]
