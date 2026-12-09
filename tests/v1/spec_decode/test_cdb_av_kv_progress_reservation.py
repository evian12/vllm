"""Check the reserved shared-KV capacity boundary on the real queue class."""

from types import SimpleNamespace as State

import pytest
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


def test_domain_progress_headroom_is_used_by_both_growth_paths(monkeypatch):
    req = State(request_id="id", num_prompt_tokens=8, max_tokens=8,
                num_computed_tokens=14, num_output_tokens=7)
    manager = State(block_pool=State(get_num_free_blocks=lambda: 7),
                    get_blocks=lambda rid: State(blocks=([1],)))
    scheduler = State(kv_cache_manager=manager, running=[req], max_model_len=64,
                      num_lookahead_tokens=8, max_num_running_reqs=4)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s, queue.block_size, queue.max_k = scheduler, 16, 8
    queue._kv_reservation_policy = "domain_refill"
    queue._model_domain_pool = State(get_num_free_blocks=lambda: 7)
    queue.leases, queue.cached_leases = {"id": [1]}, {}
    assert queue.progress_headroom == 8
    assert not queue.target_allocation_fits_kv(req, 2)
    assert not queue.draft_allocation_fits_kv(req, 1)

    monkeypatch.setenv("CDB_AV_PROGRESS_HEADROOM", "6")
    queue._configure_progress_headroom()
    assert queue.progress_headroom == 6
    assert queue._safe_kv_order() == {"id": 0}
    assert queue.target_allocation_fits_kv(req, 2)
    assert queue.draft_allocation_fits_kv(req, 1)
    assert queue.leases == {"id": [1]}


@pytest.mark.parametrize("value", ["0", "9", "invalid"])
def test_domain_progress_headroom_rejects_invalid_overrides(monkeypatch, value):
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = State(max_num_running_reqs=4)
    queue._kv_reservation_policy = "domain_refill"
    monkeypatch.setenv("CDB_AV_PROGRESS_HEADROOM", value)
    with pytest.raises(ValueError, match="CDB_AV_PROGRESS_HEADROOM"):
        queue._configure_progress_headroom()
