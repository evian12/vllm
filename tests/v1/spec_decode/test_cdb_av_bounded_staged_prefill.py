# SPDX-License-Identifier: Apache-2.0
"""Exercise the real Target admission gate with and without staged supply."""
from types import SimpleNamespace

import pytest

from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


def inputs(*, draft_free=25, target_free=40, request_started=False):
    resident = SimpleNamespace(
        request_id="pin", max_tokens=256, num_output_tokens=54, num_prompt_tokens=16)
    candidate = SimpleNamespace(
        request_id="new", max_tokens=120, num_output_tokens=0, num_prompt_tokens=16)
    running = [resident]
    claims = [KVClaim("pin", 6, 4, 18, 18)]
    if request_started:
        running.append(SimpleNamespace(
            request_id="staged", max_tokens=256, num_output_tokens=1, num_prompt_tokens=16))
        claims.append(KVClaim("staged", 1, 0, 18, 18))
    claims.append(KVClaim("new", 0, 0, 10, 9))
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = SimpleNamespace(
        running=running, max_num_running_reqs=4, num_lookahead_tokens=8,
        max_model_len=1024, kv_cache_manager=SimpleNamespace(
            block_pool=SimpleNamespace(get_num_free_blocks=lambda: target_free)))
    queue._kv_reservation_policy = "domain_refill"
    queue._model_domain_pool = SimpleNamespace(get_num_free_blocks=lambda: draft_free)
    queue._preserve_prefill_kv_headroom = True
    queue._kv_progress_request_id = "pin"
    queue.block_size, queue.max_k, queue.window = 16, 8, 1
    queue.ready, queue.leases, queue.inflight = {}, {}, {}
    queue._safe_kv_claims = lambda request: claims
    return queue, candidate


def test_full_prefill_gate_can_open_without_reclaim_or_changing_the_finisher():
    queue, candidate = inputs()
    assert not queue.target_allocation_fits_kv(candidate, 16, computed=0, lookahead=0)
    queue._bounded_staged_prefill = True
    assert queue.target_allocation_fits_kv(candidate, 16, computed=0, lookahead=0)
    assert queue._kv_progress_request_id == "pin"
    assert queue.s.kv_cache_manager.block_pool.get_num_free_blocks() == 40
    assert queue.draft_pool.get_num_free_blocks() == 25


@pytest.mark.parametrize("constraints,query,has_pin", [
    ({"draft_free": 23}, 16, True),
    ({"target_free": 0}, 16, True),
    ({"request_started": True}, 16, True),
    ({}, 8, True),
    ({}, 16, False),
])
def test_staged_gate_preserves_physical_draft_and_backlog_limits(constraints, query, has_pin):
    queue, candidate = inputs(**constraints)
    queue._bounded_staged_prefill = True
    if not has_pin:
        queue._kv_progress_request_id = None
    assert not queue.target_allocation_fits_kv(candidate, query, computed=0, lookahead=0)


def test_staged_gate_does_not_override_explicit_complete_reservation():
    queue, candidate = inputs()
    queue._bounded_staged_prefill = True
    assert not queue.target_allocation_fits_kv(
        candidate, 16, computed=0, lookahead=0, require_complete_reservation=True)
