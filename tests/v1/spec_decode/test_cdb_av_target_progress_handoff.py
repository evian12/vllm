# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


@pytest.fixture
def handoff():
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    previous = SimpleNamespace(request_id="previous", max_tokens=24,
                               num_output_tokens=6, is_finished=lambda: False)
    ready = SimpleNamespace(request_id="ready", max_tokens=24,
                            num_output_tokens=10, num_computed_tokens=15)
    queue.s = SimpleNamespace(
        running=[previous, ready],
        requests={r.request_id: r for r in (previous, ready)},
        max_model_len=4096, num_lookahead_tokens=8, max_num_running_reqs=4,
        kv_cache_manager=SimpleNamespace(
            block_pool=SimpleNamespace(get_num_free_blocks=lambda: 11)),
    )
    queue._model_domain_pool = SimpleNamespace(get_num_free_blocks=lambda: 11)
    queue._kv_progress_request_id = "previous"
    queue._target_selected_ready = {"ready"}
    queue._target_progress_handoff_used = False
    queue._kv_reservation_policy = "domain_refill"
    queue._p3_window_open = True
    queue.leases = {}
    queue._worker_step_ready_ids = frozenset()
    queue.ready = {"ready": {}}
    queue.block_size = 16
    queue.window = 2
    queue._safe_kv_claims = lambda request: [
        KVClaim("previous", 1, 1, 4, 4),
        KVClaim("ready", 1, 1, 3, 4),
    ]
    return queue, previous, ready


def test_ready_handoff_reuses_the_existing_two_pool_proof(handoff):
    queue, previous, ready = handoff
    assert not queue.target_allocation_fits_kv(ready, 2)
    assert queue.can_handoff_target_progress(ready, 2)
    assert queue._kv_progress_request_id == previous.request_id
    queue.commit_target_progress_handoff(ready)
    assert queue._kv_progress_request_id == ready.request_id
    assert queue._target_progress_handoff_used
    assert queue.target_allocation_fits_kv(ready, 2)


@pytest.mark.parametrize("condition", ["already_handed_off", "no_draft_slot", "not_selected", "unsafe"])
def test_handoff_only_with_permission_and_an_execution_opportunity(handoff, condition):
    queue, previous, ready = handoff
    if condition == "already_handed_off":
        queue._target_progress_handoff_used = True
    elif condition == "no_draft_slot":
        queue.leases = dict.fromkeys(("a", "b", "c", "d"))
    elif condition == "not_selected":
        queue._target_selected_ready.clear()
    elif condition == "unsafe":
        queue._safe_kv_claims = lambda request: [
            KVClaim("previous", 1, 1, 4, 4),
            KVClaim("ready", 1, 1, 6, 4),
        ]
    assert not queue.can_handoff_target_progress(ready, 2)
    assert queue._kv_progress_request_id == previous.request_id


@pytest.mark.parametrize("allocation_fails", [False, True])
def test_scheduler_handoff_requires_successful_target_allocation(monkeypatch, tmp_path,
                                                                allocation_fails):
    from transformers import OPTConfig
    from tests.v1.core.utils import create_requests, create_scheduler

    OPTConfig(max_position_embeddings=4096).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=512,
        max_model_len=4096, skip_tokenizer_init=True, num_speculative_tokens=8,
    )
    requests = create_requests(num_requests=3, num_tokens=128, max_tokens=512)
    first, replacement, last = requests
    for req in requests:
        scheduler.add_request(req)
    assert len(scheduler.schedule().num_scheduled_tokens) == len(requests)
    for req in requests:
        req.status = RequestStatus.RUNNING
        req.append_output_token_ids(42)
        req.spec_token_ids = [13, 17]

    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = scheduler
    queue._kv_reservation_policy = "domain_refill"
    queue._kv_progress_request_id = first.request_id
    queue._reclaim_ready_rows = False
    queue.target_progress_handoff_enabled = True
    queue.ready = {req.request_id: {"tokens": [13, 17]} for req in requests}
    queue.inflight, queue.leases, queue.draft_wait = {}, {}, {}
    queue.window = 1
    queue.refresh_draft_wait = lambda: None
    queue._safe_kv_order = lambda: {req.request_id: i for i, req in enumerate(requests)}
    queue.target_allocation_fits_kv = lambda req, _n: req is not replacement
    queue.can_handoff_target_progress = lambda req, _n: req is replacement
    scheduler._cdb_p2 = queue
    original = scheduler.kv_cache_manager.allocate_slots

    def allocate(req, *args, **kwargs):
        if allocation_fails and req is replacement:
            return None
        return original(req, *args, **kwargs)

    monkeypatch.setattr(scheduler.kv_cache_manager, "allocate_slots", allocate)
    batch = scheduler.schedule()
    assert first.request_id in batch.scheduled_spec_decode_tokens
    assert last.request_id in batch.scheduled_spec_decode_tokens
    assert (replacement.request_id in batch.scheduled_spec_decode_tokens) is not allocation_fails
    assert queue._kv_progress_request_id == (first if allocation_fails else replacement).request_id
    assert getattr(queue, "_target_progress_handoff_used", False) is not allocation_fails
    assert not batch.preempted_req_ids
