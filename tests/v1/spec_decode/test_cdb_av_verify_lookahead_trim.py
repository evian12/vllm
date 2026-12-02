# SPDX-License-Identifier: Apache-2.0

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue


@pytest.mark.parametrize(
    ("case", "prompt", "normal", "expected_checks", "reserved"),
    [
        ("original_passes", 24, 8, [None], 8),
        ("trim", 24, 8, [None, 5], 5),
        ("zero", 29, 8, [None, 0], 0),
        ("multiple_pages", 24, 24, [None, 21, 5], 5),
        ("still_denied", 24, 8, [None, 5], None),
        ("same_page", 30, 8, [None], None),
        ("disabled", 24, 8, [None], None),
        ("not_ready", 24, 8, [None], None),
        ("allocator_rejects", 24, 8, [None, 5], 5),
    ],
)
def test_real_scheduler_verify_trim(
    tmp_path, monkeypatch, case, prompt, normal, expected_checks, reserved
):
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=64,
        max_model_len=512, skip_tokenizer_init=True,
    )
    scheduler.num_lookahead_tokens = normal
    request, following = create_requests(num_requests=2, num_tokens=prompt, max_tokens=16)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = scheduler
    queue.window = 1
    queue.block_size = 16
    queue.online_phase_enabled = True
    queue._verify_lookahead_trim = case != "disabled"
    queue._kv_reservation_policy = "domain_refill"
    queue._kv_progress_request_id = request.request_id
    queue._safe_kv_order = lambda: {request.request_id: 0, following.request_id: 1}
    queue.leases, queue.inflight, queue.draft_wait = {}, {}, {}
    queue.ready = {}
    for row in (request, following):
        row.append_output_token_ids([42])
        row.num_computed_tokens = prompt
        row.status = RequestStatus.RUNNING
        scheduler.requests[row.request_id] = row
        scheduler.running.append(row)
        if row is not request or case != "not_ready":
            row.spec_token_ids = [2, 3]
            queue.ready[row.request_id] = {"tokens": [2, 3], "ready_at": 1.0}

    proofs = []
    allocations = []
    original = scheduler.kv_cache_manager.allocate_slots

    def fits(row, num_new_tokens, *, lookahead=None):
        if row is following:
            return True
        proofs.append(lookahead)
        return case == "original_passes" or (
            case in {"trim", "zero", "multiple_pages", "allocator_rejects"}
            and lookahead == reserved
        )

    def allocate(row, num_new_tokens, *, num_lookahead_tokens, **kwargs):
        allocations.append((row.request_id, num_new_tokens, num_lookahead_tokens))
        if case == "allocator_rejects" and row is request:
            return None
        return original(row, num_new_tokens, num_lookahead_tokens=num_lookahead_tokens, **kwargs)

    queue.target_allocation_fits_kv = fits
    scheduler._cdb_p2 = queue
    monkeypatch.setattr(scheduler.kv_cache_manager, "allocate_slots", allocate)
    batch = scheduler.schedule()
    assert proofs == expected_checks
    expected_allocations = [(following.request_id, 3, normal)]
    if reserved is not None:
        expected_allocations.insert(0, (request.request_id, 3, reserved))
    assert allocations == expected_allocations
    assert batch.scheduled_spec_decode_tokens[following.request_id] == [2, 3]
    if reserved is not None and case != "allocator_rejects":
        assert batch.scheduled_spec_decode_tokens[request.request_id] == [2, 3]
    else:
        assert request.request_id not in batch.num_scheduled_tokens
    assert request.status == RequestStatus.RUNNING
    assert following.status == RequestStatus.RUNNING
