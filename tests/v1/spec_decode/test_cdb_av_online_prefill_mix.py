# SPDX-License-Identifier: Apache-2.0

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue


@pytest.mark.parametrize(
    ("case", "plans_mix"),
    [("safe_aged", True), ("recent", False), ("no_demand", False),
     ("kv_denied", False), ("too_large", False), ("disabled", False)],
)
def test_online_target_mixes_first_prefill_with_verify(tmp_path, monkeypatch, case, plans_mix):
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.time.time", lambda: 10.0)
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=64,
        max_model_len=512, skip_tokenizer_init=True,
    )
    rows = create_requests(num_requests=4, num_tokens=8, max_tokens=16)
    for request in rows:
        request.append_output_token_ids([42])
        request.num_computed_tokens = 8
        request.spec_token_ids = [2, 3]
        request.status = RequestStatus.RUNNING
        scheduler.requests[request.request_id] = request
        scheduler.running.append(request)
    fresh, = create_requests(num_requests=1, num_tokens=56 if case == "too_large" else 16,
                             max_tokens=64, req_ids=["fresh"])
    fresh.arrival_time = 9.999 if case == "recent" else 9.0
    scheduler.add_request(fresh)

    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = scheduler
    queue.window = 1
    queue.online_phase_enabled = True
    queue._online_mix_waiting_prefill = case != "disabled"
    queue._online_prefill_wait = 0.1
    queue._kv_reservation_policy = "domain_refill"
    queue._kv_progress_request_id = rows[-1].request_id
    queue._safe_kv_order = lambda: {r.request_id: i for i, r in enumerate(rows[::-1])}
    queue.target_refill_demand_allows = lambda: case != "no_demand"
    queue.leases, queue.inflight, queue.draft_wait = {}, {}, {}
    queue.ready = {r.request_id: {"tokens": [2, 3], "ready_at": 1.0} for r in rows}
    checked = []

    def fits(request, n, *, computed=None, lookahead=None):
        if request is fresh:
            checked.append((n, computed, lookahead))
            return case != "kv_denied"
        return True

    queue.target_allocation_fits_kv = fits
    scheduler._cdb_p2 = queue
    batch = scheduler.schedule()
    assert rows[-1].request_id in batch.scheduled_spec_decode_tokens
    assert len(batch.scheduled_spec_decode_tokens) == (3 if plans_mix else 4)
    assert len(batch.num_scheduled_tokens) == 4
    assert bool(batch.scheduled_new_reqs) == plans_mix
    if plans_mix:
        assert batch.num_scheduled_tokens["fresh"] == 16
        assert checked == [(16, 0, 0), (16, 0, 0)]
        assert rows[-2].request_id in queue.ready
        assert rows[-2].request_id not in batch.scheduled_spec_decode_tokens
    elif case == "kv_denied":
        assert checked == [(16, 0, 0)]
    else:
        assert not checked
