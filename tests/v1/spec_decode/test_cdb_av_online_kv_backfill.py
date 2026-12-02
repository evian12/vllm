# SPDX-License-Identifier: Apache-2.0

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue


@pytest.mark.parametrize(
    ("mode", "checks", "accepted"),
    [
        ("enabled", ["head", "follower"], True),
        ("disabled", ["head"], False),
        ("unsafe_follower", ["head", "follower"], False),
        ("higher_demand", [], False),
        ("different_priority", ["head"], False),
        ("larger_follower", ["head"], False),
    ],
)
def test_waiting_prefill_backfills_only_one_safe_follower(
    tmp_path, mode, checks, accepted,
):
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=128,
        max_model_len=512, skip_tokenizer_init=True,
    )

    def request(rid, prompt):
        return create_requests(
            num_requests=1, num_tokens=prompt, max_tokens=64, req_ids=[rid],
        )[0]

    head = request("head", 32)
    follower = request("follower", 40 if mode == "larger_follower" else 16)
    remaining = request("remaining", 12)
    if mode == "different_priority":
        follower.priority = 1
    for row in (head, follower, remaining):
        scheduler.add_request(row)

    queue = PersistentDraftQueue.__new__(PersistentDraftQueue)
    queue.s = scheduler
    queue.window = 1
    queue.online_phase_enabled = True
    queue.online_kv_backfill_enabled = mode != "disabled"
    queue.safe_kv_enabled = queue.progress_kv_enabled = True
    queue.leases, queue.inflight, queue.draft_wait, queue.ready = {}, {}, {}, {}
    queue.target_refill_demand_allows = lambda: mode != "higher_demand"
    tried = []
    released = False

    def fits(row, count, *, computed=None, lookahead=None):
        tried.append(row.request_id)
        return released if row is head else mode != "unsafe_follower"

    queue.target_allocation_fits_kv = fits
    scheduler._cdb_p2 = queue
    result = scheduler.schedule()
    assert tried == checks
    if not accepted:
        assert not result.num_scheduled_tokens
        assert list(scheduler.waiting) == [head, follower, remaining]
        assert not getattr(head, "_cdb_kv_backfilled", False)
        return

    assert result.num_scheduled_tokens == {"follower": 16}
    assert list(scheduler.waiting) == [head, remaining]
    assert head._cdb_kv_backfilled
    tried.clear()
    assert not scheduler.schedule().num_scheduled_tokens
    assert tried == ["head"]
    released = True
    assert scheduler.schedule().num_scheduled_tokens == {"head": 32, "remaining": 12}
