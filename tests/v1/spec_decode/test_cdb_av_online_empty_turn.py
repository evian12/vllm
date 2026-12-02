# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue


class Pool:
    def __init__(self):
        self.free = 5

    def get_num_free_blocks(self):
        return self.free


class Waiting(list):
    def peek_request(self):
        return self[0]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("unchanged", None),
        ("draft_pages", "ready_wait"),
        ("target_pages", "ready_wait"),
        ("waiting", "ready_wait"),
        ("new_ready", "ready_wait"),
        ("new_admission", "ready_wait"),
        ("draft_drained", "draft_drained"),
        ("prefill_due", "prefill_wait"),
    ],
)
def test_empty_target_discounts_only_the_unchanged_ready_set(monkeypatch, change, reason):
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_persistent.time.monotonic", lambda: 2.0)
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_persistent.time.time", lambda: 100.0)
    queue = PersistentDraftQueue.__new__(PersistentDraftQueue)
    target, draft = Pool(), Pool()
    queue.s = SimpleNamespace(
        max_num_running_reqs=4, waiting=Waiting(),
        running=[SimpleNamespace(num_output_tokens=3)],
        kv_cache_manager=SimpleNamespace(block_pool=target),
    )
    queue._model_domain_pool = draft
    queue._online_ready_since = {}
    queue._online_ready_wait = 0.05
    queue._online_prefill_wait = 0.1
    queue._online_last_target = 2.0
    queue.ready = {"published": {"ready_at": 1.0}}
    queue.draft_wait = {}
    queue.window, queue._p3_steps = 1, 1
    queue.target_refill_demand_allows = lambda: True
    status = {"ready_req_ids": [], "active_req_ids": ["active"]}
    admitted = []
    if change == "prefill_due":
        queue.s.running = [SimpleNamespace(num_output_tokens=0, arrival_time=1.0)]
        queue._online_last_target = 1.0
    queue._online_empty_target_state = queue.online_target_state()

    if change == "draft_pages":
        draft.free += 1
    if change == "target_pages":
        target.free += 1
    if change == "waiting":
        queue.s.waiting.append(SimpleNamespace(request_id="new", arrival_time=100.0))
    if change == "new_ready":
        status["ready_req_ids"].append("fresh")
    if change == "new_admission":
        admitted.append("fresh")
    if change == "draft_drained":
        status["active_req_ids"] = []

    assert queue.online_target_reason(status, admitted) == reason
    assert list(queue.ready) == ["published"]
    if change in ("unchanged", "prefill_due", "draft_drained"):
        assert queue._online_empty_target_state is not None
    else:
        assert queue._online_empty_target_state is None
