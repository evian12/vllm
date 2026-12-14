# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue, ReuseDraftSession

TICKET = ("fresh", 4, 3, 5)


@pytest.fixture
def session():
    worker = ReuseDraftSession.__new__(ReuseDraftSession)
    worker._draft_extension_enabled = True
    worker._fresh_extension_offers = (TICKET,)
    worker.window = 4
    worker.horizon = 8
    worker.steps_completed = 3
    worker.capacity = 4
    worker.block_size = 16
    worker.pending_prefill = []
    worker.active = ["normal"]
    worker.members = {"fresh": dict(ready=True, progress=5, cap=8,
                                    next_position=16, blocks=[1, 2], ready_at=1.0)}
    return worker


def test_fresh_stop_joins_existing_forward(session):
    session._extend_fresh_stop(TICKET)
    assert session.active == ["normal", "fresh"]
    assert session.members["fresh"]["extension_ready_at"] == 1.0
    assert not session.members["fresh"]["ready"]


@pytest.mark.parametrize(
    "changes",
    [
        {"_fresh_extension_offers": ()},
        {"steps_completed": 4},
        {"active": []},
        {"capacity": 1},
        {"pending_prefill": ["prefill"]},
    ],
)
def test_worker_rejects_unsafe_or_stale_extension(session, changes):
    vars(session).update(changes)
    before = list(session.active)
    with pytest.raises(RuntimeError, match="fresh stop in an existing batch"):
        session._extend_fresh_stop(TICKET)
    assert session.active == before
    assert session.members["fresh"]["ready"]


@pytest.mark.parametrize("member_changes", [{"cap": 5}, {"blocks": [1]}])
def test_worker_requires_output_and_preallocated_kv_room(session, member_changes):
    session.members["fresh"].update(member_changes)
    with pytest.raises(RuntimeError, match="fresh stop in an existing batch"):
        session._extend_fresh_stop(TICKET)


@pytest.fixture
def queue():
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.s = SimpleNamespace(
        waiting=[], max_num_scheduled_tokens=16, max_model_len=64,
        requests={"fresh": SimpleNamespace(max_tokens=32, num_output_tokens=16,
                                           num_tokens=40)},
    )
    q._draft_extension_snapshot = lambda: q.snapshot
    q.draft_allocation_fits_kv = lambda request, extra: extra == 0
    q.snapshot = (1, 2)
    q.window = 4
    q._p3_steps = 3
    q.leases = {"fresh": [1, 2]}
    return q


def offer(queue):
    queue.offer_draft_extension(dict(
        active_req_ids=["normal"], slots=1, remaining_steps=5,
        draft_extension_offers=[TICKET],
    ))


def test_queue_ticket_is_one_shot(queue):
    offer(queue)
    assert queue.take_draft_extension() == TICKET
    assert queue.take_draft_extension() is None


def test_queue_drops_ticket_after_resource_state_change(queue):
    offer(queue)
    queue.snapshot = (4, 5)
    assert queue.take_draft_extension() is None


def test_new_target_waiter_takes_priority(queue):
    offer(queue)
    queue.s.waiting.append("new")
    assert queue.take_draft_extension() is None


def test_queue_respects_existing_kv_safety_check(queue):
    queue.draft_allocation_fits_kv = lambda *_: False
    offer(queue)
    assert queue.take_draft_extension() is None


class Waiting(list):
    def peek_request(self):
        return self[0]


@pytest.fixture
def spare(queue):
    queue.s.waiting = Waiting([object()])
    queue.max_k, queue.block_size = 8, 16
    queue.online_phase_enabled = queue._draft_on_demand = True
    queue._draft_extension_enabled = queue._uses_mixed_prefill = queue.draft_wait_enabled = True
    queue._mixed_prefill_budgets = [(1, .01)]
    queue._draft_deadline = SimpleNamespace(service={"fresh": (3, 8, 7)})
    queue.s.requests["fresh"].num_computed_tokens = 39
    queue.s.requests["normal"] = SimpleNamespace(num_tokens=15)
    queue.leases = {"fresh": [1, 2, 3], "normal": [4]}
    queue.s.kv_cache_manager = SimpleNamespace(get_block_ids=lambda _: ([1, 2, 3],))
    return queue, dict(active_req_ids=["normal"], slots=3, remaining_steps=None,
                       progress={"normal": 1, "fresh": 5}, draft_extension_offers=[TICKET])


@pytest.mark.parametrize("case", ["eligible", "target", "refilled", "arrival", "before_phase"])
def test_spare_slot_respects_phase_and_refill(spare, monkeypatch, case):
    from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue

    q, status = spare
    reason = "ready_batch" if case == "target" else None
    monkeypatch.setattr(PersistentDraftQueue, "online_target_reason", lambda *_: reason)
    monkeypatch.setattr(q, "_arrival_before_drain", lambda *_: False)
    q.offer_draft_extension(status)
    if case != "before_phase":
        assert q.online_target_reason(status, ["other"] if case == "refilled" else []) == reason
    if case == "arrival":
        q.s.waiting.insert(0, object())
    assert q.take_draft_extension() == (TICKET if case == "eligible" else None)
    assert q.take_draft_extension() is None


@pytest.mark.parametrize("case", ["no_peer_room", "no_target", "no_draft", "trim", "debt",
                                  "no_yield", "limit", "stale", "pending", "page_stop"])
def test_spare_extension_requires_backing(spare, case):
    q, status = spare
    if case == "no_peer_room":
        status["progress"]["normal"] = 2
    elif case == "no_target":
        q.s.kv_cache_manager.get_block_ids = lambda _: ([1, 2],)
    elif case == "no_draft":
        q.leases["fresh"].pop()
    elif case == "trim":
        q._window_ready_trims = {"fresh": {}}
    elif case == "debt":
        q._verify_cache_debt = {"fresh": 1}
    elif case == "no_yield":
        q._draft_deadline.service["fresh"] = (3, 8, 3)
    elif case == "limit":
        q.max_k = 5
    elif case == "pending":
        status["prefill_pending"] = True
    elif case == "page_stop":
        status["page_limited_ready"] = ["other"]
    q.offer_draft_extension(status, continuing=True)
    if case == "stale":
        q.snapshot = (4, 5)
    assert q.take_draft_extension() is None
