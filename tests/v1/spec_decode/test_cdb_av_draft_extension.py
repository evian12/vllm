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

def test_queue_extension_can_share_when_waiting_cannot_use_current_refill(queue):
    queue._draft_extension_refill_gate = True
    queue.s.waiting.append("waiting")
    queue.target_refill_demand_allows = lambda: False
    offer(queue)
    assert queue.take_draft_extension() == TICKET

    offer(queue)
    queue.target_refill_demand_allows = lambda: True
    assert queue.take_draft_extension() is None
    offer(queue)
    assert queue.take_draft_extension() is None
