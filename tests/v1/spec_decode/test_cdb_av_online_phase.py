# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode import cdb_av_persistent
from vllm.v1.spec_decode.cdb_av_config import validate_draft_step_status
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftSession
from vllm.v1.spec_decode.cdb_av_online_phase import target_reason
from vllm.v1.spec_decode.cdb_av_persistent import (
    PersistentDraftQueue,
    PersistentDraftSession,
    snapshot,
    token_fingerprint,
)


@pytest.mark.parametrize(
    ("draft_rows", "ready_rows", "ready_wait", "prefill_due", "reason"),
    [
        (0, 2, 0.00, False, "draft_drained"),
        (4, 0, 0.00, True, None),
        (2, 3, 0.01, False, None),
        (2, 4, 0.01, False, "ready_batch"),
        (3, 1, 0.06, False, "ready_wait"),
        (2, 1, 0.01, True, "prefill_wait"),
    ],
)
def test_online_phase_target_decision(
    draft_rows, ready_rows, ready_wait, prefill_due, reason,
):
    assert target_reason(
        draft_rows=draft_rows, ready_rows=ready_rows, capacity=4,
        ready_wait=ready_wait, ready_wait_limit=0.05, prefill_due=prefill_due,
    ) == reason


def test_online_worker_step_ack_is_unbounded_and_explicit():
    status = dict(window=2, steps_completed=70, remaining_steps=None,
                  pending=True, done=False)
    validate_draft_step_status(status, 2, 70, None)
    with pytest.raises(ValueError, match="Invalid expected Draft step"):
        validate_draft_step_status(status, 2, 70, 8)
    del status["remaining_steps"]
    with pytest.raises(ValueError, match="remaining_steps"):
        validate_draft_step_status(status, 2, 70, None)


def test_online_worker_carries_unfinished_request_across_target(monkeypatch):
    monkeypatch.setenv("CDB_AV_CARRY_VALIDATE", "0")
    monkeypatch.setattr(cdb_av_persistent.torch.cuda, "synchronize", lambda device: None)
    prefix = [1, 2, 3]
    session = PersistentDraftSession.__new__(PersistentDraftSession)
    session.initialized = True
    session.done = False
    session.steps_completed = 3
    session.horizon = None
    session.window = 1
    session.target_epoch = 4
    session.capacity = 4
    session.active = ["carry"]
    session.kv_snapshots = {}
    session.p = SimpleNamespace(device="cpu", num_speculative_tokens=8)
    session.members = {
        "carry": dict(req_id="carry", context_tokens=3, fingerprint=token_fingerprint(prefix),
                      cap=8, progress=2, next_token=6, next_position=4,
                      blocks=[1, 2], tokens=[5, 6], origin_window=1, ready=False),
        "ready": dict(context_tokens=3, fingerprint=token_fingerprint(prefix),
                      tokens=[7, 8], origin_window=1, ready=True, ready_at=1.0),
    }
    old = snapshot(session.members["carry"])
    with pytest.raises(RuntimeError, match="boundary length mismatch"):
        session.boundary(online_window=2, online_step=3)
    result = session.boundary(online_window=1, online_step=3)
    assert result["online_step"] == 3
    assert [row["req_id"] for row in result["records"]] == ["ready"]
    assert result["carry"] == {"carry": old}

    request = SimpleNamespace(prompt_token_ids=prefix[:2], output_token_ids=prefix[2:])
    ack = session.open_window(
        dict(window=2, H=None, capacity=4, max_k=8, target_epoch=5),
        {"carry": request},
    )
    assert ack["horizon"] is None and ack["window"] == 2
    assert session.active == ["carry"]
    assert snapshot(session.members["carry"]) == old


def test_online_prepared_prefill_resumes_before_reopening_admission(monkeypatch):
    monkeypatch.setenv("CDB_AV_CARRY_VALIDATE", "0")
    monkeypatch.setattr(cdb_av_persistent.torch.cuda, "synchronize", lambda device: None)
    prefix = [1, 2, 3]
    request = SimpleNamespace(prompt_token_ids=prefix[:-1], output_token_ids=prefix[-1:])
    session = ReuseDraftSession.__new__(ReuseDraftSession)
    session.initialized = True
    session.done = False
    session.steps_completed = 1
    session.horizon = None
    session.window = 1
    session.target_epoch = 1
    session.capacity = 4
    session.block_size = 16
    session.active = []
    session.pending_prefill = []
    session.members = {}
    session.cached = {}
    session.kv_snapshots = {}
    session.counters = {"reused_kv_tokens": 0, "full_prefill_tokens": 0, "full_prefill_count": 0}
    session.p = SimpleNamespace(device="cpu", num_speculative_tokens=8)
    plan = dict(req_id="r", prefix=prefix, blocks=[1], cap=8, fingerprint=token_fingerprint(prefix))
    assert session._prepare_mixed([plan], {"r": request})["prepared"] == ["r"]
    result = session.boundary(online_window=1, online_step=1)
    assert result["carry"]["r"]["prefill_cursor"] == 0

    queue = PersistentDraftQueue.__new__(PersistentDraftQueue)
    queue.online_phase_enabled = True
    queue._online_ready_since = {}
    queue._p3_window_open = False
    queue._uses_mixed_prefill = True
    queue.horizon, queue.max_k = None, 8
    queue.window, queue.target_epoch = 1, 2
    queue.s = SimpleNamespace(max_num_running_reqs=4, max_num_scheduled_tokens=1024)
    queue.carry = result["carry"]
    queue.leases = {"r": [1]}
    queue.inflight = {}
    queue.reconcile = lambda: None

    def plans():
        assert queue._cdb_admit_limit == 0
        return []

    def rpc(operation, payload):
        assert operation == "open"
        return session.open_window(payload, {"r": request})

    queue.plans, queue.rpc = plans, rpc
    assert queue.begin_window(False)
    assert session.pending_prefill[0][1] == 0
    assert session.active_member_ids() == ["r"]


@pytest.mark.parametrize("budget", [16, 28])
def test_real_target_scheduler_prioritizes_verify_and_packs_prefill(tmp_path, budget):
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=3, max_num_batched_tokens=budget,
        max_model_len=512, skip_tokenizer_init=True,
    )
    verify, in_progress, fresh = create_requests(num_requests=3, num_tokens=16, max_tokens=64)
    verify.append_output_token_ids([42])
    verify.num_computed_tokens = 16
    verify.spec_token_ids = [7, 8, 9]
    for request in (in_progress, verify):
        scheduler.requests[request.request_id] = request
        request.status = RequestStatus.RUNNING
        scheduler.running.append(request)
    scheduler.add_request(fresh)

    queue = PersistentDraftQueue.__new__(PersistentDraftQueue)
    queue.s = scheduler
    queue.window = 1
    queue.online_phase_enabled = True
    queue.leases = {}
    queue.inflight = {}
    queue.draft_wait = {}
    queue.ready = {verify.request_id: {"tokens": [7, 8, 9], "ready_at": 1.0}}
    scheduler._cdb_p2 = queue
    output = scheduler.schedule()
    assert output.scheduled_spec_decode_tokens == {verify.request_id: [7, 8, 9]}
    expected = {verify.request_id: 4, in_progress.request_id: min(16, budget - 4)}
    if budget > 20:
        expected[fresh.request_id] = budget - 20
    assert output.num_scheduled_tokens == expected


def test_engine_skips_empty_target_dispatch_while_draft_owns_phase(monkeypatch):
    monkeypatch.setenv("CDB_AV_PERSISTENT", "1")
    monkeypatch.delenv("CDB_AV_PERF_DIR", raising=False)
    queue = PersistentDraftQueue.__new__(PersistentDraftQueue)
    queue.online_phase_enabled = True
    queue._p3_window_open = True
    calls = []
    queue.reconcile = lambda: calls.append("reconcile")
    engine = SimpleNamespace(
        _cdb_persistent=queue, _process_aborts_queue=lambda: calls.append("aborts"),
    )
    assert EngineCore.step(engine) == ({}, False)
    assert calls == ["reconcile", "aborts"]
@pytest.mark.parametrize("invalid_open", [False, True])
def test_worker_fused_open_prepare_keeps_open_before_prepare(invalid_open):
    calls = []
    plans = [{"req_id": "r"}]
    requests = {"r": object()}
    opened = {"opened": True, "window": 1}

    def open_window(payload, rows):
        assert rows is requests
        calls.append("open")
        if invalid_open:
            raise RuntimeError("invalid Carry")
        return opened.copy()

    def prepare(work, rows):
        assert work is plans and rows is requests
        calls.append("prepare")
        return {"prepared": ["r"]}

    session = SimpleNamespace(open_window=open_window, prepare=prepare)
    runner = SimpleNamespace(_cdb_persistent_session=session, requests=requests)
    if invalid_open:
        with pytest.raises(RuntimeError, match="invalid Carry"):
            cdb_av_persistent.worker_rpc(runner, "p2_open_prepare", {"plans": plans})
        assert calls == ["open"]
    else:
        assert cdb_av_persistent.worker_rpc(runner, "p2_open_prepare", {"plans": plans}) == {
            **opened, "prepared": ["r"],
        }
        assert calls == ["open", "prepare"]


@pytest.mark.parametrize("mode", ["fused", "disabled", "audit", "waiting", "multiple", "priced", "wrong_open", "wrong_plan"])
def test_open_prepare_uses_both_acks_before_exposing_window(mode):
    queue = PersistentDraftQueue.__new__(PersistentDraftQueue)
    queue.window, queue.target_epoch, queue.horizon, queue.max_k = 0, 2, None, 8
    queue.s = SimpleNamespace(max_num_running_reqs=4, max_num_scheduled_tokens=128)
    queue.online_phase_enabled, queue._p3_window_open = True, False
    queue._solo_open_prepare = mode != "disabled"
    queue.s.running = [object(), object()] if mode == "multiple" else [object()]
    queue.s.waiting = [object()] if mode == "waiting" else []
    queue._priced_prefill_draft = mode == "priced"
    queue._uses_mixed_prefill = True
    queue.audit_leases = {"r": object()} if mode == "audit" else {}
    queue._online_ready_since = {}
    queue.leases, queue.carry, queue.inflight = {}, {}, {}
    queue.draft_wait = {"r": object()}
    queue.reconcile = lambda: None
    calls, rollback = [], []

    def plan():
        queue.leases["r"] = [object()]
        return [{"req_id": "r"}]

    def rpc(operation, payload):
        calls.append(operation)
        assert not queue._p3_window_open
        ack = dict(opened=True, window=2 if mode == "wrong_open" else 1,
                   horizon=None, capacity=4, max_k=8)
        if operation == "open":
            return ack
        if operation == "prepare":
            return {"prepared": ["r"]}
        assert payload["plans"] == [{"req_id": "r"}]
        prepared = [] if mode == "wrong_plan" else ["r"]
        return {**ack, "prepared": prepared}

    queue.plans, queue.rpc = plan, rpc
    queue.rollback_plans = lambda ids, reason: rollback.append((ids, reason))
    if mode.startswith("wrong"):
        with pytest.raises(RuntimeError, match="acknowledgement mismatch"):
            queue.begin_window(False)
        assert not queue._p3_window_open
        assert rollback == [(["r"], "window_prepare_failed")]
    else:
        assert queue.begin_window(False) and queue._p3_window_open
        assert rollback == []
    assert calls == (["open", "prepare"] if mode in ("disabled", "audit", "waiting", "multiple", "priced")
                     else ["open_prepare"])


@pytest.mark.parametrize("proposed, delivered, competing, temperature, expected", [
    (7, 3, False, 0, 4), (6, 1, False, 0, 2), (3, 1, False, 0, 8),
    (8, 9, False, 0, 8), (7, 3, True, 0, 8), (7, 3, False, .5, 8),
])
def test_isolated_probe_only_follows_a_real_expensive_verify_rejection(
    monkeypatch, proposed, delivered, competing, temperature, expected,
):
    from types import SimpleNamespace as NS

    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
    from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue

    monkeypatch.setattr(PersistentDraftQueue, "committed", lambda *args: None)
    request = NS(request_id="r", sampling_params=NS(temperature=temperature), is_finished=lambda: False)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._solo_recent_waste = True
    q._solo_short_probe = ("old", 2)
    q._draft_deadline = None
    q.s = NS(running=[request], waiting=[object()] if competing else [])
    q.inflight = {"r": {"fingerprint": "owned", "old_prefix": [12]}}
    q.cached_leases = {"r": [object()]}
    q.commits = {}
    q.committed(request, list(range(proposed)), list(range(delivered)))
    assert q._recent_solo_waste_cap(request, 8, "configured") == expected
    assert q._recent_solo_waste_cap(request, 8, "dynamic") == 8
    q.s.waiting = [object()]
    assert q._recent_solo_waste_cap(request, 8, "configured") == 8


@pytest.mark.parametrize(("first_commit", "allocates", "pending", "fires"), [
    (.82, True, False, True), (.80, True, False, False), (.85, True, False, False),
    (.82, False, False, False), (.82, True, True, False),
])
def test_tpot_phase_dispatch_prices_actual_draft_peer_and_owned_verify(
        monkeypatch, first_commit, allocates, pending, fires):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    from vllm.v1.spec_decode.cdb_av_draft_deadline import DraftDeadline
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    due = NS(request_id="due", num_output_tokens=14, max_tokens=30)
    peer = NS(request_id="peer")
    q.s = NS(running=[due, peer], requests={"due": due, "peer": peer},
             waiting=[], max_num_running_reqs=4, max_num_scheduled_tokens=1024)
    q.ready = {}
    q._stream_tpot_phase = .012
    q._stream_first_commit = {"due": first_commit}
    q._draft_deadline = deadline = DraftDeadline("shadow", .04, objective="joint")
    deadline.service = {"due": (4, 8, 12)}
    deadline.target_s, deadline.draft_step_s = .010, .004
    q._durable_verify_batch = Mock(return_value=["due"] if allocates else [])
    status = {"prefill_pending": pending, "active_req_ids": ["peer"],
              "ready_req_ids": ["due"], "progress": {"due": 2, "peer": 1}}
    monkeypatch.setattr("time.monotonic", lambda: 1.)
    assert q._stream_tpot_due(status, []) is fires
    if first_commit == .82 and not pending:
        q._durable_verify_batch.assert_called_once_with({"due": 2}, 1024, worker_ready={"due": 2})
    if fires:
        assert q._stream_tpot_ticket["due"] == pytest.approx(.002)


@pytest.mark.parametrize(("funded_width", "peer_pages", "fires"), [
    (1, 0, False), (2, 0, True), (2, 3, False),
])
def test_tpot_cohort_admits_overdue_flow_in_wide_batch_and_protects_funded_peer(
        monkeypatch, funded_width, peer_pages, fires):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    from vllm.v1.spec_decode.cdb_av_draft_deadline import DraftDeadline
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue

    due = NS(request_id="due", num_output_tokens=14, max_tokens=30)
    other = NS(request_id="other", num_output_tokens=15, max_tokens=30)
    peer = NS(request_id="peer", num_output_tokens=14, num_tokens=22, max_tokens=30)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.s = NS(running=[due, other, peer], requests={r.request_id: r for r in (due, other, peer)},
             waiting=[], max_num_running_reqs=4, max_num_scheduled_tokens=1024)
    q.ready = {}
    q.leases = {"peer": list(range(peer_pages))}
    q.block_size, q.max_k = 16, 8
    q._stream_tpot_phase = .012
    q._stream_tpot_cohort = True
    q._stream_first_commit = {"due": .80, "other": .90, "peer": .80}
    q._draft_deadline = deadline = DraftDeadline("shadow", .04, objective="joint")
    deadline.service = {"due": (4, 8, 12), "other": (4, 8, 12)}
    deadline.last_commit["peer"] = (.99, 2)
    deadline.target_s, deadline.draft_step_s = .010, .004
    q._durable_verify_batch = Mock(return_value=["due", "other"][:funded_width])
    status = {"active_req_ids": ["peer"], "ready_req_ids": ["due", "other"],
              "progress": {"due": 2, "other": 2, "peer": 1}}
    monkeypatch.setattr("time.monotonic", lambda: 1.)
    assert q._stream_tpot_due(status, []) is fires
    if fires:
        assert q._stream_tpot_ticket == {"due": pytest.approx(-.018)}


@pytest.mark.parametrize(("third_row_cost", "first_commit", "peer_pages", "previous_k", "fires"), [
    (.011, .80, 3, 2, False),
    (.018, .80, 3, 2, True),
    (.011, .832, 3, 2, True),
    (.011, .80, 1, 2, True),
    (.011, .80, 3, 3, True),
])
def test_overdue_verify_yields_only_to_a_profitable_backed_draft_step(
        monkeypatch, third_row_cost, first_commit, peer_pages, previous_k, fires):
    from types import SimpleNamespace as NS

    from vllm.v1.spec_decode import cdb_av_kv_reuse
    from vllm.v1.spec_decode.cdb_av_draft_deadline import DraftDeadline

    ids = ("due", "other", "peer")
    requests = {rid: NS(request_id=rid, num_output_tokens=14,
                        num_tokens=22, num_computed_tokens=21, max_tokens=30)
                for rid in ids}
    q = cdb_av_kv_reuse.ReuseDraftQueue.__new__(cdb_av_kv_reuse.ReuseDraftQueue)
    q.s = NS(running=list(requests.values()), requests=requests, waiting=[],
             max_num_running_reqs=4, max_num_scheduled_tokens=1024,
             max_model_len=4096,
             kv_cache_manager=NS(get_block_ids=lambda rid: [list(range(3))]))
    q.window, q._p3_steps = 4, 1
    q.ready, q.leases = {}, {"peer": list(range(peer_pages))}
    q.block_size, q.max_k = 16, 8
    q._stream_tpot_phase, q._online_ready_wait = .012, .025
    q._stream_tpot_cohort = True
    q._stream_first_commit = {"due": first_commit, "other": .90, "peer": .98}
    q._online_ready_since = {"due": .99, "other": .99}
    q._draft_deadline = history = DraftDeadline("shadow", .04, objective="joint")
    history.service = {"due": (4, 8, 8), "other": (4, 8, 8), "peer": (4, 8, 12)}
    history.last_commit["peer"] = (.99, previous_k)
    history.target_s, history.draft_step_s = .010, .004
    history.target_seconds_by_rows = {2: .010, 3: third_row_cost}
    q._durable_verify_batch = lambda *args, **kwargs: ["due", "other"]
    q.target_rebuild_inputs = lambda *args: 0
    status = {"active_req_ids": ["peer"], "ready_req_ids": ["due", "other"],
              "progress": {"due": 2, "other": 2, "peer": 1},
              "delivery_active": {"peer": (8, 22)}, "remaining_steps": 3}
    observed = []
    monkeypatch.setattr("time.monotonic", lambda: 1.)
    monkeypatch.setattr(cdb_av_kv_reuse, "emit", lambda event, **_: observed.append(event))
    assert q._stream_tpot_due(status, []) is fires
    assert hasattr(q, "_stream_tpot_ticket") is fires
    assert observed == ([] if fires else ["p2_stream_tpot_backed_draft_value"])
