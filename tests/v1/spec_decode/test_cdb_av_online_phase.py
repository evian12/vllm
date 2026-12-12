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


@pytest.mark.parametrize("active, ready, pending, bundle", [
    ([], ["r"], False, True), (["r"], [], False, False),
    ([], ["other"], False, False), ([], ["r"], True, False),
])
def test_solo_worker_bundles_boundary_only_after_matching_ready(active, ready, pending, bundle):
    calls = []
    status = dict(active_req_ids=active, ready_req_ids=ready, prefill_pending=pending,
                  window=2, steps_completed=3)

    def step():
        calls.append("step")
        return status.copy()

    def boundary(**kwargs):
        calls.append("boundary")
        assert kwargs == {"online_window": 2, "online_step": 3}
        return {"records": [{"req_id": "r"}], "carry": {}}

    session = SimpleNamespace(horizon=None, step=step, boundary=boundary)
    runner = SimpleNamespace(_cdb_persistent_session=session)
    result = cdb_av_persistent.worker_rpc(runner, "p2_step", {"solo_boundary_request": "r"})
    assert ("solo_boundary_ack" in result) is bundle
    assert calls == (["step", "boundary"] if bundle else ["step"])


@pytest.mark.parametrize("bundled, cancels", [(False, False), (True, False), (True, True)])
def test_solo_scheduler_validates_both_acks_and_reconciles_before_publish(bundled, cancels):
    from unittest.mock import Mock

    q = PersistentDraftQueue.__new__(PersistentDraftQueue)
    request = SimpleNamespace(request_id="r")
    q.s = SimpleNamespace(running=[request], waiting=[], max_num_running_reqs=4,
                          max_num_scheduled_tokens=128, update_draft_token_ids=Mock())
    q.window, q.target_epoch, q.horizon, q.max_k = 1, 7, None, 8
    q.online_phase_enabled, q._solo_step_boundary, q._p3_window_open = True, bundled, True
    q._p3_steps = 0
    q._uses_mixed_prefill = True
    q.ready, q.carry, q.inflight, q.draft_wait = {}, {}, {}, {}
    q.leases = {"r": [SimpleNamespace(ref_cnt=1, is_null=False)]}
    fingerprint = token_fingerprint([1, 2, 3])
    context = {"context_tokens": 3, "fingerprint": fingerprint}
    q.contexts = {"r": {"context": context}}
    q.online_target_reason = lambda status, admitted: "draft_drained"
    q.plans = lambda: []
    q.release = lambda rid, reason: q.leases.pop(rid)
    operations = []
    reconciles = []
    ack = dict(records=[dict(req_id="r", tokens=[7], window=1, ready_at=1., **context)],
               carry={}, online_window=1, online_step=1)

    def rpc(operation, payload=None):
        operations.append(operation)
        assert not q.s.update_draft_token_ids.called
        if operation == "boundary":
            assert not bundled
            return ack
        assert payload == ({"solo_boundary_request": "r"} if bundled else None)
        result = dict(window=1, steps_completed=1, remaining_steps=None,
                      pending=True, done=False, active_req_ids=[], ready_req_ids=["r"],
                      progress={"r": 1}, slots=4)
        if bundled:
            result["solo_boundary_ack"] = ack
        return result

    def reconcile():
        reconciles.append(True)
        if cancels and len(reconciles) == 2:
            q.leases.clear()

    q.rpc, q.reconcile = rpc, reconcile
    q.advance(False)
    assert operations == (["step"] if bundled else ["step", "boundary"])
    assert q.s.update_draft_token_ids.called is not cancels
    assert list(q.ready) == ([] if cancels else ["r"])
    assert not q._p3_window_open and not q.leases
