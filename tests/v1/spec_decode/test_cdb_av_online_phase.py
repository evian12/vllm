# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode import cdb_av_persistent
from vllm.v1.spec_decode.cdb_av_config import validate_draft_step_status
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue, ReuseDraftSession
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


@pytest.mark.parametrize(("join", "budget", "cursor"), [
    (False, 9, 0), (True, 9, 0), (True, 3, 0), (True, 6, 1),
])
def test_online_prepared_prefill_resumes_before_reopening_admission(monkeypatch, join, budget, cursor):
    monkeypatch.setenv("CDB_AV_JOIN_CARRY_PREFILL", "1" if join else "0")
    monkeypatch.setenv("CDB_AV_INITIAL_ADMIT", "4")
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
    session.p = SimpleNamespace(
        device="cpu", num_speculative_tokens=8,
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=budget)),
    )
    plan = dict(req_id="r", prefix=prefix, blocks=[1], cap=8, fingerprint=token_fingerprint(prefix))
    assert session._prepare_mixed([plan], {"r": request})["prepared"] == ["r"]
    if cursor:
        old = session.pending_prefill[0]
        session.pending_prefill[0] = (old[0], cursor, *old[2:])
        session.members["r"]["kv_inputs"] = prefix[:cursor]
        session.members["r"]["prefill_cursor"] = cursor
    result = session.boundary(online_window=1, online_step=1)
    assert result["carry"]["r"]["prefill_cursor"] == cursor

    queue = PersistentDraftQueue.__new__(PersistentDraftQueue)
    queue.online_phase_enabled = True
    queue._online_ready_since = {}
    queue._p3_window_open = False
    queue._uses_mixed_prefill = True
    queue._join_carry_prefill = join
    queue.horizon, queue.max_k = None, 8
    queue.window, queue.target_epoch = 1, 2
    queue.s = SimpleNamespace(max_num_running_reqs=4, max_num_scheduled_tokens=budget)
    queue.carry = result["carry"]
    queue.leases = {"r": [1]}
    queue.inflight = {}
    queue.reconcile = lambda: None
    new_prefix = [7, 8, 9, 10]
    fresh = dict(req_id="fresh", prefix=new_prefix, blocks=[2], cap=8,
                 fingerprint=token_fingerprint(new_prefix))
    fresh_request = SimpleNamespace(
        prompt_token_ids=new_prefix[:-1], output_token_ids=new_prefix[-1:])
    residual = budget - (len(prefix) - cursor)
    packed = join and residual >= len(new_prefix)

    def plans():
        assert queue._cdb_admit_limit == (3 if join and residual else 0)
        if join:
            assert queue._cdb_admit_token_limit == residual
        if packed:
            queue.leases["fresh"] = [2]
            return [fresh]
        return []

    def rpc(operation, payload):
        requests = {"r": request, "fresh": fresh_request}
        if operation == "open":
            return session.open_window(payload, requests)
        assert operation == "prepare"
        return session.prepare(payload["plans"], requests)

    queue.plans, queue.rpc = plans, rpc
    assert queue.begin_window(False)
    assert not queue._cdb_pending_carry_open
    assert session.pending_prefill[0][1] == cursor
    assert session.active_member_ids() == (["r", "fresh"] if packed else ["r"])
    if join and residual < len(new_prefix):
        with pytest.raises(RuntimeError, match="Carry Prefill query budget"):
            session.prepare([fresh], {"fresh": fresh_request})
        assert session.active_member_ids() == ["r"]
    if packed:
        session.ready_records = []
        session._draft_stage_pending = None
        session.policy = "fixed"
        session._metadata = lambda block_rows, seqs, qlens, slots: (seqs, qlens, slots)
        session._forward = lambda ids, positions, metadata, indices, request_ids, phase: (
            check_joined_prefill_forward(ids, positions, metadata, indices, request_ids,
                                         phase, prefix, new_prefix, cursor)
        )
        status = session.step()
        assert status["progress"] == {"r": 1, "fresh": 1}
        assert session.members["r"]["kv_inputs"] == prefix
        assert session.members["fresh"]["kv_inputs"] == new_prefix
        assert all("prefill_cursor" not in member for member in session.members.values())


def check_joined_prefill_forward(ids, positions, metadata, indices, request_ids, phase,
                                 old, new, cursor):
    assert phase == "mixed_prefill"
    assert request_ids == ["r", "fresh"]
    assert ids.tolist() == old[cursor:] + new
    assert positions.tolist() == list(range(cursor, len(old))) + list(range(len(new)))
    assert metadata == (
        [len(old), len(new)], [len(old) - cursor, len(new)],
        list(range(16 + cursor, 16 + len(old))) + list(range(32, 32 + len(new))),
    )
    assert indices.tolist() == [len(old) - cursor - 1, len(ids) - 1]
    return torch.tensor([[0., 1.], [1., 0.]])


def test_pending_carry_admission_skips_oversized_row_without_discarding_its_cache(monkeypatch):
    monkeypatch.setenv("CDB_AV_CHUNKED_DRAFT_PREFILL", "1")
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = SimpleNamespace(
        max_num_running_reqs=4, max_num_scheduled_tokens=16, max_model_len=64)
    queue.window, queue.block_size = 4, 16
    queue._kv_reservation_policy = "domain_refill"
    queue._cdb_pending_carry_open = True
    queue._cdb_admit_limit, queue._cdb_admit_token_limit = 1, 4
    queue.acceptance_replay = None
    queue._complete_domain_reservations_fit = lambda: True
    queue.carry = {"pending": {}}
    queue.leases = {"pending": []}
    queue.ready, queue.inflight, queue.commits, queue.contexts = {}, {}, {}, {}
    block = SimpleNamespace(block_id=2, ref_cnt=1, is_null=False)
    cached = SimpleNamespace(block_id=3, ref_cnt=1, is_null=False)
    queue.cached_leases = {"large": [cached]}
    queue.history_pages = set()
    queue._model_domain_pool = SimpleNamespace(
        get_num_free_blocks=lambda: 64, get_new_blocks=lambda n: [block])
    queue.unsupported_reason = lambda request: None
    queue.resolve_k_cap = lambda request, ctx: (8, "hf")
    checked = []
    queue.draft_allocation_fits_kv = lambda request, extra: not checked.append((request.request_id, extra))

    def request(rid, count):
        return SimpleNamespace(
            request_id=rid, status=RequestStatus.RUNNING, is_finished=lambda: False,
            num_output_tokens=1, spec_token_ids=[], num_computed_tokens=count - 1,
            num_tokens=count, prompt_token_ids=[7] * (count - 1), output_token_ids=[8],
        )

    queue.draft_plan_requests = lambda: [request("large", 10), request("small", 3)]
    plans = queue.plans()
    assert [plan["req_id"] for plan in plans] == ["small"]
    assert queue.cached_leases == {"large": [cached]}
    assert queue.leases["small"] == [block]
    assert checked == [("small", 1)]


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
