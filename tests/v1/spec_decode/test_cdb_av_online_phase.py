# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm import SamplingParams
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode import cdb_av_kv_reuse, cdb_av_persistent
from vllm.v1.spec_decode.cdb_av_config import validate_draft_step_status
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue, ReuseDraftSession
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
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



@pytest.mark.parametrize("worker_ready", [False, True])
@pytest.mark.parametrize(
    ("target_pages", "waiting", "carry", "enabled", "shadow", "expected"),
    [
        (9, False, True, True, False, None),
        (10, False, True, True, False, "ready_wait"),
        (9, True, True, True, False, "ready_wait"),
        (9, False, False, True, False, "draft_drained"),
        (9, False, True, False, False, "ready_wait"),
        (9, False, True, False, True, "ready_wait"),
    ],
)
def test_online_phase_only_skips_target_with_no_offer_and_real_draft(
    monkeypatch, target_pages, waiting, carry, enabled, shadow, expected, worker_ready,
):
    monkeypatch.setattr(cdb_av_persistent.time, "monotonic", lambda: 2.0)
    rows = [SimpleNamespace(
        request_id=rid, status=RequestStatus.RUNNING, is_finished=lambda: False,
        has_encoder_inputs=False, num_output_placeholders=0, num_computed_tokens=29,
        num_tokens=30, spec_token_ids=[1, 2, 3] if rid == "ready" and not worker_ready else [],
        num_output_tokens=8,
    ) for rid in (("ready", "carry") if carry else ("ready",))]
    claims = [KVClaim(row.request_id, 2, 2, 4, 4) for row in rows]
    manager = SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: target_pages),
        allocate_slots=Mock(side_effect=AssertionError("phase preview allocated KV")),
    )
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = SimpleNamespace(
        use_pp=False, need_mamba_block_aligned_split=False, running=rows, waiting=["prefill"] if waiting else [],
        max_num_running_reqs=4, max_num_scheduled_tokens=64, max_model_len=512,
        num_lookahead_tokens=8, kv_cache_manager=manager,
    )
    queue._kv_reservation_policy = "domain_refill"
    queue._target_work_gate, queue._target_work_shadow = enabled, shadow
    queue.max_k, queue.block_size = 8, 16
    queue._online_ready_since, queue._online_ready_wait = {"ready": 1.0}, .05
    queue._online_last_target, queue._online_prefill_wait = 2.0, .1
    queue._model_domain_pool = SimpleNamespace(get_num_free_blocks=lambda: 10)
    queue._safe_kv_claims = lambda: claims
    queue.ready = {"ready": {"tokens": [1, 2, 3], "ready_at": 1.0}}
    queue.leases = {"carry": []} if carry else {}
    queue.inflight, queue.draft_wait, queue.window, queue._p3_steps = {}, {}, 1, 1
    status = {"ready_req_ids": (), "active_req_ids": ("carry",) if carry else ()}
    if worker_ready:
        queue.ready.clear()
        queue.leases["ready"] = []
        status.update(ready_req_ids=("ready",), progress={"ready": 3})
    assert queue.online_target_reason(status, ()) == expected
    if shadow:
        assert queue._target_work_pending == ("ready_wait", "verify_blocked")
    assert [claim.target for claim in claims] == [2] * len(rows)
    assert rows[0].spec_token_ids == ([] if worker_ready else [1, 2, 3])
    manager.allocate_slots.assert_not_called()



def test_target_work_prefill_proof_matches_waiting_head_guard():
    from vllm.v1.spec_decode.cdb_av_online_phase import waiting_prefill_is_blocked

    request = SimpleNamespace(
        request_id="waiting", status=RequestStatus.WAITING, is_finished=lambda: False,
        num_computed_tokens=0, num_output_tokens=0, has_encoder_inputs=False,
        lora_request=None,
    )
    claims = [KVClaim("waiting", 0, 0, 6, 6)]
    queue = SimpleNamespace(
        _preserve_prefill_kv_headroom=True,
        _safe_kv_claims=Mock(return_value=claims),
        _prefill_cohort_fits=Mock(side_effect=[False, True]),
        s=SimpleNamespace(
            connector=None, ec_connector=None, running=[],
            kv_cache_manager=SimpleNamespace(enable_caching=False),
            scheduler_config=SimpleNamespace(policy="fcfs"),
            waiting=SimpleNamespace(peek_request=lambda: request),
        ),
    )
    assert waiting_prefill_is_blocked(queue, (10, 10))
    queue._prefill_cohort_fits.assert_called_once_with(request, claims, 10, 10)
    assert not waiting_prefill_is_blocked(queue, (20, 20))



@pytest.mark.parametrize("joint_shadow", [False, True])
def test_empty_target_carry_fallback_reenters_draft_after_partial_commit(
        tmp_path, monkeypatch, joint_shadow):
    shadow_events = []
    monkeypatch.setattr(cdb_av_kv_reuse, "emit",
                        lambda name, **data: shadow_events.append((name, data)))
    monkeypatch.setenv("CDB_AV_CARRY_VALIDATE", "0")
    monkeypatch.setattr(cdb_av_persistent.torch.cuda, "synchronize", lambda device: None)
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=64,
        max_model_len=512, num_blocks=23, skip_tokenizer_init=True,
    )
    scheduler.num_lookahead_tokens = 8
    scheduler.num_spec_tokens = 8
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = scheduler
    scheduler._cdb_p2 = queue
    queue.window, queue.target_epoch, queue._p3_steps, queue.horizon = 1, 0, 3, None
    queue.max_k, queue.block_size = 8, 16
    queue._kv_reservation_policy = "domain_refill"
    queue.online_phase_enabled, queue._p3_window_open = True, True
    queue._carry_verify_fallback, queue.draft_wait_enabled = True, True
    queue._joint_kv_shadow = joint_shadow
    queue._online_ready_since, queue._online_ready_wait = {}, .05
    queue._online_last_target, queue._online_prefill_wait = 0, .1
    queue._model_domain_pool = DraftDomainBlockPool(23, False, 16)
    queue.leases, queue.inflight, queue.draft_wait, queue.contexts = {}, {}, {}, {}
    queue.cached_leases, queue.ready, queue.carry, queue.commits = {}, {}, {}, {}
    queue.audit_leases, queue.replay_blocks, queue.pending_allocations = {}, [], []
    queue.acceptance_replay, queue.request_average = None, None
    queue._uses_mixed_prefill, queue._draft_wait_fallbacks = True, {}

    pin, = create_requests(num_requests=1, num_tokens=16, max_tokens=96, req_ids=["carry"])
    blocked = create_requests(num_requests=3, num_tokens=16, max_tokens=128, req_ids=["a", "b", "c"])
    queue._kv_progress_request_id = pin.request_id
    drafts = [5, 6]
    for req in (pin, *blocked):
        req.sampling_params = SamplingParams(temperature=0, max_tokens=req.max_tokens)
        scheduler.kv_cache_manager.allocate_slots(req, 32)
        blocks = queue.draft_pool.get_new_blocks(2)
        req.append_output_token_ids([42] * (1 if req is pin else 16))
        req.num_computed_tokens = req.num_tokens - 1
        req.status = RequestStatus.RUNNING
        scheduler.requests[req.request_id] = req
        scheduler.running.append(req)
        prefix = list(req.prompt_token_ids) + list(req.output_token_ids)
        if req is pin:
            queue.leases[req.request_id] = blocks
            queue.contexts[req.request_id] = {
                "context": {"context_tokens": len(prefix), "fingerprint": token_fingerprint(prefix)},
                "computed": req.num_computed_tokens,
            }
        else:
            req.spec_token_ids = drafts.copy()
            queue.ready[req.request_id] = {"tokens": drafts.copy(), "ready_at": 0.0}
            queue.cached_leases[req.request_id] = blocks

    prefix = list(pin.prompt_token_ids) + list(pin.output_token_ids)
    session = ReuseDraftSession.__new__(ReuseDraftSession)
    session.initialized, session.done, session.horizon = True, False, None
    session.window, session.target_epoch, session.steps_completed = 1, 0, 3
    session.cached, session.kv_snapshots, session.pending_prefill = {}, {}, []
    session.active = [pin.request_id]
    session.p = SimpleNamespace(device="cpu")
    session.members = {pin.request_id: {
        "ready": False, "cap": 8, "progress": 2, "tokens": drafts,
        "prefix": prefix, "kv_inputs": prefix + drafts[:-1],
        "context_tokens": len(prefix), "fingerprint": token_fingerprint(prefix),
        "origin_window": 1,
    }}
    queue.rpc = lambda op, payload: session.boundary(**payload) if op == "boundary" else None

    status = {"active_req_ids": (pin.request_id,), "ready_req_ids": (),
              "progress": {pin.request_id: len(drafts)}}
    queue._online_end_reason = queue.online_target_reason(status, ())
    assert queue._online_end_reason == "ready_wait"
    assert queue._carry_verify_pending[0] == (pin.request_id, 2)
    queue.finish_window()
    assert not session.active and not queue.carry and not queue.leases
    assert session.cached[pin.request_id]["kv_inputs"] == prefix + drafts[:-1]
    assert queue.ready[pin.request_id]["tokens"] == drafts

    output = scheduler.schedule()
    assert output.scheduled_spec_decode_tokens == {pin.request_id: drafts}
    assert [(key, data) for key, data in shadow_events if "joint_kv_shadow" in key] == (
        [("p2_joint_kv_shadow_match", {"verify_rows": 1})] if joint_shadow else [])
    assert not output.preempted_req_ids
    queue.before_target(output)
    assert pin.request_id in queue.inflight and pin.request_id not in queue.ready
    scheduler.update_from_output(output, ModelRunnerOutput(
        req_ids=[pin.request_id], req_id_to_index={pin.request_id: 0},
        sampled_token_ids=[[drafts[0], 9]], logprobs=None,
        prompt_logprobs_dict={}, pooler_output=[],
    ))
    queue.refresh_draft_wait()
    assert queue.draft_wait[pin.request_id]["context"] == {
        "context_tokens": len(prefix) + 2,
        "fingerprint": token_fingerprint(prefix + [drafts[0], 9]),
    }
    assert pin.request_id not in queue.inflight and pin.request_id not in queue.carry
    assert queue.commits[pin.request_id]["generated"] == [drafts[0], 9]
    assert queue.commits[pin.request_id]["accepted"] == 1
    assert list(pin.output_token_ids) == [42, drafts[0], 9]


@pytest.mark.parametrize(
    ("budget", "fresh_limit", "fresh_rows"),
    [(14, 64, []), (24, 64, [8]), (64, 64, [16, 16]), (24, 480, [])],
)
def test_joint_target_forecast_matches_real_scheduler(
    tmp_path, monkeypatch, budget, fresh_limit, fresh_rows,
):
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=budget,
        max_model_len=512, num_blocks=64, skip_tokenizer_init=True,
    )
    verify, continued = create_requests(num_requests=2, num_tokens=16, max_tokens=32)
    fresh = create_requests(num_requests=2, num_tokens=16, max_tokens=fresh_limit,
                            req_ids=["fresh-0", "fresh-1"])
    for request, computed in ((verify, 16), (continued, 4)):
        scheduler.kv_cache_manager.allocate_slots(request, computed)
        request.num_computed_tokens = computed
        request.status = RequestStatus.RUNNING
        scheduler.requests[request.request_id] = request
        scheduler.running.append(request)
    verify.append_output_token_ids([42])
    verify.spec_token_ids = [7, 8, 9]
    for request in fresh:
        scheduler.add_request(request)

    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = scheduler
    queue.window = 1
    queue.block_size, queue.max_k = 16, 8
    queue.online_phase_enabled = True
    queue._kv_reservation_policy = "domain_refill"
    queue._model_domain_pool = DraftDomainBlockPool(26, False, 16)
    queue.leases, queue.cached_leases, queue.inflight, queue.draft_wait = {}, {}, {}, {}
    queue.ready = {verify.request_id: {"tokens": [7, 8, 9], "ready_at": 1.0}}
    queue._joint_target_shadow = queue._preserve_prefill_kv_headroom = True
    scheduler._cdb_p2 = queue

    def assert_read_only(real_forecast):
        def check(q, remaining):
            before = (q._safe_kv_claims(), tuple(q.s.waiting), tuple(verify.spec_token_ids))
            forecast = real_forecast(q, remaining)
            assert before == (q._safe_kv_claims(), tuple(q.s.waiting), tuple(verify.spec_token_ids))
            return forecast
        return check

    from vllm.v1.spec_decode import cdb_av_joint_kv
    monkeypatch.setattr(cdb_av_joint_kv, "forecast_target",
                        assert_read_only(cdb_av_joint_kv.forecast_target))
    events = []
    monkeypatch.setattr(cdb_av_kv_reuse, "emit", lambda event, **data: events.append(event))

    output = scheduler.schedule()
    assert output.scheduled_spec_decode_tokens == {verify.request_id: [7, 8, 9]}
    assert output.num_scheduled_tokens == {
        verify.request_id: 4, continued.request_id: min(12, budget - 4),
        **{req.request_id: tokens for req, tokens in zip(fresh, fresh_rows)},
    }
    assert [req.req_id for req in output.scheduled_new_reqs] == [
        req.request_id for req in fresh[:len(fresh_rows)]
    ]
    assert "p2_joint_target_mixed_match" in events
    assert "p2_joint_target_mismatch" not in events


@pytest.mark.parametrize(
    ("mode", "already_deferred", "head_tokens", "expect_defer"),
    [("shadow", False, 16, False), ("bounded", False, 16, True),
     ("bounded", True, 16, False), ("bounded", False, 2, False)],
)
def test_joint_prefill_policy_reaches_real_scheduler_and_bounds_head_wait(
    tmp_path, monkeypatch, mode, already_deferred, head_tokens, expect_defer,
):
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=64,
        max_model_len=512, num_blocks=64, skip_tokenizer_init=True,
    )
    verify = create_requests(num_requests=4, num_tokens=16, max_tokens=32)
    fresh, = create_requests(num_requests=1, num_tokens=head_tokens, max_tokens=32,
                             req_ids=["fresh"])

    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = scheduler
    queue.window = 1
    queue.block_size, queue.max_k = 16, 8
    queue.online_phase_enabled = True
    queue._kv_reservation_policy = "domain_refill"
    queue._model_domain_pool = DraftDomainBlockPool(64, False, 16)
    queue.leases, queue.cached_leases, queue.inflight, queue.draft_wait = {}, {}, {}, {}
    queue.ready = {}
    queue._online_mix_waiting_prefill = queue._preserve_prefill_kv_headroom = True
    queue._online_prefill_wait = 0
    queue._joint_prefill_policy = mode
    queue._joint_prefill_deferred = fresh.request_id if already_deferred else None
    scheduler._cdb_p2 = queue

    for request in verify:
        scheduler.kv_cache_manager.allocate_slots(request, 16)
        request.num_computed_tokens = 16
        request.append_output_token_ids([42])
        request.spec_token_ids = [7, 8, 9]
        request.sampling_params.ignore_eos = True
        request.status = RequestStatus.RUNNING
        scheduler.requests[request.request_id] = request
        scheduler.running.append(request)
        queue.ready[request.request_id] = {"tokens": [7, 8, 9], "ready_at": 1.0}
        queue.cached_leases[request.request_id] = queue.draft_pool.get_new_blocks(2)
    scheduler.add_request(fresh)

    events = []
    monkeypatch.setattr(cdb_av_kv_reuse, "emit", lambda event, **data: events.append(event))
    monkeypatch.setattr(PersistentDraftQueue, "before_target", lambda *args: None)

    output = scheduler.schedule()
    queue.before_target(output)
    assert len(output.scheduled_spec_decode_tokens) == (4 if expect_defer else 3)
    assert (fresh.request_id in output.num_scheduled_tokens) is not expect_defer
    assert (queue._joint_prefill_deferred == fresh.request_id) == expect_defer
    assert ("p2_joint_prefill_favors_verify" in events) == (head_tokens > 4)
    assert ("p2_joint_prefill_deferred" in events) == expect_defer
    assert ("p2_joint_prefill_deferred_head_admitted" in events) == already_deferred
    assert "p2_joint_prefill_matched" in events
    assert "p2_joint_prefill_mismatch" not in events
