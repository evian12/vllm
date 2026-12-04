# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace as State

import pytest

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode import cdb_av_target_preflight
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue
from vllm.v1.spec_decode.cdb_av_target_preflight import TargetBatchPreview, preview_target


def test_target_batch_accounts_for_each_allocation_until_the_forward():
    claims = [KVClaim("pin", 1, 0, 4, 0), KVClaim("b", 1, 0, 3, 0), KVClaim("c", 1, 0, 3, 0)]
    batch = TargetBatchPreview((5, 5), claims, margin=1, progress="pin", rows=4, tokens=8)
    batch.add("b", "verify", 3, 1)
    batch.add("c", "verify", 3, 1)
    assert batch.rows == [("verify", "b", 3)]
    assert batch.free == (4, 5) and batch.token_budget == 5
    assert claims[1].target == 1 and batch.claims["b"].target == 2


def test_preview_includes_worker_ready_and_continued_prefill():
    def running(rid, computed, tokens, spec):
        return State(
            request_id=rid, status=RequestStatus.RUNNING, is_finished=lambda: False,
            has_encoder_inputs=False, lora_request=None, num_output_placeholders=0,
            num_computed_tokens=computed, num_tokens=tokens, spec_token_ids=spec,
            num_output_tokens=int(bool(spec) or rid == "private"),
        )

    rows = [running("ready", 30, 31, [7, 8]), running("private", 30, 31, []),
            running("continue", 18, 60, [])]
    claims = [KVClaim(row.request_id, 2, 1, 8, 8) for row in rows]
    pool = State(get_num_free_blocks=lambda: 60)
    def fail_if_called(*args, **kwargs):
        pytest.fail("Preflight tried to allocate live slots")
    manager = State(enable_caching=False, block_pool=pool, allocate_slots=fail_if_called)
    s = State(
        running=rows, connector=None, ec_connector=None, kv_cache_manager=manager,
        use_pp=False, need_mamba_block_aligned_split=False,
        scheduler_config=State(policy="fcfs"), waiting=[], max_num_running_reqs=4,
        max_num_scheduled_tokens=6, num_lookahead_tokens=0, max_model_len=128,
        num_target_tokens_for_running_request=lambda req, limit: min(42, limit),
    )
    queue = State(
        s=s, progress_kv_enabled=True, inflight={}, max_k=8, block_size=16, draft_pool=pool,
        ready={"ready": {"tokens": [7, 8]}}, leases={"private": object()}, draft_wait={},
        _safe_kv_claims=lambda: claims, _live_progress_id=lambda _: "private",
    )
    status = {"ready_req_ids": ["private"], "progress": {"private": 1}}
    assert preview_target(queue, status) == (
        ("verify", "private", 2), ("verify", "ready", 3),
        ("continued_prefill", "continue", 1),
    )
    assert [claim.target for claim in claims] == [2, 2, 2]
    assert rows[1].spec_token_ids == []
    assert tuple(queue.ready) == ("ready",)


@pytest.mark.parametrize(
    ("mode", "projected", "active", "reason"),
    [
        ("gate", (), ["active"], None),
        ("gate", None, ["active"], "ready_batch"),
        ("gate", (("verify", "r", 3),), ["active"], "ready_batch"),
        ("shadow", (), ["active"], "ready_batch"),
        ("gate", (), [], "draft_drained"),
    ],
)
def test_only_proven_empty_target_can_be_deferred(monkeypatch, mode, projected, active, reason):
    monkeypatch.setenv("CDB_EXPERIMENT_TARGET_PREFLIGHT", mode)
    monkeypatch.setattr(cdb_av_target_preflight, "preview_target", lambda queue, status: projected)
    queue = PersistentDraftQueue.__new__(PersistentDraftQueue)
    queue.s = State(max_num_running_reqs=2, waiting=[])
    queue._online_last_target = float("inf")
    queue._online_prefill_wait = queue._online_ready_wait = 1.0
    queue._online_ready_since = {}
    queue.ready = {"r": {"ready_at": 0.0}}
    queue.draft_wait = {}
    queue.window = 1
    queue._p3_steps = 1
    status = {"active_req_ids": active, "ready_req_ids": ["r2"]}

    assert queue.online_target_reason(status, []) == reason


def test_target_projection_offers_same_verify_slot_for_waiting_prefill():
    from time import time

    def running(rid):
        return State(
            request_id=rid, status=RequestStatus.RUNNING, is_finished=lambda: False,
            has_encoder_inputs=False, lora_request=None, num_output_placeholders=0,
            num_computed_tokens=30, num_tokens=31, spec_token_ids=[8],
        )

    rows = [running(rid) for rid in "abcd"]
    fresh = State(
        request_id="fresh", status=RequestStatus.WAITING, num_computed_tokens=0,
        num_output_tokens=0, num_tokens=80, num_prompt_tokens=80, has_encoder_inputs=False,
        lora_request=None, arrival_time=time() - 1,
    )
    claims = [KVClaim(row.request_id, 2, 1, 8, 8) for row in rows]
    fresh_claim = KVClaim("fresh", 0, 0, 8, 8)
    pool = State(get_num_free_blocks=lambda: 60)

    class Waiting(list):
        def peek_request(self):
            return self[0]

    s = State(
        running=rows, waiting=Waiting([fresh]), max_num_running_reqs=4,
        connector=None, ec_connector=None, use_pp=False, need_mamba_block_aligned_split=False,
        kv_cache_manager=State(enable_caching=False, block_pool=pool),
        scheduler_config=State(policy="fcfs", long_prefill_token_threshold=0,
                               enable_chunked_prefill=True),
        max_num_scheduled_tokens=96, max_model_len=128, num_lookahead_tokens=0,
    )
    queue = State(
        s=s, progress_kv_enabled=True, inflight={}, max_k=8, block_size=16, draft_pool=pool,
        ready={row.request_id: {"tokens": [8]} for row in rows}, leases={}, draft_wait={},
        _safe_kv_claims=lambda req=None: [*claims, fresh_claim] if req else claims,
        _live_progress_id=lambda _: "a", _online_mix_waiting_prefill=True,
        _online_prefill_wait=.1, _preserve_prefill_kv_headroom=False,
        target_refill_demand_allows=lambda: True,
        target_allocation_fits_kv=lambda *args, **kwargs: kwargs["require_complete_reservation"],
    )
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
    queue.online_prefill_fits = (
        lambda *args, **kwargs: ReuseDraftQueue.online_prefill_fits(queue, *args, **kwargs)
    )
    status = {"ready_req_ids": [], "progress": {}}
    assert preview_target(queue, status) == tuple(("verify", rid, 2) for rid in "abcd")
    assert preview_target(queue, status, match_selection=True) == (
        ("verify", "a", 2), ("verify", "b", 2), ("verify", "c", 2),
        ("new_prefill", "fresh", 80),
    )
    assert [row.request_id for row in s.running] == list("abcd")
    assert list(queue.ready) == list("abcd") and s.waiting == [fresh]

    queue.target_allocation_fits_kv = lambda *args, **kwargs: False
    assert preview_target(queue, status, match_selection=True) == preview_target(queue, status)

    queue.target_allocation_fits_kv = lambda *args, **kwargs: True
    queue.ready = {"a": {"tokens": [8]}}
    queue.leases.update(dict.fromkeys("bcd"))
    for req in rows[1:]:
        req.spec_token_ids = []
    status = {"ready_req_ids": list("bcd"), "progress": dict.fromkeys("bcd", 1),
              "ready_in_publication_order": tuple("dbc")}
    assert preview_target(queue, status, match_selection=True, use_completion_order=True) == (
        ("verify", "a", 2), ("verify", "d", 2), ("verify", "b", 2),
        ("new_prefill", "fresh", 80),
    )

    status["ready_in_publication_order"] = ("d",)
    assert preview_target(queue, status, match_selection=True, use_completion_order=True) == (
        ("verify", "a", 2), ("verify", "d", 2), ("verify", "b", 2),
        ("new_prefill", "fresh", 80),
    )
