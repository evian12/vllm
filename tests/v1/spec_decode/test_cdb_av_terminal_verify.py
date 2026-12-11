# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue


def test_only_full_published_terminal_query_can_elide_lookahead():
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue._terminal_verify_first = True
    queue.ready = {"end": {"tokens": [23, 42]}}
    req = SimpleNamespace(request_id="end", num_tokens=32, num_computed_tokens=31,
                          max_tokens=8, num_output_tokens=7, num_output_placeholders=0,
                          spec_token_ids=[23, 42])
    assert queue.terminal_query(req, 3)
    assert not queue.terminal_query(req, 2)
    req.spec_token_ids = [42, 23]
    assert not queue.terminal_query(req, 3)
    req.spec_token_ids = [23, 42]
    req.num_output_tokens = 6
    assert not queue.terminal_query(req, 3)


def test_phase_change_requires_feasible_whole_ready_batch(monkeypatch):
    monkeypatch.setattr(PersistentDraftQueue, "online_target_reason", lambda *args: None)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._terminal_verify_first = True
    q.ready = {}
    q.max_k, q.block_size, q.window = 8, 16, 1
    req = SimpleNamespace(max_tokens=8, num_output_tokens=7, status=RequestStatus.RUNNING,
                          is_finished=lambda: False, num_tokens=32, num_computed_tokens=31,
                          num_output_placeholders=0)
    free = [13]
    pool = SimpleNamespace(get_num_free_blocks=lambda: free[0])
    q.s = SimpleNamespace(waiting=[1], max_model_len=4096, max_num_running_reqs=4,
                          num_lookahead_tokens=8, max_num_scheduled_tokens=128,
                          requests={"end": req}, kv_cache_manager=SimpleNamespace(block_pool=pool))
    monkeypatch.setattr(ReuseDraftQueue, "draft_pool", property(lambda _: pool))
    q._safe_kv_claims = lambda: [KVClaim("end", 2, 2, 4, 4), KVClaim("pin", 4, 6, 6, 8)]
    q._live_progress_id = lambda claims: "pin"
    status = dict(active_req_ids=["pin"], ready_req_ids=["end"], progress={"end": 3, "pin": 2})
    assert q.online_target_reason(status, []) == "terminal_ready_release"
    assert q.online_target_reason(status, ["new"]) is None
    free[0] = 10
    assert q.online_target_reason(status, []) is None
    req.num_output_tokens = 5
    req._cdb_recent_verify = (2, 4, 5, 6, 4, 3, 5, 1)
    q._likely_terminal_phase = True
    assert q.online_target_reason(status, []) is None
    free[0] = 14
    assert q.online_target_reason(status, []) == "terminal_ready_release"
    assert req._cdb_likely_phase_window == q.window
    assert not q.terminal_query(req, 4)
    req._cdb_recent_verify = (2,) * 8
    assert q.online_target_reason(status, []) is None
    req._cdb_recent_verify = (9,) * 8
    req.num_output_tokens = 2
    assert q.online_target_reason(status, []) is None


def test_terminal_receipt_follows_physical_target_release():
    from vllm.v1.core.sched.scheduler import Scheduler

    dispatched = {"done"}
    req = SimpleNamespace(request_id="done", is_finished=lambda: True)
    free = [10]
    def release(request):
        assert request is req and request.request_id in dispatched
        free[0] += 4
    manager = SimpleNamespace(free=release, block_pool=SimpleNamespace(
        get_num_free_blocks=lambda: free[0]))
    scheduler = SimpleNamespace(_cdb_p2=SimpleNamespace(_terminal_dispatched=dispatched),
                                kv_cache_manager=manager, requests={"done": req})
    Scheduler._free_blocks(scheduler, req)
    assert free == [14] and dispatched == set() and scheduler.requests == {}
