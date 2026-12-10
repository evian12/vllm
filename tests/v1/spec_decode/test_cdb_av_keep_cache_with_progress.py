# SPDX-License-Identifier: Apache-2.0
"""Exercise ReuseDraftQueue.plans at the protected Draft capacity boundary."""
from types import SimpleNamespace

import pytest

from tests.v1.spec_decode.test_cdb_av_draft_wait import Request
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.spec_decode.cdb_av_fingerprint import token_fingerprint
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue


def setup_queue(mode, with_third=False):
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    requests = [Request("finisher"), Request("waiting")]
    if with_third:
        requests.append(Request("next"))
    target = BlockPool(9 + 3 * len(requests), False, 16)
    draft = DraftDomainBlockPool(10 + 2 * len(requests), False, 16)
    target_blocks = {r.request_id: target.get_new_blocks(3) for r in requests}
    manager = SimpleNamespace(block_pool=target, get_blocks=lambda rid:
                              SimpleNamespace(blocks=(target_blocks[rid],)))
    queue.s = SimpleNamespace(running=requests, max_model_len=1024, max_num_scheduled_tokens=128,
                              max_num_running_reqs=4, num_lookahead_tokens=8,
                              kv_cache_manager=manager)
    queue._model_domain_pool = draft
    queue._kv_reservation_policy = "domain_refill"
    queue._kv_progress_request_id = "finisher"
    queue._keep_cache_with_progress = mode
    queue.block_size, queue.max_k, queue.window = 16, 8, 1
    queue._cdb_admit_limit = queue._cdb_admit_token_limit = None
    queue.acceptance_replay = None
    queue.contexts, queue.leases, queue.ready, queue.inflight, queue.carry = {}, {}, {}, {}, {}
    queue.history_pages = set()
    queue.cached_leases, queue.commits = {}, {}
    queue.draft_plan_requests = lambda: list(queue.s.running)
    queue.resolve_k_cap = lambda request, ctx: (8, "hf_confidence")
    queue.unsupported_reason = lambda request: None
    for r in requests:
        r.prompt_token_ids = [1] * 24
        r.num_prompt_tokens = len(r.prompt_token_ids)
        r.num_computed_tokens = r.num_tokens - 1
        r.max_tokens = 8 if r.request_id == "finisher" else 16
        queue.cached_leases[r.request_id] = draft.get_new_blocks(2)
        queue.commits[r.request_id] = dict(old_prefix=list(r.prompt_token_ids), drafts=[17, 18],
                                          generated=[3], accepted=0,
                                          source_fp=token_fingerprint(r.prompt_token_ids))
    assert (target.get_num_free_blocks(), draft.get_num_free_blocks()) == (8, 9)
    assert not queue._complete_domain_reservations_fit()
    return queue, draft, target_blocks


@pytest.mark.parametrize("mode", ["off", "shadow", "active"])
def test_blocked_row_and_finisher_share_a_planning_call(mode):
    q, pool, target_blocks = setup_queue(mode)
    original_ids = [b.block_id for b in q.cached_leases["waiting"]]
    cert = q.commits["waiting"]
    drops = []

    def worker(op, payload):
        assert op == "drop" and payload == {"ids": ["waiting"]}
        drops.append(op)
        assert pool.get_num_free_blocks() == 8
        return {"dropped": payload["ids"]}

    q.rpc = worker
    plans = q.plans()
    assert [p["req_id"] for p in plans] == ["finisher"]
    if mode != "active":
        assert drops == ["drop"] and "waiting" not in q.commits
        assert pool.get_num_free_blocks() == 10
        return
    assert not drops and pool.get_num_free_blocks() == 8
    assert q.commits["waiting"] is cert
    assert [b.block_id for b in q.cached_leases["waiting"]] == original_ids
    # Model an acknowledged retirement of only the finisher. Retry the waiting row.
    pool.free_blocks(q.leases.pop("finisher"))
    q.s.kv_cache_manager.block_pool.free_blocks(target_blocks.pop("finisher"))
    q.s.running = q.s.running[1:]
    q._kv_progress_request_id = "waiting"
    retried, = q.plans()
    assert retried["req_id"] == "waiting" and retried["reuse"]
    assert retried["commit"] is cert and retried["blocks"][:2] == original_ids
    assert "waiting" not in q.cached_leases


def test_retention_retries_drop_if_progress_is_no_longer_staged():
    q, pool, _ = setup_queue("active")
    assert [p["req_id"] for p in q.plans()] == ["finisher"]
    held = q.cached_leases["waiting"]
    q.rpc = lambda op, payload: {"dropped": []}
    with pytest.raises(RuntimeError, match="acknowledgement mismatch"):
        q.plans()
    assert q.cached_leases["waiting"] is held and pool.get_num_free_blocks() == 8
    assert all(b.ref_cnt == 1 for b in held)
    q.rpc = lambda op, payload: {"dropped": payload["ids"]}
    assert q.plans() == []
    assert "waiting" not in q.cached_leases and "waiting" not in q.commits
    assert pool.get_num_free_blocks() == 10 and all(b.ref_cnt == 0 for b in held)


def test_another_candidate_can_use_released_pages_in_the_same_batch():
    q, pool, _ = setup_queue("active", with_third=True)
    calls = []

    def worker(op, payload):
        assert op == "drop" and payload["ids"] == ["waiting"]
        calls.append(op)
        return {"dropped": payload["ids"]}

    q.rpc = worker
    assert [p["req_id"] for p in q.plans()] == ["finisher", "next"]
    assert calls == ["drop"] and "waiting" not in q.cached_leases
    assert pool.get_num_free_blocks() == 9
