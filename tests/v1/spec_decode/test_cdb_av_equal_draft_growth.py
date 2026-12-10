# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from tests.v1.spec_decode.test_cdb_av_draft_wait import Request
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.spec_decode.cdb_av_draft_deadline import DraftDeadline
from vllm.v1.spec_decode.cdb_av_fingerprint import token_fingerprint
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue


def make_queue(*, enabled=True, mode="active", free=12):
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    a, b, pin = (Request(name) for name in ("a", "b", "pin"))
    requests = [a, b, pin]
    target = BlockPool(1 + 9 + 16, False, 16)
    draft = DraftDomainBlockPool(1 + 6 + free, False, 16)
    target_ids = {r.request_id:target.get_new_blocks(3) for r in requests}
    queue.s = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(block_pool=target, get_blocks=lambda rid:
                                          SimpleNamespace(blocks=(target_ids[rid],))),
        running=requests, max_model_len=1024, max_num_scheduled_tokens=128,
        num_lookahead_tokens=8, max_num_running_reqs=4)
    queue.block_size, queue.max_k, queue.window = 16, 8, 1
    queue._model_domain_pool = draft
    queue._kv_reservation_policy = "domain_refill"
    queue._kv_progress_request_id = pin.request_id
    queue._draft_order_equal_growth = enabled
    queue._cdb_admit_limit, queue._cdb_admit_token_limit = 1, 128
    queue._draft_deadline = DraftDeadline(mode, .040, objective="yield")
    queue._draft_deadline.draft_step_s = .005
    queue._draft_deadline.target_s = .02
    queue._draft_deadline.target_cycle_s = .05
    queue.acceptance_replay = None
    queue.history_pages = set()
    queue.leases, queue.ready, queue.inflight, queue.carry, queue.contexts = {}, {}, {}, {}, {}
    queue.cached_leases, queue.commits = {}, {}
    queue.resolve_k_cap = lambda request, ctx: (8,"hf_confidence")
    queue.unsupported_reason = lambda request: None
    queue.draft_plan_requests = lambda: [a,b]
    for r in requests:
        r.prompt_token_ids = [1]*24
        r.num_prompt_tokens = 24
        r.num_computed_tokens = r.num_tokens - 1
        r.max_tokens = 32
        queue.cached_leases[r.request_id] = draft.get_new_blocks(2)
        queue.commits[r.request_id] = dict(old_prefix=list(r.prompt_token_ids),drafts=[7,8],
                                          generated=[3],accepted=0,
                                          source_fp=token_fingerprint(r.prompt_token_ids))
        queue._draft_deadline.observe_commit(r.request_id,1.,2, 3 if r is b else 1)
    assert draft.get_num_free_blocks() == free
    assert not queue._complete_domain_reservations_fit()
    return queue, requests


@pytest.mark.parametrize("enabled,mode,expected", [(True,"active","b"), (True,"shadow","a"),
                                                  (False,"active","a")])
def test_plan_allocates_once_and_preserves_other_leases(enabled,mode,expected):
    q,(a,b,pin) = make_queue(enabled=enabled,mode=mode)
    before = {rid:tuple(blocks) for rid,blocks in q.cached_leases.items()}
    target_free = q.s.kv_cache_manager.block_pool.get_num_free_blocks()
    reqs = [a,b]
    assert q._deadline_draft_order(reqs,"pin")[0].request_id == expected
    assert q.draft_pool.get_num_free_blocks() == 12 and not q.leases
    assert all(tuple(q.cached_leases[rid]) == blocks for rid,blocks in before.items())
    plan, = q.plans()
    assert plan["req_id"] == expected and plan["reuse"]
    assert plan.get("deadline_reordered",False) == (expected=="b")
    assert len(q.leases[expected]) == 3 and tuple(q.leases[expected][:2]) == before[expected]
    assert q.draft_pool.get_num_free_blocks() == 11
    assert q.s.kv_cache_manager.block_pool.get_num_free_blocks() == target_free
    assert all(tuple(q.cached_leases[rid]) == blocks and rid in q.commits
               for rid,blocks in before.items() if rid != expected)


@pytest.mark.parametrize("reason", ["witness","capacity","certificate","unequal","first_row_growth","audit"])
def test_growth_never_changes_constraint_or_mutates_pool(monkeypatch,reason):
    free = {"witness":10,"capacity":8}.get(reason,12)
    q,(a,b,pin) = make_queue(free=free)
    requests = [a,b]
    if reason == "certificate":
        q.commits["b"]["source_fp"] = "wrong"
    elif reason == "unequal":
        q.cached_leases["b"].extend(q.draft_pool.get_new_blocks(1))
    elif reason == "first_row_growth":
        requests = [pin,a,b]
        q._cdb_admit_limit = 2
    elif reason == "audit":
        monkeypatch.setenv("CDB_AV_REUSE_VALIDATE","1")
    available = q.draft_pool.get_num_free_blocks()
    assert q._deadline_draft_order(requests,"pin") is requests
    assert not q.leases and len(q.commits)==3
    assert q.draft_pool.get_num_free_blocks() == available
