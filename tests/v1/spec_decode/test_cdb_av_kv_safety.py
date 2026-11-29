# SPDX-License-Identifier: Apache-2.0
"""Resource-safety checks, including exhaustive reference and actual queue hooks."""
from dataclasses import replace
from itertools import permutations, product
from types import SimpleNamespace as State

import pytest
import torch

from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.spec_decode.cdb_av_kv_safety import (
    KVClaim, safe_sequence, sequence_after_growth,
)
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue


def claim(rid, held, maximum):
    return KVClaim(rid, held, 0, maximum, 0)


def test_safe_sequence_matches_exhaustive_finish_orders():
    # Independent reference enumerates every complete order; not just examples
    # that mirror the greedy implementation. Includes unsafe circular waits.
    pairs = [(a, m) for m in range(1, 5) for a in range(m+1)]
    for a, b, c in product(pairs, repeat=3):
        claims = [claim(str(i), v[0], v[1]) for i,v in enumerate([a,b,c])]
        for free in range(6):
            possible = False
            for order in permutations(claims):
                work = free
                for request in order:
                    if request.need > work:
                        break
                    work += request.held
                else:
                    possible = True
                    break
            assert (safe_sequence(free, claims, margin=0) is not None) == possible


def test_sequence_admits_more_than_simultaneous_maximum_but_rejects_circular_growth():
    claims = [claim('a', 4, 10), claim('b', 4, 10)]
    # Neither simultaneous reservation of12 nor a zero-free strategy is used.
    assert safe_sequence(7, claims, margin=1) == ('a', 'b')
    assert sequence_after_growth(7, claims, 'b', target=1, margin=1) == ('b','a')
    # Both now need6 and only5 usable pages remain: neither can finish.
    after_b = [claims[0], replace(claims[1], target=5)]
    assert sequence_after_growth(6, after_b, 'a', target=1, margin=1) is None


def test_exact_margin_and_nonmutation():
    claims = [KVClaim('a', 2, 2, 4, 4)]
    before = claims[:]
    assert safe_sequence(5, claims, margin=1) == ('a',)
    assert safe_sequence(4, claims, margin=1) is None
    assert sequence_after_growth(5, claims, 'a', draft=2, margin=1) == ('a',)
    assert claims == before


@pytest.mark.parametrize('arguments', [(-1, [], 0), (2, [], -1), (True, [], 0),
                                      (2, [claim('a',0,1),claim('a',0,1)], 0)])
def test_invalid_ledgers_fail_closed(arguments):
    free, claims, margin = arguments
    with pytest.raises(ValueError):safe_sequence(free, claims, margin=margin)


def test_invalid_claim_and_growth_fail_closed():
    with pytest.raises(ValueError):KVClaim('a', 2, 0, 1, 0)
    with pytest.raises(ValueError):KVClaim('a', True, 0, 1, 0)
    with pytest.raises(ValueError):sequence_after_growth(2, [claim('a',1,2)], 'missing', margin=0)
    with pytest.raises(ValueError):sequence_after_growth(2, [claim('a',1,2)], 'a', target=2, margin=0)


def test_many_adversarial_growth_sequences_cannot_lose_a_finisher():
    # Real allocation state changes; failed grants must not consume anything.
    requests = [KVClaim(str(i), 1, 1, 5, 5) for i in range(4)]
    free = 12
    assert safe_sequence(free, requests, margin=2)
    completed = []
    for tick in range(1000):
        if not requests:break
        order = safe_sequence(free, requests, margin=2)
        assert order
        # First try to steal protected headroom for the last request.
        selected = requests[-1] if tick%3 else next(c for c in requests if c.request_id==order[0])
        if selected.need:
            target = int(selected.target < selected.max_target)
            draft = 1-target
            sequence = sequence_after_growth(free, requests, selected.request_id,
                                             target=target,draft=draft,margin=2)
            if sequence is not None:
                free-=1
                requests=[replace(c,target=c.target+target,draft=c.draft+draft)
                          if c is selected else c for c in requests]
        else:
            free+=selected.held
            requests.remove(selected);completed.append(selected.request_id)
    assert len(completed)==4 and free==20


@pytest.fixture
def queue():
    # Claim per request: maximum Target3 + private Draft3 pages, margin8.
    reqs = [State(request_id=rid,num_prompt_tokens=16,max_tokens=16,
                  num_computed_tokens=15,num_tokens=17) for rid in ['a','b']]
    held={'a':2,'b':1};pool=State(free=12)
    pool.get_num_free_blocks=lambda:pool.free
    spec=FullAttentionSpec(block_size=16,num_kv_heads=1,head_size=32,dtype=torch.bfloat16)
    manager=State(enable_caching=False,block_pool=pool,
        kv_cache_config=State(kv_cache_groups=[State(kv_cache_spec=spec)]),
        get_blocks=lambda rid:State(blocks=([None]*held.get(rid,0),)))
    q=ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._kv_reservation_policy='safe_sequence';q.block_size=16;q.max_k=8
    q.engine=State(async_scheduling=False);q.draft_wait_enabled=True
    q.s=State(running=reqs,requests={r.request_id:r for r in reqs},
        kv_cache_manager=manager,connector=None,max_model_len=4096,
        max_num_running_reqs=4,max_num_scheduled_tokens=1024,num_lookahead_tokens=8)
    q.leases={'a':[None]*2};q.cached_leases={'b':[None]}
    return q,pool,held


def test_queue_target_growth_includes_lookahead_and_cached_draft(queue):
    q,pool,_=queue;a,b=q.s.running
    # Free12-margin8=4; A still needs2, B4: safe. B Target +1 remains safe.
    assert q.target_allocation_fits_kv(b,2,computed=15,lookahead=8)
    assert len(q.cached_leases['b'])==1
    pool.free=10
    # B needs4, A2; lending B one would leave A2>work1 and B3>work1.
    assert not q.target_allocation_fits_kv(b,2,computed=15,lookahead=8)
    assert q.target_allocation_fits_kv(a,2,computed=15,lookahead=8)
    assert q.draft_allocation_fits_kv(a,1)
    assert not q.draft_allocation_fits_kv(b,1)


def test_new_target_admission_projects_prefill_not_full_future_claim(queue):
    q,pool,_=queue
    q.s.running=q.s.running[:1]
    newcomer=State(request_id='new',num_prompt_tokens=16,max_tokens=16,num_computed_tokens=0)
    assert q.target_allocation_fits_kv(newcomer,16,computed=0,lookahead=0)
    pool.free=10
    assert not q.target_allocation_fits_kv(newcomer,16,computed=0,lookahead=0)


def test_scheduling_and_draft_admission_follow_resource_finish_order(queue,monkeypatch):
    q,pool,_=queue
    q.s.running.reverse();pool.free=10
    monkeypatch.setattr(PersistentDraftQueue,'begin_target_schedule',lambda self,budget:None)
    monkeypatch.setattr(PersistentDraftQueue,'draft_plan_requests',lambda self:list(self.s.running))
    q.begin_target_schedule(1024)
    assert [r.request_id for r in q.s.running]==['a','b']
    assert [r.request_id for r in q.draft_plan_requests()]==['a','b']


def test_resource_wait_does_not_turn_into_ar(queue,monkeypatch):
    q,_,_=queue
    monkeypatch.setattr(PersistentDraftQueue,'draft_wait_reason',lambda self,req:'kv_resource')
    assert q.draft_wait_reason(q.s.running[0]) is None
    q._kv_reservation_policy='complete'
    assert q.draft_wait_reason(q.s.running[0])=='kv_resource'


def test_profile_rejects_unsupported_pool_and_protection_disabled(queue,monkeypatch):
    q,_,_=queue;monkeypatch.setenv('CDB_AV_RESERVE_KV_FOR_PROGRESS','1')
    q._validate_safe_kv_profile()
    q.s.kv_cache_manager.enable_caching=True
    with pytest.raises(RuntimeError,match='Safe KV sequence'):q._validate_safe_kv_profile()
    q.s.kv_cache_manager.enable_caching=False
    monkeypatch.setenv('CDB_AV_RESERVE_KV_FOR_PROGRESS','0')
    with pytest.raises(RuntimeError,match='Safe KV sequence'):q._validate_safe_kv_profile()


def test_real_scheduler_gates_waiting_and_running_growth_without_preemption(tmp_path):
    from transformers import OPTConfig
    from tests.v1.core.utils import create_scheduler, create_requests
    OPTConfig().save_pretrained(tmp_path)
    scheduler=create_scheduler(model=str(tmp_path),max_num_seqs=4,
                               max_num_batched_tokens=1024,skip_tokenizer_init=True)
    blocked=set();observed=[]
    class Gate:
        safe_kv_enabled=True
        ready={}
        frozen=set()
        preempt_protected=set()
        def begin_target_schedule(self,budget):pass
        def update_target_selection(self,selected):pass
        def can_schedule_verify(self,request,num_new_tokens):return True
        def target_recompute_limit(self,request,computed):return None
        def target_allocation_fits_kv(self,request,num_new_tokens,**kwargs):
            observed.append((request.request_id,num_new_tokens,kwargs))
            return request.request_id not in blocked
    scheduler._cdb_p2=Gate()
    requests=create_requests(num_requests=5)
    for request in requests:scheduler.add_request(request)
    blocked.add(requests[0].request_id)
    before=scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    assert not scheduler.schedule().num_scheduled_tokens
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks()==before
    assert not scheduler.running and len(scheduler.waiting)==5
    assert observed[-1][2]==dict(computed=0,lookahead=0)
    blocked.clear()
    first=scheduler.schedule()
    assert len(first.num_scheduled_tokens)==4 and len(scheduler.running)==4
    for request in scheduler.running:request.append_output_token_ids(42)
    blocked.update(r.request_id for r in scheduler.running)
    before=scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    output=scheduler.schedule()
    assert not output.num_scheduled_tokens
    assert not output.preempted_req_ids
    assert len(scheduler.running)==4 and len(scheduler.waiting)==1
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks()==before
    blocked.clear()
    assert len(scheduler.schedule().num_scheduled_tokens)==4
