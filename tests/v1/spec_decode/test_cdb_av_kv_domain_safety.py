# SPDX-License-Identifier: Apache-2.0
"""Independent permutation oracle and actual queue/allocation integration."""
from dataclasses import replace
from itertools import permutations, product
from types import SimpleNamespace as State
import random
import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim, safe_sequence
from vllm.v1.spec_decode.cdb_av_kv_domain_safety import (
    domain_safe_sequence as safe, domain_sequence_after_growth as grow,
)
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue


def oracle(free,claims,margin):
    for order in permutations(claims):
        available=[free[0]-margin,free[1]-margin]
        if min(available)<0:continue
        for c in order:
            need=(c.max_target-c.target,c.max_draft-c.draft)
            if any(need[i]>available[i] for i in range(2)):break
            available=[available[0]-need[0]+c.max_target,
                       available[1]-need[1]+c.max_draft]
        else:return True
    return False


def test_vector_proof_matches_independent_exhaustive_permutation_oracle():
    choices=[(a,m) for m in product(range(3),repeat=2)
             for a in product(*(range(n+1) for n in m))]
    for a,b in product(choices,repeat=2):
        claims=[KVClaim('a',*a[0],*a[1]),KVClaim('b',*b[0],*b[1])]
        for ft,fd in product(range(3),repeat=2):
            for margin in (0,1):
                assert (safe(ft,fd,claims,margin=margin) is not None)==oracle((ft,fd),claims,margin)
    rng=random.Random(42)
    for _ in range(2000):
        claims=[]
        for i in range(3):
            mx=tuple(rng.randrange(7) for _ in range(2))
            held=tuple(rng.randrange(n+1) for n in mx)
            claims.append(KVClaim(str(i),*held,*mx))
        free=tuple(rng.randrange(9) for _ in range(2));margin=rng.randrange(3)
        assert (safe(*free,claims,margin=margin) is not None)==oracle(free,claims,margin)


def test_domains_cannot_lend_pages_to_each_other():
    claims=[KVClaim('a',4,0,4,4),KVClaim('b',0,4,4,4)]
    assert safe_sequence(6,claims,margin=0) is not None
    assert safe(3,3,claims,margin=0) is None
    assert safe(4,3,claims,margin=0)==('b','a')


@pytest.mark.parametrize('free',[(True,2),(-1,2),(2,False),(2,-1)])
def test_invalid_free_vectors_fail_closed(free):
    with pytest.raises(ValueError):safe(*free,[],margin=0)


@pytest.mark.parametrize('kwargs',[dict(margin=-1),dict(margin=True),dict(target=True,margin=0),dict(draft=-1,margin=0)])
def test_invalid_growth_vectors_fail_closed(kwargs):
    with pytest.raises(ValueError):grow(4,4,[KVClaim('a',0,0,4,4)],'a',**kwargs)


def test_duplicate_unknown_overclaim_and_failed_projection_do_not_mutate():
    claims=[KVClaim('a',2,2,4,4)]
    before=claims[:]
    with pytest.raises(ValueError):safe(4,4,claims*2,margin=0)
    with pytest.raises(ValueError):grow(4,4,claims,'missing',margin=0)
    with pytest.raises(ValueError):grow(4,4,claims,'a',target=3,margin=0)
    assert grow(1,4,claims,'a',target=2,margin=0) is None
    assert safe(2,2,claims,margin=0)==('a',)
    assert safe(2,2,claims,margin=1) is None
    assert claims==before


def test_actual_two_pools_adversarial_growth_preserves_a_finisher_and_full_recovery():
    pools=(BlockPool(40,False,16),DraftDomainBlockPool(40,False,16))
    rows=[KVClaim(str(i),1,1,14,14) for i in range(4)]
    owned={c.request_id:[pools[0].get_new_blocks(1),pools[1].get_new_blocks(1)] for c in rows}
    completed=[];blocked=0
    for tick in range(2000):
        if not rows:break
        free=tuple(p.get_num_free_blocks() for p in pools);order=safe(*free,rows,margin=8);assert order
        # Give the first feasible finisher a turn;other requests try to take headroom.
        selected=next(c for c in rows if c.request_id==order[0]) if tick%3==0 else rows[(tick//3)%len(rows)]
        if selected.target==selected.max_target and selected.draft==selected.max_draft:
            for i,pool in enumerate(pools):pool.free_blocks(owned[selected.request_id][i])
            rows.remove(selected);completed.append(selected.request_id);continue
        index=0 if selected.target<selected.max_target else 1
        kw={'target':1} if index==0 else {'draft':1}
        after=grow(*free,rows,selected.request_id,margin=8,**kw)
        if after is None:
            blocked+=1;assert tuple(p.get_num_free_blocks() for p in pools)==free;continue
        owned[selected.request_id][index]+=pools[index].get_new_blocks(1)
        rows=[replace(c,target=c.target+int(index==0),draft=c.draft+int(index==1)) if c is selected else c for c in rows]
    assert len(completed)==4 and blocked>0
    assert [p.get_num_free_blocks() for p in pools]==[39,39]


@pytest.fixture
def queue():
    target=BlockPool(40,False,16);draft=DraftDomainBlockPool(40,False,16)
    reqs=[State(request_id=rid,num_prompt_tokens=240,max_tokens=16,
                num_computed_tokens=15,num_tokens=17) for rid in ['a','b','c']]
    held={r.request_id:target.get_new_blocks(2) for r in reqs}
    q=ReuseDraftQueue.__new__(ReuseDraftQueue);q._kv_reservation_policy='domain_sequence';q.block_size=16;q.max_k=8
    q.s=State(running=reqs,requests={r.request_id:r for r in reqs},max_model_len=4096,
              max_num_running_reqs=4,max_num_scheduled_tokens=1024,num_lookahead_tokens=8,
              kv_cache_manager=State(block_pool=target,get_blocks=lambda rid:State(blocks=(held.get(rid,[]),))))
    q._model_domain_pool=draft;q.leases={'a':draft.get_new_blocks(2)}
    q.cached_leases={r.request_id:draft.get_new_blocks(2) for r in reqs[1:]}
    return q,target,draft,held


def test_queue_growth_uses_both_real_pools_cached_claims_and_lookahead(queue):
    q,t,d,held=queue;a,b,c=q.s.running
    assert q.safe_kv_enabled and q.model_domains_enabled and q.draft_pool is d
    assert q.target_allocation_fits_kv(c,32,computed=15,lookahead=8)
    assert q.draft_allocation_fits_kv(c,1)
    # Target capacity cannot replace missing Draft headroom,or vice versa.
    extra=d.get_new_blocks(18)
    assert not q.target_allocation_fits_kv(c,32,computed=15,lookahead=8)
    d.free_blocks(extra)
    extra=t.get_new_blocks(18)
    assert not q.draft_allocation_fits_kv(c,1)
    t.free_blocks(extra)
    assert q._safe_kv_order()=={'a':0,'b':1,'c':2}
    assert all(len(bs)==2 for bs in [*held.values(),*q.leases.values(),*q.cached_leases.values()])


def test_queue_finish_order_changes_with_asymmetric_resources_and_controls_both_paths(queue,monkeypatch):
    q,t,d,held=queue
    # A holds mostlyTarget;B holds mostlyDraft;onlyB can finish with this vector.
    q.s.running=q.s.running[:2];q.s.running[0].num_prompt_tokens=16;q.s.running[1].num_prompt_tokens=16
    for bs in held.values():t.free_blocks(bs)
    held.clear();held['a']=t.get_new_blocks(2);held['b']=t.get_new_blocks(1)
    for bs in [*q.leases.values(),*q.cached_leases.values()]:d.free_blocks(bs)
    q.leases={'a':d.get_new_blocks(1)};q.cached_leases={'b':d.get_new_blocks(2)}
    # maximaTarget3/Draft3. WithTarget2 andDraft1 usable,onlyB is feasible.
    t.get_new_blocks(t.get_num_free_blocks()-10);d.get_new_blocks(d.get_num_free_blocks()-9)
    monkeypatch.setattr(PersistentDraftQueue,'begin_target_schedule',lambda self,budget:None)
    monkeypatch.setattr(PersistentDraftQueue,'draft_plan_requests',lambda self:list(self.s.running))
    q.begin_target_schedule(1024)
    assert [r.request_id for r in q.s.running]==['b','a']
    assert [r.request_id for r in q.draft_plan_requests()]==['b','a']


def test_resource_wait_never_permits_ar_for_new_policy(queue,monkeypatch):
    q,_,_,_=queue
    monkeypatch.setattr(PersistentDraftQueue,'draft_wait_reason',lambda self,req:'kv_resource')
    assert q.draft_wait_reason(q.s.running[0]) is None
    q._kv_reservation_policy='model_domains'
    assert not q.safe_kv_enabled and q.model_domains_enabled
    assert q.draft_wait_reason(q.s.running[0])=='kv_resource'


def test_existing_model_domain_release_reset_and_failed_rollback_stay_isolated(queue):
    q,t,d,_=queue
    q.contexts={};q.carry={};q.commits={};q.window=0
    free=t.get_num_free_blocks();PersistentDraftQueue.release(q,'a','cancelled')
    q.rpc=lambda op,payload:dict(dropped=payload['ids'])
    q.discard_cached(['b','c'],'ended')
    assert t.get_num_free_blocks()==free and d.get_num_free_blocks()==39
    q.pending_allocations=[];blocks=d.get_new_blocks(2);q._rollback_allocations([blocks]);assert d.get_num_free_blocks()==39
    q._rollback_allocations([t.blocks[1:2]]);assert q.pending_allocations==[t.blocks[1:2]] and t.blocks[1].ref_cnt==1
