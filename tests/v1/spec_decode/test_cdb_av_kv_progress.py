# SPDX-License-Identifier: Apache-2.0
"""Pinned-resource oracle, stage opportunities and real Scheduler residency."""
from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace as State
import random
import pytest

from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from vllm.v1.spec_decode.cdb_av_kv_domain_safety import domain_safe_sequence
from vllm.v1.spec_decode.cdb_av_kv_progress import (
    progress_sequence, progress_after_growth, can_refill_with_progress,
    select_progress_ready,
)
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue


def oracle(free, claims, margin, progress):
    for order in permutations(claims):
        if progress is not None and order[0].request_id != progress:
            continue
        work = [n-margin for n in free]
        if min(work) < 0:
            continue
        for c in order:
            need = [c.max_target-c.target, c.max_draft-c.draft]
            if any(need[i] > work[i] for i in range(2)):
                break
            work = [work[i]-need[i]+[c.max_target, c.max_draft][i] for i in range(2)]
        else:
            return True
    return False


def test_pinned_sequence_matches_independent_permutation_oracle():
    rng=random.Random(4201)
    for _ in range(6000):
        claims=[]
        for i in range(rng.randrange(1,5)):
            mx=[rng.randrange(8) for _ in range(2)]
            held=[rng.randrange(n+1) for n in mx]
            claims.append(KVClaim(str(i),*held,*mx))
        free=[rng.randrange(10) for _ in range(2)];margin=rng.randrange(3)
        pin=rng.choice(claims).request_id
        assert (progress_sequence(*free,claims,margin=margin,progress=pin) is not None)==oracle(free,claims,margin,pin)


def test_ordinary_banker_may_change_finisher_but_pinned_growth_cannot():
    claims=[KVClaim('pin',1,1,4,4),KVClaim('other',3,3,4,4)]
    assert progress_sequence(3,3,claims,margin=0,progress='pin')==('pin','other')
    projected=[claims[0],replace(claims[1],target=4)]
    assert domain_safe_sequence(2,3,projected,margin=0)==('other','pin')
    assert progress_after_growth(3,3,claims,'other',target=1,margin=0,progress='pin') is None
    assert claims[1].target==3
    assert progress_after_growth(3,3,claims,'pin',target=1,margin=0,progress='pin')==('pin','other')


@pytest.mark.parametrize('kw',[dict(target=True),dict(draft=-1),dict(margin=True)])
def test_invalid_growth_fails_closed(kw):
    options=dict(margin=0,progress='pin');options.update(kw)
    with pytest.raises(ValueError):progress_after_growth(4,4,[KVClaim('pin',0,0,4,4)],'pin',**options)


def test_unknown_pin_and_overclaim_rejected():
    claims=[KVClaim('pin',1,1,4,4)]
    with pytest.raises(ValueError):progress_sequence(4,4,claims,margin=0,progress='missing')
    with pytest.raises(ValueError):progress_after_growth(4,4,claims,'pin',target=4,margin=0,progress='pin')


def test_refill_retains_finisher_opportunity_without_global_residency_bound():
    active=['long1','long2'];planned=['long3']
    assert not can_refill_with_progress(4,active,planned,'long4',progress='pin')
    assert can_refill_with_progress(4,active,planned,'pin',progress='pin')
    assert can_refill_with_progress(4,['pin','long1'],['long2'],'long3',progress='pin')
    assert not can_refill_with_progress(4,['pin','a','b','c'],[],'d',progress='pin')
    assert can_refill_with_progress(4,['a','b','c'],[],'d',progress=None)
    with pytest.raises(ValueError):can_refill_with_progress(4,['a'],['a'],'b',progress='pin')


def test_published_finisher_not_hidden_by_ready_fifo_or_four_native_prefills():
    ready=['old0','old1','old2','old3','pin']
    selected=select_progress_ready(ready,ready,[],4,costs={r:9 for r in ready},token_budget=1024,progress='pin')
    assert selected==('pin','old0','old1','old2')
    native=['prefill0','prefill1','prefill2','prefill3']
    assert select_progress_ready(native+['pin'],['pin'],[],4,costs={'pin':9},token_budget=1024,progress='pin')==('pin',)
    assert select_progress_ready(ready,ready,[],4,costs={r:9 for r in ready},token_budget=1024,progress=None)==tuple(ready[:4])


def test_real_parent_ready_selection_calls_progress_hook_with_full_candidate_cost():
    from vllm.v1.request import RequestStatus
    q=ReuseDraftQueue.__new__(ReuseDraftQueue);q._kv_reservation_policy='domain_refill'
    q._kv_progress_request_id='pin';q.inflight={};q.leases={};q.draft_wait={};q.window=1
    q.ready={rid:dict(tokens=[42]*8) for rid in ['a','b','c','d','pin']}
    q.s=State(running=[State(request_id=r,status=RequestStatus.RUNNING,is_finished=lambda:False) for r in q.ready],max_num_running_reqs=4)
    q.refresh_draft_wait=lambda:None
    PersistentDraftQueue.begin_target_schedule(q,1024)
    assert q._target_selected_ready=={'pin','a','b','c'}
    assert q.frozen=={'d'}


def test_progress_queue_keeps_pin_until_completion_then_selects_next(queue):
    q,_,_,_=queue
    q._kv_reservation_policy='domain_refill'
    assert q._safe_kv_order()=={'a':0,'b':1,'c':2}
    assert q._kv_progress_request_id=='a'
    q.s.running.reverse()
    assert list(q._safe_kv_order())[0]=='a'
    q.s.running=[r for r in q.s.running if r.request_id!='a']
    assert list(q._safe_kv_order())[0]=='c'
    assert q._kv_progress_request_id=='c'


@pytest.fixture
def queue():
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
    target=BlockPool(80,False,16);draft=DraftDomainBlockPool(80,False,16)
    reqs=[State(request_id=r,num_prompt_tokens=240,max_tokens=16,num_computed_tokens=15,num_tokens=17) for r in ['a','b','c']]
    held={r.request_id:target.get_new_blocks(2) for r in reqs}
    q=ReuseDraftQueue.__new__(ReuseDraftQueue);q._kv_reservation_policy='domain_refill';q.block_size=16;q.max_k=8
    q.s=State(running=reqs,requests={r.request_id:r for r in reqs},max_model_len=4096,max_num_running_reqs=4,max_num_scheduled_tokens=1024,num_lookahead_tokens=8,kv_cache_manager=State(block_pool=target,get_blocks=lambda rid:State(blocks=(held.get(rid,[]),))))
    q._model_domain_pool=draft;q.leases={'a':draft.get_new_blocks(2)};q.cached_leases={r.request_id:draft.get_new_blocks(2) for r in reqs[1:]}
    return q,target,draft,held


def test_real_scheduler_can_prefill_fifth_long_resident_with_four_frozen(tmp_path):
    from tests.v1.core.utils import create_scheduler,create_requests
    from vllm.v1.request import RequestStatus
    from transformers import OPTConfig
    OPTConfig().save_pretrained(tmp_path)
    s=create_scheduler(model=str(tmp_path),max_num_seqs=4,max_num_batched_tokens=1024,skip_tokenizer_init=True)
    frozen=set();checks=[]
    class Gate:
        safe_kv_enabled=True;progress_kv_enabled=True;ready={}
        def begin_target_schedule(self,budget):pass
        def can_schedule_verify(self,*args):return True
        def target_allocation_fits_kv(self,request,n,**kw):checks.append((request.request_id,n));return True
        def target_recompute_limit(self,*args):return None
        def update_target_selection(self,*args):pass
    gate=Gate();gate.frozen=frozen;gate.preempt_protected=frozen
    s._cdb_p2=gate
    requests=create_requests(num_requests=5,num_tokens=128,max_tokens=2048)
    for req in requests:s.add_request(req)
    first=s.schedule();assert len(first.num_scheduled_tokens)==4
    for req in s.running:req.append_output_token_ids(42);frozen.add(req.request_id)
    output=s.schedule()
    assert requests[4].request_id in output.num_scheduled_tokens
    assert len(s.running)==5 and len(output.num_scheduled_tokens)<=4
    assert requests[4].status==RequestStatus.RUNNING and any(rid==requests[4].request_id for rid,n in checks)
