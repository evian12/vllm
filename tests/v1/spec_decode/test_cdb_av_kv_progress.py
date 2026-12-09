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
    select_progress_ready, complete_reservations_fit, has_refill_demand,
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


def test_growth_matches_materialized_claims_and_permutation_oracle():
    rng = random.Random(4213)
    for _ in range(2000):
        claims = [KVClaim(str(i), rng.randrange(5), rng.randrange(5), 4, 4)
                  for i in range(rng.randrange(1, 6))]
        first = rng.choice(claims)
        grown = rng.choice(claims)
        free = (rng.randrange(12), rng.randrange(12))
        margin = rng.randrange(4)
        for target, draft in ((0, 0), (4-grown.target, 4-grown.draft)):
            order = progress_after_growth(*free, claims, grown.request_id,
                                          target=target, draft=draft,
                                          margin=margin, progress=first.request_id)
            projected = [replace(claim, target=claim.target+target, draft=claim.draft+draft)
                         if claim is grown else claim for claim in claims]
            after = (free[0]-target, free[1]-draft)
            feasible = min(after) >= 0 and oracle(after, projected, margin, first.request_id)
            assert (order is not None) == feasible
            if order is not None:
                assert order == progress_sequence(*after, projected, margin=margin,
                                                  progress=first.request_id)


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



def test_kv_claim_reuse_rereads_holdings_and_limits(queue):
    q, target, draft, held = queue
    first = q._safe_kv_claims()
    assert all(old is new for old, new in zip(first, q._safe_kv_claims(), strict=True))

    held["a"].extend(target.get_new_blocks(1))
    q.cached_leases["b"].extend(draft.get_new_blocks(1))
    changed = q._safe_kv_claims()
    assert changed[0].target == first[0].target + 1
    assert changed[1].draft == first[1].draft + 1
    assert changed[2] is first[2]

    q.s.running[2].max_tokens += 16
    assert q._safe_kv_claims()[2].max_target == changed[2].max_target + 1
    q.s.num_lookahead_tokens += 16
    assert q._safe_kv_claims()[0].max_target == changed[0].max_target + 1

    q.s.running.pop(0)
    newcomer = State(request_id="d", num_prompt_tokens=32, max_tokens=16)
    assert [claim.request_id for claim in q._safe_kv_claims(newcomer)] == ["b", "c", "d"]
    assert [claim.request_id for claim in q._safe_kv_claims()] == ["b", "c"]
    assert set(q._safe_kv_claim_cache[1]) == {"b", "c"}


def test_real_scheduler_can_prefill_fifth_long_resident_with_four_frozen(tmp_path):
    from tests.v1.core.utils import create_scheduler,create_requests
    from vllm.v1.request import RequestStatus
    from transformers import OPTConfig
    OPTConfig(max_position_embeddings=4096).save_pretrained(tmp_path)
    s=create_scheduler(model=str(tmp_path),max_num_seqs=4,max_num_batched_tokens=1024,max_model_len=4096,skip_tokenizer_init=True)
    frozen=set();checks=[]
    class Gate:
        safe_kv_enabled=True;progress_kv_enabled=True;ready={};demand=True
        def begin_target_schedule(self,budget):pass
        def can_schedule_verify(self,*args):return True
        def target_refill_demand_allows(self):return self.demand
        def target_allocation_fits_kv(self,request,n,**kw):checks.append((request.request_id,n));return True
        def target_recompute_limit(self,*args):return None
        def update_target_selection(self,*args):pass
    gate=Gate();gate.frozen=frozen;gate.preempt_protected=frozen
    s._cdb_p2=gate
    requests=create_requests(num_requests=5,num_tokens=128,max_tokens=2048)
    for req in requests:s.add_request(req)
    first=s.schedule();assert len(first.num_scheduled_tokens)==4
    for req in s.running:req.append_output_token_ids(42);frozen.add(req.request_id)
    gate.demand=False
    free=s.kv_cache_manager.block_pool.get_num_free_blocks()
    assert not s.schedule().num_scheduled_tokens
    assert len(s.running)==4 and len(s.waiting)==1 and s.kv_cache_manager.block_pool.get_num_free_blocks()==free
    gate.demand=True
    output=s.schedule()
    assert requests[4].request_id in output.num_scheduled_tokens
    assert len(s.running)==5 and len(output.num_scheduled_tokens)<=4
    assert requests[4].status==RequestStatus.RUNNING and any(rid==requests[4].request_id for rid,n in checks)


def test_full_reservations_require_both_domains_and_keep_margins():
    claims=[KVClaim('a',1,2,4,5),KVClaim('b',2,1,5,4)]
    assert complete_reservations_fit(8,8,claims,margin=2)
    assert not complete_reservations_fit(8,7,claims,margin=2)
    assert not complete_reservations_fit(7,8,claims,margin=2)
    with pytest.raises(ValueError):complete_reservations_fit(8,8,claims*2,margin=0)
    with pytest.raises(ValueError):complete_reservations_fit(True,8,claims,margin=0)


def test_fully_reserved_mode_survives_every_legal_growth_of_fixed_residents():
    rng=random.Random(4202)
    for _ in range(1000):
        claims=[]
        for i in range(6):
            maximum=[rng.randrange(1,10) for _ in range(2)]
            held=[rng.randrange(n+1) for n in maximum]
            claims.append(KVClaim(str(i),*held,*maximum))
        free=[3+sum(c.max_target-c.target for c in claims),3+sum(c.max_draft-c.draft for c in claims)]
        selected=rng.randrange(len(claims));c=claims[selected]
        growth=[rng.randrange(c.max_target-c.target+1),rng.randrange(c.max_draft-c.draft+1)]
        projected=claims.copy();projected[selected]=replace(c,target=c.target+growth[0],draft=c.draft+growth[1])
        assert complete_reservations_fit(*free,claims,margin=3)
        assert complete_reservations_fit(free[0]-growth[0],free[1]-growth[1],projected,margin=3)
        assert progress_sequence(free[0]-growth[0],free[1]-growth[1],projected,margin=3,progress='0')[0]=='0'


def test_demand_counts_existing_staging_and_reserves_contested_pin_opportunity():
    assert has_refill_demand(4,['pin','a'],['b'],progress='pin',fully_reserved=False)
    assert not has_refill_demand(4,['pin','a'],['b','c'],progress='pin',fully_reserved=False)
    assert not has_refill_demand(4,['a','b','c'],[],progress='pin',fully_reserved=False)
    assert has_refill_demand(4,['a','b'],[],progress='pin',fully_reserved=False)
    assert has_refill_demand(4,['a','b','c'],[],progress='pin',fully_reserved=True)
    # A Draft-wait pin itself accounts for its staging slot;do not count it twice.
    assert has_refill_demand(4,['a','b'],['pin'],progress='pin',fully_reserved=False)


@pytest.mark.parametrize('fully_reserved',[False,True])
def test_four_active_members_never_admit_another_context(fully_reserved):
    assert not has_refill_demand(4,['a','b','c','d'],[],progress='pin',fully_reserved=fully_reserved)


def test_full_to_contested_transition_keeps_an_actual_pin_slot():
    claims=[KVClaim(r,1,1,2,2) for r in ['pin','a','b','c']]
    assert complete_reservations_fit(7,7,claims,margin=1)
    assert has_refill_demand(4,['a','b','c'],[],progress='pin',fully_reserved=True)
    # One new long prefix changes the reservation mode. Growth remains safe,
    # but that prefix cannot take the last Active slot while the pin is Ready.
    claims.append(KVClaim('new_long',0,0,4,4))
    assert progress_after_growth(7,7,claims,'new_long',target=1,margin=1,progress='pin')
    assert not complete_reservations_fit(6,7,[*claims[:-1],replace(claims[-1],target=1)],margin=1)
    assert not can_refill_with_progress(4,['a','b','c'],[],'new_long',progress='pin')
    assert can_refill_with_progress(4,['a','b','c'],[],'pin',progress='pin')
    assert not has_refill_demand(4,['a','b','c'],['new_long'],progress='pin',fully_reserved=False)


def test_real_queue_uses_worker_ready_membership_to_open_new_prefill_demand(queue):
    q,_,_,_=queue;q.ready={};q.inflight={};q._worker_step_ready_ids=set();q._kv_progress_request_id='a'
    assert q.target_refill_demand_allows()  # one Active,two staged,one open slot
    q.s.running.append(State(request_id='d',num_prompt_tokens=240,max_tokens=16,num_computed_tokens=15,num_tokens=17))
    assert not q.target_refill_demand_allows()  # one Active,three staged
    q._worker_step_ready_ids={'a'}
    assert q.target_refill_demand_allows()  # Ready retains KV but frees execution



@pytest.mark.parametrize(
    ('enabled', 'fully_reserved', 'denied_ready', 'expected_rows'),
    [(False, False, False, 1), (True, True, False, 1),
     (True, False, False, 4), (True, False, True, 3)],
)
def test_real_scheduler_reclaims_verify_rows_from_blocked_prefill(
        tmp_path, enabled, fully_reserved, denied_ready, expected_rows):
    from transformers import OPTConfig
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.request import RequestStatus

    OPTConfig(max_position_embeddings=4096).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=1024,
        max_model_len=4096, skip_tokenizer_init=True, num_speculative_tokens=8,
    )
    requests = create_requests(num_requests=7, num_tokens=128, max_tokens=2048)
    published = requests[:4]
    prefills = requests[4:]
    for request in requests:
        scheduler.add_request(request)
    assert len(scheduler.schedule().num_scheduled_tokens) == 4
    for request in published:
        request.append_output_token_ids(42)
        request.spec_token_ids = [42, 42]
    for request in prefills:
        assert scheduler.waiting.pop_request() is request
        request.status = RequestStatus.RUNNING
        scheduler.running.append(request)

    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue._kv_reservation_policy = 'domain_refill'
    queue._reclaim_ready_rows = enabled
    queue.s = scheduler
    queue.ready = {r.request_id: {'tokens': [42, 42]} for r in published}
    queue.inflight, queue.leases, queue.draft_wait = {}, {}, {}
    queue.window = 1
    progress = published[0].request_id
    queue._kv_progress_request_id = progress
    queue._safe_kv_order = lambda: {
        r.request_id: i for i, r in enumerate([published[0], *prefills, *published[1:]])
    }
    queue._complete_domain_reservations_fit = lambda: fully_reserved
    queue.refresh_draft_wait = lambda: None
    denied_ids = {r.request_id for r in prefills}
    if denied_ready:
        denied_ids.add(published[1].request_id)
    queue.target_allocation_fits_kv = lambda request, *a, **kw: request.request_id not in denied_ids
    scheduler._cdb_p2 = queue

    result = scheduler.schedule()
    assert len(result.scheduled_spec_decode_tokens) == expected_rows
    assert next(iter(result.scheduled_spec_decode_tokens)) == progress
    assert set(result.num_scheduled_tokens) == set(result.scheduled_spec_decode_tokens)
    assert set(result.num_scheduled_tokens).isdisjoint(denied_ids)
    assert queue._target_selected_ready == set(result.scheduled_spec_decode_tokens)
    assert not result.preempted_req_ids
    assert len(scheduler.running) == 7


@pytest.mark.parametrize("produced,guard,extra_draft_hold,expected", [
    (0, False, 0, True),
    (0, True, 0, False),
    (1607, True, 0, False),
    (1608, True, 0, True),
    (1608, True, 3, False),
])
def test_prefill_cohort_protects_both_kv_domains(produced, guard, extra_draft_hold, expected):
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool

    target = BlockPool(652, False, 16)
    draft = DraftDomainBlockPool(652, False, 16)
    prompts = (1006, 632, 1061, 920)
    requests = [
        State(request_id=str(i), num_prompt_tokens=prompt, max_tokens=2048,
              num_output_tokens=produced, num_computed_tokens=prompt + produced)
        for i, prompt in enumerate(prompts[:3])
    ]
    candidate = State(request_id="new", num_prompt_tokens=prompts[3], max_tokens=2048,
                      num_output_tokens=0, num_computed_tokens=0)

    def held_pages(req):
        return (req.num_prompt_tokens + produced + 15) // 16

    target_owned = {req.request_id: target.get_new_blocks(held_pages(req)) for req in requests}
    draft_owned = {req.request_id: draft.get_new_blocks(held_pages(req)) for req in requests}
    if extra_draft_hold:
        draft.get_new_blocks(extra_draft_hold)

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._kv_reservation_policy = "domain_refill"
    q._kv_progress_request_id = requests[0].request_id
    q._preserve_prefill_kv_headroom = guard
    q.block_size = 16
    q.max_k = 8
    q.s = State(running=requests, max_model_len=4096, max_num_running_reqs=4,
                num_lookahead_tokens=8,
                kv_cache_manager=State(block_pool=target, get_blocks=lambda rid: State(
                    blocks=(target_owned.get(rid, ()),))))
    q._model_domain_pool = draft
    q.leases = {}
    q.cached_leases = draft_owned
    before = (target.get_num_free_blocks(), draft.get_num_free_blocks())
    assert q.target_allocation_fits_kv(
        candidate, candidate.num_prompt_tokens, computed=0, lookahead=0) is expected
    assert (target.get_num_free_blocks(), draft.get_num_free_blocks()) == before
    assert q.target_allocation_fits_kv(requests[0], 1)
