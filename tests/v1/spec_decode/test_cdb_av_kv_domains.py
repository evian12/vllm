# SPDX-License-Identifier: Apache-2.0
"""Real allocation ownership and transactional cleanup across model domains."""
from types import SimpleNamespace as State
import pytest
import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.spec_decode.cdb_av_kv_domains import (
    DraftDomainBlockPool, byte_interval, validate_domain_ownership,
    validate_layout_records, validate_layout_ack, worker_domain_layout,
)
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue, worker_rpc


def records():
    return [dict(name=n,domain=d,pointer=p,shape=[2,10,16,1,8],
                 stride=[1280,128,8,8,1],itemsize=2)
            for n,d,p in [('t','Target',10000),('d','Draft',20000)]]


def test_real_pools_allow_same_id_but_reject_foreign_release_without_mutation():
    target=BlockPool(10,False,16);draft=DraftDomainBlockPool(10,False,16)
    a=target.get_new_blocks(1)[0];b=draft.get_new_blocks(1)[0]
    assert a.block_id==b.block_id==1 and a is not b
    validate_domain_ownership([(b.block_id,b.ref_cnt,b.is_null)],{a.block_id},10)
    before=draft.get_num_free_blocks()
    with pytest.raises(ValueError,match='foreign'):draft.free_blocks([a])
    assert draft.get_num_free_blocks()==before and a.ref_cnt==b.ref_cnt==1
    draft.free_blocks([b]);assert target.get_num_free_blocks()==8 and draft.get_num_free_blocks()==9
    with pytest.raises(ValueError):draft.free_blocks([b])
    target.free_blocks([a]);assert target.get_num_free_blocks()==9


def test_duplicate_release_transaction_rejected_before_any_free():
    p=DraftDomainBlockPool(10,False,16);b=p.get_new_blocks(1)[0]
    with pytest.raises(ValueError):p.free_blocks([b,b])
    assert b.ref_cnt==1 and p.get_num_free_blocks()==8


@pytest.mark.parametrize('states,formal', [([(1,1,False),(1,1,False)],()),
    ([(1,2,False)],()), ([(0,1,True)],()), ([(10,1,False)],()),
    ([(1,1,False)],{10}), ([(1,1,False)],{True})])
def test_bad_domain_ownership_fails_closed(states,formal):
    with pytest.raises(ValueError):validate_domain_ownership(states,formal,10)


def test_geometry_and_worker_proof_require_complete_valid_domains():
    ack=validate_layout_records(records(),10,16)
    validate_layout_ack(ack,10,16)
    for bad in [{**ack,'domains_disjoint':1},{**ack,'num_blocks':11},
                {**ack,'draft_layers':0},{**ack,'schema':True}]:
        with pytest.raises(ValueError):validate_layout_ack(bad,10,16)
    with pytest.raises(ValueError):validate_layout_ack(None,10,16)
    with pytest.raises(ValueError):validate_layout_records(records()[:1],10,16)


@pytest.mark.parametrize('change', ['alias','internal','shape','duplicate','unknown'])
def test_alias_and_unsupported_layouts_fail_closed(change):
    rows=records()
    if change=='alias':rows[1]['pointer']=10000
    if change=='internal':rows[1]['stride'][1]=0
    if change=='shape':rows[1]['shape'][1]=9
    if change=='duplicate':rows[1]['name']='t'
    if change=='unknown':rows[1]['domain']='other'
    with pytest.raises(ValueError):validate_layout_records(rows,10,16)


def test_byte_interval_handles_transposed_nonoverlapping_layout():
    assert byte_interval(100,[3,2],[1,3],2)==(100,112)
    assert byte_interval(100,[2,2],[10,1],2)==(100,124)
    with pytest.raises(ValueError):byte_interval(100,[2,2],[0,1],2)


@pytest.fixture
def queue():
    target=BlockPool(40,False,16);draft=DraftDomainBlockPool(40,False,16)
    spec=FullAttentionSpec(block_size=16,num_kv_heads=1,head_size=32,dtype=torch.bfloat16)
    held={};manager=State(block_pool=target,enable_caching=False,
        kv_cache_config=State(kv_cache_groups=[State(kv_cache_spec=spec)]),
        get_blocks=lambda rid:State(blocks=(held.get(rid,[]),)))
    q=ReuseDraftQueue.__new__(ReuseDraftQueue);q.s=State(kv_cache_manager=manager,
        connector=None,running=[],max_model_len=4096,num_lookahead_tokens=8,max_num_running_reqs=4)
    q.block_size=16;q.max_k=8;q._kv_reservation_policy='model_domains'
    q._model_domain_pool=draft;q.leases={};q.cached_leases={};q.contexts={};q.carry={};q.commits={};q.audit_leases={};q.window=0
    return q,target,draft,held


def test_complete_reservation_separates_target_and_draft_budgets(queue):
    q,target,draft,held=queue
    # Maximum8 pages each. Three requests consume24+8 margin in each pool,
    # while the shared complete policy requires48+8 >39 free pages.
    reqs=[State(request_id=str(i),num_prompt_tokens=96,max_tokens=16) for i in range(3)]
    q.s.running=reqs[:2]
    assert q.target_admission_fits_kv(reqs[2])
    q._kv_reservation_policy='complete'
    assert not q.target_admission_fits_kv(reqs[2])
    q._kv_reservation_policy='model_domains'
    draft.get_new_blocks(8);assert not q.target_admission_fits_kv(reqs[2])


def test_release_and_cached_release_use_only_draft_domain(queue):
    q,target,draft,held=queue
    t=target.get_new_blocks(1);b=draft.get_new_blocks(1)
    q.leases={'a':b};q.contexts={'a':{}};q.carry={};q.cached_leases={}
    PersistentDraftQueue.release(q,'a','cancelled')
    assert target.get_num_free_blocks()==38 and draft.get_num_free_blocks()==39
    q.cached_leases={'a':draft.get_new_blocks(2)};q.commits={'a':{}}
    q.rpc=lambda op,payload:dict(dropped=payload['ids'])
    q.discard_cached(['a'],'cancelled')
    assert target.get_num_free_blocks()==38 and draft.get_num_free_blocks()==39


def test_failed_allocation_rollback_does_not_touch_target_domain(queue):
    q,target,draft,held=queue
    target.get_new_blocks(1);blocks=draft.get_new_blocks(2);q.pending_allocations=[]
    q._rollback_allocations([blocks])
    assert target.get_num_free_blocks()==38 and draft.get_num_free_blocks()==39
    # A foreign reference stays tracked on failure; target remains intact.
    q._rollback_allocations([target.blocks[1:2]])
    assert q.pending_allocations==[target.blocks[1:2]]
    assert target.blocks[1].ref_cnt==1


def test_worker_proof_reads_actual_disjoint_tensors_and_rejects_alias():
    t=torch.zeros((2,10,16,1,8));d=torch.zeros_like(t)
    spec=FullAttentionSpec(block_size=16,num_kv_heads=1,head_size=8,dtype=t.dtype)
    runner=State(kv_cache_config=State(num_blocks=10,kv_cache_groups=[State(layer_names=['t','d'],kv_cache_spec=spec)]),
        shared_kv_cache_layers={},drafter=State(attn_layer_names=['d']),
        compilation_config=State(static_forward_context={'t':State(kv_cache=[t]),'d':State(kv_cache=[d])}))
    ack=worker_rpc(runner,'p2_kv_domains',{})
    validate_layout_ack(ack,10,16)
    assert not hasattr(runner,'_cdb_persistent_session')
    runner.compilation_config.static_forward_context['d'].kv_cache=[t]
    with pytest.raises(ValueError,match='overlap'):worker_domain_layout(runner)


def prepare_runtime_queue(q):
    q.ready={};q.inflight={};q.draft_wait={};q._draft_wait_fallbacks={}
    q._worker_boundary_ready_ids=set();q._target_selected_ready=set()
    q.window=q.target_epoch=0;q._uses_mixed_prefill=True;q.s.requests={}
    q.reconcile=lambda:None


def test_before_target_accepts_cross_domain_ids_and_rejects_foreign_objects(queue):
    q,target,draft,held=queue;prepare_runtime_queue(q)
    t=target.get_new_blocks(1);b=draft.get_new_blocks(1)
    q.leases={'a':b};q.s.running=[State(request_id='a')]
    q.s.kv_cache_manager.get_block_ids=lambda rid:[[t[0].block_id]]
    output=State(num_scheduled_tokens={},scheduled_spec_decode_tokens={},total_num_scheduled_tokens=0)
    q.before_target(output)
    q.leases={'a':t}
    with pytest.raises((ValueError,RuntimeError),match='ownership|foreign'):q.before_target(output)
    assert t[0].ref_cnt==b[0].ref_cnt==1


def test_reset_waits_for_worker_ack_and_frees_only_draft_domain(queue):
    q,target,draft,held=queue;prepare_runtime_queue(q)
    t=target.get_new_blocks(1);q.cached_leases={'a':draft.get_new_blocks(2)}
    q.rpc=lambda operation,payload:dict(reset=False,dropped=[])
    with pytest.raises(RuntimeError,match='reset failed'):q.reset()
    assert target.get_num_free_blocks()==38 and draft.get_num_free_blocks()==37
    assert 'a' in q.cached_leases
    q.rpc=lambda operation,payload:dict(reset=True,dropped=['a'])
    q.reset()
    assert target.get_num_free_blocks()==38 and draft.get_num_free_blocks()==39
    assert not q.cached_leases


@pytest.mark.parametrize('invalid', [False, True])
def test_worker_uniform_full_attention_with_different_model_head_sizes(invalid):
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    t=torch.zeros((2,10,16,1,32));d=torch.zeros((2,10,16,1,16))
    a=FullAttentionSpec(block_size=16,num_kv_heads=1,head_size=32,dtype=t.dtype)
    b=FullAttentionSpec(block_size=32 if invalid else 16,num_kv_heads=1,head_size=16,dtype=d.dtype)
    spec=UniformTypeKVCacheSpecs(block_size=16,kv_cache_specs={'t':a,'d':b})
    runner=State(kv_cache_config=State(num_blocks=10,kv_cache_groups=[State(layer_names=['t','d'],kv_cache_spec=spec)]),
        shared_kv_cache_layers={},drafter=State(attn_layer_names=['d']),
        compilation_config=State(static_forward_context={'t':State(kv_cache=[t]),'d':State(kv_cache=[d])}))
    if invalid:
        with pytest.raises(ValueError,match='full attention'):worker_domain_layout(runner)
    else:validate_layout_ack(worker_domain_layout(runner),10,16)
