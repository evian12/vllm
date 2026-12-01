# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as S
import pytest
from vllm.v1.spec_decode.cdb_av_dynamic_h import can_seal_completed_window
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftSession, PersistentDraftQueue


def config():
    return dict(steps=3,horizon=8,active_ids=[],ready_ids=['a','b'],
                leased_ids=['a','b'],prefill_pending=False,admitted_ids=[])


@pytest.mark.parametrize('steps',range(1,8))
def test_completed_cohort_can_end_at_any_actual_step(steps):
    c=config();c['steps']=steps
    assert can_seal_completed_window(**c)


@pytest.mark.parametrize('changes',[
    dict(steps=0),dict(steps=8),dict(steps=True),dict(horizon=True),
    dict(active_ids=['b']),dict(prefill_pending=True),dict(admitted_ids=['c']),
    dict(ready_ids=['a']),dict(ready_ids=[]),dict(leased_ids=['a','b','carry']),
    dict(ready_ids=['a','a']),dict(leased_ids=['a','a']),
])
def test_no_early_boundary_for_unfinished_refill_or_invalid_members(changes):
    c=config();c.update(changes)
    assert not can_seal_completed_window(**c)


def session():
    s=PersistentDraftSession.__new__(PersistentDraftSession)
    s.initialized=True;s.done=False;s.horizon=8;s.steps_completed=3
    s.active=[];s.pending_prefill=[];s.p=S(device='cpu')
    s.window=1;s.target_epoch=0;s.kv_snapshots={}
    s.members={rid:dict(ready=True,tokens=[42],context_tokens=2,fingerprint='x',
                       origin_window=1,ready_at=1.0,progress=1) for rid in ['a','b']}
    return s


def test_worker_checks_membership_and_returns_actual_h_without_changing_cap(monkeypatch):
    monkeypatch.setattr('torch.cuda.synchronize',lambda *a:None)
    s=session();r=s.boundary(effective_h=3)
    assert r['effective_h']==3 and set(x['req_id'] for x in r['records'])=={'a','b'}
    assert not r['carry'] and not s.members and s.horizon==8


@pytest.mark.parametrize('changes,effective_h',[
    ({'active':['b']},3),({'pending_prefill':['p']},3),({},2),({},True),
    ({'steps_completed':0},0),({'steps_completed':8},8),
])
def test_worker_rejects_invalid_dynamic_boundary_without_mutation(changes,effective_h):
    s=session();s.__dict__.update(changes);before=s.members.copy()
    with pytest.raises(RuntimeError,match='dynamic H'):
        s.boundary(effective_h=effective_h)
    assert s.members==before


def test_cpu_rejects_worker_h_ack_before_publishing_or_releasing():
    q=PersistentDraftQueue.__new__(PersistentDraftQueue)
    q._p3_window_open=True;q._p3_steps=3;q.horizon=8;q._dynamic_h_enabled=True
    q.reconcile=lambda:None;q.leases={'a':[object()]};before=q.leases.copy()
    q.rpc=lambda *a:dict(records=[],carry={},effective_h=2)
    with pytest.raises(RuntimeError,match='acknowledgement mismatch'):
        q.finish_window(effective_h=3)
    assert q.leases==before


def test_flag_off_keeps_original_fixed_h_contract():
    q=PersistentDraftQueue.__new__(PersistentDraftQueue)
    q._p3_window_open=True;q._p3_steps=3;q.horizon=8
    with pytest.raises(RuntimeError,match='exactly H=8'):
        q.finish_window(effective_h=3)
