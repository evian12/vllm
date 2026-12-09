# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.spec_decode.cdb_av_draft_query_worker import DraftQueryWorker, next_token_hint
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftSession
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftSession
from vllm.v1.spec_decode.cdb_av_refill import RefillSession, _pack_greedy_confidence


def worker_session(monkeypatch, enabled=True, *, miss=False, bad_forward=False):
    worker = ReuseDraftSession.__new__(ReuseDraftSession)
    worker.window, worker.target_epoch, worker.steps_completed = 2, 3, 4
    worker.initialized, worker.done = True, False
    worker.block_size, worker.capacity, worker.horizon = 16, 4, None
    worker.p = SimpleNamespace(device=torch.device('cpu'), input_ids=torch.zeros(16))
    worker._draft_stage_pending = None
    worker._draft_stage_profiler = None
    worker._draft_extension_enabled = False
    worker.policy, worker.threshold = 'hf_confidence', .8
    worker.active, worker.pending_prefill = ['a', 'b'], []
    worker.counters, worker.cached = Counter(), {}
    worker.forward_count = 0
    tokens = [0] * 11 + [1, 7, 9 if miss else 8, 1]
    worker.members = {
        rid: dict(kv_inputs=list(tokens), prefix=list(tokens)+[7], blocks=blocks,
                  next_position=15, next_token=7, progress=1, cap=3, ready=False,
                  tokens=[], fingerprint=rid, source='test')
        for rid, blocks in [('a', [1, 2]), ('b', [3, 4])]
    }
    physical = torch.zeros((2, 5, 16, 1, 1))
    worker.layers = lambda: [('draft', physical)]
    worker._metadata = lambda blocks, seqs, qlens, slots: SimpleNamespace(
        max_query_len=max(qlens), num_actual_tokens=sum(qlens), slot_mapping=torch.tensor(slots))
    trace, calls = [], []
    worker._draft_query_worker = (DraftQueryWorker(16, 64, _pack_greedy_confidence,
                                                   lambda kind, **event: trace.append((kind, event)))
                                  if enabled else None)

    def forward(self, ids, positions, cad, last_indices, req_ids, phase):
        self._draft_graph_packed = None
        self.forward_count += 1
        calls.append((phase, ids.tolist(), tuple(req_ids)))
        logits = torch.full((ids.numel(), 16), -90.0)
        logits[torch.arange(ids.numel()), (ids.long() + 1) % logits.shape[1]] = 0.0
        for value, slot in zip(ids.tolist(), cad.slot_mapping.tolist(), strict=True):
            block, offset = divmod(slot, self.block_size)
            physical[:, block, offset] = value
        if bad_forward and phase == 'draft_query_pair':
            raise RuntimeError('fake FA2 failure after writes')
        return logits

    monkeypatch.setattr(RefillSession, '_forward', forward)
    return worker, physical, calls, trace


def test_actual_worker_step_preserves_two_acks_and_one_real_forward(monkeypatch):
    base, base_kv, base_calls, _ = worker_session(monkeypatch, enabled=False)
    expected = [base.step(), base.step()]
    wide, wide_kv, calls, trace = worker_session(monkeypatch)
    first = wide.step()
    assert first == expected[0] and first['steps_completed'] == 5
    assert first['active_req_ids'] == ['a', 'b']
    assert [member['kv_inputs'][-1] for member in wide.members.values()] == [7, 7]
    assert calls == [('draft_query_pair', [7, 8, 7, 8], ('a', 'b'))]
    assert wide.step() == expected[1] and wide.forward_count == 1 and base.forward_count == 2
    assert len(base_calls) == 2 and torch.equal(wide_kv, base_kv)
    assert wide.members['a']['kv_inputs'] == base.members['a']['kv_inputs']
    assert wide.members['b']['tokens'] == base.members['b']['tokens']
    assert [(kind, event['real_forward']) for kind, event in trace] == [
        ('draft_query_wide_forward', True), ('draft_query_redeemed', False)]


@pytest.mark.parametrize('operation', ('prepare', 'boundary', 'drop', 'open_window'))
def test_worker_clears_staged_slots_before_an_ownership_boundary(monkeypatch, operation):
    worker, physical, _, trace = worker_session(monkeypatch)
    worker.step()
    assert torch.any(physical[:, [2, 4], 0] != 0)

    def checked(*args, **kwargs):
        assert not torch.any(physical[:, [2, 4], 0] != 0)
        assert torch.all(physical[:, [1, 3], 15] == 7)
        return {'boundary': True}

    if operation == 'prepare':
        monkeypatch.setattr(worker, '_prepare_mixed', checked)
        monkeypatch.setattr(worker, 'validate_plan_caps', lambda _: None)
        worker.prepare([], {})
    elif operation == 'boundary':
        monkeypatch.setattr(PersistentDraftSession, operation, checked)
        worker.boundary(online_window=2, online_step=5)
    elif operation == 'drop':
        monkeypatch.setattr(PersistentDraftSession, operation, checked)
        worker.drop(['a'])
    else:
        monkeypatch.setattr(PersistentDraftSession, operation, checked)
        worker.open_window({}, {})
    assert worker._draft_query_worker.pending is None
    assert trace[-1][0] == 'draft_query_discarded'


def test_hint_miss_keeps_first_step_and_second_uses_normal_forward(monkeypatch):
    base, base_kv, _, _ = worker_session(monkeypatch, enabled=False, miss=True)
    expected = [base.step(), base.step()]
    wide, wide_kv, calls, _ = worker_session(monkeypatch, miss=True)
    assert wide.step() == expected[0]
    assert not torch.any(wide_kv[:, [2, 4], 0] != 0)
    assert wide.step() == expected[1]
    assert [phase for phase, _, _ in calls] == ['draft_query_pair', 'decode']
    assert torch.equal(wide_kv, base_kv)


def test_failed_wide_forward_clears_both_unacknowledged_positions(monkeypatch):
    worker, physical, _, _ = worker_session(monkeypatch, bad_forward=True)
    with pytest.raises(RuntimeError, match='fake FA2 failure'):
        worker.step()
    assert worker.steps_completed == 4 and not torch.any(physical)
    assert worker._draft_query_worker.pending is None


def test_same_request_hint_uses_longest_then_latest_history():
    assert next_token_hint([1, 7, 8, 1], 7) == 8
    assert next_token_hint([1, 7, 8, 1, 7, 9, 1], 7) == 9
    assert next_token_hint([1, 7], 9) is None
