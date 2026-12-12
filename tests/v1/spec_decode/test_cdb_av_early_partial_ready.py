from types import SimpleNamespace as State
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue, ReuseDraftSession


@pytest.mark.parametrize('count, capacity, owned, waiting, demand, keep_peer, expected', [
    (2, 4, 3, False, False, True, True), (3, 4, 3, True, False, True, True),
    (1, 4, 3, False, False, True, False), (4, 4, 3, False, False, True, False),
    (2, 2, 3, False, False, True, False), (2, 4, 1, False, False, True, False),
    (2, 4, 3, True, True, True, False), (2, 4, 3, False, False, False, False),
])
def test_partial_ready_uses_owned_pages_in_an_existing_verify(
    count, capacity, owned, waiting, demand, keep_peer, expected,
):
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.block_size = 16
    queue.ready = {'one': {'tokens': [1, 2]}}
    queue.leases = {'carry': [object(), object()]}
    queue.s = State(max_num_running_reqs=capacity, max_num_scheduled_tokens=64,
                    waiting=[object()] if waiting else [],
                    requests={'carry': State(num_tokens=16, num_computed_tokens=15,
                                             is_finished=lambda: False)},
                    kv_cache_manager=State(get_block_ids=lambda _: (list(range(owned)),)))
    queue.target_refill_demand_allows = Mock(return_value=demand)
    queue._durable_verify_batch = lambda ids, *_args, **_kwargs: list(ids if keep_peer else ids[:1])
    status = dict(ready_req_ids=['two'], active_req_ids=['carry'],
                  progress={'two': 3, 'carry': count}, delivery_active={'carry': (8, 17)})
    expected_offer = dict(request='carry', count=count) if expected else None
    assert queue._partial_ready_for_spare_verify(status) == expected_offer


@pytest.mark.parametrize('claimed_count', [2, 3])
def test_worker_publishes_only_actual_partial_candidates_without_forward(monkeypatch, claimed_count):
    synchronize = Mock()
    monkeypatch.setattr(torch.cuda, 'synchronize', synchronize)
    session = ReuseDraftSession.__new__(ReuseDraftSession)
    session.early_partial_ready = True
    session.initialized, session.done, session.horizon = True, False, None
    session.window, session.steps_completed = 1, 2
    session.active, session.pending_prefill, session.cached = ['carry'], [], {}
    session.target_epoch, session.kv_snapshots = 1, {}
    session.p = State(device='cpu')
    session.members = {'carry': dict(ready=False, progress=2, cap=8, tokens=[11, 12],
                                     prefix=[10], kv_inputs=[10, 11], context_tokens=1,
                                     fingerprint='known', origin_window=1)}
    offer = dict(request='carry', count=claimed_count)
    if claimed_count != 2:
        with pytest.raises(RuntimeError, match='Invalid partial READY'):
            session.boundary(online_window=1, online_step=2, partial_ready=offer)
        assert session.active == ['carry'] and not session.members['carry']['ready']
        synchronize.assert_not_called()
        return
    record = session.boundary(online_window=1, online_step=2, partial_ready=offer)
    assert record['partial_ready_ack'] == offer and record['records'][0]['tokens'] == [11, 12]
    assert 'carry' in session.cached and not session.active and not record['carry']
    synchronize.assert_called_once_with('cpu')
