from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.v1.engine import core


@pytest.mark.parametrize(
    "enabled,progressed,model_executed,unfinished,expected",
    [
        (True, True, False, True, [0]),
        (False, True, False, True, [0.001]),
        (True, False, False, True, [0.001]),
        (True, True, True, True, []),
        (True, True, False, False, []),
    ],
)
def test_draft_progress_yield(
    monkeypatch, enabled, progressed, model_executed, unfinished, expected,
):
    engine = object.__new__(core.EngineCoreProc)
    engine.async_scheduling = False
    engine.scheduler = SimpleNamespace(
        connector=None, ec_connector=None,
        has_unfinished_requests=lambda: unfinished,
    )
    engine._cdb_persistent = SimpleNamespace(window=1, _p3_steps=7)
    engine.output_queue = Mock()
    engine.step_fn = lambda: ({}, model_executed)
    calls = []
    monkeypatch.setattr(core, "time", SimpleNamespace(sleep=calls.append))
    monkeypatch.setenv("CDB_AV_DRAFT_PROGRESS_YIELD", str(int(enabled)))

    def post_step(executed):
        assert executed is model_executed
        if progressed:
            engine._cdb_persistent._p3_steps = 0  # H boundary closes the window.

    engine.post_step = post_step
    assert engine._process_engine_step() is model_executed
    assert calls == expected
    engine.output_queue.put_nowait.assert_not_called()


@pytest.mark.parametrize("profile", ["native", "async", "connector", "ec_connector"])
def test_unfinished_requests_retain_idle_backoff(monkeypatch, profile):
    engine = object.__new__(core.EngineCoreProc)
    engine.async_scheduling = profile == "async"
    engine.scheduler = SimpleNamespace(
        connector=object() if profile == "connector" else None,
        ec_connector=object() if profile == "ec_connector" else None,
        has_unfinished_requests=lambda: True,
    )
    if profile != "native":
        engine._cdb_persistent = SimpleNamespace(window=1, _p3_steps=0)
    engine.step_fn = lambda: ({}, False)

    def post_step(_):
        if profile != "native":
            engine._cdb_persistent._p3_steps += 1

    engine.post_step = post_step
    sleep = Mock()
    monkeypatch.setattr(core, "time", SimpleNamespace(sleep=sleep))
    monkeypatch.setenv("CDB_AV_DRAFT_PROGRESS_YIELD", "1")
    assert engine._process_engine_step() is False
    sleep.assert_called_once_with(0.001)


@pytest.mark.parametrize('head, model_executed, expected', [
    ('ADD', True, True), ('ADD', False, False),
    ('ABORT', True, False), ('UTILITY', True, False),
])
def test_settled_target_accepts_at_most_one_leading_add_before_draft(
        monkeypatch, head, model_executed, expected):
    engine = object.__new__(core.EngineCoreProc)
    engine._cdb_target_boundary_ingress = True
    engine.async_scheduling = False
    engine.scheduler = SimpleNamespace(has_unfinished_requests=lambda: False)
    engine.input_queue = core.queue.Queue()
    calls = []
    first, second = (SimpleNamespace(request_id='first'), 0), (SimpleNamespace(request_id='second'), 0)
    engine.input_queue.put_nowait((core.EngineCoreRequestType[head], first))
    engine.input_queue.put_nowait((core.EngineCoreRequestType.ADD, second))
    engine.step_fn = lambda: ({0: 'committed'} if model_executed else {}, model_executed)
    engine.output_queue = SimpleNamespace(put_nowait=lambda value: calls.append(value[1]))
    engine._handle_client_request = lambda _, payload: calls.append(payload[0].request_id)
    engine.post_step = lambda _: calls.append('draft')
    monkeypatch.setenv('CDB_AV_DRAFT_PROGRESS_YIELD', '0')
    assert engine._process_engine_step() is model_executed
    assert calls == ((['committed'] if model_executed else []) + (['first'] if expected else []) + ['draft'])
    assert engine.input_queue.qsize() == (1 if expected else 2)
    assert engine.input_queue.get_nowait()[1] == (second if expected else first)


@pytest.mark.parametrize('funded', [False, True])
def test_post_target_prefill_reopens_regular_target_only_for_funded_arrival(funded):
    engine = object.__new__(core.EngineCoreProc)
    calls = []
    engine._cdb_target_boundary_ingress = True
    engine.step_fn = lambda: ({0: 'committed'}, True)
    engine.output_queue = SimpleNamespace(put_nowait=lambda value: calls.append(value[1]))
    engine._accept_one_add_after_target = lambda: 'new'
    can_prefill = Mock(return_value=funded)
    engine._cdb_persistent = SimpleNamespace(prefill_before_next_draft=can_prefill)
    engine.post_step = lambda _: calls.append('draft')
    assert engine._process_engine_step() is True
    can_prefill.assert_called_once_with('new')
    assert calls == (['committed'] if funded else ['committed', 'draft'])


@pytest.mark.parametrize('enabled, waiting, offered', [
    (False, True, False), (True, False, False), (True, True, True),
])
def test_settled_target_checks_already_waiting_head_for_a_deadline(enabled, waiting, offered):
    engine = object.__new__(core.EngineCoreProc)
    engine._cdb_target_boundary_ingress = True
    engine._cdb_queued_prefill_deadline = enabled
    engine.scheduler = SimpleNamespace(waiting=[object()] if waiting else [])
    engine.step_fn = lambda: ({}, True)
    engine._accept_one_add_after_target = Mock(return_value=None)
    probe = Mock(return_value=True)
    engine._cdb_persistent = SimpleNamespace(prefill_before_next_draft=probe)
    engine.post_step = Mock()
    assert engine._process_engine_step()
    if offered:
        probe.assert_called_once_with(None)
        engine.post_step.assert_not_called()
    else:
        probe.assert_not_called()
        engine.post_step.assert_called_once_with(True)


@pytest.mark.parametrize("message, backed, expected", [
    ("empty", True, True), ("empty", False, False),
    ("ingress", True, False), ("abort", True, False),
    ("arrives_during_reconcile", True, False),
])
def test_inline_draft_tick_rechecks_ingress_and_reconciles(monkeypatch, message, backed, expected):
    engine = object.__new__(core.EngineCoreProc)
    engine._cdb_inline_backed_draft = True
    engine.async_scheduling = False
    engine.scheduler = SimpleNamespace(connector=None, ec_connector=None, has_unfinished_requests=lambda: True)
    engine.input_queue, engine.aborts_queue = core.queue.Queue(), core.queue.Queue()
    if message == "ingress":
        engine.input_queue.put_nowait(object())
    if message == "abort":
        engine.aborts_queue.put_nowait(object())
    engine.step_fn = lambda: ({}, False)
    draft = engine._cdb_persistent = SimpleNamespace(window=1, _p3_steps=1, advance=Mock())
    draft.can_inline_backed_draft_step = lambda: backed

    def reconcile():
        if message == "arrives_during_reconcile":
            engine.input_queue.put_nowait(object())

    draft.reconcile = Mock(side_effect=reconcile)
    engine.post_step = lambda _: setattr(draft, "_p3_steps", 2)
    sleep = Mock()
    monkeypatch.setattr(core, "time", SimpleNamespace(sleep=sleep))
    monkeypatch.setenv("CDB_AV_DRAFT_PROGRESS_YIELD", "1")
    assert engine._process_engine_step() is False
    assert draft.advance.call_count == int(expected)
    if expected:
        draft.advance.assert_called_once_with(False)
        draft.reconcile.assert_called_once()
    sleep.assert_called_once_with(0)


@pytest.mark.parametrize("position, stale, leased", [(14, False, True), (15, False, False), (14, True, False)])
def test_inline_solo_requires_a_backed_next_input(position, stale, leased):
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._draft_on_demand, q.online_phase_enabled, q._p3_window_open = True, True, True
    q.window, q.max_k, q.block_size = 2, 8, 16
    q.s = SimpleNamespace(running=[SimpleNamespace(request_id="r", num_tokens=position)], waiting=[])
    q.leases = {"r": [object()]}
    q.ready, q.inflight, q.draft_wait, q.audit_leases = {}, {}, {}, {}
    q._demand_draft_progress = (1 if stale else 2, {"r": 2})
    assert q.can_inline_backed_draft_step() is leased
