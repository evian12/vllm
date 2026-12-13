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


def test_first_stream_trace_uses_first_token_output_with_initial_queue_event():
    from vllm.v1.engine import EngineCoreEvent, EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs

    queued = EngineCoreEvent.new_event(EngineCoreEventType.QUEUED)
    resumed = EngineCoreEvent.new_event(EngineCoreEventType.SCHEDULED)
    batch = EngineCoreOutputs(outputs=[
        EngineCoreOutput(request_id="first", new_token_ids=[0], events=[queued]),
        EngineCoreOutput(request_id="continued", new_token_ids=[9]),
        EngineCoreOutput(request_id="resumed", new_token_ids=[1], events=[resumed]),
        EngineCoreOutput(request_id="no_token", new_token_ids=[], events=[queued]),
    ])
    assert batch.first_stream_requests() == ("first",)
