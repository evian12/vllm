# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

from vllm.v1.spec_decode import cdb_av_adaptive_phase as phase


def test_expected_service_rate_responds_to_draft_speed():
    assert not phase.prefer_target(3, .02, 7, .02, .004)
    assert phase.prefer_target(3, .02, 7, .02, .04)


def test_same_request_counts_change_the_decision_with_cost_and_wait(monkeypatch):
    monkeypatch.setattr(phase, "monotonic", lambda: 10.0)
    monkeypatch.setattr(phase, "time", lambda: 10.0)
    now = (("verify", "ready", 3),)
    later = (*now, ("verify", "carry", 8))
    monkeypatch.setattr(phase, "preview_target",
                        lambda queue, status: later if len(status["ready_req_ids"]) == 2 else now)
    s = SimpleNamespace(max_num_running_reqs=4, requests={"ready": object(), "carry": object()})
    q = SimpleNamespace(s=s, max_k=8, ready={"ready": {"ready_at": 10.0}}, _online_ready_since={})
    status = {"active_req_ids": ["carry"], "ready_req_ids": ["ready"], "progress": {"carry": 7}}
    model = phase.AdaptivePhase("live")
    assert model.choose(q, status, ()) is None

    model.draft_time.add((1, False), .004)
    model.target_time.add((1, False), .02)
    model.target_time.add((2, False), .02)
    model.committed.add(2, 3)
    model.committed.add(7, 7)
    model.wait_time.add("verify", .02)
    assert model.choose(q, status, ()) is False

    q.ready["ready"]["ready_at"] = 8.0
    assert model.choose(q, status, ()) is True

    q.ready["ready"]["ready_at"] = 10.0
    model.draft_time.add((1, False), .20)
    assert model.choose(q, status, ()) is True


def test_only_observed_worker_progress_trains_ready_prediction():
    model = phase.AdaptivePhase("shadow")
    model.observe_draft({"progress": {"a": 2}, "ready_req_ids": [],
                         "active_req_ids": ["a"]}, (), 4_000_000)
    model.observe_draft({"progress": {"a": 2}, "ready_req_ids": [],
                         "active_req_ids": ["a"], "prefill_pending": True}, (), 4_000_000)
    assert model.ready_next.mean(2) is None
    assert not model.draft_time.values
    model.observe_draft({"progress": {"a": 3}, "ready_req_ids": ["a"],
                         "active_req_ids": []}, (), 4_000_000)
    assert model.ready_next.mean(2) == 1
    assert model.draft_time.shape_time(1, True) == .004



def test_pays_for_several_draft_steps_when_one_step_is_not_enough(monkeypatch):
    monkeypatch.setattr(phase, "monotonic", lambda: 10.0)
    monkeypatch.setattr(phase, "time", lambda: 10.0)
    now = (("verify", "ready", 3),)
    later = (*now, ("verify", "carry", 9))
    monkeypatch.setattr(phase, "preview_target",
                        lambda queue, status: later if len(status["ready_req_ids"]) == 2 else now)
    s = SimpleNamespace(max_num_running_reqs=4, requests={"ready": object(), "carry": object()})
    q = SimpleNamespace(s=s, max_k=8, ready={"ready": {"ready_at": 10.0}}, _online_ready_since={})
    status = {"active_req_ids": ["carry"], "ready_req_ids": ["ready"], "progress": {"carry": 5}}
    model = phase.AdaptivePhase("live")
    model.draft_time.add((1, False), .004)
    model.target_time.add((1, False), .02)
    model.target_time.add((2, False), .02)
    model.committed.add(2, 3)
    model.committed.add(8, 8)
    model.ready_next.add(5, 0.0)
    model.ready_next.add(6, 0.0)
    assert model.choose(q, status, ()) is False
    model.draft_time.add((1, False), .2)
    assert model.choose(q, status, ()) is True


def test_target_service_estimate_depends_on_observed_prefill_tokens():
    import pytest

    model = phase.AdaptivePhase("live", learn_prefill_cost=True)
    model.target_time.add((4, False), .019)
    model.target_time.add((4, True), .030)
    model.prefill_cost.observe(4, 64, .024)
    assert model.estimate_target(4, 128) == .030
    model.prefill_cost.observe(4, 256, .036)
    assert model.estimate_target(4, 160) == pytest.approx(.030)
    assert model.estimate_target(4, 512) == pytest.approx(.036)
    assert model.estimate_target(4, 0) == .019


def test_cost_comparison_credits_avoiding_an_extra_target_dispatch(monkeypatch):
    monkeypatch.setattr(phase, "monotonic", lambda: 10.0)
    now = (("verify", "ready", 3),)
    later = (*now, ("verify", "carry", 9))
    monkeypatch.setattr(phase, "preview_target",
                        lambda queue, status: later if len(status["ready_req_ids"]) == 2 else now)
    s = SimpleNamespace(max_num_running_reqs=4, requests={"ready": object(), "carry": object()})
    q = SimpleNamespace(s=s, max_k=8, ready={"ready": {"ready_at": 10.0}}, _online_ready_since={})
    status = {"active_req_ids": ["carry"], "ready_req_ids": ["ready"], "progress": {"carry": 7}}
    model = phase.AdaptivePhase("live", compare_dispatch_orders=True)
    model.draft_time.add((1, False), .03)
    model.target_time.add((1, False), .02)
    model.target_time.add((2, False), .021)
    model.committed.add(2, 3)
    model.committed.add(8, 8)
    assert model.choose(q, status, ()) is False
    model.draft_time.add((1, False), .20)
    assert model.choose(q, status, ()) is True
