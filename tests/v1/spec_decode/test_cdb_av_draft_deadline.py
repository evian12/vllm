# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode import cdb_av_kv_reuse
from vllm.v1.spec_decode.cdb_av_draft_deadline import DraftDeadline
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue


def test_compare_predicted_misses_and_keep_ties():
    deadline = DraftDeadline("active", 0.04)
    deadline.observe_step(0.005)
    deadline.begin_target(0.940)
    deadline.observe_commit("a", 0.960, 6)
    deadline.begin_target(0.955)
    deadline.observe_commit("b", 0.975, 2)
    assert deadline.prefer_swap("a", "b", 0.980)
    assert not deadline.prefer_swap("b", "a", 0.980)
    assert not deadline.prefer_swap("a", "b", 1.010)
    assert not deadline.prefer_swap("known", "unknown", 0.980)


def example_queue(mode):
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    deadline = DraftDeadline(mode, 0.04)
    deadline.last_commit = {"a": (0.96, 6), "b": (0.975, 2)}
    deadline.draft_step_s = 0.005
    deadline.target_s = 0.020
    deadline.target_cycle_s = 0.015
    queue._draft_deadline = deadline
    queue._cdb_admit_limit = 1
    queue._cdb_admit_token_limit = 3
    queue.max_k = 8
    queue.block_size = 16
    queue._model_domain_pool = SimpleNamespace(get_num_free_blocks=lambda: 16)
    queue.s = SimpleNamespace(max_model_len=1024, max_num_running_reqs=4, max_num_scheduled_tokens=1024)
    queue.leases, queue.ready, queue.inflight, queue.carry = {}, {}, {}, {}
    queue.unsupported_reason = lambda _: None
    requests = [
        SimpleNamespace(request_id=rid, status=RequestStatus.RUNNING,
                        is_finished=lambda: False, num_tokens=24, max_tokens=200,
                        num_output_tokens=8, output_token_ids=[9] * 8,
                        spec_token_ids=[], num_computed_tokens=23)
        for rid in ("a", "b")
    ]
    queue.cached_leases = {r.request_id: [object(), object()] for r in requests}
    queue.commits = {
        r.request_id: {"old_prefix": [1] * 22, "generated": [9, 9],
                       "accepted": 1, "drafts": [9, 8, 7]}
        for r in requests
    }
    return queue, requests


@pytest.mark.parametrize("mode, expectation", [("shadow", ["a", "b"]), ("active", ["b", "a"])])
def test_changes_only_the_earliest_service_order(monkeypatch, mode, expectation):
    monkeypatch.setattr(cdb_av_kv_reuse, "time", SimpleNamespace(monotonic=lambda: 0.980))
    queue, requests = example_queue(mode)
    result = queue._deadline_draft_order(requests, None)
    assert [r.request_id for r in result] == expectation
    assert queue.cached_leases.keys() == {"a", "b"}


@pytest.mark.parametrize("constraint", ["pin", "growth", "query", "token", "proof"])
def test_baseline_remains_when_swap_changes_an_execution_constraint(monkeypatch, constraint):
    monkeypatch.setattr(cdb_av_kv_reuse, "time", SimpleNamespace(monotonic=lambda: 0.980))
    queue, requests = example_queue("active")
    if constraint == "pin":
        queue._kv_progress_request_id = "a"
    elif constraint == "growth":
        queue.cached_leases["b"].pop()
    elif constraint == "query":
        queue.commits["b"].update(accepted=1, drafts=[9])
    elif constraint == "token":
        queue._cdb_admit_token_limit = 0
    else:
        queue.s.max_num_running_reqs = 1
    witness = "a" if constraint == "proof" else None
    result = queue._deadline_draft_order(requests, witness)
    assert [r.request_id for r in result] == ["a", "b"]


def test_uses_a_configured_service_objective(monkeypatch):
    monkeypatch.setenv("CDB_AV_DRAFT_DEADLINE_MS", "nan")
    monkeypatch.setenv("CDB_AV_DRAFT_DEADLINE_MODE", "shadow")
    with pytest.raises(ValueError, match="finite and positive"):
        DraftDeadline.from_env()
    monkeypatch.setenv("CDB_AV_DRAFT_DEADLINE_MS", "40")
    assert DraftDeadline.from_env().budget_s == 0.04


def test_first_target_token_without_speculative_proposal(monkeypatch):
    monkeypatch.setattr(cdb_av_kv_reuse, "time", SimpleNamespace(monotonic=lambda: 0.980))
    queue, requests = example_queue("shadow")
    req = requests[0]
    queue._draft_deadline.begin_target(0.960)

    # A mixed Target can commit the Prefill row before a Verify row.
    queue.committed(req, None, [10])

    assert queue._draft_deadline.last_commit[req.request_id] == (0.98, 0)
    assert queue._draft_deadline._target_started == 0.96
    assert queue._draft_deadline.target_s == 0.02


@pytest.mark.parametrize("objective,now,expected", [
    ("deadline", 1.010, "a"), ("yield", 1.010, "b"), ("joint", 1.010, "b"),
    ("joint", 0.980, "b"),
])
def test_online_value_at_same_shape(monkeypatch, objective, now, expected):
    queue, requests = example_queue("active")
    clock = queue._draft_deadline
    clock.objective = objective
    clock.observe_commit("a", 0.960, 6, 1)
    clock.observe_commit("b", 0.975, 2, 3)
    monkeypatch.setattr(cdb_av_kv_reuse, "time", SimpleNamespace(monotonic=lambda: now))
    assert queue._deadline_draft_order(requests, None)[0].request_id == expected
    if objective != "deadline":
        clock.forget("b")
        assert "b" not in clock.service and not clock.prefer_swap("a", "b", now)


def test_joint_keeps_order_on_conflicting_objectives():
    queue, _ = example_queue("active")
    clock = queue._draft_deadline
    clock.objective = "joint"
    clock.observe_commit("a", 0.960, 6, 7)
    clock.observe_commit("b", 0.975, 2, 1)
    assert not clock.prefer_swap("a", "b", 0.980)
    assert not clock.prefer_swap("b", "a", 0.980)
    clock.observe_commit("b", 0.990, 3, 2)
    assert clock.service["b"] == (2, 5, 3)
    clock.observe_commit("c", 1.0, 0, 1)
    assert "c" not in clock.service


def test_order_estimate_requires_real_history_and_valid_mode(monkeypatch):
    monkeypatch.setenv("CDB_AV_DRAFT_DEADLINE_MODE", "active")
    monkeypatch.setenv("CDB_AV_DRAFT_DEADLINE_MS", "40")
    monkeypatch.setenv("CDB_AV_DRAFT_ORDER_OBJECTIVE", "joint")
    assert DraftDeadline.from_env().objective == "joint"
    queue, _ = example_queue("active")
    queue._draft_deadline.objective = "joint"
    assert not queue._draft_deadline.prefer_swap("a", "b", 0.980)
    monkeypatch.setenv("CDB_AV_DRAFT_ORDER_OBJECTIVE", "unknown")
    with pytest.raises(ValueError, match="OBJECTIVE"):
        DraftDeadline.from_env()

def test_target_compositions_compare_same_work_and_preserve_recoverable_slos():
    from vllm.v1.spec_decode.cdb_av_draft_deadline import (
        TargetCompositionCosts, price_target_compositions,
    )

    costs = TargetCompositionCosts()
    verify = (4, 4, 4, 4)
    prefill = (200, 200)
    profiles = (
        (4, 0, 16, 0, .010), (0, 2, 0, 400, .064),
        (3, 1, 12, 200, .030), (1, 1, 4, 200, .030),
        (2, 2, 8, 400, .030), (2, 0, 8, 0, .008),
    )
    for _ in range(4):
        for sample in profiles:
            costs.observe(*sample)
    kwargs = dict(feasible=(0, 1, 2), baseline=1, gap=.004,
                  verify_slack=((.080,),)*4, prefill_slack=((.080,),)*2)
    assert price_target_compositions(costs, verify, prefill, **kwargs) == 2
    assert price_target_compositions(costs, verify, prefill,
                                     **(kwargs | dict(feasible=(0, 1)))) is None
    kwargs["verify_slack"] = ((.080,), (.080,), (.035, .070), (.080,))
    assert price_target_compositions(costs, verify, prefill, **kwargs) is None


def test_target_compositions_require_observed_costs_for_the_full_horizon():
    from vllm.v1.spec_decode.cdb_av_draft_deadline import (
        TargetCompositionCosts, price_target_compositions,
    )

    costs = TargetCompositionCosts()
    for _ in range(10):
        costs.observe(2, 2, 8, 400, .020)
        costs.observe(2, 0, 8, 0, .004)
    assert price_target_compositions(
        costs, (4,)*4, (200, 200), feasible=(0, 1, 2), baseline=1, gap=.004,
        verify_slack=((.050,),)*4, prefill_slack=((.050,),)*2) is None


def test_early_prefill_requires_measured_gain_and_preserves_all_verify_tiers():
    from vllm.v1.spec_decode.cdb_av_draft_deadline import price_early_prefill

    quote = dict(pure=.025, mixed=.075, followup=.023, releases_in=1.0,
                 first_slack=(.15, .35, .85), verify_slack=[(.2, .3, .4)] * 4,
                 draining=False)
    assert price_early_prefill(**quote)
    assert not price_early_prefill(**(quote | dict(releases_in=.04)))
    tier_lost = [(.01, .06, .13), *quote["verify_slack"][1:]]
    assert not price_early_prefill(**(quote | dict(verify_slack=tier_lost)))
    deferred_lost = [*quote["verify_slack"][:-1], (.01, .09, .14)]
    assert not price_early_prefill(**(quote | dict(verify_slack=deferred_lost)))
    missed = dict(first_slack=(-.9, -.8, -.7))
    assert not price_early_prefill(**(quote | missed))
    assert price_early_prefill(**(quote | missed | dict(draining=True)))


def test_ordinary_mix_requires_enough_nearby_settled_samples():
    from vllm.v1.spec_decode.cdb_av_draft_deadline import TargetCompositionCosts

    costs = TargetCompositionCosts()
    for _ in range(3):
        costs.observe(3, 1, 18, 500, .070)
    assert costs.estimate_ordinary_mix((5, 5, 5), 500) is None
    costs.observe(3, 1, 15, 500, .080)
    assert costs.estimate_ordinary_mix((5, 5, 5), 500) == .080
    assert costs.estimate_ordinary_mix((5, 5, 5), 630) is None
    assert costs.estimate_ordinary_mix((6, 6, 5), 500) == .080


def test_physical_prefill_prices_one_row_with_current_pages(monkeypatch):
    from vllm.v1.spec_decode.cdb_av_draft_deadline import TargetCompositionCosts

    monkeypatch.setattr(cdb_av_kv_reuse.time, "monotonic", lambda: 100.)
    monkeypatch.setattr(cdb_av_kv_reuse.time, "time", lambda: 200.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.block_size = 16
    head = SimpleNamespace(request_id="head", status=RequestStatus.WAITING, num_prompt_tokens=512,
                           num_computed_tokens=0, num_output_tokens=0, max_tokens=2048,
                           arrival_time=198., has_encoder_inputs=False, lora_request=None)
    running = [
        SimpleNamespace(request_id=rid, num_tokens=400, num_computed_tokens=399,
                        num_output_tokens=200, max_tokens=2048)
        for rid in "abcd"
    ]
    free = 36
    manager = SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: free),
        get_block_ids=lambda _: (range(25),),
    )

    class Waiting(list):
        def peek_request(self):
            return self[0]

    q.s = SimpleNamespace(running=running, requests={r.request_id: r for r in running},
                          waiting=Waiting([head, object()]), kv_cache_manager=manager,
                          scheduler_config=SimpleNamespace(long_prefill_token_threshold=1024))
    q._model_domain_pool = SimpleNamespace(get_num_free_blocks=lambda: 32)
    q.ready = {rid: dict(tokens=list(range(8))) for rid in "abcd"}
    q.target_rebuild_inputs = lambda *_: 0
    q._composition_ttft, q._composition_tpot = 7., .02
    q._simple_stream = dict.fromkeys("abcd", (98., 200))
    q._draft_deadline = DraftDeadline("shadow", .04, objective="joint")
    q._draft_deadline.target_cycle_s = .07
    q._draft_deadline.service = dict.fromkeys("abcd", (10, 80, 80))
    q._composition_costs = TargetCompositionCosts()
    for _ in range(4):
        q._composition_costs.observe(4, 0, 36, 0, .025)
        q._composition_costs.observe(3, 1, 27, 512, .075)
        q._composition_costs.observe(1, 0, 9, 0, .023)

    assert q._price_physical_early_prefill(tuple("abcd"), 1024) == tuple("bcd")
    assert q._physical_prefill_quote[:3] == ("head", tuple("bcd"), "a")
    free = 35
    assert q._price_physical_early_prefill(tuple("abcd"), 1024) is None

    free = 36
    head.arrival_time = 170.
    q._price_backed_prefill_drain = True
    q.backed_idle_prefill_demand = lambda: False
    assert q._price_physical_early_prefill(tuple("abcd"), 1024) is None
    q.backed_idle_prefill_demand = lambda: True
    q.s.running.append(SimpleNamespace(request_id="prepared"))
    assert q._price_physical_early_prefill(tuple("abcd"), 1024) == tuple("bcd")
    assert q._physical_prefill_quote[3]["advancing_late_queue"]
    q._simple_stream["a"] = (95.90, 200)
    assert q._price_physical_early_prefill(tuple("abcd"), 1024) is None

    q._simple_stream["a"] = (98., 200)
    q.backed_idle_prefill_demand = lambda: False
    q._backed_prefill_preserves_delivery = lambda _: True
    q.s.max_num_running_reqs = 4
    q.s.waiting.pop()
    assert q.late_sole_prefill_allowed()
    assert q._price_physical_early_prefill(tuple("abcd"), 1024) == tuple("bcd")
    assert q._physical_prefill_quote[3]["late_sole_prefill"]
    q._backed_prefill_preserves_delivery = lambda _: False
    assert not q.late_sole_prefill_allowed()
    assert q._price_physical_early_prefill(tuple("abcd"), 1024) is None
    q._backed_prefill_preserves_delivery = lambda _: True
    free = 35
    assert q._price_physical_early_prefill(tuple("abcd"), 1024) is None


def test_measured_last_draft_step_needs_cost_slo_and_owned_pages(monkeypatch):
    from unittest.mock import Mock

    from vllm.v1.spec_decode.cdb_av_draft_deadline import TargetCompositionCosts

    monkeypatch.setattr(cdb_av_kv_reuse.time, "monotonic", lambda: 100.)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._physical_only_admission = True
    q._composition_tpot = .02
    q.window, q.block_size = 3, 16
    q.ready = {"ready": {"tokens": [1, 2, 3]}}
    q.leases = {"peer": [object()] * 4}
    q.s = SimpleNamespace(waiting=[], max_num_running_reqs=4, requests={
        "ready": SimpleNamespace(max_tokens=200, num_output_tokens=50),
    })
    q._simple_stream = {"ready": (99.2, 50)}
    history = DraftDeadline("shadow", .04, objective="joint")
    history.draft_step_s = .004
    history.service = {"ready": (10, 30, 30)}
    q._draft_deadline = history
    costs = TargetCompositionCosts()
    for _ in range(4):
        costs.observe(1, 0, 4, 0, .022)
        costs.observe(2, 0, 10, 0, .024)
    q._composition_costs = costs
    q._durable_verify_batch = Mock(return_value=["ready"])
    status = dict(ready_req_ids=[], progress={"peer": 4}, delivery_active={"peer": (5, 63)})
    assert not q._price_last_backed_draft_step(status)
    q._durable_verify_batch.assert_called_once_with(("ready", "peer"), None, worker_ready={"peer": 5})
    q._durable_verify_batch.reset_mock()
    q._durable_verify_batch.return_value = ["ready", "peer"]

    assert not q._price_last_backed_draft_step(status | {"delivery_active": {"peer": (5, 64)}})
    history.draft_step_s = .030
    assert not q._price_last_backed_draft_step(status)
    history.draft_step_s = .004
    q._simple_stream["ready"] = (98.963, 50)
    assert not q._price_last_backed_draft_step(status)
    q._durable_verify_batch.assert_not_called()

    q._simple_stream["ready"] = (99.2, 50)
    assert q._price_last_backed_draft_step(status)
    assert q._last_priced_draft_step == (3, "peer", ("ready", "peer"))
    assert not q._price_last_backed_draft_step(status)
