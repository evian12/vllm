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


def test_joint_slo_uses_verified_prepare_history_and_existing_first_token():
    clock = DraftDeadline("active", .04, objective="tpot", ttft_s=.2)
    clock.target_cycle_s = .04
    old, urgent = [SimpleNamespace(request_id=rid, max_tokens=9, num_output_tokens=6) for rid in ("old", "urgent")]
    clock.observe_tpot_delivery("old", .8, 0, 1, .05)
    clock.observe_tpot_delivery("urgent", .73, 0, 1, .06)
    for i in range(8):
        at = i * .05
        clock.observe_prepare("sample", at, True, 2)
        clock.observe_tpot_delivery("sample", at + .03, 3, 3, 0.)
    assert clock.prefer_tpot_swap(old, urgent, 1., 2, True, True)
    assert not clock.prefer_tpot_swap(old, urgent, 1., 2, True, False)
    clock.first_output["urgent"] = (.73, .21, 1)
    assert not clock.prefer_tpot_swap(old, urgent, 1., 2, True, True)


def test_joint_slo_uses_fixed_two_metric_budgets(monkeypatch):
    monkeypatch.setenv("CDB_AV_DRAFT_DEADLINE_MODE", "shadow")
    monkeypatch.setenv("CDB_AV_DRAFT_ORDER_OBJECTIVE", "tpot")
    monkeypatch.setenv("CDB_AV_DRAFT_JOINT_SLO_S", "0.1,0.02")
    clock = DraftDeadline.from_env()
    assert (clock.ttft_s, clock.budget_s) == (.1, .02)
    monkeypatch.setenv("CDB_AV_DRAFT_JOINT_SLO_S", "0.1,inf")
    with pytest.raises(ValueError, match="CDB_AV_DRAFT_JOINT_SLO_S"):
        DraftDeadline.from_env()


def test_joint_slo_compares_later_compatible_unstarted_draft_row(monkeypatch):
    queue, requests = example_queue("active")
    queue._draft_deadline.objective = "tpot"
    first, incompatible = requests
    urgent = SimpleNamespace(**vars(first) | {"request_id": "urgent"})
    incompatible.num_tokens += 1
    incompatible.num_computed_tokens += 1
    queue.cached_leases.clear()
    queue.commits.clear()
    assert queue._deadline_admission_cost(first) == (24, 2)
    queue._cdb_admit_token_limit = 24
    monkeypatch.setattr(queue, "_equal_draft_growth_fits", lambda pair, query, growth: (
        pair == (first, urgent) and (query, growth) == (24, 2)))
    monkeypatch.setattr(queue._draft_deadline, "prefer_tpot_swap", lambda old, new, *args: new is urgent)
    assert queue._deadline_draft_order([first, incompatible, urgent], None) == [urgent, incompatible, first]
    assert queue.leases == queue.cached_leases == {}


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
