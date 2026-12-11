from types import SimpleNamespace as NS

import pytest

from vllm.v1.spec_decode.cdb_av_draft_deadline import DraftDeadline, DraftDelivery, prefer_draft
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue


def test_expanded_verify_time_changes_the_phase_price():
    offers = [DraftDelivery("a", .003, 5)]
    low = prefer_draft(immediate_tokens=6, target_seconds=.010, waiting_budget_seconds=.040,
                       spare_rows=2, deliveries=offers, current_rows=2,
                       target_seconds_by_rows={2:.010, 3:.014})
    assert low is not None and low.verify_requests == ("a",)
    high = prefer_draft(immediate_tokens=6, target_seconds=.010, waiting_budget_seconds=.040,
                        spare_rows=2, deliveries=offers, current_rows=2,
                        target_seconds_by_rows={2:.010, 3:.030})
    assert high is None


@pytest.mark.parametrize("owned_pages, observed", [(2, True), (1, False)])
def test_phase_shadow_requires_a_funded_followup_and_changes_no_allocation(
    monkeypatch, owned_pages, observed,
):
    monkeypatch.setattr("time.monotonic", lambda: 10)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._online_ready_wait = .050
    q.block_size = 16
    q.ready = {"a": {"ready_at": 9.990, "tokens": [1, 2, 3, 4]}}
    q.carry = {"b": {"progress": 3, "cap": 8, "next_position": 15}}
    q.leases = {"b": [0] * owned_pages}
    q.s = NS(max_num_running_reqs=4, max_model_len=100,
             requests={r: NS(num_tokens=17, max_tokens=65, num_output_tokens=1)
                       for r in ("a", "b")},
             kv_cache_manager=NS(get_block_ids=lambda rid: ([0] * owned_pages,)))
    q._draft_deadline = DraftDeadline("shadow", .040, objective="joint")
    q._draft_deadline.target_seconds_by_rows = {1:.010, 2:.012}
    q._draft_deadline.draft_step_s = .002
    q._draft_deadline.service = {"a": (2, 8, 8), "b": (2, 8, 8)}
    q._draft_deadline.last_commit = {"b": (9.90, 4)}
    logs = []
    monkeypatch.setattr("vllm.v1.spec_decode.cdb_av_kv_reuse.logger.info",
                        lambda *args: logs.append(args))
    q._observe_phase_delivery(["a"], True)
    assert bool(logs) is observed
    assert len(q.leases["b"]) == owned_pages
    if observed:
        assert '"draft_next_verify": ["b"]' in logs[0][1]


def test_target_service_is_binned_by_observed_verify_width():
    d = DraftDeadline("shadow", .04)
    d.begin_target(1.0, 3)
    d.observe_commit("r", 1.016, 3, 4)
    d.observe_commit("s", 1.017, 4, 5)
    d.begin_target(2.0)
    d.observe_commit("r", 2.030, 3, 4)
    assert set(d.target_seconds_by_rows) == {3}
    assert d.target_seconds_by_rows[3] == pytest.approx(.016)
