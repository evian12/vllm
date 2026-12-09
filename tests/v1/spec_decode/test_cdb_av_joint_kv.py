from types import SimpleNamespace

from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_joint_kv import (
    BatchRow,
    Reclaim,
    forecast_verify,
    prove_batch,
)
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


def proof(free, claims, rows, **options):
    return prove_batch(free, claims, rows, capacity=4, token_budget=16,
                       margin=1, progress="pin", **options)


def test_two_individually_feasible_rows_can_exhaust_a_shared_batch_budget():
    claims = (KVClaim("pin", 3, 3, 5, 5), KVClaim("a", 1, 1, 2, 1),
              KVClaim("b", 1, 1, 2, 1))
    a, b = BatchRow("a", 3, target_pages=1), BatchRow("b", 3, target_pages=1)
    assert proof((4, 4), claims, (a,))
    assert proof((4, 4), claims, (b,))
    assert proof((4, 4), claims, (a, b)) is None
    assert proof((4, 4), claims, (BatchRow("pin", 17),)) is None
    assert proof((4, 4), claims, (a, a)) is None
    assert proof((4, 4), (*claims, claims[-1]), (a,)) is None


def test_draft_trim_helps_draft_pressure_and_cannot_pay_a_target_deficit():
    claims = (KVClaim("pin", 2, 1, 5, 4), KVClaim("a", 1, 1, 2, 2),
              KVClaim("victim", 2, 3, 3, 4))
    draft = (BatchRow("a", 1, draft_pages=1),)
    verify = (BatchRow("a", 3, target_pages=1),)
    trim, drop, suspend = Reclaim("victim", 2), Reclaim("victim", 0), Reclaim("victim", None)
    assert proof((4, 4), claims, draft) is None
    assert proof((4, 4), claims, draft, reclaim=trim)
    assert proof((4, 4), claims, verify, reclaim=trim) is None
    assert proof((4, 4), claims, verify, reclaim=drop) is None
    assert proof((4, 4), claims, verify, reclaim=suspend) == ("pin", "a")
    assert proof((4, 4), claims, verify, reclaim=suspend, protected={"victim"}) is None
    assert proof((4, 4), claims, verify, reclaim=Reclaim("pin", None)) is None
    assert proof((4, 4), claims, verify, reclaim=Reclaim("a", None)) is None


def test_admission_counts_future_draft_demand_in_a_mixed_target_batch():
    claims = (KVClaim("pin", 1, 1, 2, 2),)
    rows = (BatchRow("pin", 3, target_pages=1), BatchRow("new", 8, target_pages=1))
    assert proof((4, 4), claims, rows, admission=(KVClaim("new", 0, 0, 2, 4),))
    assert proof((4, 4), claims, rows, admission=(KVClaim("new", 0, 0, 2, 6),)) is None
    assert proof((4, 4), claims, rows, admission=(KVClaim("new", 1, 0, 2, 4),)) is None


def test_forecast_calls_scheduler_sizing_and_does_not_allocate():
    def request(rid):
        return SimpleNamespace(
            request_id=rid, status=RequestStatus.RUNNING, is_finished=lambda: False,
            has_encoder_inputs=False, num_output_placeholders=0,
            num_computed_tokens=15, num_tokens=16, spec_token_ids=[99, 42],
        )

    claims = (KVClaim("pin", 2, 2, 4, 4), KVClaim("a", 1, 1, 2, 1),
              KVClaim("b", 1, 1, 2, 1))
    sizing = []

    def requested_tokens(row, budget):
        sizing.append((row.request_id, budget))
        return min(3, budget)

    manager = SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda: 11))
    scheduler = SimpleNamespace(
        use_pp=False, need_mamba_block_aligned_split=False,
        max_num_running_reqs=4, max_model_len=4096, num_lookahead_tokens=0,
        running=[request("a"), request("b"), request("pin")],
        kv_cache_manager=manager, num_target_tokens_for_running_request=requested_tokens,
    )
    queue = SimpleNamespace(
        s=scheduler, progress_kv_enabled=True, online_phase_enabled=True, block_size=16,
        inflight={}, frozen={"pin"}, _target_selected_ready={"a", "b"},
        ready={rid: {"tokens": [99, 42]} for rid in ("a", "b")},
        draft_pool=SimpleNamespace(get_num_free_blocks=lambda: 11),
        _safe_kv_claims=lambda: claims, _live_progress_id=lambda _: "pin",
    )
    assert forecast_verify(queue, 16) == {"a"}
    assert sizing == [("a", 16), ("b", 13)]
    assert queue._target_selected_ready == {"a", "b"}
    assert scheduler.running[1].spec_token_ids == [99, 42]
