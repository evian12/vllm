# SPDX-License-Identifier: Apache-2.0
"""Exercise mixed Target selection and its official output ledger on CPU."""

from random import Random
from time import time
from types import SimpleNamespace

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode import cdb_av_mixed_verify_budget, cdb_av_refill
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_mixed_verify_budget import MixedVerifyBudget
from vllm.v1.spec_decode.cdb_av_refill_queue import RefillQueue
from vllm.v1.spec_decode.cdb_av_target_action_budget import (
    Budget,
    Outcome,
    Stream,
    assess,
    assess_same_end,
)


def test_shared_deadlines_match_independent_evaluations():
    random = Random(42)
    now, end = 3.0, 3.025
    for _ in range(120):
        budget = Budget(random.uniform(.2, 1.0), random.uniform(.01, .2), random.uniform(.5, 2.0))
        rates = (20.0, 100.0, 450.0)
        states = {}
        for i in range(random.randrange(6, 65)):
            arrived = random.choice((2.0, 2.5, 2.9))
            limit = random.randrange(1, 100)
            prior = random.randrange(limit)
            stream = Stream(arrived, limit)
            if prior:
                first = random.randrange(1, prior + 1)
                stream = stream.delivered((arrived + now) / 2, first)
                if first < prior:
                    stream = stream.delivered(now, prior - first)
            states[str(i)] = stream
        actions = []
        for _ in range(4):
            picked = random.sample(list(states), 4)
            work = tuple((rid, end, min(states[rid].output_tokens - states[rid].delivered_tokens,
                                       random.randrange(1, 9))) for rid in picked)
            actions.append(Outcome(end, work))
        shared = assess_same_end(states, budget, now, actions, rates)
        independent = [assess(states, budget, now, outcome, rates) for outcome in actions]
        for actual, expected in zip(shared, independent, strict=True):
            assert actual.immediate_tok_s == expected.immediate_tok_s
            assert actual.unattainable_output == expected.unattainable_output
            assert actual.qualified_completed_output == expected.qualified_completed_output
            assert actual.prefix_deficit_by_rate == pytest.approx(expected.prefix_deficit_by_rate)
        assert [[a.dominates(b) for b in shared] for a in shared] == [
            [a.dominates(b) for b in independent] for a in independent
        ]


def test_unexecuted_choice_does_not_count_as_a_dispatch_or_commit(monkeypatch):
    events = []
    monkeypatch.setattr(cdb_av_mixed_verify_budget, "emit", lambda kind, **_: events.append(kind))
    model = MixedVerifyBudget("active", Budget(1., .1, 2.))
    expected = SimpleNamespace(scheduled={"ready": 3, "fresh": 16}, verify={"ready"}, fresh={"fresh"})
    model.expected_target = expected
    model.begin_schedule()
    assert model.expected_target is None
    assert events == ["p2_mixed_verify_budget_not_dispatched"]

    model.expected_target = expected
    empty = SimpleNamespace(total_num_scheduled_tokens=0, num_scheduled_tokens={},
                            scheduled_spec_decode_tokens={}, scheduled_new_reqs=[])
    model.begin(empty, {})
    model.observe({}, {})
    assert events[-1] == "p2_mixed_verify_budget_dispatch_mismatch"
    assert model.expected_target is None


def test_gate_counts_do_not_move_the_low_log_checkpoint(monkeypatch):
    monkeypatch.setenv("CDB_AV_LOW_LOG", "1")
    monkeypatch.setenv("CDB_AV_REFILL_TRACE", "0")
    counts = cdb_av_refill.Counter({"__total__": 1023})
    monkeypatch.setattr(cdb_av_refill, "_LOW_LOG_COUNTS", counts)
    MixedVerifyBudget("shadow", Budget(1., .1, 2.)).record_gate("ready_width")
    assert counts == {"__total__": 1023, "p2_mixed_verify_budget_gate:ready_width": 1}


@pytest.mark.parametrize(
    "tokens,demand,fits,reason,checked",
    [(8, True, True, "prefill_token_budget", False),
     (32, False, True, "prefill_refill_demand", False),
     (32, True, False, "prefill_kv_admission", True),
     (32, True, True, None, True)],
)
def test_prefill_admission_gates_record_only_the_first_failed_check(
    monkeypatch, tokens, demand, fits, reason, checked,
):
    head, = create_requests(num_requests=1, num_tokens=16, max_tokens=32)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = SimpleNamespace(waiting=SimpleNamespace(peek_request=lambda: head),
                              running=[], scheduler_config=SimpleNamespace(long_prefill_token_threshold=0))
    queue._online_prefill_wait = 0.
    queue._mixed_verify_budget = MixedVerifyBudget("shadow", Budget(1., .1, 2.))
    queue.target_refill_demand_allows = lambda: demand
    reasons, proofs = [], []

    def prove(request, count, **kwargs):
        proofs.append((request, count, kwargs))
        return fits

    queue.target_allocation_fits_kv = prove
    monkeypatch.setattr(cdb_av_mixed_verify_budget, "emit", lambda _, **data: reasons.append(data["reason"]))
    assert queue.online_prefill_fits((), set(), tokens) == (reason is None)
    assert reasons == ([reason] if reason else [])
    expected = [(head, 16, dict(computed=0, lookahead=0, require_complete_reservation=True))]
    assert proofs == (expected if checked else [])


@pytest.mark.parametrize(
    "mode,long_challenger,expected,gate",
    [("off", False, False, None), ("shadow", False, False, None),
     ("active", True, False, "alternate_shape"), ("active", False, True, None),
     ("active", False, False, "delivery_history"),
     ("active", False, False, "stream_ledger"),
     ("active", False, False, "verify_yield_history"),
     ("active", False, False, "target_shape_history")],
)
def test_same_prefill_admission_with_budgeted_verify(
    tmp_path, monkeypatch, mode, long_challenger, expected, gate,
):
    monkeypatch.setenv("CDB_AV_MIXED_VERIFY_BUDGET_MODE", mode)
    monkeypatch.setenv("CDB_AV_MIXED_VERIFY_BUDGET_S", "2,0.1,1")
    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(
        model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=128,
        max_model_len=512, num_blocks=128, skip_tokenizer_init=True,
    )
    scheduler.num_spec_tokens = 8
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    scheduler._cdb_p2 = queue
    queue.s, queue.window, queue.target_epoch = scheduler, 1, 0
    queue.block_size, queue.max_k = 16, 8
    queue.online_phase_enabled, queue.draft_wait_enabled = True, True
    queue._model_domain_pool = DraftDomainBlockPool(128, False, 16)
    queue._kv_reservation_policy = "domain_refill"
    queue._preserve_prefill_kv_headroom = True
    queue._online_mix_waiting_prefill = queue._uses_mixed_prefill = True
    queue._online_prefill_wait = 0.0
    queue._kv_progress_request_id = "pin"
    queue.leases, queue.cached_leases, queue.ready, queue.inflight = {}, {}, {}, {}
    queue.draft_wait, queue._draft_wait_fallbacks, queue.commits = {}, {}, {}
    queue.contexts = {}
    queue.acceptance_replay = queue.request_average = None
    queue.rpc = lambda op, args: {"dropped": args["ids"]} if op == "drop" else None

    now = time()
    monkeypatch.setattr(cdb_av_mixed_verify_budget, "time", lambda: now)
    ids = ["pin", "first", "second", "urgent"]
    requests = []
    for rid in ids:
        urgent = rid == "urgent"
        context = 17 if urgent and long_challenger else 16
        request, = create_requests(
            num_requests=1, num_tokens=context, max_tokens=2 if urgent else 64,
            req_ids=[rid],
        )
        request.arrival_time = now - (0.95 if urgent else 0.5)
        scheduler.kv_cache_manager.allocate_slots(request, context)
        request.num_computed_tokens = context
        request.status = RequestStatus.RUNNING
        request.append_output_token_ids([42])
        request.spec_token_ids = [7, 8]
        scheduler.requests[rid] = request
        scheduler.running.append(request)
        queue.cached_leases[rid] = queue.draft_pool.get_new_blocks(2)
        queue.ready[rid] = {"tokens": [7, 8], "ready_at": 1.0, "window": 1,
                            **RefillQueue.context(request)}
        requests.append(request)
    fresh, = create_requests(num_requests=1, num_tokens=16, max_tokens=32, req_ids=["fresh"])
    fresh.arrival_time = now - 0.2
    scheduler.add_request(fresh)

    budget = queue._mixed_verify_budget = MixedVerifyBudget.from_environment()
    choices, gates = [], []

    def capture(kind, **data):
        if kind == "p2_mixed_verify_budget_gate":
            gates.append(data["reason"])
        else:
            choices.append(kind)

    monkeypatch.setattr(cdb_av_mixed_verify_budget, "emit", capture)
    if budget is not None:
        query_tokens = 16 + 3 * 3
        budget.elapsed[4, 3, query_tokens.bit_length()].extend([0.01] * 8)
        budget.yields[3].extend([1] * 8)
        budget.deliveries.extend((now - (33 - i) * 0.005, 100) for i in range(32))
        for request in requests:
            budget.streams[request.request_id] = Stream(
                request.arrival_time, request.max_tokens,
            ).delivered(now - 0.04, 1)
        if gate == "delivery_history":
            budget.deliveries.clear()
        elif gate == "stream_ledger":
            budget.streams.clear()
        elif gate == "verify_yield_history":
            budget.yields.clear()
        elif gate == "target_shape_history":
            budget.elapsed.clear()

    scheduled = scheduler.schedule()
    verify = set(scheduled.scheduled_spec_decode_tokens)
    assert "pin" in verify
    assert len(verify) == 3
    assert ("urgent" in verify) == expected
    assert [r.req_id for r in scheduled.scheduled_new_reqs] == ["fresh"]
    assert scheduled.num_scheduled_tokens == dict.fromkeys(verify, 3) | {"fresh": 16}
    if mode == "shadow" or expected:
        assert "p2_mixed_verify_budget_choice" in choices
    else:
        assert not choices
    assert gates == ([gate] if gate else [])
    assert ("p2_mixed_verify_budget_reordered" in choices) == expected

    if expected:
        queue.before_target(scheduled)
        assert "p2_mixed_verify_budget_dispatch_match" in choices
        assert "p2_mixed_verify_budget_committed" not in choices
        execution_ids = list(scheduled.num_scheduled_tokens)
        outputs = scheduler.update_from_output(scheduled, ModelRunnerOutput(
            req_ids=execution_ids, req_id_to_index={r: i for i, r in enumerate(execution_ids)},
            sampled_token_ids=[[9] if r == "fresh" else [7, 8, 9] for r in execution_ids],
            logprobs=None, prompt_logprobs_dict={}, pooler_output=[],
        ))
        official = {row.request_id: row.new_token_ids
                    for client in outputs.values() for row in client.outputs}
        assert official["urgent"] == [7]
        assert budget.streams["fresh"].first_tokens == 1
        assert "urgent" not in budget.streams
        assert budget.deliveries[-1][1] == sum(map(len, official.values()))
        assert choices[-1] == "p2_mixed_verify_budget_committed"
