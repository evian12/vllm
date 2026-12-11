# SPDX-License-Identifier: Apache-2.0
import pytest

from vllm.v1.spec_decode.cdb_av_batch_externality import BatchExchange, Deadline


def test_penalizes_shared_and_displaced_requests_in_both_dispatches():
    exchange = BatchExchange(.020, .030, .019, .031, .010, .010)
    result = exchange.evaluate(shared_verify=[Deadline(.018, .02)] * 3,
                               deferred_verify=Deadline(.020, .02),
                               fresh=Deadline(.035, .02),
                               waiting=[Deadline(.05, .02)])
    assert result.shared_verify_delay_s == pytest.approx(.010)
    assert result.elapsed_delta_s == pytest.approx(-.002)
    assert result.shared_verify_lateness == pytest.approx(1.50)
    assert result.displaced_verify_lateness == pytest.approx(1.95)
    assert result.fresh_prefill_lateness == pytest.approx(-1.30)
    assert result.waiting_lateness == pytest.approx(-.10)
    assert result.service_lateness_delta == pytest.approx(2.05)
    assert not result.mixed_dominates


def test_identical_batch_shapes_are_not_the_same_service_decision():
    exchange = BatchExchange(.020, .020, .020, .020, .010, .010)
    urgent, no_pressure = Deadline(.022, .05), Deadline(.1, .05)
    delayed_new = exchange.evaluate(shared_verify=[no_pressure], deferred_verify=urgent,
                                    fresh=no_pressure)
    urgent_new = exchange.evaluate(shared_verify=[no_pressure], deferred_verify=no_pressure,
                                   fresh=urgent)
    assert delayed_new.service_lateness_delta > 0 and not delayed_new.mixed_dominates
    assert urgent_new.service_lateness_delta < 0 and urgent_new.mixed_dominates


def test_extra_time_is_exposed_as_a_tradeoff():
    exchange = BatchExchange(.020, .025, .020, .020, .010, .010)
    result = exchange.evaluate(shared_verify=[], deferred_verify=Deadline(.1, .1),
                               fresh=Deadline(.02, .04), waiting=[Deadline(.1, .1)])
    assert result.elapsed_delta_s > 0
    assert result.service_lateness_delta < 0
    assert not result.mixed_dominates


def test_consecutive_target_can_win_when_a_draft_handoff_would_not():
    full_then_draft = BatchExchange(.02, .025, .017, .025, .025, .025)
    mixed_then_target = BatchExchange(.02, .025, .017, .025, .025, 0.)
    both = dict(shared_verify=[], deferred_verify=Deadline(.042, .02),
                fresh=Deadline(.030, .04), waiting=[Deadline(.05, .02)])
    assert not full_then_draft.evaluate(**both).mixed_dominates
    result = mixed_then_target.evaluate(**both)
    assert result.elapsed_delta_s == pytest.approx(-.028)
    assert result.mixed_dominates


def test_real_target_scheduler_logs_feasible_subsets_without_changing_output(tmp_path):
    import json

    from transformers import OPTConfig
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_joint_kv import enumerate_target_batches
    from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue

    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=128,
                                 max_model_len=512, num_blocks=128, skip_tokenizer_init=True)
    requests = create_requests(num_requests=4, num_tokens=16, max_tokens=32)
    fresh, = create_requests(num_requests=1, num_tokens=16, max_tokens=32, req_ids=["fresh"])
    for r in requests:
        scheduler.kv_cache_manager.allocate_slots(r, 16)
        r.num_computed_tokens = 16
        r.status = RequestStatus.RUNNING
        r.append_output_token_ids([42])
        r.spec_token_ids = [7,8]
        scheduler.requests[r.request_id] = r
        scheduler.running.append(r)
    scheduler.add_request(fresh)

    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q.s, q.window, q.target_epoch = scheduler, 1, 0
    q.block_size, q.max_k = 16, 8
    q.online_phase_enabled = True
    q._kv_reservation_policy = "domain_refill"
    q._model_domain_pool = DraftDomainBlockPool(128, False, 16)
    q.leases, q.cached_leases, q.inflight, q.draft_wait = {}, {}, {}, {}
    q.ready = {r.request_id: {"tokens": [7,8], "ready_at": 1.0} for r in requests}
    scheduler._cdb_p2 = q
    q._batch_externality_shadow = True
    q._online_mix_waiting_prefill = q._preserve_prefill_kv_headroom = False

    before = (list(scheduler.running), tuple(scheduler.waiting), q._safe_kv_claims())
    selected = tuple(r.request_id for r in requests)
    proofs = enumerate_target_batches(q, selected, 128)
    assert any(plan.verify == set(selected) and not plan.fresh for plan in proofs)
    assert any(len(plan.verify) == 3 and plan.fresh == {"fresh"} for plan in proofs)
    assert any(len(plan.verify) == 2 and plan.fresh == {"fresh"} for plan in proofs)
    assert before == (scheduler.running, tuple(scheduler.waiting), q._safe_kv_claims())
    assert not hasattr(q, "_externality_offers")

    output = scheduler.schedule()
    assert set(output.scheduled_spec_decode_tokens) == set(selected)
    assert not output.scheduled_new_reqs
    assert q._externality_offers["baseline_plan"] == {
        "scheduled": output.num_scheduled_tokens, "verify": sorted(selected), "fresh": [],
    }
    mixed = [plan for plan in q._externality_offers["plans"] if "fresh" in plan["fresh"]]
    logged = json.loads(json.dumps(mixed))
    assert {len(plan["verify"]) for plan in logged} >= {2,3}


def test_forecast_preemption_counts_restoration_and_preserves_live_pages():
    from types import SimpleNamespace

    from vllm.v1.core.sched.request_queue import SchedulingPolicy
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_joint_kv import compare_target_reclaim
    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    def req(rid, tokens, proposals):
        return SimpleNamespace(
            request_id=rid, status=RequestStatus.RUNNING, is_finished=lambda:False,
            has_encoder_inputs=False, num_output_placeholders=0, num_tokens=tokens,
            num_computed_tokens=tokens-1, num_output_tokens=2, spec_token_ids=proposals)
    pin, ready, victim = req("pin",16,[]), req("ready",16,[7,8]), req("victim",48,[])
    manager = SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda:8),enable_caching=False)
    scheduler = SimpleNamespace(
        use_pp=False, is_encoder_decoder=False, need_mamba_block_aligned_split=False,
        policy=SchedulingPolicy.FCFS, lora_config=None, connector=None, ec_connector=None,
        max_num_running_reqs=4, max_model_len=4096, num_lookahead_tokens=0,
        running=[pin,ready,victim], requests={r.request_id:r for r in (pin,ready,victim)},
        waiting=[], kv_cache_manager=manager, num_target_tokens_for_running_request=lambda r,b:3,
    )
    claims=(KVClaim("pin",1,1,1,1),KVClaim("ready",1,1,2,2),KVClaim("victim",3,1,3,2))
    queue=SimpleNamespace(
        s=scheduler, progress_kv_enabled=True, online_phase_enabled=True, block_size=16,
        leases={"pin":[1]}, ready={"ready":{"tokens":[7,8]}}, inflight={},
        draft_wait={"victim":None}, cached_leases={"victim":[4]}, frozen={"pin","victim"},
        preempt_protected={"pin","ready"}, draft_pool=SimpleNamespace(get_num_free_blocks=lambda:14),
        _safe_kv_claims=lambda:claims, _live_progress_id=lambda _: "pin",
    )

    (rid, kind, target_restore, draft_restore, plan), = compare_target_reclaim(queue,("ready",),32)

    assert (rid,kind,target_restore,draft_restore) == ("victim","suspend",48,48)
    assert plan.verify == {"ready"} and plan.scheduled == {"ready":3}
    assert scheduler.running == [pin,ready,victim] and manager.block_pool.get_num_free_blocks()==8
    assert queue.cached_leases == {"victim":[4]} and queue.draft_pool.get_num_free_blocks()==14
    queue.preempt_protected.add("victim")
    assert not compare_target_reclaim(queue,("ready",),32)


@pytest.mark.parametrize("pin_tokens, admitted", [(24, True), (112, False)])
def test_target_prefill_forecast_aligns_claims_after_ready_first_sort(tmp_path, pin_tokens, admitted):
    from transformers import OPTConfig

    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_joint_kv import forecast_target
    from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue

    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(model=str(tmp_path), max_num_seqs=4,
                                 max_num_batched_tokens=128, max_model_len=512,
                                 num_blocks=32, skip_tokenizer_init=True)
    pin, = create_requests(num_requests=1, num_tokens=16, max_tokens=pin_tokens, req_ids=["pin"])
    ready, = create_requests(num_requests=1, num_tokens=16, max_tokens=112, req_ids=["ready"])
    fresh, = create_requests(num_requests=1, num_tokens=16, max_tokens=240, req_ids=["fresh"])
    for request in (pin, ready):
        scheduler.kv_cache_manager.allocate_slots(request, 16)
        request.num_computed_tokens = 16
        request.status = RequestStatus.RUNNING
        request.append_output_token_ids([42])
        scheduler.requests[request.request_id] = request
        scheduler.running.append(request)
    ready.spec_token_ids = [7, 8]
    scheduler.add_request(fresh)

    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s, queue.window, queue.target_epoch = scheduler, 1, 0
    queue.block_size, queue.max_k, queue.online_phase_enabled = 16, 8, True
    queue._kv_reservation_policy = "domain_refill"
    queue._model_domain_pool = DraftDomainBlockPool(32, False, 16)
    queue._kv_progress_request_id = "pin"
    queue.leases, queue.cached_leases, queue.inflight = {}, {}, {}
    queue.draft_wait = {"pin": None}
    queue.ready = {"ready": {"tokens": [7, 8], "ready_at": 1.0}}
    queue._preserve_prefill_kv_headroom = True
    scheduler._cdb_p2 = queue

    before = (list(scheduler.running), tuple(scheduler.waiting), queue._safe_kv_claims(),
              scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
              queue.draft_pool.get_num_free_blocks())
    projected = forecast_target(queue, 128, selected=("ready",))
    assert before == (scheduler.running, tuple(scheduler.waiting), queue._safe_kv_claims(),
                      scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
                      queue.draft_pool.get_num_free_blocks())
    actual = scheduler.schedule()
    assert projected.scheduled == actual.num_scheduled_tokens
    assert projected.verify == {"ready"}
    assert projected.fresh == {request.req_id for request in actual.scheduled_new_reqs}
    assert projected.fresh == ({"fresh"} if admitted else set())


def test_target_timing_counts_only_published_tokens_after_output_cap(tmp_path):
    from transformers import OPTConfig

    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue

    OPTConfig(max_position_embeddings=512).save_pretrained(tmp_path)
    scheduler = create_scheduler(model=str(tmp_path), max_num_seqs=4,
                                 max_num_batched_tokens=128, max_model_len=512,
                                 num_blocks=32, skip_tokenizer_init=True)
    scheduler.num_spec_tokens = 8
    request, = create_requests(num_requests=1, num_tokens=16, max_tokens=2, req_ids=["ready"])
    rid = request.request_id
    scheduler.kv_cache_manager.allocate_slots(request, 16)
    request.num_computed_tokens = 16
    request.status = RequestStatus.RUNNING
    request.append_output_token_ids([42])
    request.spec_token_ids = [7, 8]
    scheduler.requests[rid] = request
    scheduler.running.append(request)

    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s, queue.window, queue.target_epoch = scheduler, 1, 0
    queue.block_size, queue.max_k, queue.online_phase_enabled = 16, 8, True
    queue._kv_reservation_policy = "domain_refill"
    queue._model_domain_pool = DraftDomainBlockPool(32, False, 16)
    queue.leases, queue.inflight, queue.draft_wait, queue.commits = {}, {}, {}, {}
    queue.cached_leases = {rid: queue.draft_pool.get_new_blocks(1)}
    queue.ready = {rid: {"tokens": [7, 8], "ready_at": 1.0}}
    scheduler._cdb_p2 = queue

    scheduled = scheduler.schedule()
    assert scheduled.scheduled_spec_decode_tokens == {rid: [7, 8]}
    queue.inflight[rid] = {"tokens": [7, 8], "window": 1, "fingerprint": None,
                           "context_tokens": 17, "old_prefix": [*request.prompt_token_ids, 42]}
    queue._externality_dispatch = {"committed": {}}
    outputs = scheduler.update_from_output(scheduled, ModelRunnerOutput(
        req_ids=[rid], req_id_to_index={rid: 0}, sampled_token_ids=[[7, 8, 9]],
        logprobs=None, prompt_logprobs_dict={}, pooler_output=[],
    ))
    assert queue.commits[rid]["generated"] == [7, 8, 9]
    assert [row.new_token_ids for client in outputs.values() for row in client.outputs] == [[7]]
    assert queue._externality_dispatch["committed"] == {rid: 1}
