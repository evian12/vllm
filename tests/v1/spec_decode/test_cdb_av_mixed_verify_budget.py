# SPDX-License-Identifier: Apache-2.0
"""Exercise mixed Target selection and its official output ledger on CPU."""

from time import time

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode import cdb_av_mixed_verify_budget
from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_mixed_verify_budget import MixedVerifyBudget
from vllm.v1.spec_decode.cdb_av_refill_queue import RefillQueue
from vllm.v1.spec_decode.cdb_av_target_action_budget import Stream


@pytest.mark.parametrize(
    "mode,long_challenger,expected",
    [("off", False, False), ("shadow", False, False),
     ("active", True, False), ("active", False, True)],
)
def test_same_prefill_admission_with_budgeted_verify(
    tmp_path, monkeypatch, mode, long_challenger, expected,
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
    choices = []
    monkeypatch.setattr(cdb_av_mixed_verify_budget, "emit", lambda kind, **data: choices.append(kind))
    if budget is not None:
        query_tokens = 16 + 3 * 3
        budget.elapsed[4, 3, query_tokens.bit_length()].extend([0.01] * 8)
        budget.yields[3].extend([1] * 8)
        budget.deliveries.extend((now - (33 - i) * 0.005, 100) for i in range(32))
        for request in requests:
            budget.streams[request.request_id] = Stream(
                request.arrival_time, request.max_tokens,
            ).delivered(now - 0.04, 1)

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
    assert ("p2_mixed_verify_budget_reordered" in choices) == expected

    if expected:
        queue.before_target(scheduled)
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
