# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.worker import gpu_model_runner
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
from vllm.v1.worker.gpu_model_runner import GPUModelRunner


def make_runner(monkeypatch, enabled):
    monkeypatch.setattr(gpu_model_runner, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True))
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner._cdb_keep_empty_target_row = enabled
    runner._cdb_empty_target_row = None
    runner.use_async_scheduling = False
    runner.encoder_cache = {}
    runner.num_prompt_logprobs = {}
    runner._may_reorder_batch = Mock()
    runner._get_valid_sampled_token_count = lambda: []
    runner.input_batch = InputBatch(max_num_reqs=4, max_model_len=32, max_num_batched_tokens=32,
                                    device=torch.device("cpu"), pin_memory=False, vocab_size=64,
                                    block_sizes=[16], kernel_block_sizes=[16])
    runner.requests = {}
    for rid in ("a", "b"):
        runner.requests[rid] = CachedRequestState(
            req_id=rid, prompt_token_ids=[1, 2, 3], mm_features=[],
            sampling_params=SamplingParams(temperature=0), generator=None,
            block_ids=([3] if rid == "a" else [7],), num_computed_tokens=3,
            output_token_ids=[5],
        )
    runner.input_batch.add_request(runner.requests["a"])
    runner.input_batch.refresh_metadata()
    runner.input_batch.add_request = Mock(wraps=runner.input_batch.add_request)
    return runner


def step(*ids, finished=()):
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(
            req_ids=list(ids), resumed_req_ids=set(), new_token_ids=[], all_token_ids={},
            new_block_ids=[([6],) if rid == "a" else None for rid in ids],
            num_computed_tokens=[3] * len(ids), num_output_tokens=[1] * len(ids),
        ),
        num_scheduled_tokens={rid: 3 for rid in ids}, total_num_scheduled_tokens=3 * len(ids),
        scheduled_spec_decode_tokens={rid: [8, 9] for rid in ids},
        scheduled_encoder_inputs={}, num_common_prefix_blocks=[],
        finished_req_ids=set(finished), free_encoder_mm_hashes=[],
    )


@pytest.mark.parametrize(
    ("scheduled", "finished", "added"),
    [(("a",), (), 0), (("b",), (), 1), (("b", "a"), (), 2), ((), ("a",), 0)],
)
def test_empty_target_retains_only_the_same_singleton(monkeypatch, scheduled, finished, added):
    control, candidate = [make_runner(monkeypatch, enabled) for enabled in (False, True)]
    for runner in (control, candidate):
        runner._update_states(step())
        runner._update_states(step())
    assert control.input_batch.num_reqs == 0
    assert candidate.input_batch.req_ids == ["a"]

    for runner in (control, candidate):
        runner._update_states(step(*scheduled, finished=finished))
    assert candidate.input_batch.add_request.call_count == added
    assert candidate.input_batch.req_ids == control.input_batch.req_ids == list(scheduled)
    assert candidate.requests.keys() == control.requests.keys()
    for index, rid in enumerate(scheduled):
        assert candidate.requests[rid].block_ids == control.requests[rid].block_ids
        assert candidate.input_batch.spec_token_ids[index] == control.input_batch.spec_token_ids[index]
        assert candidate.input_batch.num_computed_tokens_cpu[index] == control.input_batch.num_computed_tokens_cpu[index]
        assert (
            candidate.input_batch.token_ids_cpu[index, :6].tolist()
            == control.input_batch.token_ids_cpu[index, :6].tolist()
        )
