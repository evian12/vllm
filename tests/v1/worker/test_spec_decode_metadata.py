# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu_model_runner import GPUModelRunner


@pytest.mark.parametrize(
    ("scheduled", "drafts"),
    [
        ([9], [8]),
        ([4, 1024, 4, 24], [3, 0, 0, 8]),
        ([32, 21, 16, 14], [8, 8, 8, 8]),
        ([63, 1], [0, 0]),
    ],
)
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_packed_verify_metadata(scheduled, drafts, index_dtype):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.device = torch.device("cpu")
    runner.arange_np = np.arange(2048, dtype=np.int64)
    input_ids = torch.arange(sum(scheduled), dtype=torch.int32) * 7 + 3
    runner.input_ids = SimpleNamespace(gpu=input_ids)
    counts = np.array(drafts, dtype=np.int32)
    ends = np.cumsum(scheduled, dtype=index_dtype)
    result = runner._calc_spec_decode_metadata(counts, ends)

    logits, target, bonus, draft_ids = [], [], [], []
    for end, count in zip(ends.tolist(), drafts, strict=True):
        target.extend(range(len(logits), len(logits) + count))
        bonus.append(len(logits) + count)
        logits.extend(range(end - count - 1, end))
        draft_ids.extend(input_ids[end - count : end].tolist())
    expected = {
        "logits_indices": logits,
        "target_logits_indices": target,
        "bonus_logits_indices": bonus,
        "draft_token_ids": draft_ids,
        "cu_num_draft_tokens": np.cumsum(drafts).tolist(),
        "cu_num_sampled_tokens": [index + 1 for index in bonus],
    }
    for name, values in expected.items():
        value = getattr(result, name)
        assert value.dtype == (
            torch.int64 if name == "logits_indices" and index_dtype == np.int64 else torch.int32
        )
        assert value.is_contiguous()
        assert value.tolist() == values
    assert result.num_draft_tokens == drafts

    next_result = runner._calc_spec_decode_metadata(counts, ends)
    next_result.logits_indices.fill_(-1)
    assert result.logits_indices.tolist() == logits
    assert next_result.target_logits_indices.tolist() == target
    assert next_result.bonus_logits_indices.tolist() == bonus
