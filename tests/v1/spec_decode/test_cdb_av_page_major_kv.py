# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm.v1.spec_decode.cdb_av_page_major_kv import LayerPage, PageMajorKV


def test_page_strides_preserve_all_layer_cells_in_each_typed_page():
    layers = [LayerPage("t0", False, 2, 4), LayerPage("t1", False, 2, 4),
              LayerPage("d0", True, 1, 4)]
    layout = PageMajorKV(layers, blocks=3, block_tokens=2, device="cpu")
    views = layout.views()
    for index, tensor in enumerate(views.values(), 1):
        for block in range(3):
            tensor[:, block].fill_(index * 10 + block)
    for index, tensor in enumerate(views.values(), 1):
        for block in range(3):
            assert torch.all(tensor[:, block] == index * 10 + block)
    proof = layout.attest(views, {"d0"})
    assert proof["target_layers"] == 2 and proof["draft_layers"] == 1
    assert proof["storage_bytes"] == sum(t.numel() * t.element_size() for t in views.values())


def test_worker_rejects_backing_mismatch_and_invalid_block_ids():
    layout = PageMajorKV([LayerPage("t", False, 2, 4), LayerPage("d", True, 1, 4)],
                         blocks=3, block_tokens=2, device="cpu")
    views = layout.views()
    with pytest.raises(RuntimeError, match="view changed"):
        layout.attest({**views, "t": views["t"].clone()}, {"d"})
    with pytest.raises(RuntimeError, match="view changed"):
        layout.attest(views, {"t"})
    layout.validate_blocks([0, 2])
    with pytest.raises(RuntimeError, match="outside"):
        layout.validate_blocks([1, 3])
