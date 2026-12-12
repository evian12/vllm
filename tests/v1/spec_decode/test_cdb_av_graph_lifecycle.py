# SPDX-License-Identifier: Apache-2.0
"""Graph ownership controls;real CUDA tests exercise a deliberately tiny model."""
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock
import weakref

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.spec_decode import cdb_av_refill as module
from vllm.v1.spec_decode.cdb_av_refill import RefillSession


class TinyModel(torch.nn.Module):
    def __init__(self, bias, device):
        super().__init__()
        self.register_buffer(
            "bias", torch.tensor([bias], device=device, dtype=torch.float32)
        )

    def forward(self, input_ids, positions, inputs_embeds=None):
        return (input_ids.float() + self.bias).unsqueeze(-1)

    def compute_logits(self, hidden):
        return hidden.clone()


def session_and_metadata(device="cpu", qlens=(1,)):
    session = RefillSession.__new__(RefillSession)
    positions = torch.arange(4, device=device, dtype=torch.int64)
    layer = NS(kv_cache=[torch.zeros((2, 1, 16, 1, 1), device=device)])
    session.p = NS(
        model=TinyModel(10, device),
        device=torch.device(device),
        input_ids=torch.arange(2, 6, device=device, dtype=torch.int32),
        _slot_mapping_buffer=torch.zeros(4, device=device, dtype=torch.int64),
        _get_positions=lambda n: positions[:n],
        _set_positions=lambda n, value: positions[:n].copy_(value),
        _get_slot_mapping=lambda n, value: value,
        attn_layer_names=["layer"],
        model_returns_tuple=lambda: False,
        max_model_len=1024,
        cudagraph_dispatcher=NS(
            dispatch=lambda n: (CUDAGraphMode.NONE, NS(num_tokens=n))
        ),
        vllm_config=NS(compilation_config=NS(static_forward_context={"layer": layer})),
    )
    session.capacity, session.block_size = 4, 16
    session.builder = NS(build_for_drafting=lambda cad, draft_index: NS())
    session._draft_stage_profiler = None
    session._draft_stage_metadata_ms = 0.0
    session.forward_count = session.row_sum = session.steps_completed = 0
    session.window, session.graph_query_bound = 1, 8
    starts = torch.tensor([0] + list(torch.tensor(qlens).cumsum(0)), dtype=torch.int32)
    n = sum(qlens)
    cad = CommonAttentionMetadata(
        query_start_loc=starts.to(device),
        query_start_loc_cpu=starts,
        seq_lens=torch.full((len(qlens),), 8, dtype=torch.int32, device=device),
        num_reqs=len(qlens),
        num_actual_tokens=n,
        max_query_len=max(qlens),
        max_seq_len=8,
        block_table_tensor=torch.zeros(
            (len(qlens), 1), dtype=torch.int32, device=device
        ),
        slot_mapping=torch.arange(n, device=device, dtype=torch.int64),
        causal=True,
        _seq_lens_cpu=None,
        _num_computed_tokens_cpu=None,
    )
    return session, cad


@pytest.fixture
def cpu_capture(monkeypatch):
    # CPU tests execute the actual dispatch/cache code, not CUDA kernels.
    class FakeGraph:
        def replay(self):
            pass

    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda graph: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(module, "set_forward_context", lambda *a, **k: nullcontext())
    monkeypatch.setenv("CDB_AV_DRAFT_GRAPH_VALIDATE", "0")


def test_same_model_reuses_its_capture(cpu_capture):
    session, cad = session_and_metadata()
    key = session._decode_graph_key(cad, 1)
    first = session._decode_graph_forward(cad, 1, key)
    entry = session.p._cdb_decode_graphs[key]
    second = session._decode_graph_forward(cad, 1, key)
    assert session.p._cdb_decode_graphs[key] is entry
    assert torch.equal(first, second)


def test_model_replacement_never_replays_previous_backbone(cpu_capture):
    session, cad = session_and_metadata()
    key = session._decode_graph_key(cad, 1)
    old_output = session._decode_graph_forward(cad, 1, key)
    old_entry = session.p._cdb_decode_graphs[key]
    old_model = (
        session.p.model
    )  # Keep old storage alive;the test needs no undefined memory.
    session.p.model = TinyModel(30, "cpu")
    output = session._decode_graph_forward(cad, 1, key)
    expected = session.p.model(session.p.input_ids[:1], session.p._get_positions(1))
    assert torch.equal(output, expected), (output.tolist(), expected.tolist())
    assert session.p._cdb_decode_graphs[key] is not old_entry
    assert not torch.equal(output, old_output)
    assert old_model is not session.p.model


def test_old_model_budget_and_warmup_history_do_not_block_new_model(
    cpu_capture, monkeypatch
):
    session, cad = session_and_metadata(qlens=(1, 2))
    old_model = session.p.model
    session.p._cdb_decode_graph_model_ref = weakref.ref(old_model)
    old_key = (4, 16, 2, "dynamic8")
    session.p._cdb_decode_graphs = {old_key: object()}
    session.p._cdb_ragged_graph_hits = Counter({old_key: 99})
    session.p.model = TinyModel(30, "cpu")
    monkeypatch.setenv("CDB_AV_DRAFT_DECODE_GRAPH", "1")
    monkeypatch.setenv("CDB_AV_DRAFT_RAGGED_GRAPH", "1")
    monkeypatch.setenv("CDB_AV_DRAFT_RAGGED_DYNAMIC", "1")
    monkeypatch.setenv("CDB_AV_RAGGED_GRAPH_MAX_KEYS", "1")
    monkeypatch.setenv("CDB_AV_RAGGED_GRAPH_MIN_HITS", "1")
    execute_graph = Mock(return_value=torch.tensor([[32.0], [34.0]]))
    monkeypatch.setattr(session, "_decode_graph_forward", execute_graph)
    session._forward(
        session.p.input_ids[:3].clone(),
        session.p._get_positions(3).clone(),
        cad,
        torch.tensor([0, 2]),
        ["a", "b"],
        "mixed_prefill",
    )
    execute_graph.assert_called_once()
    assert old_key not in session.p._cdb_decode_graphs
    assert old_key not in session.p._cdb_ragged_graph_hits


def test_capture_failure_does_not_publish_partial_entry(cpu_capture, monkeypatch):
    session, cad = session_and_metadata()
    key = session._decode_graph_key(cad, 1)

    def fail(*args, **kwargs):
        raise RuntimeError("injected capture failure")

    monkeypatch.setattr(torch.cuda, "graph", fail)
    with pytest.raises(RuntimeError, match="injected capture failure"):
        session._decode_graph_forward(cad, 1, key)
    assert key not in session.p._cdb_decode_graphs


def test_replay_error_propagates_without_eager_retry(cpu_capture, monkeypatch):
    session, cad = session_and_metadata()
    key = session._decode_graph_key(cad, 1)
    session._decode_graph_forward(cad, 1, key)
    graph = session.p._cdb_decode_graphs[key]["graph"]
    monkeypatch.setattr(
        graph, "replay", Mock(side_effect=RuntimeError("injected replay failure"))
    )
    eager = Mock(side_effect=AssertionError("unexpected eager retry"))
    monkeypatch.setattr(session.p.model, "forward", eager)
    with pytest.raises(RuntimeError, match="injected replay failure"):
        session._decode_graph_forward(cad, 1, key)
    eager.assert_not_called()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA lifecycle gate")
def test_GPU_model_replacement_uses_new_backbone(monkeypatch):
    monkeypatch.setenv("CDB_AV_DRAFT_GRAPH_VALIDATE", "0")
    monkeypatch.setattr(module, "set_forward_context", lambda *a, **k: nullcontext())
    session, cad = session_and_metadata("cuda")
    key = session._decode_graph_key(cad, 1)
    # Warm the ordinary kernels before real CUDA capture.
    for _ in range(3):
        session.p.model(session.p.input_ids[:1], session.p._get_positions(1))
    torch.cuda.synchronize()
    first = session._decode_graph_forward(cad, 1, key).clone()
    old_entry, old_model = session.p._cdb_decode_graphs[key], session.p.model
    session.p.model = TinyModel(30, "cuda")
    expected = session.p.model(session.p.input_ids[:1], session.p._get_positions(1))
    output = session._decode_graph_forward(cad, 1, key)
    assert torch.equal(output, expected), (output.tolist(), expected.tolist())
    assert session.p._cdb_decode_graphs[key] is not old_entry
    assert not torch.equal(output, first)
    assert old_model is not session.p.model


def test_full_draft_graph_pool_follows_storage_epoch_and_replay_stream(cpu_capture, monkeypatch):
    session, cad = session_and_metadata()
    session.policy = "hf_confidence"
    session.p.vllm_config.scheduler_config = NS(async_scheduling=False)
    monkeypatch.setenv("CDB_AV_PERSISTENT", "1")
    monkeypatch.setenv("CDB_AV_DRAFT_GRAPH_SHARED_POOL", "1")
    monkeypatch.setenv("CDB_EXPERIMENT_DRAFT_FULL_GRAPH", "1")
    stream = NS(cuda_stream=12)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    handle = Mock(side_effect=[(1, 1), (1, 2)])
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", handle)
    capture = Mock(side_effect=lambda graph, pool=None: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", capture)

    session._decode_graph_forward(cad, 1, (1, 16))
    session._decode_graph_forward(cad, 1, (1, 32))
    assert [call.kwargs["pool"] for call in capture.call_args_list] == [(1, 1), (1, 1)]
    assert handle.call_count == 1

    stream.cuda_stream = 21
    session._decode_graph_forward(cad, 1, (1, 16))
    assert capture.call_args.kwargs == {}
    assert session.p._cdb_decode_graphs[(1, 16)]["pool_stream"] is None
    assert session.p._cdb_decode_graphs[(1, 32)]["pool_stream"] == 12

    session.p.model = TinyModel(30, "cpu")
    session._decode_graph_forward(cad, 1, (1, 16))
    assert capture.call_args.kwargs["pool"] == (1, 2)
    assert handle.call_count == 2
