# SPDX-License-Identifier: Apache-2.0
"""CPU control-flow gates for actual Target cache/resource/failure functions.

CUDA addresses/kernels are simulated here; real-model correctness and memory
pressure require separate GPU evidence.
"""
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock
import weakref

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.v1.spec_decode import cdb_av_target_graph as module


def metadata_schema():
    # Load the exact standalone dataclass without importing hardware backend
    # registration, which queries CUDA while this control-flow suite is CPU-only.
    import ast
    from dataclasses import dataclass
    from pathlib import Path
    path = Path(module.__file__).parents[1] / 'attention/backends/flash_attn.py'
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                and n.name == 'FlashAttentionMetadata')
    namespace = dict(torch=torch, dataclass=dataclass,
                     __name__='vllm.v1.attention.backends.flash_attn')
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['FlashAttentionMetadata']


FlashAttentionMetadata = metadata_schema()


class CudaFlagTensor(torch.Tensor):
    """CPU storage with only the scope flag overridden, never a CUDA tensor."""

    @property
    def is_cuda(self):
        return True


class TinyModel(torch.nn.Module):
    def forward(self, input_ids, positions, intermediate_tensors, inputs_embeds):
        return (input_ids.float() + positions.float()).unsqueeze(-1)


@pytest.fixture
def graph_case(monkeypatch):
    monkeypatch.setenv('CDB_AV_TARGET_GRAPH_VALIDATE', '0')
    monkeypatch.setenv('CDB_AV_TRACE_TARGET_GRAPH', '0')
    ids = torch.tensor([2, 3, 4], dtype=torch.int32).as_subclass(CudaFlagTensor)
    positions = torch.tensor([7, 6, 7], dtype=torch.int64)
    starts = torch.tensor([0, 1, 3], dtype=torch.int32)
    live = FlashAttentionMetadata(
        num_actual_tokens=3, max_query_len=2, query_start_loc=starts,
        max_seq_len=8, seq_lens=torch.tensor([8, 8], dtype=torch.int32),
        block_table=torch.tensor([[1], [2]], dtype=torch.int32),
        slot_mapping=torch.tensor([23, 38, 39], dtype=torch.int64),
        use_cascade=False, common_prefix_len=0, cu_prefix_query_lens=None,
        prefix_kv_lens=None, suffix_kv_lens=None)
    layer = NS(kv_cache=[torch.zeros((2, 4, 16, 1, 1), dtype=torch.bfloat16)
                           .as_subclass(CudaFlagTensor)])
    model = TinyModel()
    runner = NS(model=model, input_batch=NS(req_ids=['a', 'b']),
                query_start_loc=NS(cpu=starts),
                vllm_config=NS(compilation_config=NS(
                    static_forward_context={'layer': layer})))
    graph = module.TargetFullGraph.__new__(module.TargetFullGraph)
    graph.r = runner
    graph.model_ref = weakref.ref(model)
    graph.layers = {'layer': layer}
    graph.capacity, graph.max_query, graph.max_model_len = 4, 9, 1024
    graph.dynamic, graph.seq_floor = True, 0
    graph.limit, graph.min_hits = 1, 1
    graph.wide_min_hits = None
    graph.exact_solo = False
    graph.cache, graph.hits, graph.counts = {}, Counter(), Counter()
    graph.reuse_bounds, graph.replay_host = False, False
    graph.storage = None
    graph.timing_enabled, graph.timing_samples = False, 0
    context = NS(cudagraph_runtime_mode=CUDAGraphMode.NONE, ubatch_slices=None,
                 attn_metadata={'layer': live},
                 slot_mapping={'layer': live.slot_mapping})
    monkeypatch.setattr(module, 'get_forward_context', lambda: context)
    monkeypatch.setattr(module, 'set_forward_context', lambda *a, **k: nullcontext())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: None)
    monkeypatch.setattr(torch.cuda, 'graph', lambda graph: nullcontext())
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (1024**3, 2*1024**3))

    class FakeGraph:
        def replay(self):
            pass

    monkeypatch.setattr(torch.cuda, 'CUDAGraph', FakeGraph)
    graph._storage()
    return graph, (ids, positions, None, None, {}), context, layer


def fail(message):
    def raising(*args, **kwargs):
        raise RuntimeError(message)
    return raising


@pytest.mark.parametrize('free,captured', [
    (512*1024**2-1, False), (512*1024**2, True),
])
def test_memory_precheck_boundary_prevents_capture(graph_case, monkeypatch, free, captured):
    graph, args, _, _ = graph_case
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free, 2*1024**3))
    graph.r.model.forward = Mock(wraps=graph.r.model.forward)
    output = graph.forward(*args)
    assert bool(graph.cache) is captured
    assert (output is not None) is captured
    assert graph.r.model.forward.call_count == int(captured)
    assert graph.counts['capture' if captured else 'fallback_memory'] == 1


def test_wide_capture_waits_for_observed_reuse_without_reserving_slots(graph_case, monkeypatch):
    graph, args, _, _ = graph_case
    graph.wide_min_hits = 3
    memory = Mock(return_value=(1024**3, 2*1024**3))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', memory)
    assert graph.forward(*args) is None
    assert graph.forward(*args) is None
    assert graph.counts['fallback_wide_warmup'] == 2
    assert not graph.cache
    memory.assert_not_called()
    assert graph.forward(*args) is not None
    memory.assert_called_once()
    assert len(graph.cache) == 1


@pytest.mark.parametrize('kind', ['budget', 'warmup'])
def test_policy_fallback_happens_before_memory_and_capture(graph_case, monkeypatch, kind):
    graph, args, _, _ = graph_case
    if kind == 'budget':
        graph.cache[('another-key',)] = object()
    else:
        graph.min_hits = 8
    monkeypatch.setattr(torch.cuda, 'mem_get_info', fail('unexpected memory call'))
    graph.r.model.forward = Mock(side_effect=AssertionError('unexpected model call'))
    assert graph.forward(*args) is None
    graph.r.model.forward.assert_not_called()
    assert graph.counts['fallback_'+kind] == 1


@pytest.mark.parametrize('stage', ['metadata', 'construct', 'context', 'model'])
def test_capture_failure_never_publishes_partial_entry(graph_case, monkeypatch, stage):
    graph, args, _, _ = graph_case
    if stage == 'metadata':
        monkeypatch.setattr(module, 'clone_metadata', fail('injected capture failure'))
    elif stage == 'construct':
        monkeypatch.setattr(torch.cuda, 'CUDAGraph', fail('injected capture failure'))
    elif stage == 'context':
        monkeypatch.setattr(torch.cuda, 'graph', fail('injected capture failure'))
    else:
        graph.r.model.forward = Mock(side_effect=RuntimeError('injected capture failure'))
    with pytest.raises(RuntimeError, match='injected capture failure'):
        graph.forward(*args)
    assert not graph.cache
    assert not graph.counts['capture']


def test_replay_failure_propagates_without_eager_retry(graph_case, monkeypatch):
    graph, args, _, _ = graph_case
    graph.forward(*args)
    entry = next(iter(graph.cache.values()))
    monkeypatch.setattr(entry['graph'], 'replay', fail('injected replay failure'))
    graph.r.model.forward = Mock(side_effect=AssertionError('unexpected eager retry'))
    with pytest.raises(RuntimeError, match='injected replay failure'):
        graph.forward(*args)
    graph.r.model.forward.assert_not_called()


@pytest.mark.parametrize('mutation', ['pointer', 'shape', 'stride'])
def test_KV_storage_epoch_restarts_warmup_before_cached_budget(
    graph_case, monkeypatch, mutation
):
    graph, args, _, layer = graph_case
    graph.forward(*args)
    old_entry = next(iter(graph.cache.values()))
    graph.min_hits = 8
    old = layer.kv_cache[0]
    if mutation == 'pointer':
        layer.kv_cache[0] = old.clone()
    elif mutation == 'shape':
        layer.kv_cache[0] = old.reshape(2, 4, 8, 2, 1)
    else:
        layer.kv_cache[0] = old.as_strided(old.shape, (64, 1, 4, 1, 1))
    if mutation != 'pointer':
        assert old.data_ptr() == layer.kv_cache[0].data_ptr()
    if mutation == 'stride':
        assert old.stride() != layer.kv_cache[0].stride()
    assert graph.forward(*args) is None
    assert not graph.cache
    assert list(graph.hits.values()) == [1]
    for _ in range(6):
        assert graph.forward(*args) is None
    assert graph.forward(*args) is not None
    assert next(iter(graph.cache.values())) is not old_entry
    assert old is not None


@pytest.mark.parametrize('mutation', ['model', 'attention'])
def test_owner_identity_failure_propagates_before_cached_replay(graph_case, mutation):
    graph, args, _, _ = graph_case
    graph.forward(*args)
    if mutation == 'model':
        graph.r.model = TinyModel()
    else:
        graph.r.vllm_config.compilation_config.static_forward_context['layer'] = NS()
    with pytest.raises(RuntimeError, match='identity changed'):
        graph.forward(*args)


def test_existing_capture_replays_without_new_memory_precheck(graph_case, monkeypatch):
    graph, args, _, _ = graph_case
    graph.forward(*args)
    entry = next(iter(graph.cache.values()))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', fail('unexpected capture memory query'))
    graph.r.model.forward = Mock(side_effect=AssertionError('unexpected eager call'))
    assert graph.forward(*args) is not None
    assert next(iter(graph.cache.values())) is entry
    graph.r.model.forward.assert_not_called()
    assert graph.counts['replay'] == 1


def test_invalid_model_output_does_not_publish_capture(graph_case):
    graph, args, _, _ = graph_case
    graph.r.model.forward = Mock(return_value={'unsupported': True})
    with pytest.raises(RuntimeError, match='Unsupported Target Graph model output'):
        graph.forward(*args)
    assert not graph.cache
