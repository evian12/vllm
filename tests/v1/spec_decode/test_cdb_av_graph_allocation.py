# SPDX-License-Identifier: Apache-2.0
"""Allocation epochs must be checked before a stale ragged capture budget."""
from collections import Counter
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from tests.v1.spec_decode.test_cdb_av_graph_lifecycle import (
    cpu_capture,
    session_and_metadata,
)
from vllm.v1.spec_decode import cdb_av_refill as module


@pytest.fixture
def graph_flags(monkeypatch):
    for name, value in {
        "CDB_AV_DRAFT_DECODE_GRAPH": "1",
        "CDB_AV_DRAFT_RAGGED_GRAPH": "1",
        "CDB_AV_DRAFT_RAGGED_DYNAMIC": "1",
        "CDB_AV_RAGGED_GRAPH_MAX_KEYS": "1",
        "CDB_AV_RAGGED_GRAPH_MIN_HITS": "1",
        "CDB_AV_DRAFT_GRAPH_VALIDATE": "0",
    }.items():
        monkeypatch.setenv(name, value)


def seed_budget():
    session, cad = session_and_metadata(qlens=(1, 2))
    session._ensure_decode_graph_model()
    old_key = (4, 16, 2, "dynamic8")
    session.p._cdb_decode_graph_storage = session._decode_graph_storage()
    session.p._cdb_decode_graphs = {old_key: object()}
    session.p._cdb_ragged_graph_hits = Counter({old_key: 99})
    return session, cad, old_key


def dispatch(session, cad):
    return session._forward(
        session.p.input_ids[:3].clone(),
        session.p._get_positions(3).clone(),
        cad,
        torch.tensor([0, 2], device=session.p.device),
        ["a", "b"],
        "mixed_prefill",
    )


def replace_allocation(session, field):
    p = session.p
    if field == "input_ids":
        old = p.input_ids
        p.input_ids = old.clone()
    elif field == "positions":
        old = p._get_positions(4)
        fresh = old.clone()
        p._get_positions = lambda n: fresh[:n]
        p._set_positions = lambda n, value: fresh[:n].copy_(value)
    elif field == "slot_mapping":
        old = p._slot_mapping_buffer
        p._slot_mapping_buffer = old.clone()
    else:
        layer = p.vllm_config.compilation_config.static_forward_context["layer"]
        old = layer.kv_cache[0]
        layer.kv_cache[0] = old.clone()
    return old


@pytest.mark.parametrize("field", ["input_ids", "positions", "slot_mapping", "kv"])
def test_reallocation_invalidates_before_budget(
    cpu_capture, graph_flags, monkeypatch, field
):
    session, cad, old_key = seed_budget()
    old_storage = session._decode_graph_storage()
    previous_buffer = replace_allocation(session, field)
    assert old_storage != session._decode_graph_storage()
    execute = Mock(return_value=torch.tensor([[12.0], [14.0]]))
    monkeypatch.setattr(session, "_decode_graph_forward", execute)
    dispatch(session, cad)
    execute.assert_called_once()
    assert old_key not in session.p._cdb_decode_graphs
    assert old_key not in session.p._cdb_ragged_graph_hits
    assert previous_buffer is not None


def test_unchanged_allocation_keeps_full_budget(cpu_capture, graph_flags, monkeypatch):
    session, cad, old_key = seed_budget()
    execute = Mock(side_effect=AssertionError("budget must prevent capture"))
    monkeypatch.setattr(session, "_decode_graph_forward", execute)
    output = dispatch(session, cad)
    execute.assert_not_called()
    assert old_key in session.p._cdb_decode_graphs
    assert torch.equal(output, torch.tensor([[12.0], [14.0]]))


@pytest.mark.parametrize("cached_key", [False, True])
def test_reallocation_restarts_original_warmup(
    cpu_capture, graph_flags, monkeypatch, cached_key
):
    session, cad, old_key = seed_budget()
    key = session._mixed_graph_key(cad, 3, dynamic=True, max_query=8)
    session.p._cdb_ragged_graph_hits[key] = 99
    if cached_key:
        session.p._cdb_decode_graphs[key] = object()
    previous_buffer = replace_allocation(session, "kv")
    monkeypatch.setenv("CDB_AV_RAGGED_GRAPH_MIN_HITS", "8")
    execute = Mock(return_value=torch.tensor([[12.0], [14.0]]))
    monkeypatch.setattr(session, "_decode_graph_forward", execute)
    for _ in range(7):
        dispatch(session, cad)
    execute.assert_not_called()
    assert old_key not in session.p._cdb_decode_graphs
    assert session.p._cdb_ragged_graph_hits[key] == 7
    dispatch(session, cad)
    execute.assert_called_once()
    assert previous_buffer is not None


def test_direct_capture_reallocation_drops_old_warmup(cpu_capture):
    session, cad = session_and_metadata()
    key = session._decode_graph_key(cad, 1)
    session._decode_graph_forward(cad, 1, key)
    old_entry = session.p._cdb_decode_graphs[key]
    session.p._cdb_ragged_graph_hits["old-epoch"] = 99
    previous_buffer = replace_allocation(session, "kv")
    session._decode_graph_forward(cad, 1, key)
    assert session.p._cdb_decode_graphs[key] is not old_entry
    assert not session.p._cdb_ragged_graph_hits
    assert previous_buffer is not None


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA allocation lifecycle gate"
)
def test_GPU_reallocated_KV_retires_old_capture_budget(graph_flags, monkeypatch):
    monkeypatch.setattr(module, "set_forward_context", lambda *a, **k: nullcontext())
    session, old_cad = session_and_metadata("cuda", qlens=(2, 2))
    for _ in range(3):
        session.p.model(session.p.input_ids, session.p._get_positions(4))
    torch.cuda.synchronize()
    session._forward(
        session.p.input_ids.clone(),
        session.p._get_positions(4).clone(),
        old_cad,
        torch.tensor([1, 3], device="cuda"),
        ["a", "b"],
        "mixed_prefill",
    )
    old_key = session._mixed_graph_key(old_cad, 4, dynamic=True, max_query=8)
    old_entry = session.p._cdb_decode_graphs[old_key]
    old_buffer = replace_allocation(session, "kv")
    _, cad = session_and_metadata("cuda", qlens=(1, 2))
    output = dispatch(session, cad)
    new_key = session._mixed_graph_key(cad, 3, dynamic=True, max_query=8)
    assert old_key not in session.p._cdb_decode_graphs
    assert new_key in session.p._cdb_decode_graphs
    assert session.p._cdb_decode_graphs[new_key] is not old_entry
    assert torch.equal(output, torch.tensor([[12.0], [14.0]], device="cuda"))
    assert old_buffer is not None
