# SPDX-License-Identifier: Apache-2.0
"""Bind typed FA2 views and apply resource-manager mapping transactions."""
import json
import os

import torch

from vllm.logger import init_logger
from vllm.v1.spec_decode.cdb_av_page_major_kv import LayerPage, shared_address_views
from vllm.v1.spec_decode.cdb_av_shared_kv import KVDomain
from vllm.v1.kv_cache_interface import FullAttentionSpec

logger = init_logger(__name__)


class LiveKVWorker:
    def __init__(self, device, total, page_bytes, initial_blocks):
        self.device = device
        self.page_bytes = page_bytes
        self.bytes = total
        self.counts = [total // width for width in page_bytes]
        self.initial_blocks = initial_blocks
        self.logical = ({0: ("", 0, -1)}, {0: ("", 0, -1)})
        self.used = set(range(page_bytes[0] // page_bytes[1]))
        self.previous_domain = {}
        self.reuse_directions = set()
        self._release_history = {} if os.getenv("CDB_EXPERIMENT_REUSE_RELEASED_KV") == "1" else None
        self._diagnostic_bindings = {}
        self._diagnostic_directions = set()
        self.sequence = 0

    def apply(self, payload):
        if payload["sequence"] != self.sequence + 1:
            raise RuntimeError("Stale shared KV Worker transaction")
        logical = tuple(side.copy() for side in self.logical)
        used = self.used.copy()
        released = payload["release"]
        ratio = self.page_bytes[0] // self.page_bytes[1]
        ownership = self.previous_domain.copy()
        crossed = set()
        history = self._release_history.copy() if self._release_history is not None else None
        bindings = self._diagnostic_bindings.copy()

        if released:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.device))
            event.synchronize()
        for rows, release in ((payload["add"], False), (released, True)):
            for row in rows:
                side = KVDomain(row["domain"])
                for block, physical in zip(row["logical"], row["physical"], strict=True):
                    if not 0 < block < self.counts[side] or not 0 < physical < self.counts[side]:
                        raise RuntimeError("Shared KV address outside its typed view")
                    value = row["owner"], physical, row["lease"]
                    stride = ratio if side == KVDomain.TARGET else 1
                    units = set(range(physical * stride, (physical + 1) * stride))
                    if release:
                        if logical[side].get(block) != value or not units <= used:
                            raise RuntimeError("Stale or foreign shared KV release")
                        del logical[side][block]
                        used.difference_update(units)
                        ownership.update((unit, side) for unit in units)
                        if history is not None:
                            bindings.pop((side, block), None)
                            proof = {"release_domain": side.name, "release_owner": row["owner"],
                                     "release_lease": row["lease"], "release_logical": block,
                                     "release_physical": physical, "release_ack": payload["sequence"]}
                            history.update((unit, proof) for unit in units)
                    else:
                        if block in logical[side] or used.intersection(units):
                            raise RuntimeError("Overlapping live shared KV address")
                        changed = {ownership[unit] for unit in units if unit in ownership and ownership[unit] != side}
                        crossed.update((previous, side) for previous in changed)
                        if history is not None and changed:
                            unit = min(unit for unit in units if ownership.get(unit) in changed)
                            bindings[(side, block)] = {**history[unit], "physical_unit": unit,
                                                       "mapped_domain": side.name, "mapped_owner": row["owner"],
                                                       "mapped_lease": row["lease"], "mapped_logical": block,
                                                       "mapped_physical": physical,
                                                       "mapping_sequence": payload["sequence"]}
                        logical[side][block] = value
                        used.update(units)
        if os.getenv("CDB_AV_SHARED_KV_TRACE") == "1":
            for source, destination in sorted(crossed):
                if (source, destination) not in self.reuse_directions:
                    logger.info("[CDB_SHARED_KV_CROSS] %s -> %s sequence=%d", source.name, destination.name,
                                payload["sequence"])
        self.reuse_directions.update(crossed)
        self.logical, self.used, self.previous_domain = logical, used, ownership
        self._release_history, self._diagnostic_bindings = history, bindings
        self.sequence = payload["sequence"]
        return {"sequence": self.sequence, "released": released}

    def translate(self, domain, ids, owner=None):
        table = self.logical[domain]
        result = []
        for block in ids:
            entry = table.get(block)
            if entry is None or (block and owner is not None and entry[0] != owner):
                raise RuntimeError(f"Worker did not receive shared KV mapping: {domain.name} {owner} {block}")
            if self._release_history is not None:
                witness = self._diagnostic_bindings.get((domain, block))
                if witness is not None:
                    direction = witness["release_domain"], witness["mapped_domain"]
                    if direction not in self._diagnostic_directions:
                        self._diagnostic_directions.add(direction)
                        logger.info("[CDB_SHARED_KV_REUSE] %s", json.dumps(witness, sort_keys=True))
            result.append(entry[1])
        return result

    def proof(self):
        return dict(schema=1, domains_disjoint=True, num_blocks=self.initial_blocks,
                    block_size=16, target_layers=32, draft_layers=16,
                    layout="dynamic_shared", storage_bytes=self.bytes,
                    page_bytes=self.page_bytes, physical_block_counts=self.counts)


def initialize_shared_kv(runner, config, kernel_block_sizes):
    if (len(config.kv_cache_groups) != 1 or kernel_block_sizes != [16]
            or runner.shared_kv_cache_layers or runner.runner_only_attn_layers):
        raise RuntimeError("Shared KV supports one 16-token full-attention group")
    draft_names = set(runner.drafter.attn_layer_names)
    layers = []
    for group in runner._kv_cache_spec_attn_group_iterator():
        spec = group.kv_cache_spec
        if (not isinstance(spec, FullAttentionSpec) or spec.dtype != torch.bfloat16
                or group.backend.get_name() != "FLASH_ATTN"):
            raise RuntimeError("Shared KV currently supports BF16 FA2")
        layers.extend(LayerPage(layer, layer in draft_names, spec.num_kv_heads, spec.head_size)
                      for layer in group.layer_names)
    if (len(layers) != 48 or len(draft_names) != 16
            or {layer.name for layer in layers} != set(config.kv_cache_groups[0].layer_names)):
        raise RuntimeError("Unsupported shared KV layer geometry")
    sizes = tuple(sum(2 * 16 * row.heads * row.width * 2 for row in layers if row.draft == draft)
                  for draft in (False, True))
    total = sum(tensor.size for tensor in config.kv_cache_tensors)
    if sizes != (2 * 1024**2, 512 * 1024) or total != sum(sizes) * config.num_blocks:
        raise RuntimeError("Unexpected Llama shared KV memory layout")
    usable = total // sizes[0] * sizes[0]
    if usable != total:
        logger.info("[CDB_SHARED_KV_TAIL] total=%d usable=%d", total, usable)
    backing = torch.zeros(usable // 2, dtype=torch.bfloat16, device=runner.device)
    worker = LiveKVWorker(runner.device, usable, sizes, config.num_blocks)
    runner._cdb_live_kv = worker
    runner.drafter._cdb_live_kv = worker
    return shared_address_views(backing, layers, block_tokens=16)
