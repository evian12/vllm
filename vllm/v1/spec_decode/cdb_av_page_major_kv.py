# SPDX-License-Identifier: Apache-2.0
"""Worker views with all layers of one typed KV page at an aligned address."""
from dataclasses import dataclass
from math import prod

import torch

from vllm.v1.kv_cache_interface import FullAttentionSpec


@dataclass(frozen=True)
class LayerPage:
    name: str
    draft: bool
    heads: int
    width: int


class PageMajorKV:
    """One backing. Fixed page ownership ranges in this layout-only pilot."""

    def __init__(self, layers, *, blocks, block_tokens, device):
        if (blocks < 2 or block_tokens <= 0
                or len({row.name for row in layers}) != len(layers)
                or {row.draft for row in layers} != {False, True}
                or any(row.heads < 1 or row.width < 1 for row in layers)):
            raise ValueError("Invalid CDB page-major KV geometry")
        self.blocks, self.block_tokens = blocks, block_tokens
        self.descriptors = {}
        offset = 0
        for draft in (False, True):
            members = [row for row in layers if row.draft == draft]
            cell_sizes = [2 * block_tokens * row.heads * row.width for row in members]
            pitch = sum(cell_sizes)
            layer_offset = offset
            for row, elements in zip(members, cell_sizes):
                shape = (2, blocks, block_tokens, row.heads, row.width)
                stride = (elements // 2, pitch, row.heads * row.width, row.width, 1)
                self.descriptors[row.name] = (row.draft, layer_offset, shape, stride)
                layer_offset += elements
            offset += pitch * blocks
        self.storage = torch.zeros(offset, device=device, dtype=torch.bfloat16)

    def views(self):
        return {name: self.storage.as_strided(shape, stride, storage_offset=offset)
                for name, (_, offset, shape, stride) in self.descriptors.items()}

    def attest(self, actual, draft_names):
        if set(actual) != self.descriptors.keys():
            raise RuntimeError("Worker page-major layer set mismatch")
        pointer = self.storage.untyped_storage().data_ptr()
        for name, (draft, offset, shape, stride) in self.descriptors.items():
            tensor = actual[name]
            if (draft != (name in draft_names)
                    or tensor.dtype != self.storage.dtype
                    or tensor.untyped_storage().data_ptr() != pointer
                    or tensor.storage_offset() != offset
                    or tuple(tensor.shape) != shape or tuple(tensor.stride()) != stride):
                raise RuntimeError(f"Worker page-major KV view changed for {name}")
        return dict(schema=1, domains_disjoint=True, num_blocks=self.blocks,
                    block_size=self.block_tokens, target_layers=len(actual) - len(draft_names),
                    draft_layers=len(draft_names), layout="page_major_fixed_partitions",
                    storage_bytes=self.storage.numel() * self.storage.element_size())

    def validate_blocks(self, blocks):
        if any(type(block) is not int or not 0 <= block < self.blocks for block in blocks):
            raise RuntimeError("Worker received a KV block outside its page-major layout")


def initialize_page_major(runner, config, kernel_block_sizes):
    if (len(config.kv_cache_groups) != 1 or kernel_block_sizes != [16]
            or runner.shared_kv_cache_layers or runner.runner_only_attn_layers):
        raise RuntimeError("Page-major CDB requires one 16-token unshared KV group")
    draft_names = set(runner.drafter.attn_layer_names)
    layers = []
    for group in runner._kv_cache_spec_attn_group_iterator():
        spec = group.kv_cache_spec
        if (not isinstance(spec, FullAttentionSpec) or spec.block_size != 16
                or spec.dtype != torch.bfloat16 or group.backend.get_name() != "FLASH_ATTN"):
            raise RuntimeError("Page-major CDB currently requires BF16 FA2 full attention")
        layers.extend(LayerPage(name, name in draft_names, spec.num_kv_heads, spec.head_size)
                      for name in group.layer_names)
    if ({row.name for row in layers} != set(config.kv_cache_groups[0].layer_names)
            or not draft_names.issubset(config.kv_cache_groups[0].layer_names)):
        raise RuntimeError("Page-major CDB layer coverage mismatch")
    layout = PageMajorKV(layers, blocks=config.num_blocks, block_tokens=16, device=runner.device)
    sizes = {item.shared_by[0]: item.size for item in config.kv_cache_tensors if len(item.shared_by) == 1}
    if (len(sizes) != len(config.kv_cache_tensors)
            or sizes != {name: prod(shape) * layout.storage.element_size()
                         for name, (_, _, shape, _) in layout.descriptors.items()}):
        raise RuntimeError("Page-major CDB changed the physical KV budget")
    runner._cdb_page_major_layout = layout
    return layout.views()


def shared_address_views(storage, layers, *, block_tokens):
    """Create typed views over the same storage for a physical-page map.

    Both domain views can address the range. The map must supply disjoint live
    block IDs and retain ownership until the Worker confirms release.
    """
    if (storage.ndim != 1 or not storage.is_contiguous() or storage.dtype != torch.bfloat16
            or block_tokens <= 0 or {layer.draft for layer in layers} != {False, True}
            or len({layer.name for layer in layers}) != len(layers)
            or any(layer.heads < 1 or layer.width < 1 for layer in layers)):
        raise ValueError("Invalid shared page-major view")
    result = {}
    for draft in (False, True):
        members = [row for row in layers if row.draft == draft]
        sizes = [2 * block_tokens * row.heads * row.width for row in members]
        pitch = sum(sizes)
        blocks = storage.numel() // pitch
        if blocks < 2 or storage.numel() % pitch:
            raise ValueError("Shared backing cannot be divided into typed page pitches")
        offset = 0
        for row, size in zip(members, sizes):
            shape = (2, blocks, block_tokens, row.heads, row.width)
            stride = (size // 2, pitch, row.heads * row.width, row.width, 1)
            result[row.name] = storage.as_strided(shape, stride, storage_offset=offset)
            offset += size
    return result
