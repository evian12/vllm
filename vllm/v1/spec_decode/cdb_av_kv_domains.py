# SPDX-License-Identifier: Apache-2.0
"""Independent logical KV domains over existing, byte-disjoint model tensors.

No GPU allocation or KV copying. Target keeps its allocator. Draft gets a CPU
block ledger only after the Worker proves the existing physical domains disjoint.
"""
from vllm.v1.core.block_pool import BlockPool


def byte_interval(pointer, shape, stride, itemsize):
    if (type(pointer) is not int or pointer <= 0 or type(itemsize) is not int
            or itemsize <= 0 or not shape or len(shape) != len(stride)
            or any(type(n) is not int or n <= 0 for n in shape)
            or any(type(s) is not int or s < 0 for s in stride)):
        raise ValueError('Unsupported KV tensor byte layout')
    extent = 1
    for n, step in sorted(zip(shape, stride), key=lambda pair: pair[1]):
        if n > 1:
            if step < extent:
                raise ValueError('KV tensor has overlapping internal slots')
            extent = step * n
    return (pointer, pointer + itemsize *
            (1 + sum((n - 1) * s for n, s in zip(shape, stride))))


def validate_layout_records(records, num_blocks, block_size):
    if type(num_blocks) is not int or num_blocks < 2:
        raise ValueError('Invalid model-domain block count')
    if type(block_size) is not int or block_size < 1:
        raise ValueError('Invalid model-domain block size')
    names = set()
    domains = {'Target': [], 'Draft': []}
    for record in records:
        name, domain = record['name'], record['domain']
        if type(name) is not str or not name or name in names or domain not in domains:
            raise ValueError('Invalid KV model-domain layer identity')
        names.add(name)
        shape = record['shape']
        if len(shape) != 5 or list(shape[:3]) != [2, num_blocks, block_size]:
            raise ValueError('Model domains require the validated FA2 block layout')
        domains[domain].append(byte_interval(record['pointer'], shape,
                                             record['stride'], record['itemsize']))
    if not all(domains.values()):
        raise ValueError('Missing Target or Draft KV domain')
    intervals = domains['Target'] + domains['Draft']
    for i, a in enumerate(intervals):
        for b in intervals[i + 1:]:
            if max(a[0], b[0]) < min(a[1], b[1]):
                raise ValueError('KV physical byte ranges overlap')
    return dict(schema=1, domains_disjoint=True, num_blocks=num_blocks,
                block_size=block_size, target_layers=len(domains['Target']),
                draft_layers=len(domains['Draft']))


def worker_domain_layout(runner):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs
    config = runner.kv_cache_config
    if len(config.kv_cache_groups) != 1 or runner.shared_kv_cache_layers:
        raise ValueError('Model domains require one unshared full-attention group')
    group = config.kv_cache_groups[0]
    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        members = spec.kv_cache_specs
        full_attention = (set(members) == set(group.layer_names)
                          and all(isinstance(s, FullAttentionSpec)
                                  and s.block_size == spec.block_size
                                  for s in members.values()))
    else:
        full_attention = isinstance(spec, FullAttentionSpec)
    if not full_attention:
        raise ValueError('Model domains require every layer to use full attention')
    draft_names = set(runner.drafter.attn_layer_names)
    if not draft_names or not draft_names.issubset(group.layer_names):
        raise ValueError('Draft layer domain is missing or ambiguous')
    if (shared := getattr(runner, "_cdb_live_kv", None)) is not None:
        return shared.proof()
    if (page_major := getattr(runner, "_cdb_page_major_layout", None)) is not None:
        actual = {name: runner.compilation_config.static_forward_context[name].kv_cache[0]
                  for name in group.layer_names}
        return page_major.attest(actual, draft_names)
    records = []
    for name in group.layer_names:
        layer = runner.compilation_config.static_forward_context[name]
        tensor = layer.kv_cache[0]
        records.append(dict(name=name, domain='Draft' if name in draft_names else 'Target',
                            pointer=tensor.data_ptr(), shape=list(tensor.shape),
                            stride=list(tensor.stride()), itemsize=tensor.element_size()))
    return validate_layout_records(records, config.num_blocks,
                                   group.kv_cache_spec.block_size)


def validate_layout_ack(ack, num_blocks, block_size):
    if not isinstance(ack, dict):
        raise ValueError('Missing Worker KV model-domain proof')
    for key, value in [('schema', 1), ('domains_disjoint', True),
                       ('num_blocks', num_blocks), ('block_size', block_size)]:
        if type(ack.get(key)) is not type(value) or ack[key] != value:
            raise ValueError('Worker KV model-domain proof mismatch: ' + key)
    if any(type(ack.get(k)) is not int or ack[k] <= 0
           for k in ['target_layers', 'draft_layers']):
        raise ValueError('Worker KV model-domain proof has empty layers')


def validate_domain_ownership(draft_states, target_block_ids, num_blocks):
    from vllm.v1.spec_decode.cdb_av_config import validate_exclusive_kv_ownership
    states = list(draft_states)
    # Keep all same-domain uniqueness/null/refcount checks. Equal numbers in
    # different proven physical model domains are deliberately permitted.
    validate_exclusive_kv_ownership(states, ())
    if any(type(bid) is not int or not 0 < bid < num_blocks
           for bid in [*(s[0] for s in states), *target_block_ids]):
        raise ValueError('KV block ID outside its model domain')


class DraftDomainBlockPool(BlockPool):
    """CPU-only ledger, with foreign/double release rejected before mutation."""
    def validate_owned(self, ordered_blocks):
        blocks = list(ordered_blocks)
        seen = set()
        for block in blocks:
            bid = block.block_id
            if (type(bid) is not int or not 0 < bid < len(self.blocks)
                    or self.blocks[bid] is not block or bid in seen
                    or block.is_null or block.ref_cnt != 1):
                raise ValueError('Invalid or foreign Draft model-domain release')
            seen.add(bid)
        return blocks

    def free_blocks(self, ordered_blocks):
        return super().free_blocks(self.validate_owned(ordered_blocks))
