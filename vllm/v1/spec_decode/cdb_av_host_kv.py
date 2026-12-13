# SPDX-License-Identifier: Apache-2.0
"""Worker-owned host snapshots of validated CDB model-domain pages."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class HostSnapshot:
    sources: tuple[int, ...]
    positions: tuple[int, ...]
    slots: tuple[int, ...]


class HostKVPageStore:
    def __init__(self, runner, capacity: int):
        from vllm.v1.spec_decode.cdb_av_kv_domains import worker_domain_layout

        self.runner = runner
        self.layout = worker_domain_layout(runner)
        self.capacity = capacity
        self.handlers = {}
        self.free = {}
        self.snapshots = {}
        self.transfer_id = 0

    def _open(self, domain):
        if domain in self.handlers:
            return
        from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
        from vllm.v1.kv_offload.worker.cpu_gpu import CpuGpuOffloadingHandlers

        runner = self.runner
        draft = set(runner.drafter.attn_layer_names)
        group, = runner.kv_cache_config.kv_cache_groups
        layers = runner.compilation_config.static_forward_context
        tensors = {name: layers[name].kv_cache[0] for name in group.layer_names
                   if (name in draft) == (domain == "Draft")}
        handlers = CpuGpuOffloadingHandlers(
            gpu_block_size=self.layout["block_size"],
            cpu_block_size=self.layout["block_size"], num_cpu_blocks=self.capacity,
            gpu_caches=tensors, attn_backends=dict.fromkeys(tensors, FlashAttentionBackend),
        )
        host_tensors = handlers.gpu_to_cpu_handler.dst_tensors
        if not all(tensor.is_pinned() for tensor in host_tensors):
            raise RuntimeError("CDB host KV requires pinned buffers")
        self.handlers[domain] = handlers
        self.free[domain] = set(range(self.capacity))

    def _transfer(self, handler, source, destination):
        self.transfer_id += 1
        job = self.transfer_id
        if not handler.transfer_async(job, (source, destination)):
            raise RuntimeError("CDB host KV transfer submission failed")
        handler.wait({job})
        if handler.get_finished() != [(job, True)]:
            raise RuntimeError("CDB host KV transfer acknowledgement mismatch")

    def save(self, domain, request, ticket, sources, first_position, deficit, *, previous_positions=None):
        """Save only pages requested for an actual same-domain deficit."""
        from vllm.v1.kv_offload.mediums import CPULoadStoreSpec, GPULoadStoreSpec
        from vllm.v1.spec_decode.cdb_av_kv_domains import validate_domain_block_ids

        if (domain not in ("Target", "Draft") or type(ticket) is not int or ticket <= 0
                or type(deficit) is not int or not 0 < len(sources) <= deficit
                or type(first_position) is not int or first_position < 0
                or len(set(sources)) != len(sources)):
            raise ValueError("Invalid CDB host KV save")
        validate_domain_block_ids(sources, self.layout["num_blocks"])
        key = domain, request, ticket
        sources = tuple(sources)
        positions = tuple(range(first_position, first_position + len(sources)))
        previous = self.snapshots.get(key)
        if previous_positions is None:
            if previous is not None:
                if previous.sources != sources or previous.positions != positions:
                    raise RuntimeError("Stale CDB host KV save")
                return True
        else:
            prior = tuple(previous_positions)
            if domain != "Target" or previous is None or not prior or positions[-1] + 1 != prior[0]:
                raise RuntimeError("Invalid CDB host KV extension")
            if previous.positions == positions + prior and previous.sources[:len(sources)] == sources:
                return True
            if previous.positions != prior:
                raise RuntimeError("Stale CDB host KV extension")
        if len(sources) > self.capacity:
            return False
        self._open(domain)
        if len(sources) > len(self.free[domain]):
            return False
        slots = tuple(sorted(self.free[domain])[:len(sources)])
        self.free[domain].difference_update(slots)
        self._transfer(self.handlers[domain].gpu_to_cpu_handler,
                       GPULoadStoreSpec(list(sources)), CPULoadStoreSpec(list(slots)))
        if previous is not None:
            sources += previous.sources
            positions += previous.positions
            slots += previous.slots
        self.snapshots[key] = HostSnapshot(sources, positions, slots)
        return True

    def restore(self, domain, request, ticket, positions, destination, occupied):
        """Restore an ordered slice into same-domain pages reserved by the caller."""
        from vllm.v1.kv_offload.mediums import CPULoadStoreSpec, GPULoadStoreSpec
        from vllm.v1.spec_decode.cdb_av_kv_domains import validate_domain_block_ids

        slot = self.snapshots.get((domain, request, ticket))
        if (slot is None or not destination or len(destination) != len(positions)
                or len(set(destination)) != len(destination) or occupied.intersection(destination)):
            return False
        validate_domain_block_ids(destination, self.layout["num_blocks"])
        if (any(type(pos) is not int for pos in positions)
                or tuple(positions) != slot.positions[:len(positions)]):
            return False
        self._transfer(self.handlers[domain].cpu_to_gpu_handler,
                       CPULoadStoreSpec(list(slot.slots[:len(destination)])),
                       GPULoadStoreSpec(destination))
        return True

    def drop(self, domain, request, ticket):
        slot = self.snapshots.pop((domain, request, ticket), None)
        if slot is not None:
            self.free[domain].update(slot.slots)


def host_page_store(runner):
    store = getattr(runner, "_cdb_host_page_store", None)
    if store is None:
        capacity = int(os.getenv("CDB_AV_HOST_KV_PAGES", "0"))
        if capacity <= 0:
            return None
        store = runner._cdb_host_page_store = HostKVPageStore(runner, capacity)
    return store


def host_trim_metadata(host, block_size, keep, count):
    """Describe the valid part of a suffix and reject accounting without a deficit."""
    ticket, deficit, valid = (host[key] for key in ("ticket", "deficit", "valid_inputs"))
    if (type(ticket) is not int or ticket <= 0 or type(deficit) is not int
            or not 0 < count - keep <= deficit
            or type(valid) is not int or not keep * block_size < valid <= count * block_size):
        raise ValueError("Invalid CDB host KV trim")
    end = (valid + block_size - 1) // block_size
    return dict(ticket=ticket, positions=list(range(keep, end)), valid_inputs=valid)


def merge_target_host_trim(current, previous, block_size):
    """Describe an extended snapshot without resaving its existing suffix."""
    if previous is None:
        return current
    prior = previous["positions"]
    added = current["positions"]
    if (previous["ticket"] != current["ticket"] or not prior
            or added[-1] + 1 != prior[0]
            or current["valid_inputs"] != prior[0] * block_size
            or prior != list(range(prior[0], (previous["valid_inputs"] + block_size - 1) // block_size))):
        raise ValueError("Invalid CDB Target host KV extension")
    return dict(ticket=current["ticket"], positions=added + prior,
                valid_inputs=previous["valid_inputs"])
