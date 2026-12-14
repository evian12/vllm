# SPDX-License-Identifier: Apache-2.0
"""Opt-in accepted-prefix reuse on exclusive P2 Draft leases.

A cache token describes an INPUT actually forwarded, not a sampled candidate.
Ready caches remain owned but are not scheduler-frozen. A commit certificate is
required before they can become active again. Rejection invalidates actual slots.
"""
import os
import json
import time
from vllm.logger import init_logger
from collections import Counter, deque
from functools import lru_cache
import torch
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue, PersistentDraftSession
from vllm.v1.spec_decode.cdb_av_refill_queue import RefillQueue
from vllm.v1.spec_decode.cdb_av_refill import emit
from vllm.v1.spec_decode.cdb_av_fingerprint import token_fingerprint, BATCH_ENABLED
from vllm.v1.spec_decode.cdb_av_kv_metrics import kv_segment_errors

logger = init_logger(__name__)


@lru_cache(maxsize=128, typed=True)
def _page_counts_claim(rid, target, draft, end, target_extra, k, limit, block):
    """Intern immutable values only. Never retain requests, pages or proof results."""
    from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim

    return KVClaim(rid, target, draft,
                   (min(end + target_extra, limit) + block - 1) // block,
                   (min(end + k, limit) + block - 1) // block)


# Scheduler plans have no Worker input buffer. This private marker denotes
# the length of old_prefix + drafts[:-1] only, never an observed KV lineage.
_PROJECTED_INPUTS = object()


def reuse_span_diagnostic(cached_inputs, prefix, old_prefix, drafts, certificate):
    """Return reusable input count, stable fallback reason, and diagnostic detail."""
    if (
        certificate is None
        or certificate.get('source_fp') != token_fingerprint(old_prefix)
        or certificate.get('drafts') != drafts
    ):
        return 0, 'provenance', 'source_fingerprint_or_draft_list_mismatch'

    generated = certificate.get('generated')
    if not isinstance(generated, list) or not generated:
        return 0, 'commit_prefix', 'generated_missing_or_empty'

    accepted = len(generated) - 1
    if not 0 <= accepted <= len(drafts):
        return 0, 'commit_prefix', 'accepted_count_out_of_range'
    if generated[:accepted] != drafts[:accepted]:
        return 0, 'commit_prefix', 'accepted_tokens_differ_from_drafts'

    certified_prefix = old_prefix + generated
    if len(prefix) < len(certified_prefix):
        return 0, 'commit_prefix', 'target_prefix_shorter_than_certificate'
    current = (prefix if type(prefix) is list and len(prefix) == len(certified_prefix)
               else prefix[:len(certified_prefix)])
    if current != certified_prefix:
        mismatch = next(
            (i for i, (actual, expected) in enumerate(
                zip(prefix, certified_prefix)
            ) if actual != expected),
            min(len(prefix), len(certified_prefix)),
        )
        return 0, 'commit_prefix', f'target_prefix_diverged_at_{mismatch}'

    # The final predicted candidate has no KV unless separately forwarded.
    # Only inputs actually forwarded by Draft can be reused.
    if cached_inputs is _PROJECTED_INPUTS:
        return len(old_prefix) + min(accepted, max(0, len(drafts) - 1)), None, None
    if cached_inputs != old_prefix + drafts[:-1]:
        return 0, 'cached_input_lineage', 'forwarded_input_sequence_mismatch'

    # Both exact comparisons above include the old prefix. Beyond that,
    # accepted drafts match the commit, but the last prediction has no KV.
    # Physical trims are applied by each owner after this logical bound.
    return min(len(cached_inputs), len(old_prefix) + accepted), None, None


def reuse_span(cached_inputs, prefix, old_prefix, drafts, certificate):
    """Backward-compatible two-field interface for KV reuse callers."""
    reusable, reason, _detail = reuse_span_diagnostic(
        cached_inputs, prefix, old_prefix, drafts, certificate
    )
    return reusable, reason


class ReuseDraftSession(PersistentDraftSession):
    def __init__(self, proposer):
        super().__init__(proposer)
        self.cached = {}
        self.counters = Counter()
        self.history = []
        self._draft_extension_enabled = (
            self.policy == 'hf_confidence'
            and os.getenv('CDB_AV_DRAFT_EXTENSION', '0') == '1'
        )
        self._draft_boundary_delivery = os.getenv("CDB_AV_JOINT_DRAFT_BOUNDARY_SHADOW") == "1"
        self._prefill_draft_handoff = os.getenv("CDB_AV_PREFILL_DRAFT_HANDOFF") == "1"
        self._fresh_extension_offers = ()
        self._measure_shape = (self.policy == "hf_confidence"
                               and os.getenv("CDB_EXPERIMENT_DRAFT_FULL_GRAPH") == "1")
        self._shape_calls = 0
        self._shape_costs = {}

    def _record_shape(self, elapsed):
        # Read CPU dimensions only. The ordinary token handoff already waited
        # for this step. No CUDA synchronization or per-request tracing here.
        rows, inputs, bound, query = self._step_shape
        packed = self._draft_graph_packed is not None
        kind = "packed" if packed else "eager"
        if query > self.graph_query_bound:
            kind, inputs = "long", 0
        key = (kind, rows, inputs, bound)
        cost = self._shape_costs.setdefault(key, [0, 0])
        cost[0] += 1
        cost[1] += elapsed
        self._shape_calls += 1
        if self._shape_calls % 2048 == 0:
            logger.info("[CDB_DRAFT_SHAPE_COST] %s", json.dumps(dict(
                calls=self._shape_calls,
                shapes=[[*k, *v] for k, v in sorted(self._shape_costs.items())],
                ragged_keys=sum(len(k) >= 3 for k in getattr(self.p, "_cdb_decode_graphs", {})))))

    def _forward(self, ids, positions, cad, last_indices, req_ids, phase):
        result = super()._forward(ids, positions, cad, last_indices, req_ids, phase)
        if getattr(self, "_measure_shape", False) and last_indices is not None:
            required = max(cad.max_seq_len, cad.block_table_tensor.shape[1] * self.block_size)
            self._step_shape = (len(req_ids), cad.num_actual_tokens,
                                max(self.block_size, 1 << (required - 1).bit_length()), cad.max_query_len)
        if os.getenv('CDB_AV_REUSE_REPLAY', '0') == '1' and phase != 'reuse_reference_full':
            q = cad.query_start_loc_cpu.tolist()
            self.history.append(dict(ids=ids.cpu().tolist(), positions=positions.cpu().tolist(),
                blocks=cad.block_table_tensor.cpu().tolist(), seqs=cad.seq_lens.cpu().tolist(),
                qlens=[b-a for a,b in zip(q,q[1:])], slots=cad.slot_mapping.cpu().tolist(),
                req_ids=list(req_ids), phase=phase))
        return result

    def replay(self, mapping):
        mapping = {int(k):v for k,v in mapping.items()}
        for op in self.history:
            if 'invalidate' in op:
                blocks, start, end = op['invalidate']
                self._clear_slots([mapping[b] for b in blocks], start, end)
                continue
            blocks = [[mapping[b] if b else 0 for b in bs] for bs in op['blocks']]
            slots = [mapping[x//self.block_size]*self.block_size+x%self.block_size for x in op['slots']]
            cad = self._metadata(blocks,op['seqs'],op['qlens'],slots)
            # Teacher-forced recomputation from empty, separate pages. No KV copy.
            super()._forward(torch.tensor(op['ids'],dtype=torch.int32,device=self.p.device),
                torch.tensor(op['positions'],dtype=torch.int64,device=self.p.device),cad,
                None,op['req_ids'],'reuse_shape_replay')
        checks=[]
        for rid,m in self.members.items():
            count=len(m['kv_inputs'])
            actual=self.values(m['blocks'],count)
            reference=self.values([mapping[b] for b in m['blocks']],count)
            layers=[dict(layer=name,exact=bool(torch.equal(a.view(torch.uint8),b.view(torch.uint8))),
                         different_bytes=int((a.view(torch.uint8)!=b.view(torch.uint8)).sum()),bytes=a.numel()*a.element_size())
                    for (name,_),a,b in zip(self.layers(),actual,reference)]
            checks.append(dict(req_id=rid,fingerprint=m['fingerprint'],valid_tokens=count,layers=layers))
        emit('reuse_shape_replay',window=self.window,operations=len(self.history),checks=checks,
             exact=all(x['exact'] for c in checks for x in c['layers']))
        if not all(x['exact'] for c in checks for x in c['layers']):
            raise RuntimeError('Independent same-shape full-history KV replay mismatch')
        return {'exact':True,'checks':checks}

    def layers(self):
        context = self.p.vllm_config.compilation_config.static_forward_context
        result = []
        for name in self.p.attn_layer_names:
            kv = context[name].kv_cache[0]
            if kv.ndim != 5 or kv.shape[0] != 2:
                raise ValueError('KV reuse currently requires FLASH_ATTN (2,blocks,slots,heads,dim)')
            result.append((name,kv))
        return result

    def invalidate(self, blocks, start, end):
        if start != end and os.getenv('CDB_AV_REUSE_REPLAY','0') == '1':
            self.history.append({'invalidate':(list(blocks),start,end)})
        self._clear_slots(blocks,start,end)
        self.counters['invalidated_suffix_tokens'] += end-start

    def _clear_slots(self, blocks, start, end):
        if start == end:return
        pos = list(range(start,end))
        b = torch.tensor([blocks[x//self.block_size] for x in pos],device=self.p.device)
        off = torch.tensor([x%self.block_size for x in pos],device=self.p.device)
        for _,kv in self.layers():
            kv[:,b,off] = 0  # assignment into the real tensor, not a sliced copy

    def values(self, blocks, count):
        b = torch.tensor([blocks[x//self.block_size] for x in range(count)],device=self.p.device)
        off = torch.tensor([x%self.block_size for x in range(count)],device=self.p.device)
        return [kv[:,b,off].contiguous() for _,kv in self.layers()]

    def fill(self, prefix, start, end, blocks, rid, phase):
        if start == end:return
        pos = list(range(start,end))
        slots = [blocks[x//self.block_size]*self.block_size+x%self.block_size for x in pos]
        cad = self._metadata([blocks],[end],[end-start],slots)
        self._forward(torch.tensor(prefix[start:end],dtype=torch.int32,device=self.p.device),
            torch.tensor(pos,dtype=torch.int64,device=self.p.device),cad,None,[rid],phase)

    def fill_batch(self, entries):
        """Prefill multiple independent requests in one Draft forward.

        Each entry contains:
            prefix, start, end, blocks, req_id, phase

        Positions and KV slots remain request-local, while token inputs
        are concatenated into one packed forward.
        """
        if not entries:
            return

        # Validate the whole packed batch before touching GPU state.
        seen_req_ids = set()
        block_owners = {}

        for prefix, start, end, blocks, rid, phase in entries:
            if rid in seen_req_ids:
                raise RuntimeError(f"Duplicate request ID: {rid}")
            seen_req_ids.add(rid)

            if len(set(blocks)) != len(blocks) or any(b <= 0 for b in blocks):
                raise RuntimeError(f"Invalid KV block lease for {rid}")

            for block in blocks:
                owner = block_owners.get(block)
                if owner is not None and owner != rid:
                    raise RuntimeError(
                        f"Block collision: block={block}, "
                        f"requests={owner},{rid}"
                    )
                block_owners[block] = rid

        ids_parts = []
        pos_parts = []
        slots = []
        block_rows = []
        seqs = []
        qlens = []
        req_ids = []

        for prefix, start, end, blocks, rid, phase in entries:
            if not 0 <= start < end <= len(prefix):
                raise ValueError(
                    f"Invalid Prefill range for {rid}: "
                    f"start={start}, end={end}, prefix={len(prefix)}"
                )

            if len(blocks) * self.block_size < end:
                raise RuntimeError(f"Insufficient KV blocks for {rid}")

            positions = list(range(start, end))
            ids_parts.extend(prefix[start:end])
            pos_parts.extend(positions)
            slots.extend(
                blocks[pos // self.block_size] * self.block_size
                + pos % self.block_size
                for pos in positions
            )

            block_rows.append(blocks)
            seqs.append(end)
            qlens.append(end - start)
            req_ids.append(rid)

        ids = torch.tensor(
            ids_parts, dtype=torch.int32, device=self.p.device
        )
        positions = torch.tensor(
            pos_parts, dtype=torch.int64, device=self.p.device
        )

        cad = self._metadata(block_rows, seqs, qlens, slots)

        self._forward(
            ids, positions, cad, None, req_ids, "reuse_batch_prefill"
        )

        emit(
            "reuse_batch_prefill",
            window=self.window,
            req_ids=req_ids,
            forward_rows=len(ids_parts),
            query_lengths=qlens,
            seq_lens=seqs,
            query_start_loc=cad.query_start_loc_cpu.tolist(),
        )

    def _prepare_legacy(self, plans, requests):
        """Prepare all members with one packed Prefill forward."""
        occupied = len(self.active) + len(
            getattr(self, 'pending_prefill', ())
        )
        if occupied + len(plans) > self.capacity:
            raise RuntimeError("P2 active capacity exceeded")

        staged = []
        entries = []

        # Phase 1: validate leases, determine reusable prefixes, and
        # invalidate stale suffixes. Do not register new members yet.
        for plan in plans:
            rid = plan["req_id"]
            prefix = plan["prefix"]
            blocks = plan["blocks"]
            state = requests[rid]

            actual = (
                list(state.prompt_token_ids)
                + list(state.output_token_ids)
            )
            if (
                rid in self.members
                or not state.output_token_ids
                or actual != prefix
                or token_fingerprint(prefix) != plan["fingerprint"]
            ):
                raise RuntimeError(
                    "P2 requires a matching Target-confirmed context"
                )

            old = self.cached.pop(rid, None)
            used = {
                b
                for m in [*self.members.values(), *self.cached.values()]
                for b in m["blocks"]
            }
            if (
                used.intersection(blocks)
                or len(set(blocks)) != len(blocks)
                or any(b <= 0 for b in blocks)
            ):
                raise RuntimeError("Cross-request KV lease collision")

            if len(blocks) * self.block_size < len(prefix) + plan["cap"]:
                raise RuntimeError("P2 insufficient leased KV capacity")

            start = 0
            reason = None
            old_valid = 0

            if old is not None:
                if blocks[:len(old["blocks"])] != old["blocks"]:
                    raise RuntimeError(
                        "KV lease changed before reuse acknowledgement"
                    )
                old_valid = len(old["kv_inputs"])
                start, reason = reuse_span(
                    old["kv_inputs"],
                    prefix,
                    old["prefix"],
                    old["tokens"],
                    plan.get("commit"),
                )
            elif plan.get("reuse"):
                reason = "missing_worker_cache"

            end = len(prefix) - 1
            preserved = (
                self.values(blocks, start)
                if plan.get("audit_blocks") and start
                else []
            )

            # Only invalidate the suffix that is no longer trustworthy.
            self.invalidate(blocks, start, old_valid)

            phase = "reuse_incremental" if start else "reuse_full"
            if start < end:
                entries.append(
                    (prefix, start, end, blocks, rid, phase)
                )

            staged.append(
                dict(
                    plan=plan,
                    rid=rid,
                    prefix=prefix,
                    blocks=blocks,
                    start=start,
                    end=end,
                    old_valid=old_valid,
                    reason=reason,
                    preserved=preserved,
                    phase=phase,
                )
            )

        # Phase 2: all requests share a single Draft forward.
        # If it raises, do not register any new members.
        self.fill_batch(entries)

        # Phase 3: publish member state only after successful Prefill.
        for item in staged:
            plan = item["plan"]
            rid = item["rid"]
            prefix = item["prefix"]
            blocks = item["blocks"]
            start = item["start"]
            end = item["end"]
            old_valid = item["old_valid"]
            reason = item["reason"]
            preserved = item["preserved"]

            if reason:
                self.counters["fallback_count"] += 1
                emit(
                    "reuse_fallback",
                    window=self.window,
                    req_id=rid,
                    reason=reason,
                )

            self.counters["reused_kv_tokens"] += start
            self.counters[
                "incremental_prefill_tokens" if start
                else "full_prefill_tokens"
            ] += end - start
            self.counters[
                "reuse_count" if start else "full_prefill_count"
            ] += 1

            m = dict(
                req_id=rid,
                source="target_first",
                context_tokens=len(prefix),
                fingerprint=plan["fingerprint"],
                cap=plan["cap"],
                k_source=plan.get("k_source", "configured"),
                progress=0,
                tokens=[],
                blocks=blocks,
                next_position=end,
                next_token=prefix[-1],
                ready=False,
                ready_at=None,
                origin_window=self.window,
                prefix=list(prefix),
                kv_inputs=list(prefix[:-1]),
            )
            self.members[rid] = m
            self.active.append(rid)

            branch = (plan.get("commit") or {}).get("branch", "initial")
            emit(
                "reuse_prepared",
                window=self.window,
                req_id=rid,
                fingerprint=m["fingerprint"],
                context_tokens=len(prefix),
                reused=start,
                incremental=end - start if start else 0,
                full=end if not start else 0,
                invalidated=old_valid - start,
                branch=branch,
                blocks=blocks,
                next_position=end,
                kv_valid_upto=end,
            )

            # Keep the independent full-prefix audit outside the normal
            # packed Prefill forward so its cost remains separately visible.
            if plan.get("audit_blocks"):
                reference = plan["audit_blocks"]
                self.fill(
                    prefix, 0, end, reference, rid,
                    "reuse_reference_full",
                )

                actual_kv = self.values(blocks, end)
                ref = self.values(reference, end)
                layers = []

                layer_tensors = self.layers()
                if not len(layer_tensors) == len(actual_kv) == len(ref):
                    raise ValueError("KV audit layer count mismatch")
                if start and len(preserved) != len(layer_tensors):
                    raise ValueError("KV audit preserved layer count mismatch")
                for (name, _), a, b in zip(
                    layer_tensors, actual_kv, ref
                ):
                    # Validate gathered layout before any legacy byte comparison.
                    segments = kv_segment_errors(a, b, start, end)
                    # KV layout: (K/V, tokens, heads, head_dim).
                    for kv_index, kv_name in enumerate(("K", "V")):
                        actual = a[kv_index]
                        reference_kv = b[kv_index]

                        # Compare the original cached prefix captured
                        # BEFORE incremental preparation.
                        if start:
                            old_before = preserved[
                                len(layers) // 2
                            ][kv_index]
                            old_reference = reference_kv[:start]
                            old_prefix_exact = bool(torch.equal(
                                old_before.contiguous().view(torch.uint8),
                                old_reference.contiguous().view(torch.uint8),
                            ))
                        else:
                            old_prefix_exact = None

                        # Compare only tokens computed in this preparation.
                        new_actual = actual[start:end]
                        new_reference = reference_kv[start:end]
                        new_suffix_exact = bool(torch.equal(
                            new_actual.contiguous().view(torch.uint8),
                            new_reference.contiguous().view(torch.uint8),
                        ))

                        aa = actual.float()
                        bb = reference_kv.float()
                        delta = aa - bb
                        max_abs = delta.abs().max()
                        rms = delta.square().mean().sqrt()
                        ref_norm = bb.norm()
                        rel_l2 = delta.norm() / ref_norm.clamp_min(1e-12)

                        av = actual.contiguous().view(torch.uint8)
                        bv = reference_kv.contiguous().view(torch.uint8)

                        layers.append(
                            dict(
                                layer=name,
                                kv=kv_name,
                                exact=bool(torch.equal(av, bv)),
                                old_prefix_exact=old_prefix_exact,
                                new_suffix_exact=new_suffix_exact,
                                different_bytes=int((av != bv).sum()),
                                bytes=av.numel(),
                                max_abs=float(max_abs),
                                rms=float(rms),
                                rel_l2=float(rel_l2),
                                **segments[kv_index],
                            )
                        )

                if preserved:
                    now = self.values(blocks, start)
                    if any(
                        not torch.equal(
                            a.view(torch.uint8), b.view(torch.uint8)
                        )
                        for a, b in zip(preserved, now)
                    ):
                        raise RuntimeError(
                            "Accepted-prefix bytes were modified "
                            "during incremental preparation"
                        )

                emit(
                    "reuse_kv_audit",
                    window=self.window,
                    req_id=rid,
                    branch=branch,
                    reused=start,
                    fingerprint=m["fingerprint"],
                    prefix=prefix[:-1],
                    positions=list(range(end)),
                    preserved_exact=True,
                    layers=layers,
                    independent_exact=all(
                        x["exact"] for x in layers
                    ),
                )
                torch.cuda.synchronize(self.p.device)

        return {"prepared": [p["req_id"] for p in plans]}

    def _prepare_mixed(self, plans, requests):
        occupied = len(self.active) + len(
            getattr(self, 'pending_prefill', ())
        )
        if occupied + len(plans) > self.capacity:
            raise RuntimeError("P2 active capacity exceeded")
        if not hasattr(self, 'pending_prefill'):
            raise RuntimeError("Mixed Prefill queue is not initialized")
        if self.pending_prefill:
            raise RuntimeError("Previous Prefill rows have not been executed")

        staged = []
        used = ({b for m in self.members.values() for b in m['blocks']}
                | {b for m in self.cached.values() for b in m['blocks']})
        seen = set()

        # Validate every request/lease and derive reuse ranges before publishing
        # any new member. No KV bytes are modified in this phase.
        for plan in plans:
            rid = plan['req_id']
            prefix = list(plan['prefix'])
            blocks = list(plan['blocks'])
            state = requests[rid]
            actual = list(state.prompt_token_ids) + list(state.output_token_ids)
            if (rid in seen or rid in self.members or not state.output_token_ids
                    or actual != prefix
                    or token_fingerprint(prefix) != plan['fingerprint']):
                raise RuntimeError('P2 requires a unique matching Target-confirmed context')
            seen.add(rid)

            old = self.cached.get(rid)
            own_old_blocks = set(old['blocks']) if old is not None else set()
            if old is not None and blocks[:len(old['blocks'])] != old['blocks']:
                raise RuntimeError('KV lease changed before reuse acknowledgement')
            other_owned = used - own_old_blocks
            if (other_owned.intersection(blocks) or len(set(blocks)) != len(blocks)
                    or any(b <= 0 for b in blocks)):
                raise RuntimeError('Cross-request KV lease collision')
            last_input = len(prefix) + plan['cap'] - int(bool(plan.get('exact_draft_input_slots')))
            if plan.get('draft_on_demand'):
                last_input = len(prefix)
            if len(blocks) * self.block_size < last_input:
                raise RuntimeError('P2 insufficient leased KV capacity')

            start, reason, old_valid = 0, None, 0
            if old is not None:
                old_valid = old.get('kv_valid_upto', len(old['kv_inputs']))
                start, reason = reuse_span(
                    old['kv_inputs'], prefix, old['prefix'],
                    old['tokens'], plan.get('commit'))
                start = min(start, old_valid)
                if (plan.get('commit') or {}).get('kv_valid_upto') != old.get('kv_valid_upto'):
                    raise RuntimeError('CPU/Worker READY KV trim certificate mismatch')
                if old_valid > len(blocks) * self.block_size:
                    raise RuntimeError('Cached KV lineage exceeds current lease capacity')
            elif plan.get('reuse'):
                reason = 'missing_worker_cache'

            end = len(prefix)
            if not 0 <= start < end:
                raise RuntimeError(
                    f'Invalid reusable prefix for {rid}: start={start}, end={end}')
            phase = 'reuse_incremental' if start else 'reuse_full'
            staged.append(dict(
                plan=plan, rid=rid, prefix=prefix, blocks=blocks,
                start=start, end=end, old_valid=old_valid,
                reason=reason, phase=phase))
            used.difference_update(own_old_blocks)
            used.update(blocks)

        # Publish only after all plans have passed validation. The actual Prefill
        # rows are deferred to RefillSession.step(), where they join Decode rows.
        for item in staged:
            plan, rid = item['plan'], item['rid']
            prefix, blocks = item['prefix'], item['blocks']
            start, end, old_valid = item['start'], item['end'], item['old_valid']
            reason = item['reason']

            if reason:
                self.counters['fallback_count'] += 1
                emit('reuse_fallback', window=self.window, req_id=rid, reason=reason)
            self.counters['reused_kv_tokens'] += start
            self.counters[
                'incremental_prefill_tokens' if start else 'full_prefill_tokens'
            ] += end - start
            self.counters['reuse_count' if start else 'full_prefill_count'] += 1

            member = dict(
                req_id=rid, source='target_first',
                context_tokens=len(prefix), fingerprint=plan['fingerprint'],
                cap=plan['cap'], k_source=plan.get('k_source', 'configured'),
                progress=0, tokens=[], blocks=blocks,
                next_position=end - 1, next_token=prefix[-1],
                ready=False, ready_at=None, origin_window=self.window,
                prefix=prefix, kv_inputs=prefix[:start],
                stale_kv_end=old_valid,
                packed_ready_recovery=bool((plan.get('commit') or {}).get('packed_ready_recovery')),
                draft_on_demand=bool(plan.get('draft_on_demand')))
            if getattr(self, 'horizon', 0) is None:
                # An online Target boundary can precede this row's first Forward.
                member['prefill_cursor'] = start
            self.members[rid] = member
            self.pending_prefill.append(
                (prefix, start, end, blocks, rid, item['phase']))
            emit(
                'reuse_pending_prefill', window=self.window, req_id=rid,
                fingerprint=member['fingerprint'], context_tokens=len(prefix),
                reused=start, pending_tokens=end-start, blocks=blocks,
                next_position=member['next_position'], kv_valid_upto=start)

        return {'prepared': [p['req_id'] for p in plans]}

    def prepare(self, plans, requests):
        self.validate_plan_caps(plans)
        # Keep the byte-level independent audit path unchanged. Production
        # requests without audit leases use the mixed Prefill+Decode path.
        if any(plan.get('audit_blocks') for plan in plans):
            return self._prepare_legacy(plans, requests)
        result = self._prepare_mixed(plans, requests)
        for plan in plans:
            if plan.get('ready_funded') or 'kv_valid_upto' in (plan.get('commit') or {}):
                self.members[plan['req_id']]['funding_trace'] = (
                    'receiver' if plan.get('ready_funded') else 'restored_donor')
        return result

    def _continue_long_prefill(self):
        """Advance one KV-only chunk without consuming a proposal token."""
        if os.getenv('CDB_AV_CHUNKED_DRAFT_PREFILL') != '1' or not self.pending_prefill:
            return None
        budget = self.p.vllm_config.scheduler_config.max_num_batched_tokens
        materialized = sum(end - start for _, start, end, _, _, _ in self.pending_prefill)
        if materialized + len(self.active) <= budget:
            return None
        if any(self.members[rid].get('packed_ready_recovery')
               for _, _, _, _, rid, _ in self.pending_prefill):
            raise RuntimeError('Packed READY recovery must fit one Draft forward')
        if (len(self.pending_prefill) != 1 or budget <= len(self.active)
                or (self.horizon is not None and self.steps_completed >= self.horizon)):
            raise RuntimeError('Invalid chunked Draft prefill budget')
        prefix, start, end, blocks, rid, phase = self.pending_prefill[0]
        member = self.members[rid]
        stop = min(start + budget, end - 1)
        if not (len(member['kv_inputs']) == start < stop < end):
            raise RuntimeError('Invalid chunked Draft KV lineage')
        positions = list(range(start, stop))
        slots = [blocks[pos // self.block_size] * self.block_size + pos % self.block_size
                 for pos in positions]
        metadata = self._metadata([blocks], [stop], [stop - start], slots)
        self._forward(torch.tensor(prefix[start:stop], dtype=torch.int32, device=self.p.device),
                      torch.tensor(positions, dtype=torch.int64, device=self.p.device),
                      metadata, None, [rid], 'chunked_draft_prefill')
        member['kv_inputs'].extend(prefix[start:stop])
        member['prefill_cursor'] = stop
        self.pending_prefill[0] = (prefix, stop, end, blocks, rid, phase)
        self.steps_completed += 1
        active = self.active_member_ids()
        return dict(pending=True, done=False, window=self.window,
                    steps_completed=self.steps_completed, active_req_ids=active,
                    newly_completed_req_ids=[],
                    ready_req_ids=[rid for rid, m in self.members.items() if m['ready']],
                    progress={rid: m['progress'] for rid, m in self.members.items()},
                    slots=self.capacity - len(active),
                    remaining_steps=(self.horizon - self.steps_completed
                                     if self.horizon is not None else None),
                    prefill_pending=True)

    def _extend_fresh_stop(self, ticket):
        rid, window, step, progress = ticket
        member = self.members.get(rid)
        if (not self._draft_extension_enabled or ticket not in self._fresh_extension_offers
                or window != self.window or step != self.steps_completed
                or (self.horizon is not None and self.steps_completed >= self.horizon)
                or self.pending_prefill
                or not 0 < len(self.active) < self.capacity or member is None
                or not member['ready'] or rid in self.active or 'ready_trim' in member
                or not 0 < progress == member['progress'] < member['cap']
                or member['next_position'] >= len(member['blocks']) * self.block_size):
            raise RuntimeError('CDB Draft Extension must extend a fresh stop in an existing batch')
        member['extension_ready_at'] = member['ready_at']
        member['ready'] = False
        self.active.append(rid)

    def _apply_draft_page_plan(self, plan):
        """Validate next-input ownership before growing or ending active rows."""
        if plan["window"] != self.window or plan["step"] != self.steps_completed:
            raise RuntimeError("Stale Draft page plan")
        owned = {block for member in self.members.values() for block in member["blocks"]}
        owned.update(block for member in self.cached.values() for block in member["blocks"])
        owned.update(block for member in self.suspended.values() for block in member["blocks"])
        ids = set()
        temporary = plan.get("temporary")
        for rid, position, old, new in plan["rows"]:
            member = self.members.get(rid)
            if (rid in ids or rid not in self.active or member is None
                    or not member.get("draft_on_demand") or member["ready"]
                    or member["progress"] < 1 or member["next_position"] != position
                    or old != member["blocks"] or position != len(old) * self.block_size
                    or (new is not None and (new <= 0 or new in owned))):
                raise RuntimeError("Invalid next-input Draft page plan")
            ids.add(rid)
            if new is not None:
                owned.add(new)
        if temporary is not None:
            receivers = [rid for rid, _, _, new in plan["rows"] if new is not None]
            if (temporary not in receivers or self.pending_prefill
                    or not any(rid not in ids for rid in self.active)):
                raise RuntimeError("Temporary Draft page requires another backed Decode row")

        stopped = []
        for rid, position, _, new in plan["rows"]:
            member = self.members[rid]
            if new is None:
                member["ready"] = True
                member["ready_at"] = time.monotonic()
                self.active.remove(rid)
                stopped.append(rid)
                emit("ready", window=self.window, step=self.steps_completed,
                     req_id=rid, ready_at=member["ready_at"], tokens=member["tokens"],
                     fingerprint=member["fingerprint"], reason="draft_page_limit",
                     k_source=member.get("k_source", "configured"), k_cap=member["cap"],
                     k_actual=member["progress"])
            else:
                member["blocks"].append(new)
                if rid == temporary:
                    member["stop_after_temporary_page"] = True
        return stopped

    def step(self, draft_extension=None, draft_page_plan=None):
        temporary = draft_page_plan.get("temporary") if draft_page_plan is not None else None
        stopped = self._apply_draft_page_plan(draft_page_plan) if draft_page_plan is not None else []
        if draft_extension is not None:
            draft_extension = tuple(draft_extension)
            self._extend_fresh_stop(draft_extension)
        if getattr(self, '_draft_extension_enabled', False):
            self._fresh_extension_offers = ()
        partial = self._continue_long_prefill()
        if partial is not None:
            if stopped:
                partial["newly_completed_req_ids"].extend(stopped)
                partial["page_limited_ready"] = stopped
            if draft_page_plan is not None:
                partial["draft_pages_ack"] = draft_page_plan["rows"]
            return partial
        decode_inputs = {
            rid: (self.members[rid]['next_position'],
                  self.members[rid]['next_token'])
            for rid in self.active
        }
        pending = list(getattr(self, 'pending_prefill', ()))
        for rid, (pos, _) in decode_inputs.items():
            if len(self.members[rid]['kv_inputs']) != pos:
                raise RuntimeError(
                    f'KV valid input length/next position mismatch for {rid}')
        for prefix, start, end, blocks, rid, phase in pending:
            if len(self.members[rid]['kv_inputs']) != start:
                raise RuntimeError(
                    f'Pending Prefill KV lineage mismatch for {rid}: '
                    f'{len(self.members[rid]["kv_inputs"])} != {start}')

        # Parent executes one packed forward and updates token/progress state.
        measure = getattr(self, "_measure_shape", False) and (decode_inputs or pending)
        if measure:
            started = time.monotonic_ns()
        status = super().step()
        if measure:
            self._record_shape(time.monotonic_ns() - started)
        for _, start, end, _, rid, _ in pending:
            role = self.members[rid].pop('funding_trace', None)
            if role:
                logger.info('[CDB_DRAFT_FUNDING_FORWARD] %s', json.dumps(dict(
                    id=rid, role=role, inputs=end-start, window=self.window,
                    decode_rows=len(decode_inputs), prefill_rows=len(pending))))

        # The old worker cache remains visible during Prepare/Forward so its
        # KV can be reused. Retire its metadata only after the mixed Forward
        # succeeds; otherwise boundary() would reject a duplicate Ready cache.
        for _, _, _, _, rid, _ in pending:
            old_cache = self.cached.pop(rid, None)
            if old_cache is not None:
                emit('reuse_cache_consumed', window=self.window, req_id=rid)

        # Decode inputs append exactly the token that was forwarded at position pos.
        for rid, (_, token) in decode_inputs.items():
            self.members[rid]['kv_inputs'].append(token)

        if temporary is not None:
            member = self.members[temporary]
            if (temporary not in status["newly_completed_req_ids"]
                    or not member["ready"] or temporary in self.active):
                raise RuntimeError("Temporary Draft page escaped its forward")
            # The parent has already waited for the sampled logits on this stream.
            page = member["blocks"].pop()
            valid = len(member["blocks"]) * self.block_size
            if len(member["kv_inputs"]) != valid + 1:
                raise RuntimeError("Temporary Draft page wrote more than one position")
            member["kv_valid_upto"] = valid
            status["temporary_draft_ack"] = dict(
                request=temporary, page=page, kv_valid_upto=valid,
                fingerprint=member["fingerprint"], tokens=list(member["tokens"]))

        # Prefill rows now have valid KV through end-1. Only now clear any stale
        # old suffix beyond end; never zero slots before the forward that rewrites
        # the accepted-prefix extension.
        for prefix, start, end, blocks, rid, phase in pending:
            member = self.members[rid]
            old_valid = member.pop('stale_kv_end', 0)
            if old_valid > end:
                self.invalidate(blocks, end, old_valid)
            # The private list already contains the verified inputs up to
            # start, including any chunks completed before this Forward.
            member['kv_inputs'].extend(prefix[start:end])
            member.pop('prefill_cursor', None)

        if getattr(self, '_draft_extension_enabled', False):
            extended_id = draft_extension[0] if draft_extension is not None else None
            if draft_extension is not None:
                if (extended_id not in status['newly_completed_req_ids']
                        or status['progress'][extended_id] != draft_extension[3] + 1):
                    raise RuntimeError('CDB Draft Extension did not generate exactly one token')
                normal_rows = [rid for rid in decode_inputs if rid != extended_id]
                if not normal_rows:
                    raise RuntimeError('CDB Draft Extension launched without a normal row')
                status['draft_extension'] = dict(request=extended_id,
                    normal_rows=normal_rows, before=draft_extension[3],
                    after=status['progress'][extended_id])
            self._fresh_extension_offers = tuple(
                (rid, self.window, self.steps_completed, status['progress'][rid])
                for rid in status['newly_completed_req_ids']
                if rid != extended_id and rid != temporary
                and 0 < status['progress'][rid] < self.members[rid]['cap'])
            status['draft_extension_offers'] = self._fresh_extension_offers
        if stopped:
            status["newly_completed_req_ids"].extend(stopped)
        if stopped or temporary is not None:
            status["page_limited_ready"] = stopped if temporary is None else [*stopped, temporary]
        if draft_page_plan is not None:
            status["draft_pages_ack"] = draft_page_plan["rows"]
        if getattr(self, "_draft_boundary_delivery", False):
            status["delivery_active"] = {
                rid: (self.members[rid]["cap"], self.members[rid]["next_position"])
                for rid in status["active_req_ids"]
            }
        if getattr(self, "_prefill_draft_handoff", False) and pending:
            status["forwarded_prefill"] = [rid for _, _, _, _, rid, _ in pending]
        return status

    def boundary(self, *, online_window=None, online_step=None):
        done = {
            rid: m for rid, m in self.members.items()
            if m['ready']
        }

        # Validate all ready entries before parent removes them.
        for rid, m in done.items():
            if rid in self.cached:
                raise RuntimeError('Duplicate Ready cache')

            if m['kv_inputs'] != m['prefix'] + m['tokens'][:-1]:
                raise RuntimeError('Wrong KV input lineage')

        result = (super().boundary() if online_step is None
                  else super().boundary(online_window=online_window,
                                        online_step=online_step))

        # Transfer cache ownership only after successful parent boundary.
        self.cached.update(done)
        return result

    def trim_ready_pages(self, request, fingerprint, candidates, blocks, keep, *,
                         window=None, step=None, candidate_count=None):
        """Detach an acknowledged READY cache suffix without changing candidates."""
        same_window = window is not None
        if same_window:
            if (window != self.window or step != self.steps_completed
                    or request in self.active or request in self.cached
                    or request in self.suspended):
                raise RuntimeError('Stale or active Worker READY trim')
            member = self.members.get(request)
            if member is None or len(member['tokens']) != candidate_count:
                raise RuntimeError('Worker READY trim candidate count changed')
            candidates = member['tokens']
        else:
            member = self.cached.get(request)
            if request in self.members or request in self.suspended:
                raise RuntimeError('Invalid Worker READY trim request')
        if (member is None
                or not member['ready'] or member['fingerprint'] != fingerprint
                or member['tokens'] != candidates or type(keep) is not int
                or not 0 <= keep < len(blocks)):
            raise RuntimeError('Invalid Worker READY trim request')
        if member['kv_inputs'] != member['prefix'] + candidates[:-1]:
            raise RuntimeError('Invalid Worker READY trim lineage')
        proof = dict(
            request=request, fingerprint=fingerprint, kept=blocks[:keep],
            released=blocks[keep:],
            valid_inputs=min(len(member['kv_inputs']), keep * self.block_size))
        if same_window:
            proof.update(window=window, step=step, tokens=list(candidates))
        # A repeated identical request can recover a lost reply.
        previous = member.get('ready_trim')
        if previous == proof and member['blocks'] == proof['kept']:
            return proof
        if previous is not None or member['blocks'] != blocks:
            raise RuntimeError('Stale or repeated Worker READY trim')
        torch.cuda.synchronize(self.p.device)
        member['blocks'] = proof['kept']
        member['kv_valid_upto'] = proof['valid_inputs']
        member['ready_trim'] = proof
        return proof

    def drop(self, ids):
        result = super().drop(ids)

        for rid in ids:
            self.cached.pop(rid, None)

        return result

class _CycleService:
    """Partition elapsed host time between nonempty Target settlements."""

    def __init__(self):
        self.began = self.scheduled = self.dispatched = None
        self.totals = Counter()
        self.counts = Counter()
        self.groups = Counter()
        self.extensions = Counter()
        self.awaiting_extension = {}

    def charge(self, key, started):
        self.totals[key] += time.monotonic_ns() - started
        self.counts[key] += 1

    def dispatch(self, output):
        if self.scheduled is None:
            return
        self.charge("target_plan", self.scheduled)
        self.scheduled = None
        if output.total_num_scheduled_tokens:
            rows = len(output.scheduled_spec_decode_tokens)
            self.shape = f"verify_{rows}" if rows == len(output.num_scheduled_tokens) else "prefill"
            self.dispatched = time.monotonic_ns()

    def settle(self, now):
        if self.dispatched is None:
            return
        duration = now - self.dispatched
        self.totals["target"] += duration
        self.dispatched = None
        self.counts["target"] += 1
        self.groups[self.shape] += 1
        self.groups[self.shape + "_ns"] += duration
        if self.began is None or self.counts["target"] == 128:
            wall = time.time()
            if self.began is not None:
                elapsed = now - self.began
                logger.info("[CDB_CYCLE_SERVICE] %s", json.dumps(dict(
                    start=self.wall, end=wall, elapsed_ns=elapsed,
                    remaining_ns=elapsed - sum(self.totals.values()),
                    spans_ns=self.totals, counts=self.counts, shapes=self.groups,
                    extensions=self.extensions)))
            self.wall, self.began = wall, now
            self.totals.clear()
            self.counts.clear()
            self.groups.clear()
            self.extensions.clear()


class ReuseDraftQueue(PersistentDraftQueue):
    @property
    def model_domains_enabled(self):
        return getattr(self, '_kv_reservation_policy', 'complete') in ('model_domains', 'domain_sequence', 'domain_refill')

    @property
    def safe_kv_enabled(self):
        return getattr(self, '_kv_reservation_policy', 'complete') in ('safe_sequence', 'domain_sequence', 'domain_refill')

    @property
    def progress_kv_enabled(self):
        return getattr(self, '_kv_reservation_policy', 'complete') == 'domain_refill'

    def _kv_progress_margin(self):
        if (getattr(self, "_settled_verify_admission", False)
                or getattr(self, "_exact_reclaim_deficit", False)):
            return 0
        return 2 * self.s.max_num_running_reqs

    @property
    def preempt_protected(self):
        protected = super().preempt_protected
        progress = getattr(self, '_kv_progress_request_id', None)
        if self.progress_kv_enabled and progress is not None:
            protected = protected | {progress}
        return protected

    def _live_progress_id(self, claims):
        progress = getattr(self, '_kv_progress_request_id', None)
        return progress if any(c.request_id == progress for c in claims) else None

    def _draft_extension_snapshot(self):
        claims = self._safe_kv_claims()
        return (tuple(claims), self._live_progress_id(claims),
                self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
                self.draft_pool.get_num_free_blocks(),
                tuple((r.request_id, r.num_tokens, r.num_computed_tokens)
                      for r in self.s.running),
                tuple(self.draft_wait), tuple(self.ready), tuple(self.inflight))

    def offer_draft_extension(self, status, *, continuing=False):
        if ((self.s.waiting and not continuing)
                or not status['active_req_ids'] or status['slots'] < 1
                or len(status['active_req_ids']) >= self.s.max_num_scheduled_tokens
                or status['remaining_steps'] == 0):
            return
        offers = status.get('draft_extension_offers', ())
        head = None
        if self.s.waiting:
            if (not offers or not getattr(self, "_mixed_prefill_budgets", None)
                    or not getattr(self, "_draft_on_demand", False)
                    or not getattr(self, "online_phase_enabled", False)
                    or getattr(self, "_draft_deadline", None) is None
                    or status.get("page_limited_ready") or status.get("prefill_pending")):
                return
            # Only occupy a spare row of an independently backed Decode.
            # Target still chooses the phase before the ticket can be taken.
            if not any(status["progress"][peer] > 0 and (
                       self.s.requests[peer].num_tokens - 1 + status["progress"][peer]
                       < len(self.leases[peer]) * self.block_size)
                       for peer in status["active_req_ids"]):
                return
            head = self.s.waiting.peek_request()
            ranked = []
            for offer in offers:
                rid, _, _, progress = offer
                req = self.s.requests[rid]
                service = self._draft_deadline.service.get(rid)
                if (not service or rid in getattr(self, "_window_ready_trims", {})
                        or getattr(self, "_verify_cache_debt", {}).get(rid, 0)
                        or not self.has_confirmed_draft_context(req)
                        or progress >= self.max_k
                        or progress + 2 > self.s.max_num_scheduled_tokens
                        or (req.num_computed_tokens + progress + 2
                            > len(self.s.kv_cache_manager.get_block_ids(rid)[0]) * self.block_size)
                        or req.num_tokens - 1 + progress >= len(self.leases[rid]) * self.block_size):
                    continue
                calls, proposed, emitted = service
                if proposed and emitted > calls:
                    ranked.append(((emitted - calls) / proposed, offer))
            offers = [row for _, row in sorted(ranked, key=lambda item: -item[0])]
        for ticket in offers:
            rid, _, _, progress = ticket
            request = self.s.requests[rid]
            if (request.max_tokens - request.num_output_tokens < progress + 2
                    or request.num_tokens + progress + 2 > self.s.max_model_len
                    or not self.draft_allocation_fits_kv(request, 0)):
                continue
            if (getattr(self, "_draft_on_demand", False)
                    and request.num_tokens - 1 + progress >= len(self.leases[rid]) * self.block_size):
                continue
            self._draft_extension_pending = (tuple(ticket), self._draft_extension_snapshot(), head)
            return

    def take_draft_extension(self):
        pending = self.__dict__.pop('_draft_extension_pending', None)
        if pending is None:
            return None
        ticket, snapshot, head = pending
        if ((head is None and self.s.waiting)
                or (head is not None and (not self.s.waiting or self.s.waiting.peek_request() is not head))):
            return None
        rid, window, step, _ = ticket
        if (window != self.window or step != self._p3_steps or rid not in self.leases
                or self._draft_extension_snapshot() != snapshot):
            return None
        return ticket

    def _complete_domain_reservations_fit(self):
        from vllm.v1.spec_decode.cdb_av_kv_progress import complete_reservations_fit
        return complete_reservations_fit(
            self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
            self.draft_pool.get_num_free_blocks(), self._safe_kv_claims(),
            margin=self._kv_progress_margin())

    def target_refill_demand_allows(self):
        from vllm.v1.spec_decode.cdb_av_kv_progress import has_refill_demand
        ready_in_worker = set(getattr(self, '_worker_step_ready_ids', ()))
        active = set(self.leases) - ready_in_worker
        owned = set(self.leases) | set(self.ready) | set(self.inflight)
        staged = {r.request_id for r in self.s.running} - owned
        demand = has_refill_demand(
            self.s.max_num_running_reqs, active, staged,
            progress=getattr(self, '_kv_progress_request_id', None),
            fully_reserved=self._complete_domain_reservations_fit())
        if not demand or not getattr(self, "_mixed_prefill_budgets", None):
            return demand
        # A real Verify row or a live Draft step must be able to run instead.
        # Never undo an already offered four-row trade in the allocator.
        selected = getattr(self, "_target_selected_ready", ())
        drafting = getattr(self, "_p3_window_open", False) and active
        if (not self.s.waiting or (not drafting and not selected)
                or (selected and len(self.ready) >= self.s.max_num_running_reqs)):
            return demand
        return not self._prefer_live_delivery(self.s.waiting.peek_request())

    def _prefer_live_delivery(self, head):
        '''Compare the next stream's demand with observed aggregate delivery.'''
        residents = self.s.running
        if (len(residents) < self.s.max_num_running_reqs or head.max_tokens <= 1
                or head.num_computed_tokens or head.num_output_tokens
                or head.status != RequestStatus.WAITING):
            return False
        cycle = self._draft_deadline.target_cycle_s
        if not cycle:
            return False
        age = time.time() - head.arrival_time
        tier = next(((ttft, tpot) for ttft, tpot in self._mixed_prefill_budgets
                     if age + cycle <= ttft), None)
        if tier is None:
            # A full cycle can miss while an immediate Prefill can still fit.
            # Only compare KV overlap after actual expiration.
            rows = len(getattr(self, "_target_selected_ready", ()))
            if self._late_delivery_risk(head, cycle, age=age, rows_now=rows):
                return True
            return (age >= self._mixed_prefill_budgets[-1][0]
                    and self._prefer_release_before_refill(head, cycle))
        now = time.monotonic()
        capacity = required = 0.
        horizon = float("inf")
        for req in residents:
            state = self._mixed_prefill_first.get(req.request_id)
            if state is None:
                return False
            first, budget, samples = state
            start, old = samples[0]
            end, delivered = samples[-1]
            left = req.max_tokens - delivered
            if (delivered != req.num_output_tokens or delivered <= old
                    or end <= start or left <= 0):
                return False
            pace = (end - start) / (delivered - old)
            horizon = min(horizon, left * pace)
            capacity += 1. / pace
            # A tier already out of reach even at this row's best observed
            # pace cannot justify postponing another first token.
            best = self._best_delivery_pace.get(req.request_id, 0.)
            for _, limit in self._mixed_prefill_budgets:
                room = (req.max_tokens - 1) * limit - (now - first)
                if limit >= budget and room > 0 and room >= left * best:
                    required += left / room
                    break
        if (age + horizon + cycle > tier[0] or not required
                or required + 1. / tier[1] <= capacity):
            return False
        if getattr(self, "_last_deferred_delivery_head", None) != head.request_id:
            self._last_deferred_delivery_head = head.request_id
            logger.info("[CDB_PREFILL_DELIVERY_SHARE] %s", json.dumps(dict(
                head=head.request_id, live=len(residents), age=age, horizon=horizon,
                cycle=cycle, tier=tier, capacity=capacity, required=required,
                window=self.window, drafting=self._p3_window_open)))
        return True

    def select_target_ready(self, running_ids, ready_ids, occupied, token_budget):
        if not self.progress_kv_enabled:
            return super().select_target_ready(running_ids, ready_ids, occupied, token_budget)
        from vllm.v1.spec_decode.cdb_av_kv_progress import select_progress_ready

        capacity = self.s.max_num_running_reqs
        self.__dict__.pop("_continuation_target", None)
        self.__dict__.pop("_retained_verify", None)
        self.__dict__.pop("_cohort_offer", None)
        self.__dict__.pop("_chunk_offer", None)
        self.__dict__.pop("_overlap_offer", None)
        progress = getattr(self, '_kv_progress_request_id', None)
        handoff = self.__dict__.pop("_target_released_batch", None)
        if handoff is not None:
            offered, priority, released_at = handoff
            if offered and set(offered) <= set(ready_ids) & set(running_ids):
                rank = {rid: index for index, rid in enumerate(offered)}
                self.s.running.sort(key=lambda req: rank.get(req.request_id, capacity))
                self._target_release_ticket = priority, released_at
                return offered
        if getattr(self, "_joint_reclaim_batch", False) and ready_ids:
            # Finalize the durable rows before evaluating a temporary loan.
            # The live allocator still validates each row and acknowledges each
            # transfer. This preview never reserves or relinquishes a page.
            planned = self._durable_verify_batch(
                [rid for rid in ready_ids if rid in running_ids], token_budget)
            planned_ids = set(planned)
            candidates = [*planned, *(rid for rid in ready_ids if rid not in planned_ids)]
            if (getattr(self, "_online_mix_waiting_prefill", False)
                    and len(planned) == capacity
                    and self.online_prefill_fits(
                        planned[:-1], occupied, token_budget, replacing_verify=True)):
                incumbent = self._prefill_incumbent((planned[-1],))
                if incumbent is None and not self._prefer_priced_target(
                        planned[:-1], planned, {}, 0.):
                    candidates = planned[:-1]
                elif incumbent is not None:
                    self._defer_prefill_for(incumbent, "durable_verify")
            rank = {rid: index for index, rid in enumerate(candidates)}
            self.s.running.sort(key=lambda req: rank.get(req.request_id, len(rank)))
            return tuple(candidates)
        if (getattr(self, '_reclaim_ready_rows', False)
                and len(ready_ids) > 1
                and len(set(running_ids).difference(occupied)) > capacity
                and not self._complete_domain_reservations_fit()):
            # Offer every published Ready candidate to the running pass. The
            # Scheduler checks real token/KV costs and freezes what it did not
            # schedule before considering new prefills. Keep the completion
            # witness first even when it is currently prefilling.
            ready_rank = {rid: rank for rank, rid in enumerate(ready_ids)}
            self.s.running.sort(key=lambda req: (
                -1 if req.request_id == progress
                else ready_rank.get(req.request_id, len(ready_rank))))
            return tuple(ready_ids)

        if len(ready_ids) > capacity and getattr(self, "_verify_order", None):
            owed = self._deferred_turns()
            if owed.keys() & self.ready.keys():
                now = time.monotonic()
                ready_ids = sorted(ready_ids, key=lambda rid: (
                    now - self.ready[rid]["ready_at"] < self._online_ready_wait,
                    owed.get(rid, len(owed))))
        selected = select_progress_ready(
            running_ids, ready_ids, occupied, capacity,
            costs={rid: len(record['tokens']) + 1 + self.target_rebuild_inputs(rid, record)
                   for rid, record in self.ready.items()},
            token_budget=token_budget, progress=progress)
        if getattr(self, '_ready_progress_handoff_enabled', False):
            handoff = self._blocked_ready_progress_handoff(selected, occupied, token_budget)
            if handoff:
                return handoff
        if (getattr(self, "_online_mix_waiting_prefill", False)
                and capacity > 1 and len(selected) == capacity):
            if (getattr(self, "_mixed_prefill_budgets", ()) and token_budget
                    and self._finish_prompt_chunk(selected, occupied, token_budget)):
                return selected[:-1]
            if self.online_prefill_fits(selected[:-1], occupied, token_budget, displaced=selected[-1]):
                if self._retain_delivery_batch(selected, token_budget):
                    return selected
                return selected[:-1]
            if getattr(self, "_mixed_prefill_budgets", ()):
                mixed = self._offer_earlier_mixed_prefill(selected, occupied, token_budget)
                if mixed:
                    return mixed
        if (getattr(self, "_mixed_prefill_budgets", None)
                and len(selected) == capacity and len(ready_ids) > capacity):
            waiting = [rid for rid in ready_ids if rid in running_ids and rid not in selected]
            quote = self._continuation_swap(selected, waiting, ready=True)
            if quote:
                revised = tuple(quote["id"] if rid == quote["displaced"] else rid for rid in selected)
                if set(self._durable_verify_batch(revised, token_budget)) == set(revised):
                    self._continuation_target = quote, revised
                    return revised
        return selected

    def _blocked_ready_progress_handoff(self, selected, occupied, token_budget):
        from vllm.v1.spec_decode.cdb_av_kv_progress import (
            ReadyVerifyGrowth, blocked_ready_progress_handoff,
        )

        progress = self._kv_progress_request_id
        if not selected or progress is None or progress in self.ready or token_budget is None:
            return ()
        scheduler = self.s
        running = {request.request_id: request for request in scheduler.running}
        if (progress not in running or getattr(self, '_ready_progress_handoff', None) in running
                or scheduler.use_pp or scheduler.need_mamba_block_aligned_split):
            return ()
        claims = self._safe_kv_claims()
        by_id = {claim.request_id: claim for claim in claims}
        offers = []
        lookahead = 0 if getattr(self, "_exact_reclaim_deficit", False) else scheduler.num_lookahead_tokens
        for rid in selected:
            request = running[rid]
            expected = self.ready[rid]['tokens']
            if (request.status != RequestStatus.RUNNING or request.is_finished()
                    or request.has_encoder_inputs or request.num_output_placeholders
                    or request.num_computed_tokens != request.num_tokens - 1
                    or request.spec_token_ids != list(expected)):
                return ()
            tokens = scheduler.num_target_tokens_for_running_request(request, token_budget)
            if tokens != len(expected) + 1:
                return ()
            length = min(request.num_computed_tokens + tokens + lookahead,
                         scheduler.max_model_len)
            pages = (length + self.block_size - 1) // self.block_size
            offers.append(ReadyVerifyGrowth(rid, tokens, max(0, pages - by_id[rid].target),
                                            request.max_tokens - request.num_output_tokens))
        free = (scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
                self.draft_pool.get_num_free_blocks())
        pinned = running[progress]
        handoff = blocked_ready_progress_handoff(
            free, claims, offers, margin=self._kv_progress_margin(), progress=progress,
            remaining_output_tokens=pinned.max_tokens - pinned.num_output_tokens,
            token_budget=token_budget)
        if not handoff:
            return ()

        for request in scheduler.running:
            rid = request.request_id
            if rid in occupied or rid in self.ready or request.is_finished():
                continue
            tokens = scheduler.num_target_tokens_for_running_request(request, token_budget)
            if (request.has_encoder_inputs or request.num_output_placeholders
                    or tokens > 0 and self.target_allocation_fits_kv(request, tokens)):
                return ()

        winner = handoff[0]
        # No placement or ownership changes before the Scheduler's allocation.
        # Retain this completion witness until it leaves the resident set.
        self._kv_progress_request_id = self._ready_progress_handoff = winner
        scheduler.running.sort(key=lambda request: request.request_id != winner)
        emit('p2_ready_progress_handoff', window=self.window, previous=progress,
             winner=winner, selected=handoff)
        return handoff

    def _finish_prompt_chunk(self, selected, occupied, token_budget):
        """Do not strand a final prompt chunk behind a stream of full Verify batches."""
        # The running scheduler consumes eligible rows in this order after
        # the selected Verify rows. Never quote space for a later contender.
        request = next((req for req in self.s.running
                        if req.request_id not in occupied and req.request_id not in self.ready), None)
        if (request is None or request.num_output_tokens or not request.num_computed_tokens
                or request.num_prompt_tokens <= self.s.max_num_scheduled_tokens
                or request.status != RequestStatus.RUNNING or request.has_encoder_inputs
                or request.lora_request is not None or not self.s.scheduler_config.enable_chunked_prefill
                or getattr(self, "_settled_verify_admission", False)):
            return False
        displaced = selected[-1]
        if displaced == self._kv_progress_request_id or displaced in self._mixed_prefill_awaiting_verify:
            return False
        peer = self.s.requests[displaced]
        if peer.max_tokens - peer.num_output_tokens <= len(self.ready[displaced]["tokens"]) + 1:
            return False
        remaining = request.num_prompt_tokens - request.num_computed_tokens
        available = token_budget - sum(
            len(self.ready[rid]["tokens"]) + 1 + self.target_rebuild_inputs(rid, self.ready[rid])
            for rid in selected[:-1])
        threshold = self.s.scheduler_config.long_prefill_token_threshold
        if (not 0 < remaining <= min(available, threshold or available)
                or not self.target_allocation_fits_kv(request, remaining, require_complete_reservation=True)):
            return False
        self._chunk_offer = dict(head=request.request_id, prompt=request.num_prompt_tokens,
                                 first=remaining, offset=request.num_computed_tokens,
                                 verify=list(selected[:-1]), displaced=displaced, window=self.window)
        return True

    def online_prefill_fits(self, verify, occupied, token_budget, *, replacing_verify=False,
                            earliest=None, displaced=None):
        """Check whether giving one Verify row to a waiting Prefill can fill the batch."""
        if not self.s.waiting or token_budget is None:
            return False
        request = self.s.waiting.peek_request()
        if (request.status != RequestStatus.WAITING
                or request.num_computed_tokens or request.num_output_tokens
                or request.has_encoder_inputs or request.lora_request is not None
                or time.time() - request.arrival_time < (
                    self._online_prefill_wait if earliest is None else earliest)):
            return False
        # Continued Prefill and recompute already claim the next Target row.
        if any(req.request_id not in self.ready and req.request_id not in occupied
               for req in self.s.running):
            return False
        available = token_budget - sum(
            len(self.ready[rid]["tokens"]) + 1 + self.target_rebuild_inputs(rid, self.ready[rid])
            for rid in verify)
        threshold = self.s.scheduler_config.long_prefill_token_threshold
        prompt_tokens = min(request.num_prompt_tokens, threshold or request.num_prompt_tokens)
        chunk = prompt_tokens > available
        if chunk:
            # Only share a prompt already requiring multiple Target calls.
            # Leave every later chunk room for a full set of ordinary Verify
            # peers at their hard cap. Never spend future pages here.
            if (displaced is None or not getattr(self, "_mixed_prefill_budgets", None)
                    or not self.s.scheduler_config.enable_chunked_prefill
                    or getattr(self, "_settled_verify_admission", False)
                    or getattr(self, "_prefill_draft_handoff", False)
                    or token_budget != self.s.max_num_scheduled_tokens
                    or prompt_tokens <= token_budget or available <= 0
                    or displaced == self._kv_progress_request_id
                    or displaced in self._mixed_prefill_awaiting_verify):
                return False
            peer = self.s.requests[displaced]
            if peer.max_tokens - peer.num_output_tokens <= len(self.ready[displaced]["tokens"]) + 1:
                return False
            later = token_budget - len(verify) * (self.max_k + 1)
            calls = (request.num_prompt_tokens + token_budget - 1) // token_budget
            if request.num_prompt_tokens - available > (calls - 1) * later:
                return False
            prompt_tokens = available
        if (prompt_tokens <= 0 or not self.target_refill_demand_allows()):
            return False
        # The scheduler repeats the safety test against the actual live allocation.
        if not self.target_allocation_fits_kv(
                request, prompt_tokens, computed=0, lookahead=0,
                require_complete_reservation=True):
            if (displaced is None or prompt_tokens != request.num_prompt_tokens
                    or not getattr(self, "_mixed_prefill_budgets", None)
                    or not getattr(self, "_coordinate_verify_recovery", False)
                    or not getattr(self, "_exact_reclaim_deficit", False)
                    or not getattr(self, "_preserve_prefill_kv_headroom", False)
                    or getattr(self, "_settled_verify_admission", False)
                    or getattr(self, "_prefill_draft_handoff", False)):
                return False
            return self._offer_cohort_prefill(request, verify, displaced)
        if chunk:
            self._chunk_offer = dict(head=request.request_id, prompt=request.num_prompt_tokens,
                                     first=prompt_tokens, calls=calls, verify=list(verify),
                                     displaced=displaced, window=self.window)
        if not getattr(self, "_prefill_draft_handoff", False) or request.max_tokens <= 1:
            return True
        balanced = getattr(self, "_balanced_prefill_draft", False)
        if balanced and not replacing_verify:
            # An idle Target row does not displace a Verify. Give these
            # ordinary Prefills the existing independent KV check.
            return True
        full_prompt = prompt_tokens == request.num_prompt_tokens
        supplied = full_prompt and self._first_draft_fits(
            request, verify, first_target_pending=True)
        # One unserved first commit may be outstanding when trading a Verify
        # row. A second such trade waits for actual Draft service.
        queued = (balanced and full_prompt and not supplied
                  and not self._first_target_commit
                  and not getattr(self, "_p3_window_open", False))
        if full_prompt:
            logger.info("[CDB_PREFILL_DRAFT_PREVIEW] %s", json.dumps(dict(
                id=request.request_id, verify=len(verify), supplied=supplied,
                queued=queued, window=self.window, at_ns=time.monotonic_ns())))
        return supplied or queued

    def _mixed_overlap_pressure(self, head, free, draft, claims, *, include_head=False):
        """Estimate the extra serial progress at the busiest completion point.

        Equal token growth is a service estimate only. Subtract all current
        holdings from each pool separately. No predicted release is allocated.
        """
        block = self.block_size
        current = {c.request_id: c for c in claims}
        rows = [(r.max_tokens - r.num_output_tokens, r.num_prompt_tokens + r.num_output_tokens,
                 current[r.request_id]) for r in self.s.running]
        target_cap = free + sum(c.target for c in claims)
        draft_cap = draft + sum(c.draft for c in claims)
        prior = peak = peers = horizon = vacant = 0
        for h in {left for left, _, _ in rows if 0 < left < head.max_tokens}:
            target = used = live = 0
            for left, length, claim in rows:
                if left < h:
                    continue
                pages = (length + h + block - 1) // block
                target += max(claim.target, pages)
                used += max(claim.draft, pages)
                live += 1
            if live + int(include_head) < self.s.max_num_running_reqs:
                continue
            gap = max(target - target_cap, used - draft_cap)
            prior = max(prior, gap)
            extra = (head.num_prompt_tokens + h + block - 1) // block
            # If the head would fill the last row, deferring also risks
            # losing one row of useful work from the preceding departure
            # until this horizon. Price that interval in tokens. It cannot
            # add physical pages or alter the current allocation proof.
            idle = 0
            if include_head and live < self.s.max_num_running_reqs:
                idle = h - max((left for left, _, _ in rows if left < h), default=0)
            if (gap + extra) * block - idle > peak * block - vacant:
                peak, peers, horizon, vacant = gap + extra, live, h, idle
        net = (peak - prior) * block - vacant
        if net <= 0:
            return None
        # If one stream progresses alone, each other row avoids growing
        # for that interval. Convert the marginal pressure back to tokens.
        return dict(before=prior, after=peak, peers=peers, horizon=horizon,
                    vacant_tokens=vacant, serial_tokens=net / peers)

    def _first_token_service(self, prompt, verify_rows):
        """Use the nearest no-shorter observed prompt at this actual width."""
        band = (prompt - 1) // 64
        costs = [(size, value) for (rows, size), (_, value) in self._mixed_prefill_cost.items()
                 if rows == verify_rows and size >= band]
        return min(costs)[1] if costs else self._draft_deadline.target_s

    def _late_delivery_risk(self, head, cycle, *, age, rows_now, verify=(), token_budget=None):
        """Compare one more stream with the attainable tiers of a full cohort."""
        if not getattr(self, "_delivery_cost", None) or not cycle:
            return False
        last = self._mixed_prefill_budgets[-1][0]
        service = self._first_token_service(head.num_prompt_tokens, rows_now)
        if age < last and (not service or age + service <= last):
            return False
        rows = self.s.running
        if (len(rows) < self.s.max_num_running_reqs or head.max_tokens <= 1
                or any(not r.num_output_tokens for r in rows)):
            return False
        # Estimate shared work only through the first release. Re-evaluate at
        # each opportunity. No claim, page or future slot is reserved.
        overlap = min(head.max_tokens - 1, min(r.max_tokens - r.num_output_tokens for r in rows))
        if overlap <= 0:
            return False
        now = time.monotonic()
        for row in rows:
            key = row.request_id
            if key not in self._best_delivery_pace:
                continue
            ready = key in self.ready
            quote = self._continuation_quote(key, now, ready)
            if not quote:
                continue
            samples = self._mixed_prefill_first[key][2]
            start, old = samples[0]
            end, new = samples[-1]
            delay = overlap * (end - start) / (new - old) / len(rows)
            risk = self._delivery_opportunity(key, now, ready, quote, cycle, delay=delay)
            if not risk or risk["queue_room"] is None:
                continue
            if verify and set(self._durable_verify_batch(verify, token_budget)) != set(verify):
                return False
            if getattr(self, "_late_risk_head", None) != head.request_id:
                self._late_risk_head = head.request_id
                logger.info("[CDB_LATE_DELIVERY_RISK] %s", json.dumps(dict(
                    head=head.request_id, owner=key, window=self.window, live=len(rows),
                    overlap=overlap, full=bool(verify), ready=ready, age=age,
                    service=service, verify_rows=rows_now, before_expiry=age < last,
                    drafting=self._p3_window_open, **risk)))
            return True
        return False

    def _prefer_release_before_refill(self, head, cycle):
        """Only defer a late spare-row offer while a full cohort can progress."""
        s = self.s
        if (len(s.running) < s.max_num_running_reqs
                or not getattr(self, "_exact_reclaim_deficit", False)
                or any(not r.num_output_tokens for r in s.running)):
            return False
        # If a previous Verify already exhausted usable growth, this estimate
        # must not displace the recovery path or a physical transfer.
        target = s.kv_cache_manager.block_pool.get_num_free_blocks()
        draft = self.draft_pool.get_num_free_blocks()
        prompt = (head.num_prompt_tokens + self.block_size - 1) // self.block_size
        if target < prompt or draft < prompt:
            return False
        claims = self._safe_kv_claims(head)
        # After a departure the head itself would occupy a row. A full
        # group can therefore form with one fewer incumbent. Only price
        # this overlap once the head has missed all first-token tiers.
        pressure = self._mixed_overlap_pressure(head, target, draft, claims, include_head=True)
        if not pressure:
            return False
        service = self._draft_deadline.service
        visits, yields = [], []
        for r in s.running:
            calls, _, tokens = service.get(r.request_id, (0, 0, 0))
            if not calls or not tokens:
                # Give a fresh stream full acceptance when estimating the
                # cost of admitting now. Never rely on its future release.
                continue
            rate = tokens / calls
            yields.append(rate)
            visits.append(max(1., (r.max_tokens - r.num_output_tokens) / rate))
        if not visits:
            return False
        fresh = len(s.running) - len(visits)
        if fresh:
            yields.extend([self.max_k + 1] * fresh)
        wait = min(visits) * cycle
        delay = pressure["serial_tokens"] * cycle / (sum(yields) / len(yields))
        if delay <= wait:
            return False
        if getattr(self, "_late_pressure_head", None) != head.request_id:
            self._late_pressure_head = head.request_id
            logger.info("[CDB_LATE_REFILL_OVERLAP] %s", json.dumps(dict(
                head=head.request_id, target_free=target, draft_free=draft,
                prompt_pages=prompt, predicted_wait=wait, predicted_delay=delay,
                unmeasured_rows=fresh, residents=len(s.running),
                window=self.window, drafting=self._p3_window_open,
                selected=sorted(self._target_selected_ready), **pressure)))
        return True

    def _offer_cohort_prefill(self, head, verify, displaced):
        """Compare serving now with waiting for the next resident to finish."""
        from dataclasses import replace

        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth

        history = self._draft_deadline
        cycle = history.target_cycle_s
        if (not cycle or displaced == self._kv_progress_request_id
                or displaced in self._mixed_prefill_awaiting_verify):
            return False
        peer = self.s.requests[displaced]
        if peer.max_tokens - peer.num_output_tokens <= len(self.ready[displaced]["tokens"]) + 1:
            return False
        age = time.time() - head.arrival_time
        if age >= self._mixed_prefill_budgets[-1][0]:
            return False
        band = (head.num_prompt_tokens - 1) // 64
        # Use this shape or the nearest observed longer prompt at the same width.
        profiles = [(size, value) for (rows, size), (_, value) in self._mixed_prefill_cost.items()
                    if rows == len(verify) and size >= band]
        if not profiles:
            return False
        mixed = min(profiles)[1]
        soon = age + mixed + (history.draft_step_s or 0.)
        # Optimistically let each resident take part in every Target cycle.
        # This estimates urgency only. No future release enters the KV ledger.
        visits = []
        for req in self.s.running:
            calls, _, tokens = history.service.get(req.request_id, (0, 0, 0))
            yield_per_call = tokens / calls if calls and tokens else self.max_k + 1
            visits.append(max(1., (req.max_tokens - req.num_output_tokens) / yield_per_call))
        later = soon + min(visits) * cycle
        tier = next((t for t, _ in self._mixed_prefill_budgets if soon <= t < later), None)
        if tier is None:
            return False
        now = time.monotonic()
        pure = history.target_seconds_by_rows.get(len(verify) + 1, history.target_s)
        if not pure:
            return False
        for rid in (*verify, displaced):
            if rid not in self._mixed_prefill_first:
                continue
            quote = self._continuation_quote(rid, now, True)
            delay = max(cycle, mixed) if rid == displaced else max(0., mixed - pure)
            if quote is None or self._retention_margin(rid, now, quote[0], pure, delay):
                return False

        # Reserve nothing. Project this batch's exact Verify growth first, then
        # the ordinary admission guard and one real first Draft input prefix.
        free = self.s.kv_cache_manager.block_pool.get_num_free_blocks()
        draft = self.draft_pool.get_num_free_blocks()
        claims = self._safe_kv_claims(head)
        growth = 0
        for i, claim in enumerate(claims):
            rid = claim.request_id
            if rid not in verify:
                continue
            req, row = self.s.requests[rid], self.ready[rid]
            end = req.num_computed_tokens + len(row["tokens"]) + 1 + self.target_rebuild_inputs(rid, row)
            pages = max(claim.target, (end + self.block_size - 1) // self.block_size)
            if end >= self.s.max_model_len or pages > claim.max_target:
                return False
            growth += pages - claim.target
            claims[i] = replace(claim, target=pages)
        if growth > free or not self._prefill_cohort_fits(head, claims, free - growth, draft):
            return False
        target_pages = (head.num_prompt_tokens + self.block_size - 1) // self.block_size
        draft_pages = (head.num_prompt_tokens + self.block_size) // self.block_size
        if progress_after_growth(free - growth, draft, claims, head.request_id,
                                 target=target_pages, draft=draft_pages,
                                 margin=self._kv_progress_margin(),
                                 progress=self._live_progress_id(claims)) is None:
            return False
        # A spare slot can still serve this head later. Price only the
        # contested trade of an executable Verify for an earlier Prefill.
        pressure = self._mixed_overlap_pressure(head, free - growth, draft, claims)
        if pressure:
            rates = [tokens / calls for req in self.s.running
                     for calls, _, tokens in [history.service.get(req.request_id, (0, 0, 0))]
                     if calls and tokens]
            if rates:
                delay = pressure["serial_tokens"] * cycle / (sum(rates) / len(rates))
                if delay > later - soon and len(self._durable_verify_batch(
                        (*verify, displaced), self.s.max_num_scheduled_tokens)) == len(verify) + 1:
                    if getattr(self, "_pressure_head", None) != head.request_id:
                        self._pressure_head = head.request_id
                        self._overlap_offer = dict(
                            head=head.request_id, verify=list(verify), retained=displaced,
                            tier=tier, first_saving=later - soon, delay=delay,
                            window=self.window, **pressure)
                    return False
        self._cohort_offer = dict(head=head.request_id, displaced=displaced, verify=list(verify),
                                  tier=tier, predicted_now=soon, predicted_after=later,
                                  target_free=free, draft_free=draft, verify_growth=growth,
                                  target_pages=target_pages, draft_pages=draft_pages, window=self.window)
        return True

    def _retention_margin(self, key, now, output, pure, delay):
        """Protect a tier only if this batch choice changes its predicted outcome."""
        first, first_budget, samples = self._mixed_prefill_first[key]
        start, old = samples[0]
        end, new = samples[-1]
        limit = self.s.requests[key].max_tokens
        left = max(0., limit - new - output)
        # The common tail has the same observed service in both orders.
        # No credit for future reordering or a return to the fastest window.
        finish = now - first + pure + left * (end - start) / (new - old)
        for _, budget in self._mixed_prefill_budgets:
            if budget < first_budget:
                continue
            slack = (limit - 1) * budget - finish
            if slack < 0:
                continue
            if slack < delay:
                return budget, slack
            break
        return None

    def _retain_delivery_batch(self, selected, token_budget):
        """Compare a full Verify with an overdue mixed Prefill on live work."""
        if not getattr(self, "_best_delivery_pace", None):
            return False
        head = self.s.waiting.peek_request()
        rid = head.request_id
        history = self._draft_deadline
        cycle = history.target_cycle_s
        age = time.time() - head.arrival_time
        if self._late_delivery_risk(head, cycle, age=age, rows_now=len(selected) - 1,
                                    verify=selected, token_budget=token_budget):
            return True
        pure = history.target_seconds_by_rows.get(len(selected))
        shape = len(selected) - 1, (head.num_prompt_tokens - 1) // 64
        profile = self._mixed_prefill_cost.get(shape)
        if not cycle or not pure or not profile or profile[0] < 4:
            return False
        mixed = profile[1]
        if age + mixed <= self._mixed_prefill_budgets[-1][0]:
            return False
        # Only one deferral per live incumbent for this waiting head. A
        # spare row never reaches this comparison and stays available.
        previous, served = self._retained_for
        now = time.monotonic()
        expected = []
        risks = []
        for key in selected:
            quote = self._continuation_quote(key, now, True)
            if not quote:
                return False
            expected.append(quote[0])
            if key not in self._best_delivery_pace or (previous == rid and key in served):
                continue
            delay = cycle if key == selected[-1] else max(0., mixed - pure)
            margin = self._retention_margin(key, now, quote[0], pure, delay)
            if margin is not None:
                tier, slack = margin
                risks.append((tier, slack, key, delay))
        if not risks:
            return False
        pure_rate = sum(expected) / pure
        mixed_rate = (sum(expected[:-1]) + 1) / mixed
        if pure_rate <= mixed_rate or set(self._durable_verify_batch(selected, token_budget)) != set(selected):
            return False
        tier, slack, owner, delay = min(risks)
        self._retained_verify = dict(head=rid, owner=owner, verify=list(selected),
                                     tier=tier, slack=slack, predicted_delay=delay, pure_s=pure,
                                     pure_rate=pure_rate, mixed_rate=mixed_rate,
                                     age=age, mixed_s=mixed, window=self.window)
        return True

    def _record_retained_verify(self, verify, prefill):
        row = self.__dict__.pop("_retained_verify", None)
        if not row or prefill or self.window != row["window"] or set(row["verify"]) != set(verify):
            return
        if self._retained_for[0] != row["head"]:
            self._retained_for = row["head"], set()
        self._retained_for[1].add(row["owner"])
        logger.info("[CDB_RETAINED_VERIFY] %s", json.dumps(row))

    def _mixed_delivery_slack(self, victim, head, now, live):
        """Budget through the last delivery, using only completed Verify intervals."""
        state = self._mixed_prefill_first.get(victim.request_id)
        if state is None:
            return float("inf"), 0.
        first_at, budget, history = state
        # The first token sets TTFT and contributes no TPOT interval.
        slack = (victim.num_output_tokens - 1) * budget - (now - first_at)
        if len(history) < 2:
            return slack, 0.
        start, old = history[0]
        end, new = history[-1]
        if new <= old or end <= start:
            return slack, 0.
        pace = (end - start) / (new - old)
        remaining = victim.max_tokens - victim.num_output_tokens
        # A full batch shares service with the new stream while both are live.
        overlap = min(remaining, max(0, head.max_tokens - 1))
        competing = overlap / live if live >= self.s.max_num_running_reqs else 0.
        cost = max(0., pace * (remaining + competing) - remaining * budget)
        return slack - cost, cost

    def _offer_earlier_mixed_prefill(self, selected, occupied, token_budget):
        s, history = self.s, self._draft_deadline
        if not s.waiting or history.target_cycle_s is None or history.target_s is None:
            return ()
        head = s.waiting.peek_request()
        age = time.time() - head.arrival_time
        if age >= self._online_prefill_wait or age <= 0:
            return ()
        prompt = head.num_prompt_tokens
        threshold = s.scheduler_config.long_prefill_token_threshold
        if prompt <= 0 or (threshold and prompt > threshold):
            return ()
        profile = self._mixed_prefill_cost.get((len(selected) - 1, (prompt - 1) // 64))
        if profile is None or profile[0] < 4:
            return ()
        now = time.monotonic()
        # Compare two orders on real costs already observed for this shape.
        # One observed Draft step allows for CPU scheduling and SSE delivery.
        mixed = profile[1] + (history.draft_step_s or 0.)
        soon = age + mixed
        later = max(self._online_prefill_wait, age + history.target_cycle_s) + mixed
        tier = next((ttft for ttft, _ in self._mixed_prefill_budgets if soon <= ttft < later), None)
        if tier is None:
            return ()
        from vllm.v1.spec_decode.cdb_av_draft_deadline import projected_tokens

        # Keep the relative order of the retained rows. Only compare deferrals
        # within the original executable batch, without touching KV ownership.
        offers = []
        live = sum(bool(req.num_output_tokens) for req in s.running)
        delay = history.target_cycle_s + max(history.target_s, profile[1])
        for rid in reversed(selected):
            victim, ready = s.requests[rid], self.ready[rid]
            remaining = victim.max_tokens - victim.num_output_tokens
            proposed = len(ready["tokens"])
            if (rid == getattr(self, "_kv_progress_request_id", None)
                    or rid in self._mixed_prefill_awaiting_verify
                    or remaining <= proposed + 1
                    or now + history.target_cycle_s - ready["ready_at"] > self._online_ready_wait):
                continue
            slack, cost = self._mixed_delivery_slack(victim, head, now, live)
            if slack < delay:
                continue
            expected = projected_tokens(history.service.get(rid), proposed, remaining)
            # With no history, protect up to the entire proposed output.
            tokens = expected if expected is not None else proposed + 1
            offers.append((rid, tokens, slack, cost))
        if not offers or set(self._durable_verify_batch(selected, token_budget)) != set(selected):
            return ()
        displaced, tokens, slack, cost = min(offers, key=lambda row: (row[1], -row[2]))
        verify = tuple(rid for rid in selected if rid != displaced)
        if not self.online_prefill_fits(verify, occupied, token_budget, replacing_verify=True, earliest=0.):
            return ()
        self._mixed_prefill_quote = dict(
            head=head.request_id, displaced=displaced, verify=list(verify),
            age=age, predicted_now=soon, predicted_after=later, tier=tier,
            original_tail=selected[-1], eligible=len(offers), deferred_tokens=tokens,
            slack=None if slack == float("inf") else slack, delay=delay,
            projected_overrun=cost, live=live)
        return verify

    def _first_draft_fits(self, request, verify=(), *, first_target_pending=False,
                          prioritize=False):
        """Preview a regular first Draft with settled pages and a real open-window slot."""
        from vllm.v1.spec_decode.cdb_av_config import get_initial_admit_limit, is_enabled
        from vllm.v1.spec_decode.cdb_av_kv_progress import (
            can_refill_with_progress, complete_reservations_fit, progress_after_growth,
        )

        if getattr(self, "_p3_window_open", False) or any(
                "prefill_cursor" in row for row in self.carry.values()):
            return False
        rid = request.request_id
        s = self.s
        active = set(self.leases)
        # A selected Verify may return a Draft successor. Do not spend an
        # expected completion before Target and the Worker have settled it.
        contenders = (active | set(self.draft_wait) | set(verify)) - {rid}
        capacity = s.max_num_running_reqs
        admit = (get_initial_admit_limit(capacity)
                 if is_enabled("CDB_AV_INTRA_WINDOW", default=True) else capacity)
        if len(active) >= admit or (not prioritize and len(contenders) >= capacity):
            return False
        prefix = request.num_prompt_tokens + 1
        if (prefix + len(contenders) > s.max_num_scheduled_tokens
                or prefix + self.max_k >= s.max_model_len):
            return False
        claims = self._safe_kv_claims(request)
        claim = next(c for c in claims if c.request_id == rid)
        target = max(0, (request.num_prompt_tokens + self.block_size - 1)
                     // self.block_size - claim.target) if first_target_pending else 0
        draft = max(0, (prefix + self.block_size - 1) // self.block_size - claim.draft)
        free = (s.kv_cache_manager.block_pool.get_num_free_blocks(),
                self.draft_pool.get_num_free_blocks())
        pin = self._live_progress_id(claims)
        pin_might_consume_slot = (pin is not None and pin != rid and pin not in contenders
                                  and len(contenders)+1 >= capacity)
        if ((prioritize or pin_might_consume_slot)
                and not complete_reservations_fit(*free, claims, margin=self._kv_progress_margin())):
            if prioritize:
                if not can_refill_with_progress(capacity, active, (), rid, progress=pin):
                    return False
            else:
                return False
        return progress_after_growth(*free, claims, rid, target=target, draft=draft,
                                     margin=self._kv_progress_margin(), progress=pin) is not None

    def _can_supply_another_first_draft(self, request, free):
        """Allow one pending first Draft, then require real pages for the next cohort."""
        awaiting = getattr(self, "_first_target_commit", {})
        pending = [req for req in self.s.running if req is not request
                   and (req.request_id in awaiting or not req.num_output_tokens)]
        if not pending:
            return True
        inputs = [req.num_prompt_tokens + 1 for req in (*pending, request)]
        pages = sum((count + self.block_size - 1) // self.block_size for count in inputs)
        return pages <= free and sum(inputs) <= self.s.max_num_scheduled_tokens

    def _handoff_first_draft(self):
        """Choose a funded first Draft only after Target and Worker have settled."""
        if not getattr(self, "_prefill_draft_handoff", False) or not self._first_target_commit:
            return False
        self.refresh_draft_wait()
        for rid, at in self._first_target_commit.items():
            entry = self.draft_wait.get(rid)
            if entry is None or not self._first_draft_fits(entry["request"]):
                continue
            self._set_first_draft_handoff(rid, at)
            return True
        return False

    def _set_first_draft_handoff(self, rid, committed_at):
        self._prefill_draft_priority = rid
        logger.info("[CDB_PREFILL_DRAFT_HANDOFF] %s", json.dumps(dict(
            id=rid, window=self.window, first_commit_at_ns=committed_at,
            at_ns=time.monotonic_ns())))

    def _price_first_draft(self, planned, budget):
        """Try one measured first-Draft episode against the executable pure Verify."""
        if not getattr(self, "_priced_prefill_draft", False) or not self._first_target_commit:
            return False
        from vllm.v1.spec_decode.cdb_av_draft_deadline import (
            DraftDelivery, prefer_draft, projected_tokens,
        )

        self.refresh_draft_wait()
        history, s = self._draft_deadline, self.s
        target_s = history.target_seconds_by_rows.get(len(planned))
        expanded_s = history.target_seconds_by_rows.get(len(planned)+1)
        if target_s is None or expanded_s is None:
            return False
        now = time.monotonic()
        slack = min(self.ready[rid]["ready_at"]+self._online_ready_wait-now for rid in planned)
        outputs = [projected_tokens(history.service.get(rid), len(self.ready[rid]["tokens"]),
                                    s.requests[rid].max_tokens-s.requests[rid].num_output_tokens)
                   for rid in planned]
        if slack <= 0 or None in outputs:
            return False
        for rid, committed_at in self._first_target_commit.items():
            entry = self.draft_wait.get(rid)
            if entry is None:
                continue
            req = entry["request"]
            prefix = req.num_tokens
            estimate = history.first_draft_estimate(prefix)
            if estimate is None or not self._first_draft_fits(req, prioritize=True):
                continue
            seconds, steps, proposed, generated = estimate
            cap, _ = self.resolve_k_cap(req, None)
            draft_pages = (prefix+self.block_size-1)//self.block_size
            if (not cap or proposed > cap or steps > 3
                    or prefix + max(steps, proposed) - 1 > draft_pages*self.block_size):
                continue
            expanded = self._durable_verify_batch((*planned, rid), budget,
                                                  worker_ready={rid: proposed},
                                                  draft_growth=(rid, draft_pages))
            if set(expanded) != {*planned, rid}:
                continue
            generated = min(generated, req.max_tokens-req.num_output_tokens)
            choice = prefer_draft(immediate_tokens=sum(outputs), target_seconds=target_s,
                                  waiting_budget_seconds=slack, spare_rows=1,
                                  deliveries=[DraftDelivery(rid, seconds, generated)],
                                  current_rows=len(planned),
                                  target_seconds_by_rows=history.target_seconds_by_rows)
            logger.info("[CDB_PRICED_FIRST_DRAFT] %s", json.dumps(dict(
                id=rid, window=self.window+1, incumbent=planned, steps=steps,
                draft_ms=seconds*1000, slack_ms=slack*1000,
                target_only_tok_s=sum(outputs)/target_s,
                later_tok_s=(sum(outputs)+generated)/(seconds+expanded_s),
                selected=choice is not None)))
            if choice is not None:
                self._priced_draft_episode = self.window+1, steps, rid
                self._set_first_draft_handoff(rid, committed_at)
                return True
        return False
    def _prefill_incumbent(self, alternatives):
        """Compare an executable incumbent with one waiting first-token opportunity."""
        if not getattr(self, "_joint_prefill_delivery", False) or not self.s.waiting:
            return None
        request = self.s.waiting.peek_request()
        head = request.request_id
        history = self._draft_deadline
        if (head in self._joint_prefill_deferred
                or history.prefill_would_miss_from_waiting(
                    max(0., time.time() - request.arrival_time), self._joint_prefill_ttft)):
            return None
        now = time.monotonic()
        for rid in alternatives:
            age = history.delivery_age(rid, now)
            if age is not None and age >= self._joint_prefill_tpot:
                return head, rid, age
        return None

    def _prefer_priced_target(self, mixed, pure, carry, draft_seconds):
        """Compare only already-proved Target work and bound the displaced first token."""
        costs = getattr(self, "_target_batch_cost", None)
        if costs is None or not self.s.waiting:
            return False
        request = self.s.waiting.peek_request()
        head = request.request_id
        if head in self._mixed_price_deferred:
            return False
        from vllm.v1.spec_decode.cdb_av_draft_deadline import projected_tokens

        threshold = self.s.scheduler_config.long_prefill_token_threshold
        prefill = min(request.num_prompt_tokens, threshold or request.num_prompt_tokens)
        ordered = getattr(self, "_two_target_order_pricing", False)
        verify = {}
        for rid in pure:
            req = self.s.requests[rid]
            record = self.ready.get(rid, {})
            k = carry[rid] if rid in carry else len(record["tokens"])
            expected = None if ordered else projected_tokens(
                self._draft_deadline.service.get(rid), k, req.max_tokens-req.num_output_tokens)
            if not ordered and expected is None:
                return False
            verify[rid] = k+1+self.target_rebuild_inputs(rid, record), expected
        pure_inputs = sum(verify[r][0] for r in pure)
        mixed_inputs = sum(verify[r][0] for r in mixed)
        mixed_time = costs.estimate(len(mixed), mixed_inputs, prefill)
        pure_time = costs.estimate(len(pure), pure_inputs, 0)
        if mixed_time is None or pure_time is None:
            return False
        wait = max(0., time.time()-request.arrival_time)
        if ordered:
            return self._price_two_target_orders(
                request, mixed, pure, carry, verify, prefill, mixed_time, pure_time, draft_seconds, wait)
        alternative = pure_time+draft_seconds
        # Give waiting heads which can still meet TTFT the existing mixed path.
        deadline = self._mixed_price_ttft
        protects_ttft = wait+mixed_time <= deadline < wait+mixed_time+alternative
        immediate_tokens = sum(verify[r][1] for r in mixed)+int(prefill == request.num_prompt_tokens)
        pure_tokens = sum(verify[r][1] for r in pure)
        selected = not protects_ttft and pure_tokens/alternative > immediate_tokens/mixed_time
        logger.info("[CDB_PRICED_TARGET_MIX] %s", json.dumps(dict(
            id=head, mixed=mixed, pure=pure, carry=sorted(carry), prefill_inputs=prefill,
            pure_inputs=pure_inputs, mixed_inputs=mixed_inputs, mixed_ms=mixed_time*1000,
            pure_ms=pure_time*1000, draft_ms=draft_seconds*1000, mixed_tokens=immediate_tokens,
            pure_tokens=pure_tokens, protects_ttft=protects_ttft, selected=selected,
            window=self.window)))
        if selected:
            self._mixed_price_deferred.add(head)
            self._mixed_price_target = head, tuple(pure), self.window+int(bool(carry))
        return selected

    def _price_two_target_orders(self, request, mixed, pure, carry, work, prefill,
                                mixed_time, pure_time, draft_seconds, wait):
        from vllm.v1.spec_decode.cdb_av_draft_deadline import price_target_orders

        # Both prices have to deliver one whole first token and the same Verify.
        deferred = set(pure) - set(mixed)
        if prefill != request.num_prompt_tokens or len(deferred) != 1:
            return False
        extra, = deferred
        extra_inputs, _ = work[extra]
        s = self.s
        budget = s.max_num_scheduled_tokens - max(prefill, extra_inputs)
        second_rows, second_inputs = [], 0
        for rid, record in self.ready.items():
            if rid in work:
                continue
            if len(second_rows) == s.max_num_running_reqs - 1:
                break
            req = s.requests[rid]
            count = len(record["tokens"]) + 1 + self.target_rebuild_inputs(rid, record)
            held = len(s.kv_cache_manager.get_block_ids(rid)[0]) * self.block_size
            end = req.num_computed_tokens + count
            if (not req.is_finished() and second_inputs + count <= budget
                    and end <= min(held, s.max_model_len - 1)):
                second_rows.append(rid)
                second_inputs += count
        price = price_target_orders(
            self._target_batch_cost, second_rows=len(second_rows), second_inputs=second_inputs,
            extra_verify_inputs=extra_inputs, prefill_inputs=prefill, immediate_mixed=mixed_time,
            immediate_verify=pure_time, draft_seconds=draft_seconds, waiting_seconds=wait,
            ttft_limits=tuple(self._mixed_price_ttft * scale for scale in (1, 1.5, 2)))
        if price is None:
            return False
        selected = price.prefer_verify_first
        head = request.request_id
        window = self.window + int(bool(carry) and selected)
        self._target_order_quote = dict(
            head=head, extra=extra, pure=tuple(pure), mixed=tuple(mixed),
            second_rows=second_rows, window=window, verify_first=selected,
            at_ns=time.monotonic_ns())
        logger.info("[CDB_TARGET_ORDER_QUOTE] %s", json.dumps(self._target_order_quote | dict(
            mixed_ms=price.mixed_seconds*1000, verify_first_ms=price.verify_first_seconds*1000,
            mixed_ttft_ms=price.mixed_ttft*1000, verify_first_ttft_ms=price.verify_first_ttft*1000,
            protects_ttft=price.protects_ttft)))
        if selected:
            self._mixed_price_deferred.add(head)
            self._mixed_price_target = head, tuple(pure), window
        return selected

    def _prefer_backed_carry_to_mix(self, planned, budget):
        """A short, owned Carry can compete with a mixed Target phase."""
        if getattr(self, "_target_batch_cost", None) is None or not self.carry:
            return False
        step = self._draft_deadline.draft_step_s
        if step is None:
            return False
        now = time.monotonic()
        slack = min(self.ready[r]["ready_at"]+self._online_ready_wait-now for r in planned)
        offers = []
        for rid, state in self.carry.items():
            if rid not in self.leases or "prefill_cursor" in state:
                continue
            prev = self._draft_deadline.last_commit.get(rid)
            if prev is None or prev[1] < 1:
                continue
            req = self.s.requests[rid]
            k = min(prev[1], state["cap"])
            steps = max(1, k-state["progress"])
            k = state["progress"]+steps
            if (k > state["cap"] or steps > 2 or steps*step >= slack
                    or state["next_position"]+steps > len(self.leases[rid])*self.block_size
                    or req.num_tokens+k > len(
                        self.s.kv_cache_manager.get_block_ids(rid)[0])*self.block_size):
                continue
            offers.append((steps, rid, k))
        missing = self.s.max_num_running_reqs-len(planned)
        additions = sorted(offers)[:missing]
        if len(additions) != missing:
            return False
        ready = {rid:k for _,rid,k in additions}
        full = self._durable_verify_batch((*planned,*ready), budget, worker_ready=ready)
        if set(full) != {*planned,*ready}:
            return False
        steps = max(steps for steps,_,_ in additions)
        if not self._prefer_priced_target(planned, full, ready, steps*step):
            return False
        self._mixed_price_episode = self.window+1, steps, frozenset(ready)
        return True

    def _defer_prefill_for(self, incumbent, alternative):
        head, rid, age = incumbent
        self._joint_prefill_deferred.add(head)
        logger.info("[CDB_JOINT_PREFILL_DEFER] %s", json.dumps(dict(
            head=head, incumbent=rid, normalized_age_s=age,
            alternative=alternative, window=self.window, at_ns=time.monotonic_ns())))

    def _prefill_draft_successors(self, verify, token_budget):
        """Already-backed Carry rows likely to close after one normal Draft step."""
        if not getattr(self, "_joint_prefill_delivery", False):
            return ()
        remaining = token_budget - sum(
            len(self.ready[rid]["tokens"]) + 1 + self.target_rebuild_inputs(rid, self.ready[rid])
            for rid in verify)
        s = self.s
        capacity = s.max_num_running_reqs
        offers = []
        for rid, state in self.carry.items():
            if "prefill_cursor" in state or rid not in self.leases:
                continue
            previous = self._draft_deadline.last_commit.get(rid)
            if previous is None or previous[1] < 1:
                continue
            k = state["progress"] + 1
            req = s.requests[rid]
            end = req.num_tokens + k
            if (k > state["cap"] or k < min(state["cap"], previous[1])
                    or state["next_position"] >= len(self.leases[rid]) * self.block_size
                    or end > s.max_model_len - 1
                    or end > len(s.kv_cache_manager.get_block_ids(rid)[0]) * self.block_size):
                continue
            offers.append((end - req.num_computed_tokens, rid))
        missing = capacity - len(verify)
        backed = sorted(offers)[:missing]
        if len(backed) < missing or sum(work for work, _ in backed) > remaining:
            return ()
        return tuple(rid for _, rid in backed)

    def _validate_safe_kv_profile(self):
        from vllm.v1.kv_cache_interface import FullAttentionSpec
        scheduler = self.s
        manager = scheduler.kv_cache_manager
        groups = manager.kv_cache_config.kv_cache_groups
        if (not self.reserved_kv_enabled or not self.draft_wait_enabled
                or manager.enable_caching or scheduler.connector is not None
                or len(groups) != 1
                or not isinstance(groups[0].kv_cache_spec, FullAttentionSpec)
                or groups[0].kv_cache_spec.block_size != self.block_size
                or os.getenv('CDB_AV_REUSE_VALIDATE') == '1'
                or getattr(self.engine, 'async_scheduling', False)
                or scheduler.max_num_scheduled_tokens <
                   scheduler.max_num_running_reqs * (self.max_k + 1)):
            raise RuntimeError('Safe KV sequence requires synchronous single-pool '
                               'full-attention, progress reservation, Draft wait, '
                               'no prefix cache/connector/audit, and full Ready token capacity')

    def _target_claim_extra(self):
        # Exact READY Verify carries its own query without lookahead. Other
        # Target rows can use lookahead, but do not also verify a query.
        lookahead = self.s.num_lookahead_tokens
        if getattr(self, "_exact_reclaim_deficit", False):
            return max(self.max_k, lookahead)
        return self.max_k + lookahead

    def _safe_kv_claims(self, candidate=None):
        from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinatorNoPrefixCache
        from vllm.v1.core.kv_cache_manager import KVCacheManager

        manager = self.s.kv_cache_manager
        owners = None
        if (type(manager) is KVCacheManager
                and type(manager.coordinator) is KVCacheCoordinatorNoPrefixCache
                and len(manager.coordinator.single_type_managers) == 1):
            # Same live mapping as coordinator.get_blocks, without wrapping
            # every row in a KVCacheBlocks object just to count the pages.
            owners = manager.coordinator.single_type_managers[0].req_to_blocks
        requests = list(self.s.running)
        if candidate is not None and all(r is not candidate for r in requests):
            if any(r.request_id == candidate.request_id for r in requests):
                raise RuntimeError('KV candidate request identity mismatch')
            requests.append(candidate)
        claims = []
        target_extra = self._target_claim_extra()
        for request in requests:
            rid = request.request_id
            end = request.num_prompt_tokens + request.max_tokens
            if owners is None:
                target_blocks, = manager.get_blocks(rid).blocks
            else:
                target_blocks = owners.get(rid) or ()
            draft_blocks = self.leases.get(rid) or self.cached_leases.get(rid, ())
            claims.append(_page_counts_claim(
                rid, len(target_blocks), len(draft_blocks), end, target_extra,
                self.max_k, self.s.max_model_len, self.block_size))
        return claims

    def _prefer_natural_finisher(self, free, claims, order, margin):
        from vllm.v1.spec_decode.cdb_av_kv_progress import (
            complete_reservations_fit, progress_sequence,
        )

        if (len(order) < 2 or not self.s.waiting
                or complete_reservations_fit(*free, claims, margin=margin)):
            return order

        original = order[0]
        running = {request.request_id: request for request in self.s.running}
        by_id = {claim.request_id: claim for claim in claims}
        old = running[original]
        old_remaining = old.max_tokens - old.num_output_tokens
        continuing = self.ready.keys() | self.carry.keys()
        choices = []
        for rid in continuing & running.keys():
            request = running[rid]
            claim = by_id[rid]
            remaining = request.max_tokens - request.num_output_tokens
            if (request.status == RequestStatus.RUNNING
                    and 0 < remaining < old_remaining
                    and claim.target >= by_id[original].target):
                choices.append((remaining, -claim.target, rid))

        # This is the first proof for a new finisher. The selected request
        # must still admit a complete finish order at the current balances.
        for remaining, negative_target, rid in sorted(choices):
            alternative = progress_sequence(*free, claims, margin=margin, progress=rid)
            if alternative is not None:
                active = self._natural_finisher_choice == 'on'
                logger.info('[CDB_NATURAL_KV_FINISHER] %s', json.dumps(dict(
                    committed=active, previous_choice=original, choice=rid,
                    previous_remaining=old_remaining, remaining=remaining,
                    previous_target_pages=by_id[original].target,
                    target_pages=-negative_target, window=self.window,
                    at_ns=time.monotonic_ns())))
                return alternative if active else order
        return order

    def _safe_kv_order(self):
        from vllm.v1.spec_decode.cdb_av_kv_safety import safe_sequence
        if self.progress_kv_enabled:
            from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence
            claims = self._safe_kv_claims()
            free = (self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
                    self.draft_pool.get_num_free_blocks())
            margin = self._kv_progress_margin()
            progress = self._live_progress_id(claims)
            order = progress_sequence(*free, claims, margin=margin, progress=progress)
            if (order and progress is None
                    and getattr(self, '_natural_finisher_choice', 'off') != 'off'):
                order = self._prefer_natural_finisher(free, claims, order, margin)
            if order is not None:
                self._kv_progress_request_id = order[0] if order else None
        elif self.model_domains_enabled:
            from vllm.v1.spec_decode.cdb_av_kv_domain_safety import domain_safe_sequence
            order = domain_safe_sequence(
                self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
                self.draft_pool.get_num_free_blocks(), self._safe_kv_claims(),
                margin=self._kv_progress_margin())
        else:
            order = safe_sequence(self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
                                  self._safe_kv_claims(), margin=self._kv_progress_margin())
        if order is None:
            raise RuntimeError('Safe KV sequence invariant lost')
        return {rid: i for i, rid in enumerate(order)}

    def _prefill_cohort_fits(self, candidate, claims, target_free, draft_free):
        """Leave each resident room for equal progress to the next completion.

        This admission check counts the candidate's Draft prefix before its
        Target prefill starts. Actual growth still uses the full completion
        proof and the allocator in both domains.
        """
        from vllm.v1.spec_decode.cdb_av_kv_progress import complete_reservations_fit

        margin = self._kv_progress_margin()
        if complete_reservations_fit(target_free, draft_free, claims, margin=margin):
            return True

        members = (*self.s.running, candidate)
        remaining = [max(0, req.max_tokens - req.num_output_tokens)
                     for req in members]
        horizon = min((tokens for tokens in remaining if tokens), default=0)
        target_room = target_free - margin
        draft_room = draft_free - margin
        target_extra = self._target_claim_extra()
        for req, claim, tokens in zip(members, claims, remaining, strict=True):
            assert req.request_id == claim.request_id
            length = req.num_prompt_tokens + req.num_output_tokens + min(tokens, horizon)
            target_length = min(length + target_extra, self.s.max_model_len)
            draft_length = min(length + self.max_k, self.s.max_model_len)
            target_pages = (target_length + self.block_size - 1) // self.block_size
            draft_pages = (draft_length + self.block_size - 1) // self.block_size
            target_room -= max(0, target_pages - claim.target)
            draft_room -= max(0, draft_pages - claim.draft)
            if min(target_room, draft_room) < 0:
                return False
        return True

    def _observe_staged_prefill(self, request, claims, free, target, count):
        from vllm.v1.spec_decode.cdb_av_staged_prefill import (
            DraftHolding, cohort_room, draft_page_partition, project_first_draft,
        )

        if count != request.num_prompt_tokens:
            logger.info("[CDB_STAGED_PREFILL] %s", json.dumps(dict(
                event="partial_prefill", id=request.request_id,
                at_ns=time.monotonic_ns(), count=count)))
            return
        block = self.block_size
        context = self.s.max_model_len
        margin = self._kv_progress_margin()
        members = (*self.s.running, request)
        room, horizon = cohort_room(
            free, claims, members, block=block, context=context, k=self.max_k,
            lookahead=self._target_claim_extra() - self.max_k)
        assert min(room) < margin
        draft = (min(count + 1 + self.max_k, context) + block - 1) // block
        pin = self._live_progress_id(claims)
        holdings = []
        ready_pages = []
        for resident, claim in zip(self.s.running, claims[:-1], strict=True):
            rid = resident.request_id
            ready = self.ready.get(rid)
            if (ready is None or not claim.draft or rid == pin
                    or rid in self.inflight or rid in self.leases):
                continue
            blocks = self.cached_leases.get(rid)
            if not blocks or any(b.is_null or b.ref_cnt != 1 for b in blocks):
                continue
            candidates = len(ready["tokens"])
            confirmed = ready["context_tokens"]
            valid = confirmed + candidates - 1
            prefix, candidate, unused = draft_page_partition(claim.draft, valid, confirmed, block)
            ready_pages.append(dict(
                id=rid, prefix_pages=prefix, candidate_only_pages=candidate,
                unused_reserved_pages=unused, candidate_tokens=candidates))
            holdings.append(DraftHolding(
                rid, "ready", valid, resident.max_tokens - resident.num_output_tokens,
                candidates, confirmed))
        proof = project_first_draft(
            free, claims, request.request_id, target=target, draft=draft,
            margin=margin, progress=pin, holdings=holdings, block=block)
        logger.info("[CDB_STAGED_PREFILL] %s", json.dumps(dict(
            event="cohort_reject", id=request.request_id, at_ns=time.monotonic_ns(),
            wall_s=time.time(), prompt_tokens=count,
            window=self.window, free=free, target=target, first_draft=draft,
            cohort_room_before_margin=room, horizon=horizon, margin=margin,
            pin=pin, active_carry=len(self.carry), ready=len(self.ready),
            ready_pages=ready_pages,
            resident_holding_counts=dict(Counter(h.phase for h in holdings)), **proof)))

    def fund_target_prefill(self, request, count, scheduled_verify):
        """Find backing for the next actual Prefill allocation."""
        post_forward = getattr(self, "_post_forward_reclaim", False)
        if (not getattr(self, "_combined_prefill_reclaim", False)
                or (not post_forward and not scheduled_verify)
                or request.status != RequestStatus.WAITING
                or request.num_computed_tokens or request.num_output_tokens
                or request.has_encoder_inputs or request.lora_request is not None
                or count != request.num_prompt_tokens or count <= 0):
            return False
        if post_forward:
            return self._fund_prefill_after_target_commit(request, count, scheduled_verify)
        from dataclasses import replace

        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

        s, block = self.s, self.block_size
        manager = s.kv_cache_manager
        def page_count(end):
            return (min(s.max_model_len, end) + block - 1) // block

        free = manager.block_pool.get_num_free_blocks()
        prompt_pages = page_count(count)
        short = prompt_pages - free
        if short <= 0:
            return False
        terminal = {
            rid for rid in scheduled_verify
            if s.requests[rid].max_tokens - s.requests[rid].num_output_tokens == 1
        }
        if not terminal:
            return False
        claims = {c.request_id: c for c in self._safe_kv_claims(request)}
        pin = self._live_progress_id(claims.values())
        if pin is None:
            return False
        rejected = self.ready.keys() - scheduled_verify.keys() - {pin}
        draft_free = self.draft_pool.get_num_free_blocks()
        resulting_free = free + short - prompt_pages
        post_target_free = resulting_free + sum(claims[rid].target for rid in terminal)
        # The next Draft also waits for the Worker ACK for the ending leases.
        post_draft_free = draft_free + sum(claims[rid].draft for rid in terminal)
        claim = claims[request.request_id]
        first_draft = page_count(count + self.max_k)
        if first_draft > claim.max_draft:
            return False

        contenders = []
        for rid in sorted(rejected):
            if rid in self.leases or rid in self.inflight:
                continue
            donor = s.requests[rid]
            vc = claims[rid]
            keep = vc.target - short
            computed = donor.num_tokens - 1
            if (keep < 1 or donor.num_computed_tokens != computed or donor.num_output_placeholders
                    or donor.is_finished() or donor.has_encoder_inputs
                    or donor.lora_request is not None or donor.status != RequestStatus.RUNNING):
                continue
            rebuild = max(0, computed - keep * block)
            query_end = donor.num_tokens + len(self.ready[rid]["tokens"])
            if (query_end > s.max_model_len - 1
                    or query_end - min(computed, keep * block) > s.max_num_scheduled_tokens):
                continue
            owned, = manager.coordinator.get_blocks(rid)
            if (len(owned) != vc.target or any(b.is_null or b.ref_cnt != 1 for b in owned[-short:])):
                continue

            after = {r: c for r, c in claims.items() if r not in terminal}
            after[request.request_id] = replace(claim, target=prompt_pages, draft=first_draft)
            # Prove the donor can obtain the whole next query without taking
            # any other request's pages. No lookahead-only growth is needed.
            restore = max(keep, page_count(query_end))
            if restore > vc.max_target:
                continue
            after[rid] = replace(vc, target=restore)
            available = post_target_free - (restore - keep), post_draft_free - first_draft
            if min(available) < 0 or progress_sequence(
                    *available, after.values(), margin=self._kv_progress_margin(),
                    progress=pin if pin not in terminal else None) is None:
                continue
            contenders.append((rebuild, rid, keep, computed, owned))
        if not contenders:
            return False
        rebuild, rid, keep, computed, owned = min(contenders, key=lambda row: row[:2])
        if not self._release_target_suffix(rid, keep, owned):
            return False
        s.requests[rid].num_computed_tokens = min(computed, keep * block)
        self.ready[rid]["target_rebuild"] = rebuild
        logger.info("[CDB_TARGET_PREFILL_RECLAIM] %s", json.dumps(dict(
            head=request.request_id, donor=rid, pages=short, rebuild=rebuild,
            ending_verify=sorted(terminal), free_before=free, at_ns=time.monotonic_ns())))
        return True

    def _fund_prefill_after_target_commit(self, request, count, scheduled_verify):
        """Decide on acknowledged capacity after the previous Target forward."""
        from dataclasses import replace

        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

        committed = getattr(self, "_target_forward_settled_ns", None)
        if committed is None:
            return False
        s, block = self.s, self.block_size
        manager = s.kv_cache_manager
        target_free = manager.block_pool.get_num_free_blocks()
        draft_free = self.draft_pool.get_num_free_blocks()
        exact = getattr(self, "_exact_reclaim_deficit", False)
        if exact and count != request.num_prompt_tokens:
            return False
        if (getattr(self, "_settled_verify_admission", False)
                and not self._can_supply_another_first_draft(request, draft_free)):
            return False
        first_pages = (count + block - 1) // block
        draft_pages = (count + block) // block
        short = first_pages - target_free
        if short <= 0 or draft_pages > draft_free:
            return False
        if exact:
            ending = [s.requests[rid] for rid in scheduled_verify
                      if rid in s.requests and s.requests[rid].max_tokens - s.requests[rid].num_output_tokens == 1]
            if sum(len(manager.get_block_ids(req.request_id)[0]) for req in ending) >= short:
                return False
        rid = request.request_id
        claims = {c.request_id: c for c in self._safe_kv_claims(request)}
        head = claims[rid]
        if first_pages > head.max_target or draft_pages > head.max_draft:
            return False
        pin = self._live_progress_id(claims.values())
        if pin is None:
            return False
        claims[rid] = replace(head, target=first_pages, draft=draft_pages)
        available_draft = draft_free - draft_pages
        offers = []
        joint = getattr(self, "_joint_reclaim_batch", False) or exact
        for donor_id in sorted(self.ready.keys() - scheduled_verify.keys() - {pin}):
            if donor_id in self.leases or donor_id in self.inflight:
                continue
            donor, claim = s.requests[donor_id], claims[donor_id]
            computed = donor.num_tokens - 1
            if (donor.status != RequestStatus.RUNNING or donor.is_finished()
                    or donor.num_computed_tokens != computed or donor.num_output_placeholders
                    or donor.has_encoder_inputs or donor.lora_request is not None):
                continue
            query_end = donor.num_tokens + len(self.ready[donor_id]["tokens"])
            if query_end > s.max_model_len - 1:
                continue
            owned, = manager.coordinator.get_blocks(donor_id)
            if len(owned) != claim.target:
                continue
            reclaimable = 0
            for page in reversed(owned[1:]):
                if page.is_null or page.ref_cnt != 1:
                    break
                reclaimable += 1
            min_kept = max(1, (query_end - s.max_num_scheduled_tokens + block - 1) // block)
            upper = min(reclaimable, claim.target - min_kept)
            if upper <= 0 or (not joint and upper < short):
                continue
            if joint:
                offers.append((donor_id, computed, owned, upper))
                continue

            def fits(take):
                revised = dict(claims)
                revised[donor_id] = replace(claim, target=claim.target - take)
                return progress_sequence(
                    target_free + take - first_pages, available_draft,
                    revised.values(), margin=self._kv_progress_margin(),
                    progress=pin) is not None

            if not fits(upper):
                continue
            lower = short
            while lower < upper:
                middle = (lower + upper) // 2
                if fits(middle):
                    upper = middle
                else:
                    lower = middle + 1
            keep = claim.target - lower
            rebuild = max(0, computed - keep * block)
            offers.append((rebuild, lower, donor_id, keep, computed, owned))
        if joint:
            return self._fund_prefill_from_ready_tails(
                rid, offers, claims, pin, target_free, available_draft, first_pages, committed)
        for rebuild, take, donor, keep, computed, owned in sorted(offers, key=lambda o: o[:3]):
            if not self._release_target_suffix(donor, keep, owned):
                continue
            s.requests[donor].num_computed_tokens = min(computed, keep * block)
            self.ready[donor]["target_rebuild"] = rebuild
            logger.info("[CDB_TARGET_PREFILL_RECLAIM] %s", json.dumps(dict(
                head=rid, donor=donor, pages=take, materialized_inputs=rebuild,
                rebuild=rebuild, physical_deficit=short, free_before=target_free,
                prior_forward_settled_at_ns=committed, ending_verify=[], at_ns=time.monotonic_ns())))
            return True
        return False

    def _fund_prefill_from_ready_tails(self, head, offers, claims, pin, target_free,
                                      available_draft, first_pages, committed):
        """Try the cheapest growing set of owned tails at the settled balances."""
        from dataclasses import replace
        from heapq import heappop, heappush

        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

        block = self.block_size
        short = first_pages - target_free
        margin = self._kv_progress_margin()
        holding = {rid: (computed, owned, limit) for rid, computed, owned, limit in offers}
        if getattr(self, "_exact_reclaim_deficit", False):
            taken = self._price_exact_target_reclaim(short, holding, claims, pin, available_draft)
            if not taken:
                return False
            return self._transfer_target_prefill_pages(head, taken, holding, short, target_free, committed)
        taken = {}
        heap = []
        now = time.monotonic()
        for rid, (computed, owned, _) in holding.items():
            marginal = max(0, computed - (len(owned) - 1) * block)
            urgency = 0.
            if (getattr(self, "_joint_prefill_delivery", False)
                    or getattr(self, "_prefill_draft_handoff", False)):
                age = self._draft_deadline.delivery_age(rid, now)
                if age is not None:
                    overdue = max(0., age / self._joint_prefill_tpot - 1.)
                    urgency = min(block, overdue * self._draft_deadline.last_delivery[rid][1])
            heappush(heap, (marginal + urgency, rid))
        for total in range(1, sum(limit for _, _, limit in holding.values()) + 1):
            _, rid = heappop(heap)
            n = taken[rid] = taken.get(rid, 0) + 1
            computed, owned, limit = holding[rid]
            if n < limit:
                boundary = (len(owned) - n) * block
                marginal = max(0, computed - boundary + block) - max(0, computed - boundary)
                heappush(heap, (marginal, rid))
            if total < short + margin:
                continue
            revised = {k: replace(c, target=c.target-taken[k]) if k in taken else c
                       for k, c in claims.items()}
            if progress_sequence(target_free + total - first_pages, available_draft,
                                 revised.values(), margin=margin, progress=pin) is not None:
                break
        else:
            return False

        return self._transfer_target_prefill_pages(head, taken, holding, short, target_free, committed)

    def _price_exact_target_reclaim(self, deficit, holding, claims, pin, draft_free):
        from dataclasses import replace
        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence
        from vllm.v1.spec_decode.cdb_av_staged_prefill import ReadySuffix, choose_ready_suffixes

        block = self.block_size
        now = time.monotonic()
        offers = [
            ReadySuffix(rid, len(owned), limit, computed, self._ready_reclaim_urgency(rid, now))
            for rid, (computed, owned, limit) in holding.items()
        ]

        def usable(taken):
            if len(taken) > self.s.max_num_running_reqs:
                return False
            revised = dict(claims)
            inputs = (self.s.max_num_running_reqs - len(taken)) * (self.max_k + 1)
            for rid, count in taken.items():
                computed, owned, _ = holding[rid]
                keep = len(owned) - count
                inputs += computed + len(self.ready[rid]["tokens"]) + 1 - min(computed, keep * block)
                revised[rid] = replace(revised[rid], target=keep)
            return (inputs <= self.s.max_num_scheduled_tokens
                    and progress_sequence(0, draft_free, revised.values(),
                                          margin=0, progress=pin) is not None)

        return choose_ready_suffixes(offers, deficit, block, usable)

    def _transfer_target_prefill_pages(self, head, taken, holding, short, target_free, committed):
        block = self.block_size
        released = 0
        for rid, take in taken.items():
            computed, owned, _ = holding[rid]
            keep = len(owned) - take
            if not self._release_target_suffix(rid, keep, owned):
                # Successful earlier acknowledgements remain valid ownership
                # changes. No Prefill is promised on an incomplete transfer.
                return False
            rebuild = max(0, computed - keep * block)
            self.s.requests[rid].num_computed_tokens = computed - rebuild
            self.ready[rid]["target_rebuild"] = rebuild
            released += take
            logger.info("[CDB_TARGET_PREFILL_RECLAIM] %s", json.dumps(dict(
                head=head, donor=rid, pages=take, rebuild=rebuild, physical_deficit=short,
                free_before=target_free, prior_forward_settled_at_ns=committed,
                ending_verify=[], at_ns=time.monotonic_ns())))
        return released == sum(taken.values())

    def _release_target_suffix(self, rid, keep, owned):
        manager = self.s.kv_cache_manager
        self._prefill_trim_serial = getattr(self, "_prefill_trim_serial", 0) + 1
        ids = [b.block_id for b in owned]
        payload = dict(serial=self._prefill_trim_serial, request=rid, pages=ids, keep=keep)
        try:
            ack = self.rpc("trim_target_suffix_for_prefill", payload)
        except (TimeoutError, ConnectionError):
            ack = self.rpc("trim_target_suffix_for_prefill", payload)
        if ack == {"declined": True, "serial": self._prefill_trim_serial}:
            return False
        if ack != dict(serial=self._prefill_trim_serial, request=rid, released=ids[keep:]):
            raise RuntimeError("Target Prefill suffix acknowledgement mismatch")
        authoritative, = manager.coordinator.get_blocks(rid)
        if (authoritative is not owned or [b.block_id for b in owned] != ids
                or any(b.ref_cnt != 1 or b.is_null for b in owned[keep:])):
            raise RuntimeError("Target Prefill suffix ownership changed")
        tail = owned[keep:]
        manager.block_pool.free_blocks(tail)
        del owned[keep:]
        return True

    def reclaim_unwritten_after_verify(self, receiver, count, scheduled):
        """Retry only after dropping previously rejected or unused Target slots."""
        from dataclasses import replace

        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth

        manager, block = self.s.kv_cache_manager, self.block_size
        free = manager.block_pool.get_num_free_blocks(), self.draft_pool.get_num_free_blocks()
        claims = {c.request_id: c for c in self._safe_kv_claims()}
        rid = receiver.request_id
        needed = (receiver.num_computed_tokens + count + block - 1) // block
        growth = max(0, needed - claims[rid].target)
        if not growth:
            return False
        margin = self._kv_progress_margin()
        # A failed long-term proof is not a physical shortage.
        missing = growth - free[0]
        if missing <= 0:
            return False
        pin = self._live_progress_id(claims.values())
        committed = getattr(self, "_target_committed_slots", {})
        for request in self.s.running:
            donor = request.request_id
            if donor == rid or donor in scheduled or donor not in committed or request.is_finished():
                continue
            valid = request.num_computed_tokens
            claim = claims[donor]
            keep = claim.target - missing
            if keep <= 0 or valid > keep * block:
                continue
            owned, = manager.coordinator.get_blocks(donor)
            if (len(owned) != claim.target or any(b.is_null or b.ref_cnt != 1 for b in owned[keep:])):
                continue
            revised = dict(claims)
            revised[donor] = replace(claim, target=keep)
            if progress_after_growth(free[0]+missing, free[1], revised.values(), rid,
                    target=growth, margin=margin, progress=pin) is None:
                continue
            if not self._release_target_suffix(donor, keep, owned):
                continue
            logger.info("[CDB_TARGET_UNWRITTEN_RELEASE] %s", json.dumps(dict(
                donor=donor, receiver=rid, returned=missing, valid=valid,
                prior_rejected=committed[donor], growth=growth, free_before=free[0],
                at_ns=time.monotonic_ns())))
            return True
        return False

    def target_rebuild_inputs(self, rid, record):
        return record.get("target_rebuild", 0) + getattr(self, "_verify_cache_debt", {}).get(rid, 0)

    def reserve_target_ready(self, request, count, scheduled, scheduled_verify):
        """An offered row is committed only after its complete query has pages."""
        rid = request.request_id
        manager = self.s.kv_cache_manager
        held = len(manager.get_block_ids(rid)[0])
        needed = (request.num_computed_tokens + count + self.block_size - 1) // self.block_size
        settle = getattr(self, "_settled_verify_admission", False)
        rebuild = self.target_rebuild_inputs(rid, self.ready.get(rid, {})) if settle else 0
        keep = self._verified_rebuild_floor(request, held, rebuild)
        temporary = settle and bool(scheduled_verify) and needed > held and self._verify_growth_can_settle(
            request, count, held, keep, manager.block_pool.get_num_free_blocks())
        if temporary and keep > held:
            temporary = self.target_allocation_fits_kv(request, rebuild, lookahead=0)
        if not (
            temporary
            or needed <= held
            or self.target_allocation_fits_kv(request, count, lookahead=0)
            or self.reclaim_unwritten_after_verify(request, count, scheduled)
            or (not settle and self.admit_temporary_verify_page(request, count, scheduled_verify))
        ):
            if rid not in self._target_page_wait:
                at = self._target_page_wait[rid] = time.monotonic_ns()
                logger.info("[CDB_TARGET_READY_PAGE_WAIT] %s", json.dumps(dict(
                    id=rid, held=held, needed=needed, query=count,
                    free=manager.block_pool.get_num_free_blocks(), at_ns=at)))
            return None
        blocks = manager.allocate_slots(request, count, num_lookahead_tokens=0)
        if blocks is None:
            raise RuntimeError("Target READY promise lost before a completed reservation")
        if temporary:
            self._verify_temporary[rid] = keep
        waited_at = self._target_page_wait.pop(rid, None)
        if waited_at is not None:
            reserved_at = time.monotonic_ns()
            ticket = getattr(self, "_target_release_ticket", None)
            released_at = ticket[1] if ticket and rid == ticket[0] else None
            if released_at is not None and waited_at <= released_at <= reserved_at:
                self._target_release_allocation = rid, released_at, reserved_at
            logger.info("[CDB_TARGET_WAIT_GRANTED] %s", json.dumps(dict(
                id=rid, waited_at_ns=waited_at, reserved_at_ns=reserved_at,
                held=held, needed=needed, temporary=rid in self._verify_temporary)))
        return blocks

    def _verified_rebuild_floor(self, request, held, rebuild):
        rebuilt = (request.num_computed_tokens + rebuild + self.block_size - 1) // self.block_size
        return max(held, rebuilt) if rebuild else held

    def _verify_growth_can_settle(self, request, count, held, keep, free):
        """Only newly computed positions beyond the retained prefix may be deferred."""
        end = request.num_computed_tokens + count
        growth = (end + self.block_size - 1) // self.block_size - held
        if growth > free or request.num_computed_tokens > held * self.block_size:
            return False
        return end - keep * self.block_size + self.max_k + 1 <= self.s.max_num_scheduled_tokens

    def note_target_pages_available(self, free_before):
        self._target_forward_settled_ns = time.monotonic_ns()
        if meter := getattr(self, "_cycle_service", None):
            meter.settle(self._target_forward_settled_ns)
        free_after = self.s.kv_cache_manager.block_pool.get_num_free_blocks()
        # A new finisher or a shorter remaining claim can make an existing
        # page usable without increasing the free count. Retry after settlement
        # and attribute a release only to this Forward's actual net increase.
        self._target_release_at = (self._target_forward_settled_ns
                                   if free_after > free_before and self._target_page_wait else None)
        self._target_retry_at = self._target_forward_settled_ns if self._target_page_wait else None
        sample = self.__dict__.pop("_target_batch_observation", None)
        if sample is not None:
            settled = sample.settle(self._target_batch_cost, self._target_forward_settled_ns/1e9)
            if settled is not None and sample.prefill:
                logger.info("[CDB_SETTLED_TARGET_MIX] %s", json.dumps(settled))
            if settled is not None and getattr(self, "_two_target_order_pricing", False):
                self._settle_target_order_quotes(sample, settled["committed"])

    def _settle_target_order_quotes(self, sample, committed):
        pending = self._target_orders_pending
        for head, quote in tuple(pending.items()):
            other = head if quote["verify_first"] else quote["extra"]
            rows = sample.prefill if quote["verify_first"] else sample.verify
            quote["observed_forwards"] += 1
            quote["observed_output"] += committed
            if other not in rows or not sample.received.get(other):
                continue
            logger.info("[CDB_TARGET_ORDER_SETTLED] %s", json.dumps(quote | dict(
                closure_ms=(self._target_forward_settled_ns-quote["at_ns"])/1e6,
                closing_verify=sample.verify, closing_prefill=sample.prefill)))
            del pending[head]

    def has_confirmed_draft_context(self, req):
        if super().has_confirmed_draft_context(req):
            return True
        debt = getattr(self, "_verify_cache_debt", {}).get(req.request_id)
        return bool(debt and req.num_computed_tokens == req.num_tokens - 1 - debt)

    def admit_temporary_verify_page(self, request, count, scheduled_verify):
        """Use a physically free Target page without promising durable growth."""
        rid = request.request_id
        if (not self._target_verify_deferred_cache or self._verify_temporary
                or not scheduled_verify or rid not in self.ready
                or request.num_output_placeholders):
            return False
        incumbent = None
        if getattr(self, "_joint_reclaim_batch", False):
            capacity = self.s.max_num_running_reqs
            if (getattr(self, "_online_mix_waiting_prefill", False)
                    and len(scheduled_verify) + 1 == capacity
                    and self.online_prefill_fits(
                        scheduled_verify, set(self.leases) | set(self.inflight) | set(self.draft_wait),
                        self.s.max_num_scheduled_tokens, replacing_verify=True)):
                incumbent = self._prefill_incumbent((rid,))
                if incumbent is None:
                    return False
            missing_rows = capacity - len(scheduled_verify) - 1
            if (missing_rows > 0 and self._draft_successor_rows() >= missing_rows
                    and time.monotonic() - self.ready[rid]["ready_at"] < self._online_ready_wait):
                return False
        manager, block = self.s.kv_cache_manager, self.block_size
        claims = self._safe_kv_claims()
        current = next(c for c in claims if c.request_id == rid)
        free = manager.block_pool.get_num_free_blocks()
        pin = self._live_progress_id(claims)
        needed = (request.num_computed_tokens + count + block - 1) // block
        max_rebuild = request.num_computed_tokens + count - current.target * block
        growth = needed - current.target
        if (rid == pin or not 0 < growth <= free
                or current.target == 0 or request.num_computed_tokens > current.target * block
                or needed > current.max_target
                or max_rebuild + self.max_k + 1 > self.s.max_num_scheduled_tokens):
            return False
        debt = self._verify_cache_debt.get(rid, 0)
        retry = growth > 1 or debt > 0
        if retry:
            # Only join a proven forward after a real wait. The pending
            # prefix and all candidates must fit in this single query.
            waited = getattr(self, "_target_page_wait", {}).get(rid)
            if (not getattr(self, "_exact_reclaim_deficit", False)
                    or not getattr(self, "_coordinate_verify_recovery", False)
                    or not getattr(self, "_mixed_prefill_budgets", None)
                    or waited is None or pin not in scheduled_verify
                    or request.num_computed_tokens + debt != request.num_tokens - 1
                    or count != debt + 1 + len(self.ready[rid]["tokens"])):
                return False
            # Even if no page survives, the next recovery plus a full
            # candidate set must fit this row's share of a full batch.
            if ((max_rebuild + self.max_k + 1) * self.s.max_num_running_reqs
                    > self.s.max_num_scheduled_tokens):
                return False
            cost = self._first_token_service(max_rebuild, len(scheduled_verify))
            if not cost or (time.monotonic_ns() - waited) * 1e-9 < cost:
                return False
        # Prove the original allocation can still progress after returning
        # every temporary page. Do not credit predicted peer releases.
        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

        if progress_sequence(free, self.draft_pool.get_num_free_blocks(), claims,
                             margin=self._kv_progress_margin(), progress=pin) is None:
            return False
        self._verify_temporary[rid] = current.target
        if retry:
            self._verify_retry = rid, needed, free, debt, waited, cost
        if incumbent is not None:
            self._defer_prefill_for(incumbent, "temporary_verify")
        return True

    def _keep_deferred_verify_using_rejections(self, receiver, verify_ids, claims, free, pin):
        """Retire a rejected tail before choosing to defer valid Target inputs."""
        from dataclasses import replace

        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

        s, block = self.s, self.block_size
        manager = s.kv_cache_manager
        claims_by_id = {c.request_id: c for c in claims}
        candidates = []
        for rid in verify_ids:
            rejected = self._target_committed_slots.get(rid, 0)
            if rid == receiver or not rejected or rid not in claims_by_id:
                continue
            request = s.requests[rid]
            valid = request.num_computed_tokens
            keep = (valid + block - 1) // block
            # The rejection itself must have made an entire physical page
            # dispensable. Optional lookahead alone is accounted for elsewhere.
            claim = claims_by_id[rid]
            if keep < 1 or keep >= claim.target or valid + rejected <= keep * block:
                continue
            owned, = manager.coordinator.get_blocks(rid)
            tail = owned[-1]
            if len(owned) != claim.target or tail.ref_cnt != 1 or tail.is_null:
                continue
            projected = dict(claims_by_id)
            projected[rid] = replace(claim, target=claim.target - 1)
            if progress_sequence(free[0] + 1, free[1], projected.values(),
                                 margin=self._kv_progress_margin(), progress=pin) is not None:
                remaining_room = (claim.target - 1) * block - valid
                candidates.append((-remaining_room, rid, owned))
        for _, rid, owned in sorted(candidates, key=lambda row: row[:2]):
            if self._release_target_suffix(rid, len(owned) - 1, owned):
                return rid
        return None

    def _prefer_settled_verify_finisher(self, receiver, verify_ids, free, claims, pin):
        """Keep accepted writes when the borrower can complete a stalled cohort sooner."""
        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

        rid = receiver.request_id
        if pin is None or rid == pin or rid not in verify_ids:
            return False
        waiting = self._target_page_wait.keys() | self._verify_cache_debt.keys()
        stalled = pin in verify_ids and bool(self.ready.keys() & (waiting - {rid}))
        if not stalled:
            # A deferred peer may be waiting for Draft and not READY yet.
            # Compare retaining this accepted page against returning it to
            # the pool. Switch only if both domains gain usable headroom.
            by_id = {claim.request_id: claim for claim in claims}
            old, new = by_id[pin], by_id[rid]
            target_gain = (old.max_target - old.target) - (new.max_target - new.target) - 1
            draft_gain = (old.max_draft - old.draft) - (new.max_draft - new.draft)
            if min(target_gain, draft_gain) <= 0:
                return False
        incumbent = self.s.requests[pin]
        remaining = receiver.max_tokens - receiver.num_output_tokens
        incumbent_remaining = incumbent.max_tokens - incumbent.num_output_tokens
        if remaining <= 0 or remaining + self.block_size > incumbent_remaining:
            return False
        if progress_sequence(*free, claims, margin=0, progress=rid) is None:
            return False
        self._kv_progress_request_id = rid
        if not stalled:
            logger.info("[CDB_SETTLED_KV_HEADROOM] %s", json.dumps(dict(
                id=rid, previous=pin, remaining=remaining, previous_remaining=incumbent_remaining,
                target_gain=target_gain, draft_gain=draft_gain, free=free,
                at_ns=time.monotonic_ns())))
        return True

    def settle_temporary_verify_page(self, verify_ids=()):
        """Settle after rejection and all normal Target finish releases."""
        if getattr(self, "_settled_verify_admission", False):
            self._settle_verify_batch_cache(verify_ids)
            return
        if not self._verify_temporary:
            return
        if getattr(self, "_exact_reclaim_deficit", False):
            self._release_finished_draft_for_verify(verify_ids)
        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

        rid, prior_pages = next(iter(self._verify_temporary.items()))
        s = self.s
        request = s.requests.get(rid)
        stopped = request is None or request.is_finished()
        retry = self.__dict__.pop("_verify_retry", None)
        if retry is not None:
            owner, needed, initial_free, previous_debt, waited, cost = retry
            if owner != rid or rid not in verify_ids:
                raise RuntimeError("Temporary Verify retry missing from its committed batch")
            if not stopped:
                owned, = s.kv_cache_manager.coordinator.get_blocks(rid)
                if len(owned) != needed or rid in self._verify_cache_debt:
                    raise RuntimeError("Temporary Verify retry did not consume its prefix")
            # Reuse the post-ACK multi-page settlement. Only this row's
            # newly allocated suffix may be returned as deferred writes.
            self._settle_verify_batch_cache((rid,))
            logger.info("[CDB_TARGET_VERIFY_RETRY] %s", json.dumps(dict(
                id=rid, temporary_pages=needed - prior_pages, finished=stopped,
                prior_debt=previous_debt, free_before=initial_free, waited_at_ns=waited, cost_s=cost,
                deferred_inputs=self._verify_cache_debt.get(rid, 0))))
            return
        valid = 0 if stopped else request.num_computed_tokens
        manager = s.kv_cache_manager
        returned, debt = int(stopped), 0
        rejected_donor = None
        previous_progress = None
        if not stopped:
            owned, = manager.coordinator.get_blocks(rid)
            if len(owned) != prior_pages + 1:
                raise RuntimeError("Temporary Target Verify page allocation changed")
            if request.num_tokens - 1 != valid:
                raise RuntimeError("Temporary Target Verify did not commit uniquely")
            retain = prior_pages * self.block_size
            # Rejection can make the new page entirely unused. In that case
            # release it before testing the durable balance and record no debt.
            claims = self._safe_kv_claims()
            free = manager.block_pool.get_num_free_blocks(), self.draft_pool.get_num_free_blocks()
            pin = self._live_progress_id(claims)
            keep = valid > retain and progress_sequence(
                *free, claims, margin=self._kv_progress_margin(), progress=pin) is not None
            if valid > retain and not keep and getattr(self, "_coordinate_verify_recovery", False):
                rejected_donor = self._keep_deferred_verify_using_rejections(
                    rid, verify_ids, claims, free, pin)
                keep = rejected_donor is not None
            if (valid > retain and not keep and getattr(self, "_exact_reclaim_deficit", False)
                    and self._prefer_settled_verify_finisher(request, verify_ids, free, claims, pin)):
                keep = True
                previous_progress = pin
            if not keep:
                if not self._release_target_suffix(rid, prior_pages, owned):
                    raise RuntimeError("Temporary Target Verify release lacked Worker ACK")
                returned = 1
                debt = max(0, valid - retain)
                if debt:
                    self._verify_cache_debt[rid] = debt
                    request.num_computed_tokens = retain
        del self._verify_temporary[rid]
        logger.info("[CDB_TARGET_VERIFY_DEFERRED_CACHE] %s", json.dumps(dict(
            id=rid, temporary_pages=1, finished=stopped, valid=valid,
            rejected=self._target_committed_slots.get(rid), returned_pages=returned,
            rejected_donor=rejected_donor, previous_progress=previous_progress,
            deferred_inputs=debt, free_after=manager.block_pool.get_num_free_blocks(),
            at_ns=time.monotonic_ns())))

    def _settle_verify_batch_cache(self, verify_ids):
        """Keep the current forward's writes whenever the settled pools can carry them."""
        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

        manager = self.s.kv_cache_manager
        provisional = self._verify_temporary
        requests = {
            rid: self.s.requests.get(rid) for rid in dict.fromkeys((*verify_ids, *provisional))
        }
        self._release_finished_draft_for_verify(requests)
        live = {}
        for rid, request in requests.items():
            if request is None or request.is_finished():
                continue
            if rid not in provisional and not self._target_committed_slots.get(rid):
                continue
            owned, = manager.coordinator.get_blocks(rid)
            valid = request.num_computed_tokens
            if valid != request.num_tokens - 1:
                raise RuntimeError("Target Verify did not settle uniquely")
            required = (valid + self.block_size - 1) // self.block_size
            if not 0 < required <= len(owned):
                raise RuntimeError("Invalid Target Verify ownership at settlement")
            released = len(owned) - required
            if released and not self._release_target_suffix(rid, required, owned):
                raise RuntimeError("Rejected Target tail release lacked Worker ACK")
            if rid in provisional:
                live[rid] = request, owned, released

        def can_keep():
            claims = self._safe_kv_claims()
            return progress_sequence(
                manager.block_pool.get_num_free_blocks(), self.draft_pool.get_num_free_blocks(),
                claims, margin=0, progress=self._live_progress_id(claims)) is not None

        returned = {}
        if live:
            pin = self._live_progress_id(self._safe_kv_claims())
            # Every candidate page here was allocated for this Verify. Return
            # the cheapest suffix page, protecting the existing finisher first.
            while not can_keep():
                offers = [
                    (rid == pin, request.num_computed_tokens - (len(owned) - 1) * self.block_size, rid)
                    for rid, (request, owned, _) in live.items() if len(owned) > provisional[rid]
                ]
                if not offers:
                    raise RuntimeError("Returning provisional Verify pages did not restore progress")
                _, debt, rid = min(offers)
                request, owned, _ = live[rid]
                if not self._release_target_suffix(rid, len(owned) - 1, owned):
                    raise RuntimeError("Provisional Target Verify release lacked Worker ACK")
                request.num_computed_tokens -= debt
                returned[rid] = returned.get(rid, 0) + 1
                self._verify_cache_debt[rid] = self._verify_cache_debt.get(rid, 0) + debt

        for rid, (request, _, rejected_pages) in live.items():
            logger.info("[CDB_TARGET_VERIFY_DEFERRED_CACHE] %s", json.dumps(dict(
                id=rid, rejected_pages=rejected_pages, returned_pages=returned.get(rid, 0),
                deferred_inputs=self._verify_cache_debt.get(rid, 0),
                retained_valid=request.num_computed_tokens,
                free_after=manager.block_pool.get_num_free_blocks())))
        provisional.clear()

    def _release_finished_draft_for_verify(self, verify_ids):
        cached = getattr(self, "cached_leases", {})
        finished = [
            rid for rid in verify_ids if rid in cached
            and ((request := self.s.requests.get(rid)) is None or request.is_finished())
        ]
        if finished:
            self.discard_cached(finished, "target_finished_before_verify_settlement")

    def target_allocation_fits_kv(self, request, num_new_tokens, *,
                                 computed=None, lookahead=None,
                                 require_complete_reservation=False):
        from vllm.v1.spec_decode.cdb_av_kv_safety import sequence_after_growth
        waiting_admission = computed is not None
        if computed is None:
            computed = request.num_computed_tokens
        if lookahead is None:
            lookahead = self.s.num_lookahead_tokens
        tokens = min(computed+num_new_tokens+lookahead, self.s.max_model_len)
        pages = (tokens+self.block_size-1)//self.block_size
        claims = self._safe_kv_claims(request)
        claim = next(c for c in claims if c.request_id == request.request_id)
        if getattr(self, "_exact_reclaim_deficit", False) and pages > claim.max_target:
            return False
        if self.progress_kv_enabled:
            from vllm.v1.spec_decode.cdb_av_kv_progress import (
                complete_reservations_fit, progress_after_growth,
            )
            target_free = self.s.kv_cache_manager.block_pool.get_num_free_blocks()
            draft_free = self.draft_pool.get_num_free_blocks()
            margin = self._kv_progress_margin()
            settled = getattr(self, "_settled_verify_admission", False)
            if (settled and waiting_admission and not request.num_output_tokens
                    and not self._can_supply_another_first_draft(request, draft_free)):
                return False
            # A speculative replacement of Ready work must leave every
            # resident and the new Prefill fully reserved in both domains.
            if require_complete_reservation and not settled:
                if not complete_reservations_fit(target_free, draft_free, claims, margin=margin):
                    return False
            elif (not settled and waiting_admission and self.s.running
                    and getattr(self, '_preserve_prefill_kv_headroom', False)
                    and not request.num_output_tokens
                    and all(req is not request for req in self.s.running)
                    and not self._prefill_cohort_fits(request, claims, target_free, draft_free)):
                if getattr(self, "_staged_prefill_shadow", False):
                    self._observe_staged_prefill(
                        request, claims, (target_free, draft_free),
                        max(0, pages - claim.target), num_new_tokens)
                return False
            order = progress_after_growth(
                target_free, draft_free, claims, request.request_id,
                target=max(0, pages-claim.target), margin=margin,
                progress=self._live_progress_id(claims))
        elif self.model_domains_enabled:
            from vllm.v1.spec_decode.cdb_av_kv_domain_safety import domain_sequence_after_growth
            order = domain_sequence_after_growth(
                self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
                self.draft_pool.get_num_free_blocks(), claims, request.request_id,
                target=max(0, pages-claim.target),
                margin=self._kv_progress_margin())
        else:
            order = sequence_after_growth(
                self.s.kv_cache_manager.block_pool.get_num_free_blocks(), claims,
                request.request_id, target=max(0, pages-claim.target),
                margin=self._kv_progress_margin())
        if order is None and not self.s.running:
            raise RuntimeError('Safe KV reservation cannot fit one request')
        return order is not None

    def draft_allocation_fits_kv(self, request, extra):
        from vllm.v1.spec_decode.cdb_av_kv_safety import sequence_after_growth
        if self.progress_kv_enabled:
            from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth
            claims = self._safe_kv_claims()
            return progress_after_growth(
                self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
                self.draft_pool.get_num_free_blocks(), claims, request.request_id,
                draft=extra, margin=self._kv_progress_margin(),
                progress=self._live_progress_id(claims)) is not None
        if self.model_domains_enabled:
            from vllm.v1.spec_decode.cdb_av_kv_domain_safety import domain_sequence_after_growth
            return domain_sequence_after_growth(
                self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
                self.draft_pool.get_num_free_blocks(), self._safe_kv_claims(),
                request.request_id, draft=extra,
                margin=self._kv_progress_margin()) is not None
        return sequence_after_growth(
            self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
            self._safe_kv_claims(), request.request_id, draft=extra,
            margin=self._kv_progress_margin()) is not None

    def begin_target_schedule(self, token_budget=None):
        if meter := getattr(self, "_cycle_service", None):
            meter.scheduled = time.monotonic_ns()
        if self.safe_kv_enabled:
            # The resource proof must have a scheduling opportunity. Preserve
            # original request order among feasible finishers; blocked requests
            # cannot occupy every Ready slot ahead of the progress request.
            order = self._safe_kv_order()
            self.s.running.sort(key=lambda request: order[request.request_id])
        return super().begin_target_schedule(token_budget)

    def _deferred_turns(self):
        """Earliest confirmed displacement first, only until the peer is verified."""
        return {pair[2]: i for i, pair in enumerate(
            p for p in self._verify_order if p[3] is not None and p[4] is None
            and p[2] in self._mixed_prefill_awaiting_verify)}

    def draft_plan_requests(self):
        requests = super().draft_plan_requests()
        self.__dict__.pop("_draft_turn_offer", None)
        if self.safe_kv_enabled:
            order = self._safe_kv_order()
            first = self.__dict__.pop("_prefill_draft_priority", None)
            pin = getattr(self, "_kv_progress_request_id", None)
            if first is None:
                requests.sort(key=lambda request: order[request.request_id])
            else:
                requests.sort(key=lambda request: (
                    request.request_id != pin, request.request_id != first,
                    order[request.request_id]))
            limit = getattr(self, "_cdb_admit_limit", None)
            if (getattr(self, "_verify_order", None) and self.draft_wait_enabled
                    and limit and limit < len(requests)):
                owed = self._deferred_turns()
                # Do not fund the exchange by stealing pages or splitting
                # a prompt. Only move an already backed, short continuation.
                for req in requests[limit:]:
                    rid = req.request_id
                    if rid in owed and self._continuation_inputs(rid) not in (1, 2):
                        del owed[rid]
                if owed:
                    before = {r.request_id for r in requests[:limit]}
                    requests.sort(key=lambda r: (
                        r.request_id != pin, r.request_id != first,
                        owed.get(r.request_id, len(self._verify_order))))
                    moved = [r.request_id for r in requests[:limit] if r.request_id not in before]
                    if moved:
                        self._draft_turn_offer = moved
        return requests

    def _continuation_quote(self, rid, now, ready):
        """Price the next delivery from completed per-stream observations."""
        request = self.s.requests[rid]
        remaining = request.max_tokens - request.num_output_tokens
        service = self._draft_deadline.service.get(rid)
        if not service or not service[0] or remaining <= 0:
            return None
        if ready:
            from vllm.v1.spec_decode.cdb_av_draft_deadline import projected_tokens
            output = projected_tokens(service, len(self.ready[rid]["tokens"]), remaining)
            if not output:
                return None
        else:
            output = min(remaining, service[2] / service[0])
        state = self._mixed_prefill_first.get(rid)
        if state is None:
            return output, float("inf"), 0., 0.
        first, budget, samples = state
        if len(samples) < 2:
            return None
        start, old = samples[0]
        end, new = samples[-1]
        if end <= start or new <= old or new != request.num_output_tokens:
            return None
        interval = (end - start) / (len(samples) - 1)
        tail = remaining * (end - start) / (new - old)
        slack = (request.max_tokens - 1) * budget - (now - first) - tail
        return output, slack, interval, now - end

    def _new_delivery_cost(self, first_ttft):
        return dict(recent=deque(maxlen=self.max_k), seconds=[0.] * 5,
                    count=0, output=0, peers=0, missed=0, first_ttft=first_ttft)

    def _observe_delivery_cost(self, rid, last, record, now, output):
        """Split a real inter-commit interval at Prepare ACK, READY and Target dispatch."""
        ack = self._delivery_ack.pop(rid, None)
        state = self._delivery_cost.get(rid)
        if state is None:
            state = self._delivery_cost[rid] = self._new_delivery_cost(None)
        if ack is None or not record:
            state["missed"] += 1
            return
        submitted, prepared, epoch = ack
        published, dispatch = record["ready_at"], self._online_last_target
        if not last <= submitted <= prepared <= published <= dispatch <= now or epoch >= self.target_epoch:
            state["missed"] += 1
            return
        stages = (submitted - last, prepared - submitted, published - prepared,
                  dispatch - published, now - dispatch)
        for i, seconds in enumerate(stages):
            state["seconds"][i] += seconds
        peers = self.target_epoch - epoch - 1
        state["peers"] += peers
        state["count"] += 1
        state["output"] += output
        state["recent"].append((stages, output))

    def _delivery_service_estimate(self, rid, ready, cycle, remaining):
        # A Draft admission still owes the time from Prepare submission through
        # delivery. A READY row only owes the actual Target operation.
        target = self._draft_deadline.target_s or cycle
        cost = getattr(self, "_delivery_cost", {}).get(rid)
        if not cost or len(cost["recent"]) < self.max_k:
            return (target if ready else cycle), None
        recent = cost["recent"]
        service = queue = tokens = 0
        for (admission, prepare, draft, wait, verify), output in recent:
            queue += admission + wait
            service += prepare + draft + wait + verify
            tokens += output
        operation = target if ready else service / len(recent)
        return operation, queue * remaining / tokens

    def _delivery_opportunity(self, rid, now, ready, quote, cycle, *, delay=None):
        """Compare immediate service and the cost of competing work at each attainable tier."""
        if delay is None:
            delay = cycle
        output, slack, interval, age = quote
        best = getattr(self, "_best_delivery_pace", {}).get(rid)
        if best is None:
            if age >= interval and slack < 0:
                return dict(slack=slack, budget=None, optimistic=None, delay=delay)
            return None
        first, first_budget, samples = self._mixed_prefill_first[rid]
        start, old = samples[0]
        end, new = samples[-1]
        req = self.s.requests[rid]
        # Elapsed already includes the wait since the last delivery. Price
        # only the next operation and the work left after its expected output.
        left = max(0., req.max_tokens - new - output)
        operation, queue_room = self._delivery_service_estimate(rid, ready, cycle, left)
        elapsed = now - first + operation
        projected = elapsed + left * (end - start) / (new - old)
        optimistic = elapsed + left * best
        # Only credit time actually exposed to queueing in recent cycles.
        # Never assume a new order can remove Draft or Target compute.
        if queue_room is not None:
            optimistic = max(optimistic, projected - queue_room)
        for _, budget in self._mixed_prefill_budgets:
            limit = (req.max_tokens - 1) * budget
            if budget < first_budget or optimistic > limit:
                continue
            if projected + delay <= limit:
                return None
            return dict(slack=limit - projected, budget=budget,
                        optimistic=limit - optimistic, delay=delay,
                        operation=operation, queue_room=queue_room)
        return None

    def _remaining_service(self, waiting):
        """Identify a stream that cannot finish alongside the other rows at their mean rate."""
        s = self.s
        if (not getattr(self, "_mixed_prefill_budgets", None) or s.waiting
                or len(s.running) <= s.max_num_running_reqs):
            return None
        service = self._draft_deadline.service
        # A single pooled observation stabilizes estimates at stream start.
        calls = sum(row[0] for row in service.values())
        if not calls:
            return None
        pooled = sum(row[2] for row in service.values()) / calls
        work = {}
        for req in s.running:
            if not req.num_output_tokens:
                return None
            count, _, delivered = service.get(req.request_id, (0, 0, 0))
            work[req.request_id] = (req.max_tokens - req.num_output_tokens) * (count + 1) / (delivered + pooled)
        # Every stream gets at most one row per Verify. Several streams can
        # exceed an equal share of the remaining batches simultaneously.
        share = sum(work.values()) / s.max_num_running_reqs
        critical = {rid for rid, visits in work.items() if visits > share}
        lead = max((rid for rid in waiting if rid in critical and rid in service),
                   key=work.get, default=None)
        if lead is None:
            return None
        # Do not spend an uncertain ordering advantage between tied streams.
        nearest = max((visits for rid, visits in work.items()
                       if rid != lead and visits <= work[lead]), default=0.)
        excess = work[lead] - max(nearest, share)
        if excess > 0:
            return lead, excess, critical
        return None

    def _draft_ready_edge(self, rid, peer):
        """Compare recent verified proposal depths with one Draft step of head start."""
        depths = getattr(self, "_verified_depths", {})
        left, right = depths.get(rid), depths.get(peer)
        if not left or not right:
            return None
        # Earliest possible refill for the displaced row is one step later.
        # Ties receive no credit. A READY lead still needs Target selection.
        return sum((a <= b) - (a > b + 1) for a in left for b in right) / (len(left) * len(right))

    def _service_advantage(self, rid, peer, edge):
        """Extra delivered tokens per second of occupied Draft and Target work."""
        history = self._draft_deadline
        step, verify = history.draft_step_s, history.target_s
        if not step or not verify or edge is None:
            return None
        calls, steps, tokens = history.service[rid]
        visits, work, output = history.service[peer]
        if min(calls, visits) < 2 or tokens * visits < output * calls:
            return None
        # Charge a likely late READY row the corresponding fraction of
        # another Target operation. Never credit an unobserved release.
        price = verify * (1. + max(0., -edge)) + step * steps / calls
        base = verify + step * work / visits
        return (tokens / calls) / price - (output / visits) / base

    def _service_continuation(self, selected, waiting):
        """Rank interchangeable, full-width rows after all first-token tiers expired."""
        if not getattr(self, "_verified_depths", None) or not self.s.waiting:
            return None
        active = getattr(self, "_draft_admission_active_ids", self.carry)
        if len(selected) + len(active) != self.s.max_num_running_reqs:
            return None
        history = self._draft_deadline

        def eligible(rid):
            req = self.s.requests[rid]
            return (rid not in self._mixed_prefill_first and rid in history.service
                    and req.max_tokens - req.num_output_tokens > self.max_k + 1)

        best = None
        for peer in reversed(selected):
            if (peer == getattr(self, "_kv_progress_request_id", None)
                    or peer in self._mixed_prefill_awaiting_verify or not eligible(peer)):
                continue
            old = self._continuation_inputs(peer)
            if old not in (1, 2):
                continue
            for rid in waiting:
                if not eligible(rid) or self._continuation_inputs(rid) != 1:
                    continue
                edge = self._draft_ready_edge(rid, peer)
                gain = self._service_advantage(rid, peer, edge)
                if gain is None or gain <= 0:
                    continue
                score = gain, old, edge
                if best is None or score > best[0]:
                    calls, _, output = history.service[rid]
                    visits, _, cost = history.service[peer]
                    best = score, dict(id=rid, displaced=peer, output=output / calls,
                                       cost=cost / visits, opportunity=None, slack=None,
                                       excess_visits=None, tail_gain_s=None, ready_edge=edge,
                                       service_gain=gain, input_delta=1-old,
                                       window=self.window, side="draft")
        return best[1] if best else None

    def _admission_pace(self, rid, now):
        """Separate time a Draft slot can recover from the service still owed."""
        cost = getattr(self, "_delivery_cost", {}).get(rid)
        state = self._mixed_prefill_first.get(rid)
        if not cost or not state or cost["missed"] or not cost["output"] or cost["count"] < self.max_k:
            return None
        req = self.s.requests[rid]
        first, earliest, samples = state
        last, delivered = samples[-1]
        remaining = req.max_tokens - delivered
        if (delivered != req.num_output_tokens or cost["output"] != delivered - 1
                or remaining <= self.max_k + 1 or now < last):
            return None
        # Account for the entire measured Prepare-to-commit path, including
        # CARRY and READY waits. Moving admission cannot erase those costs.
        visits = max(1., remaining * cost["count"] / cost["output"])
        operation = sum(cost["seconds"][1:]) / cost["count"]
        typical = cost["seconds"][0] / cost["count"]
        for _, budget in self._mixed_prefill_budgets:
            if budget < earliest:
                continue
            room = (req.max_tokens - 1) * budget - (now - first) - visits * operation
            if room >= 0:
                # Compare age to the allowance at the previous commit.
                # For projected slack the current wait is already elapsed.
                age = now - last
                return dict(budget=budget, service=operation, wait=typical, age=age,
                            allowance=(room + age) / visits, slack=room - (visits - 1) * typical)
        return None

    def _admission_exchange(self, selected, waiting, now, cycle):
        step = self._draft_deadline.draft_step_s
        if not step:
            return None
        candidates = []
        for rid in waiting:
            pace = self._admission_pace(rid, now)
            if (not pace or pace["age"] < pace["wait"] or pace["slack"] >= cycle
                    or pace["age"] + step <= pace["allowance"]):
                continue
            inputs = self._continuation_inputs(rid)
            if inputs not in (1, 2):
                continue
            candidates.append((rid, pace, inputs))
        if not candidates:
            return None
        best = None
        for peer in reversed(selected):
            if (peer == getattr(self, "_kv_progress_request_id", None)
                    or peer in self._mixed_prefill_awaiting_verify):
                continue
            other = self._admission_pace(peer, now)
            if not other or other["slack"] < cycle or other["age"] >= other["allowance"]:
                continue
            available = self._continuation_inputs(peer)
            if available not in (1, 2):
                continue
            for rid, pace, inputs in candidates:
                if inputs > available or pace["budget"] > other["budget"]:
                    continue
                edge = self._draft_ready_edge(rid, peer)
                if edge is None or edge <= 0:
                    continue
                a, b = self._delivery_cost[rid], self._delivery_cost[peer]
                output, cost = a["output"] / a["count"], b["output"] / b["count"]
                # Lower output per visit is worthwhile only for a row that
                # still delivers more per second of observed service.
                if output * other["service"] < cost * pace["service"]:
                    continue
                saved = edge * min(cycle, pace["age"]) - max(0., 1. - output / cost) * cycle
                if saved <= 0:
                    continue
                score = (-pace["budget"], pace["slack"] >= 0, saved, other["slack"])
                if best is None or score > best[0]:
                    best = score, dict(id=rid, displaced=peer, opportunity=pace,
                                       age=pace["age"], slack=pace["slack"], peer_pace=other,
                                       output=output, cost=cost, admission_credit=saved,
                                       ready_edge=edge, side="draft", window=self.window,
                                       excess_visits=None, tail_gain_s=None)
        return best[1] if best else None

    def _continuation_swap(self, selected, waiting, *, ready):
        """One equal-width exchange. Keep the pinned and already deferred rows."""
        cycle = self._draft_deadline.target_cycle_s
        if not cycle:
            return None
        now = time.monotonic()
        if not ready and getattr(self, "_verified_depths", None) and getattr(self, "_delivery_cost", None):
            paced = self._admission_exchange(selected, waiting, now, cycle)
            if paced:
                return paced
        offers = []
        for rid in waiting:
            if rid not in self._mixed_prefill_first:
                continue
            quote = self._continuation_quote(rid, now, ready)
            if quote is None:
                continue
            opportunity = self._delivery_opportunity(rid, now, ready, quote, cycle)
            if opportunity:
                offers.append((rid, quote[0], opportunity, quote[3]))
        excess = None
        critical = ()
        if not offers:
            lead = self._remaining_service(waiting)
            if lead is None:
                return None if ready else self._service_continuation(selected, waiting)
            rid, excess, critical = lead
            quote = self._continuation_quote(rid, now, ready)
            if quote is None:
                return None
            last = self._draft_deadline.last_delivery.get(rid)
            if last is None:
                return None
            offers.append((rid, quote[0], None, now - last[0]))
        best = None
        for peer in reversed(selected):
            if peer in critical:
                continue
            req = self.s.requests[peer]
            if (peer == getattr(self, "_kv_progress_request_id", None)
                    or peer in self._mixed_prefill_awaiting_verify
                    or req.max_tokens - req.num_output_tokens <= self.max_k + 1
                    or (ready and now + cycle - self.ready[peer]["ready_at"] > self._online_ready_wait)):
                continue
            quote = self._continuation_quote(peer, now, ready)
            if quote is None:
                continue
            cost, room, interval, _ = quote
            if room < max(cycle, interval) or (excess is not None and peer in self._mixed_prefill_first):
                continue
            for rid, output, opportunity, age in offers:
                edge = None if ready else self._draft_ready_edge(rid, peer)
                if edge is not None and edge <= 0:
                    if excess is None or (self._service_advantage(rid, peer, edge) or 0.) <= 0:
                        continue
                tail_gain = None
                if output < cost:
                    # Only an exposed tail can pay for displacing a more
                    # productive row. No SLO trade or larger Verify query.
                    if excess is None or cost <= 0:
                        continue
                    history = self._draft_deadline
                    calls, steps, _ = history.service[rid]
                    visits, work, _ = history.service[peer]
                    if min(calls, visits) < 2:
                        continue
                    if ready:
                        row, old = self.ready[rid], self.ready[peer]
                        query = len(row["tokens"]) + self.target_rebuild_inputs(rid, row)
                        if query > len(old["tokens"]) + self.target_rebuild_inputs(peer, old):
                            continue
                        extra = 0.
                    else:
                        step = getattr(history, "draft_step_s", None)
                        if not step or step <= 0:
                            continue
                        extra = max(0., steps / calls - work / visits) * step
                    # At most one saved visit. Charge lost immediate output
                    # in peer visits plus all incremental Draft steps.
                    credit = min(1., excess) * (1. if edge is None else edge)
                    tail_gain = (credit - (cost - output) / cost) * cycle - extra
                    if tail_gain <= 0:
                        continue
                if not ready:
                    # Compare confirmed Draft inputs, including a previously
                    # trimmed suffix. No K lookahead is needed for on-demand KV.
                    first = self._continuation_inputs(rid)
                    other = self._continuation_inputs(peer)
                    if first is None or other is None or first > other:
                        continue
                slack = opportunity["slack"] if opportunity else None
                crossing = slack is not None and slack >= 0
                score = (crossing, tail_gain is None, tail_gain or output - cost, -abs(slack or 0.), age)
                if best is None or score > best[0]:
                    best = score, dict(id=rid, displaced=peer, output=output, cost=cost,
                                       opportunity=opportunity, slack=slack,
                                       excess_visits=excess, tail_gain_s=tail_gain,
                                       critical_rows=len(critical),
                                       ready_edge=edge, age=age, window=self.window,
                                       side="ready" if ready else "draft")
        return best[1] if best else None

    def _continuation_inputs(self, rid):
        req = self.s.requests[rid]
        commit = self.commits.get(rid)
        if (not commit or not self._draft_on_demand
                or req.num_tokens > self.block_size * len(self.cached_leases.get(rid, ()))):
            return None
        valid = len(commit["old_prefix"]) + min(commit["accepted"], len(commit["drafts"]) - 1)
        return req.num_tokens - min(valid, commit.get("kv_valid_upto", valid))

    def _confirm_continuation(self, quote):
        self._mixed_prefill_awaiting_verify.add(quote["displaced"])
        if quote["side"] == "draft" and hasattr(self, "_verify_order"):
            self._verify_order.append([quote["window"], quote["id"], quote["displaced"], None, None])
        logger.info("[CDB_CONTINUATION_EXECUTED] %s", json.dumps(dict(
            **quote, at=time.time(), delivered=self.s.requests[quote["id"]].num_output_tokens,
            peer_delivered=self.s.requests[quote["displaced"]].num_output_tokens)))

    def _observe_verify_order(self, verify):
        pending = []
        for pair in self._verify_order:
            for pos in (1, 2):
                if pair[pos] in verify and pair[pos+2] is None:
                    pair[pos+2] = self.target_epoch
            if None not in pair[3:]:
                logger.info("[CDB_VERIFY_ORDER] %s", json.dumps(pair))
            elif all(pair[i+2] is not None or pair[i] in self.s.requests for i in (1, 2)):
                pending.append(pair)
        self._verify_order = pending

    def _first_delivery_order(self, requests):
        """Spend a waiting Draft slot only if another cycle risks the first delivery."""
        limit = self._cdb_admit_limit
        if (not getattr(self, "_mixed_prefill_first", None) or not self.draft_wait_enabled
                or not limit or limit >= len(requests)):
            return requests
        for index in range(limit, len(requests)):
            head = requests[index]
            if head.num_output_tokens == 1 and head.request_id in self._mixed_prefill_first:
                break
        else:
            return requests
        history = self._draft_deadline
        cycle = history.target_cycle_s
        if not cycle or not history.target_s:
            return requests
        now = time.monotonic()
        started, budget, _ = self._mixed_prefill_first[head.request_id]
        calls = sum(sample[0] for sample in history.service.values())
        if not calls:
            return requests
        output = sum(sample[2] for sample in history.service.values()) / calls
        # For an unseen stream use the actual mean committed batch per Verify.
        if now - started + 2 * cycle <= budget * output:
            return requests
        victim = requests[limit - 1]
        rid = victim.request_id
        if (rid == getattr(self, "_kv_progress_request_id", None)
                or rid in self._mixed_prefill_awaiting_verify
                or victim.num_output_tokens <= 1
                or victim.max_tokens - victim.num_output_tokens <= self.max_k + 1):
            return requests
        slack, _ = self._mixed_delivery_slack(victim, head, now, len(self.s.running))
        if slack < cycle + history.target_s:
            return requests
        # Bound all inputs including previous rows before changing the order.
        # Never force a split prefill or spend future pages to make this swap.
        tokens = head.num_tokens
        for peer in requests[:limit - 1]:
            charge = self._deadline_admission_cost(peer)
            tokens += peer.num_tokens if charge is None else charge
        capacity = self._cdb_admit_token_limit
        if (tokens > (capacity if capacity is not None else self.s.max_num_scheduled_tokens)
                or head.num_tokens > self.block_size * self.draft_pool.get_num_free_blocks()):
            return requests
        return [*requests[:limit - 1], head, *requests[limit - 1:index], *requests[index + 1:]]

    def _deadline_admission_cost(self, request):
        rid = request.request_id
        if (rid in self.leases or rid in self.ready or rid in self.inflight
                or request.status != RequestStatus.RUNNING or request.is_finished()
                or not request.num_output_tokens or request.spec_token_ids
                or request.num_computed_tokens != request.num_tokens - 1
                or request.num_tokens + self.max_k >= self.s.max_model_len
                or request.max_tokens - request.num_output_tokens <= self.max_k + 1
                or self.unsupported_reason(request) is not None):
            return None
        cached = self.cached_leases.get(rid)
        commit = self.commits.get(rid)
        if not cached or not commit or len(cached) * self.block_size < request.num_tokens + self.max_k:
            return None
        generated = commit["generated"]
        if (request.num_tokens != len(commit["old_prefix"]) + len(generated)
                or list(request.output_token_ids[-len(generated):]) != generated):
            return None
        uncovered = len(generated) - min(commit["accepted"], len(commit["drafts"]) - 1)
        return uncovered

    def _deadline_draft_order(self, requests, refill_progress):
        deadline = getattr(self, "_draft_deadline", None)
        limit = self._cdb_admit_limit
        if (deadline is None or deadline.target_cycle_s is None
                or limit is None or not 0 < limit < len(requests)):
            return requests
        budget = self.s.max_num_scheduled_tokens
        token_limit = self._cdb_admit_token_limit
        if (self.max_k + 1 > budget or self.draft_pool.get_num_free_blocks() < self._kv_progress_margin()):
            return requests

        from vllm.v1.spec_decode.cdb_av_kv_progress import can_refill_with_progress

        active = getattr(self, "_draft_admission_active_ids", self.carry)
        planned = []
        charge = 0
        original_cost = None
        for request in requests[:limit]:
            original_cost = self._deadline_admission_cost(request)
            rid = request.request_id
            if (original_cost is None or not can_refill_with_progress(
                    self.s.max_num_running_reqs, active, planned, rid, progress=refill_progress)):
                return requests
            planned.append(rid)
            charge += original_cost
        if token_limit is not None and charge > token_limit:
            return requests
        first = planned[-1]
        second = requests[limit].request_id
        pinned = getattr(self, "_kv_progress_request_id", None)
        if pinned in (first, second):
            return requests
        if (self._deadline_admission_cost(requests[limit]) != original_cost
                or not can_refill_with_progress(self.s.max_num_running_reqs, active, planned[:-1],
                                               second, progress=refill_progress)):
            return requests
        emit("p2_draft_deadline_compared")
        if not deadline.prefer_swap(first, second, time.monotonic()):
            return requests
        emit("p2_draft_deadline_prefer_swap")
        if deadline.mode == "active":
            emit("p2_draft_deadline_swap")
            return [*requests[:limit - 1], requests[limit], requests[limit - 1], *requests[limit + 1:]]
        return requests

    def draft_wait_reason(self, request):
        reason = super().draft_wait_reason(request)
        if self.safe_kv_enabled and reason == 'kv_resource':
            # Resource contention is waiting, never permission for AR fallback.
            return None
        return reason

    @property
    def reserved_kv_enabled(self):
        return os.getenv('CDB_AV_RESERVE_KV_FOR_PROGRESS') == '1'

    def target_admission_fits_kv(self, candidate):
        """Keep capacity for complete Target progress and a private Draft lease."""
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        scheduler = self.s
        manager = scheduler.kv_cache_manager
        groups = manager.kv_cache_config.kv_cache_groups
        if (manager.enable_caching or scheduler.connector is not None
                or len(groups) != 1
                or not isinstance(groups[0].kv_cache_spec, FullAttentionSpec)
                or groups[0].kv_cache_spec.block_size != self.block_size
                or os.getenv('CDB_AV_REUSE_VALIDATE') == '1'):
            raise RuntimeError('CDB KV reservation requires one shared full-attention KV pool')

        def pages(tokens):
            return (min(tokens, scheduler.max_model_len) + self.block_size - 1) // self.block_size

        # The progress guard also preserves the existing free-block margin
        # used by Draft lease allocation.
        required = 2 * scheduler.max_num_running_reqs
        for request in (*scheduler.running, candidate):
            rid = request.request_id
            end = request.num_prompt_tokens + request.max_tokens
            target = pages(end + self.max_k + scheduler.num_lookahead_tokens)
            draft = pages(end + self.max_k)
            target_blocks, = manager.get_blocks(rid).blocks
            draft_blocks = self.leases.get(rid) or self.cached_leases.get(rid, ())
            if len(target_blocks) > target or len(draft_blocks) > draft:
                raise RuntimeError('CDB KV allocation exceeded the request reserve')
            required += target - len(target_blocks) + draft - len(draft_blocks)

        if self.model_domains_enabled:
            target_required = draft_required = 2 * scheduler.max_num_running_reqs
            for request in (*scheduler.running, candidate):
                rid = request.request_id
                end = request.num_prompt_tokens + request.max_tokens
                target_blocks, = manager.get_blocks(rid).blocks
                draft_blocks = self.leases.get(rid) or self.cached_leases.get(rid, ())
                target_required += pages(end + self.max_k + scheduler.num_lookahead_tokens) - len(target_blocks)
                draft_required += pages(end + self.max_k) - len(draft_blocks)
            fits = (manager.block_pool.get_num_free_blocks() >= target_required
                    and self.draft_pool.get_num_free_blocks() >= draft_required)
            if not fits and not scheduler.running:
                raise RuntimeError('CDB model domains cannot reserve one request')
            return fits

        free = manager.block_pool.get_num_free_blocks()
        if free >= required:
            return True
        if not scheduler.running:
            raise RuntimeError(f'CDB KV reservation cannot fit one request: {required} > {free}')
        return False

    def __init__(self,engine):
        from vllm.v1.spec_decode.cdb_av_config import is_enabled
        self._reuse_parent_ownership_check = is_enabled(
            "CDB_AV_KV_CHECK_REUSE", default=False)
        super().__init__(engine)
        logger.info("[CDB_CPU_FASTPATH] %s", json.dumps(dict(
            source=__file__, fingerprint_batch=BATCH_ENABLED,
            ownership_parent_only=self._reuse_parent_ownership_check)))
        self.cached_leases={};self.commits={};self.audit_leases={}
        self.history_pages=set();self.replayed=set();self.replay_blocks=[]
        # Allocations whose rollback failed remain explicitly tracked for close().
        self.pending_allocations=[]
        self._kv_reservation_policy = os.getenv('CDB_AV_KV_RESERVATION_POLICY', 'complete')
        from vllm.v1.spec_decode.cdb_av_draft_deadline import DraftDeadline
        self._draft_deadline = DraftDeadline.from_env()
        if self._draft_deadline is not None and (
                not self.progress_kv_enabled or not self.online_phase_enabled
                or os.getenv("CDB_AV_K_POLICY") != "hf_confidence"):
            raise ValueError("Draft deadlines require online domain_refill with HF confidence")
        self._natural_finisher_choice = os.getenv('CDB_AV_NATURAL_FINISHER_CHOICE', 'off')
        if self._natural_finisher_choice not in ('off', 'shadow', 'on'):
            raise ValueError('CDB_AV_NATURAL_FINISHER_CHOICE must be off, shadow, or on')
        self._reclaim_ready_rows = is_enabled('CDB_AV_RECLAIM_READY_ROWS', default=False)
        self._ready_progress_handoff_enabled = (
            self.online_phase_enabled and not self._reclaim_ready_rows
            and is_enabled('CDB_AV_READY_PROGRESS_HANDOFF', default=False))
        self._online_mix_waiting_prefill = (
            self.online_phase_enabled and is_enabled("CDB_AV_ONLINE_MIX_WAITING_PREFILL"))
        self._preserve_prefill_kv_headroom = is_enabled(
            'CDB_AV_PRESERVE_PREFILL_KV_HEADROOM', default=False)
        self._staged_prefill_shadow = is_enabled("CDB_AV_STAGED_PREFILL_SHADOW")
        self._resident_draft_funding = is_enabled("CDB_AV_RESIDENT_DRAFT_FUNDING")
        self._packed_ready_recovery = is_enabled("CDB_AV_PACKED_READY_RECOVERY")
        self._draft_on_demand = is_enabled("CDB_AV_DRAFT_ON_DEMAND")
        self._same_window_ready_funding = is_enabled("CDB_AV_SAME_WINDOW_READY_FUNDING")
        self._temporary_draft_page = is_enabled("CDB_AV_TEMPORARY_DRAFT_PAGE")
        self._window_ready_trims = {}
        self._combined_prefill_reclaim = is_enabled("CDB_AV_COMBINED_PREFILL_RECLAIM")
        self._target_committed_slots = {}
        self._target_verify_deferred_cache = is_enabled("CDB_AV_TARGET_VERIFY_DEFERRED_CACHE")
        self._exact_reclaim_deficit = is_enabled("CDB_AV_EXACT_RECLAIM_DEFICIT")
        self._settled_verify_admission = is_enabled("CDB_AV_SETTLED_VERIFY_ADMISSION")
        if self._settled_verify_admission and not self._target_verify_deferred_cache:
            raise ValueError("Settled Verify admission requires deferred cache")
        self._coordinate_verify_recovery = is_enabled("CDB_AV_COORDINATE_VERIFY_RECOVERY")
        self._post_forward_reclaim = is_enabled("CDB_AV_POST_FORWARD_RECLAIM")
        self._joint_reclaim_batch = is_enabled("CDB_AV_JOINT_RECLAIM_BATCH")
        if budgets := os.getenv("CDB_AV_PREFILL_MIX_FROZEN_BUDGETS"):
            import math

            limits = [tuple(map(float, pair.split(","))) for pair in budgets.split(";")]
            if (not self.progress_kv_enabled or not self._online_mix_waiting_prefill
                    or self._draft_deadline is None or len(limits) != 3
                    or any(len(pair) != 2 or any(not math.isfinite(n) or n <= 0 for n in pair) for pair in limits)
                    or any(a[0] >= b[0] or a[1] >= b[1] for a, b in zip(limits, limits[1:]))):
                raise ValueError("Mixed Prefill deadline requires progress KV and increasing TTFT/TPOT tiers")
            self._mixed_prefill_budgets = limits
            self._mixed_prefill_cost = {}
            self._observed_draft_lengths = {}
            self._mixed_prefill_first = {}
            self._mixed_prefill_awaiting_verify = set()
            self._first_delivery_moves = {}
            self._continuation_draft = {}
            if self._coordinate_verify_recovery:
                self._cycle_service = _CycleService()
            self._verified_depths = {}
            self._verify_order = []
            self._best_delivery_pace = {}
            self._delivery_ack = {}
            self._delivery_cost = {}
            self._retained_for = None, set()
        self._skip_repeat_empty_target = is_enabled("CDB_AV_SKIP_REPEAT_EMPTY_TARGET")
        self._joint_phase_delivery_shadow = is_enabled("CDB_AV_JOINT_PHASE_DELIVERY_SHADOW")
        self._joint_draft_boundary_shadow = is_enabled("CDB_AV_JOINT_DRAFT_BOUNDARY_SHADOW")
        self._joint_prefill_delivery = is_enabled("CDB_AV_JOINT_PREFILL_DELIVERY")
        self._prefill_draft_handoff = is_enabled("CDB_AV_PREFILL_DRAFT_HANDOFF")
        self._balanced_prefill_draft = is_enabled("CDB_AV_PREFILL_DRAFT_BALANCED")
        self._priced_prefill_draft = is_enabled("CDB_AV_PREFILL_DRAFT_PRICED")
        self._two_target_order_pricing = is_enabled("CDB_AV_TWO_TARGET_ORDER_PRICING")
        if is_enabled("CDB_AV_MIXED_TARGET_PRICE") or self._two_target_order_pricing:
            from vllm.v1.spec_decode.cdb_av_draft_deadline import TargetBatchCost
            from vllm.v1.spec_decode.cdb_av_online_phase import online_wait_seconds

            if (not self._joint_reclaim_batch or not self._online_mix_waiting_prefill
                    or self._draft_deadline is None or self._draft_deadline.objective == "deadline"):
                raise ValueError("Mixed Target pricing requires joint reclaim and delivery history")
            self._target_batch_cost = TargetBatchCost()
            self._mixed_price_ttft = online_wait_seconds("CDB_AV_JOINT_PREFILL_TTFT_MS", 0)
            self._mixed_price_deferred = set()
            if self._two_target_order_pricing:
                self._target_orders_pending = {}
        self._first_target_commit = {}
        self._first_draft_started = {}
        self._first_draft_ready = {}
        self._priced_step = 0
        if self._post_forward_reclaim and not self._coordinate_verify_recovery:
            raise ValueError("Post-forward reclaim requires coordinated Verify recovery")
        if self._joint_reclaim_batch and not self._post_forward_reclaim:
            raise ValueError("Joint reclaim batches require post-forward reclaim")
        if self._exact_reclaim_deficit and (not self._post_forward_reclaim
                or not self._resident_draft_funding or not self._target_verify_deferred_cache
                or self._settled_verify_admission):
            raise ValueError("Exact reclaim deficits require settled releases and the regular phase policy")
        if self._skip_repeat_empty_target and (
                not self._joint_reclaim_batch or not self._draft_on_demand):
            raise ValueError("Skipping repeat empty Target requires joint on-demand Draft")
        if self._joint_phase_delivery_shadow and (not self._joint_reclaim_batch
                or self._draft_deadline is None or self._draft_deadline.objective == "deadline"):
            raise ValueError("Phase delivery shadow requires joint reclaim and measured delivery")
        if self._joint_draft_boundary_shadow and not self._joint_phase_delivery_shadow:
            raise ValueError("Draft boundary shadow requires phase delivery measurements")
        if self._joint_prefill_delivery or self._prefill_draft_handoff:
            from vllm.v1.spec_decode.cdb_av_online_phase import online_wait_seconds

            if (not self._joint_reclaim_batch or not self._online_mix_waiting_prefill
                    or self._draft_deadline is None):
                raise ValueError("Joint Prefill delivery requires joint reclaim, mixing and delivery history")
            self._joint_prefill_tpot = online_wait_seconds("CDB_AV_JOINT_PREFILL_TPOT_MS", 0)
        if self._joint_prefill_delivery:
            self._joint_prefill_ttft = online_wait_seconds("CDB_AV_JOINT_PREFILL_TTFT_MS", 0)
            self._joint_prefill_deferred = set()
        if self._prefill_draft_handoff and not self._draft_on_demand:
            raise ValueError("Prefill Draft handoff requires on-demand pages")
        if self._balanced_prefill_draft and not self._prefill_draft_handoff:
            raise ValueError("Balanced Prefill requires the first Draft handoff")
        if self._priced_prefill_draft and not self._balanced_prefill_draft:
            raise ValueError("Priced first Draft requires balanced Prefill")
        self._target_page_wait = {}
        self._target_release_at = None
        self._verify_temporary = {}
        self._verify_cache_debt = {}
        if self._target_verify_deferred_cache and (
                not self.progress_kv_enabled or not self.online_phase_enabled
                or not self._uses_mixed_prefill):
            raise ValueError("Deferred Verify cache requires synchronous online Split KV and mixed Draft")
        if self._combined_prefill_reclaim and not self._draft_on_demand:
            raise ValueError("Combined Prefill reclaim requires on-demand Draft pages")
        if self._draft_on_demand and not self._packed_ready_recovery:
            raise ValueError("On-demand Draft pages require packed READY recovery")
        if self._same_window_ready_funding and (not self._draft_on_demand
                                               or not (self._joint_reclaim_batch or self._exact_reclaim_deficit)):
            raise ValueError("Same-window READY funding requires on-demand Draft and joint reclaim")
        if self._temporary_draft_page and (not self._draft_on_demand
                                           or not (self._joint_reclaim_batch or self._exact_reclaim_deficit)):
            raise ValueError("Temporary Draft pages require on-demand Draft and joint reclaim")
        if self._packed_ready_recovery and (
                not self._resident_draft_funding or not self.online_phase_enabled
                or not self._uses_mixed_prefill or os.getenv("CDB_AV_K_POLICY") != "hf_confidence"):
            raise ValueError("Packed READY recovery requires resident Draft funding and online mixed HF Draft")

        self._draft_extension_enabled = is_enabled(
            'CDB_AV_DRAFT_EXTENSION', default=False)
        if self._draft_extension_enabled and (
                not self.progress_kv_enabled
                or os.getenv('CDB_AV_K_POLICY', 'manual').strip().lower() != 'hf_confidence'
                or self.horizon not in (None, 8) or not self._uses_mixed_prefill):
            raise ValueError('Draft Extension requires split KV and HF refill')
        if self._kv_reservation_policy not in ('complete', 'safe_sequence', 'model_domains', 'domain_sequence', 'domain_refill'):
            raise ValueError('CDB_AV_KV_RESERVATION_POLICY must be complete, safe_sequence, model_domains, domain_sequence or domain_refill')
        if self.online_phase_enabled and not self.progress_kv_enabled:
            raise ValueError('Online CDB phases require domain_refill KV')
        if self.safe_kv_enabled:
            self._validate_safe_kv_profile()
        # A failed Worker Prepare may still reference audit pages until Drop/Reset ACK.
        self._audit_cleanup_safe = True
        self._audit_staged = False
        if self.model_domains_enabled:
            self._validate_safe_kv_profile()
            if os.getenv('CDB_AV_REUSE_REPLAY') == '1':
                raise RuntimeError('Model domains do not support audit replay')
            from vllm.v1.spec_decode.cdb_av_kv_domains import (
                DraftDomainBlockPool, validate_layout_ack,
            )
            target_pool = self.s.kv_cache_manager.block_pool
            ack = self.rpc('kv_domains')
            validate_layout_ack(ack, target_pool.num_gpu_blocks, self.block_size)
            self._domain_layout_proof = ack
            self._model_domain_pool = DraftDomainBlockPool(
                target_pool.num_gpu_blocks, False, self.block_size)
            logger.info('[CDB_KV_MODEL_DOMAINS] %s', json.dumps(ack))

    def _release_audit_leases(self):
        """Release each audit owner after Worker quiescence; retain failed owners."""
        pool = self.draft_pool
        for rid, blocks in list(self.audit_leases.items()):
            if any(block.is_null or block.ref_cnt != 1 for block in blocks):
                raise RuntimeError(f"Cleanup lost audit KV ownership: owner={rid}")
            pool.free_blocks(blocks)
            self.audit_leases.pop(rid)

    def release(self,rid,reason):
        if reason!='ready_acknowledged':return super().release(rid,reason)
        if rid in self.cached_leases:raise RuntimeError('Duplicate cached lease')
        # Check ownership before transferring the record between maps. The old
        # order popped the only active record before validating the blocks.
        blocks=self.leases[rid]
        if any(b.ref_cnt!=1 or b.is_null for b in blocks):
            raise RuntimeError('P2 lease ownership lost')
        self.cached_leases[rid]=blocks
        self.leases.pop(rid)
        self.contexts.pop(rid,None);self.carry.pop(rid,None)
        emit('reuse_lease_park',window=self.window,req_id=rid,blocks=[b.block_id for b in blocks])

    def _draft_cap_on_retained_pages(self, prefix_tokens, pages, cap):
        """The final sampled candidate is not forwarded by Draft."""
        return max(0, min(cap, pages * self.block_size - prefix_tokens + 1))

    def _packed_ready_keep_floor(self, context, candidates, held, terminal):
        """Cover the full restored prefix and one input for each possible peer."""
        if terminal:
            return 0
        if not getattr(self, "_packed_ready_recovery", False):
            valid = context + candidates - 1
            return min(held, (valid + self.block_size - 1) // self.block_size)
        budget = self.s.max_num_scheduled_tokens - self.s.max_num_running_reqs + 1
        # Under a full accept, keep only the old prefix that must survive so
        # accepted inputs, the bonus and extra replay fit one ordinary forward.
        missing = max(0, context + candidates + 1 - budget)
        return min(held, (missing + self.block_size - 1) // self.block_size)

    def _ready_reclaim_urgency(self, rid, now):
        history = getattr(self, "_draft_deadline", None)
        age = history.delivery_age(rid, now) if history else None
        if age is None:
            return 0.
        overdue = max(0., age / getattr(self, "_joint_prefill_tpot", history.budget_s) - 1.)
        return min(self.block_size, overdue * history.last_delivery[rid][1])

    def _fund_blocked_resident_draft(self, request, extra, cap, *, same_window=False,
                                     first_draft=False, packed_decode=False):
        """Try READY-only recovery after the ordinary Draft plan was actually denied."""
        from vllm.v1.spec_decode.cdb_av_staged_prefill import (
            ReadySuffix, exact_draft_funding_plan, ready_funding_plan,
        )

        if not self.progress_kv_enabled or not self._uses_mixed_prefill or not extra:
            return False
        rid = request.request_id
        claims = self._safe_kv_claims()
        pin = self._live_progress_id(claims)
        owners = {claim.request_id: claim for claim in claims}
        free = (self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
                self.draft_pool.get_num_free_blocks())
        exact = getattr(self, "_exact_reclaim_deficit", False)
        if exact and extra <= free[1]:
            return False
        margin = self._kv_progress_margin()
        def verify_growth(req, candidates, record=None):
            # Joint Verify allocates the actual query and any folded cache debt.
            if exact:
                extra_query = self.target_rebuild_inputs(req.request_id, record or {})
            else:
                extra_query = (self._verify_cache_debt.get(req.request_id, 0) if same_window
                               else self.s.num_lookahead_tokens)
            end = min(self.s.max_model_len, req.num_computed_tokens + candidates + 1
                      + extra_query)
            return max(0, (end+self.block_size-1)//self.block_size - owners[req.request_id].target)
        offers, exact_offers = [], []
        now = time.monotonic() if exact else 0.
        window_ready = self._window_ready_offers() if same_window else {}
        for did, row in (self.ready | window_ready).items():
            req = self.s.requests.get(did)
            fresh = did in window_ready
            pages = (self.leases if fresh else self.cached_leases).get(did)
            if (not pages or did not in owners or req is None or req.is_finished()
                    or (not fresh and did in self.leases) or did in self.inflight
                    or did == pin or 'kv_valid_upto' in row
                    or any(b.ref_cnt != 1 or b.is_null for b in pages)):
                continue
            candidates = row["candidate_count"] if fresh else len(row["tokens"])
            if not candidates:
                continue
            terminal = req.max_tokens - req.num_output_tokens == 1
            keep = self._packed_ready_keep_floor(
                row['context_tokens'], candidates, len(pages), terminal)
            expendable = len(pages) - keep
            if expendable > 0:
                growth = verify_growth(req, candidates, row)
                offers.append((did, expendable, growth))
                if exact:
                    valid = row["context_tokens"] + candidates - 1
                    priority = 0. if terminal else self._ready_reclaim_urgency(did, now)
                    offer = ReadySuffix(did, len(pages), expendable, 0 if terminal else valid, priority)
                    exact_offers.append((offer, growth, 0 if terminal else valid + 2))
        if exact:
            receiver_growth = verify_growth(request, 1 if first_draft else cap)
            plan = exact_draft_funding_plan(
                free, claims, rid, extra, exact_offers, block=self.block_size, progress=pin,
                target_growth=receiver_growth, budget=self.s.max_num_scheduled_tokens,
                capacity=self.s.max_num_running_reqs, packed_decode=packed_decode)
        else:
            plan = ready_funding_plan(free, claims, rid, extra, offers, margin=margin,
                                      progress=pin, target_growth=verify_growth(request,cap))
        marker = (request.num_tokens, extra, bool(self.ready), bool(offers), bool(plan))
        if same_window:
            logger.info('[CDB_WINDOW_READY_FUNDING] %s', json.dumps(dict(
                receiver=rid, position=request.num_tokens, window=self.window,
                step=self._p3_steps, donors=list(window_ready), offers=offers, plan=plan,
                free=free, physical=extra > free[1])))
        if getattr(request, '_cdb_ready_funding_offer', None) != marker:
            request._cdb_ready_funding_offer = marker
            exact_quote = dict(target_growth=receiver_growth, packed_decode=packed_decode) if exact else {}
            logger.info('[CDB_DRAFT_FUNDING_OFFER] %s', json.dumps(dict(
                id=rid, position=request.num_tokens, extra=extra, free=free, ready=len(self.ready),
                offers=offers, plan=plan, pin=pin, physical=extra>free[1], **exact_quote)))
        if not plan:
            return False
        for did, keep in plan:
            row = window_ready[did] if did in window_ready else self.ready[did]
            ack = self._ack_ready_suffix(
                did, keep, physical_requirement=None, window_ready=window_ready.get(did))
            if ack is None:
                raise RuntimeError('Prechecked READY Draft funding lost ownership')
            tokens = ack["tokens"] if did in window_ready else row["tokens"]
            discarded = row['context_tokens'] + len(tokens) - 1 - ack['valid_inputs']
            if discarded > 0 and getattr(self, "_packed_ready_recovery", False):
                row['packed_ready_recovery'] = True
            if did in window_ready:
                self._window_ready_trims[did] = row | {"tokens": tokens}
            logger.info('[CDB_DRAFT_FUNDING_ACK] %s', json.dumps(dict(
                donor=did, receiver=rid, keep=keep, pages=ack['released'],
                terminal=self.s.requests[did].max_tokens-self.s.requests[did].num_output_tokens==1,
                valid=ack['valid_inputs'], discarded_valid_inputs=discarded,
                position=request.num_tokens, same_window=did in window_ready)))
        if not self.draft_allocation_fits_kv(request, extra):
            raise RuntimeError('Post-ACK Draft funding proof changed')
        return True

    def trim_ready_draft_pages(self, rid, keep, required_draft_pages):
        """Release a READY Draft suffix against an actual physical shortage.

        The caller must establish a benefit for the proposed next action.
        Check the current proof and ownership again before sending the RPC.
        """
        return self._ack_ready_suffix(rid, keep, physical_requirement=required_draft_pages)

    def _ack_ready_suffix(self, rid, keep, *, physical_requirement, window_ready=None):
        """Detach an exclusive suffix after a physical or joint action check."""
        from dataclasses import replace
        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

        fresh = window_ready is not None
        if (not self.progress_kv_enabled or not self._uses_mixed_prefill
                or self.audit_leases or (not fresh and rid in self.leases)
                or rid in self.inflight):
            return None
        ready = window_ready if fresh else self.ready.get(rid)
        holdings = self.leases if fresh else self.cached_leases
        blocks = holdings.get(rid)
        if (ready is None or not blocks or 'kv_valid_upto' in ready
                or type(keep) is not int or not 0 <= keep < len(blocks)):
            return None
        claims = self._safe_kv_claims()
        pin = self._live_progress_id(claims)
        if rid == pin or not any(c.request_id == rid and c.draft == len(blocks) for c in claims):
            return None
        target_free = self.s.kv_cache_manager.block_pool.get_num_free_blocks()
        draft_free = self.draft_pool.get_num_free_blocks()
        released = len(blocks) - keep
        if physical_requirement is not None and not draft_free < physical_requirement <= draft_free + released:
            return None
        revised = [replace(c, draft=keep) if c.request_id == rid else c for c in claims]
        if progress_sequence(
                target_free, draft_free + released, revised,
                margin=self._kv_progress_margin(), progress=pin) is None:
            return None
        self.draft_pool.validate_owned(blocks)
        ids = [page.block_id for page in blocks]
        count = ready['candidate_count'] if fresh else len(ready['tokens'])
        expected = dict(
            request=rid, fingerprint=ready['fingerprint'], kept=ids[:keep],
            released=ids[keep:],
            valid_inputs=min(keep * self.block_size,
                             ready['context_tokens'] + count - 1))
        payload = dict(request=rid, fingerprint=ready['fingerprint'], blocks=ids,
                       keep=keep, candidates=None if fresh else ready['tokens'])
        if fresh:
            payload.update(window=self.window, step=self._p3_steps, candidate_count=count)
            expected.update(window=self.window, step=self._p3_steps)
        start_ns = time.monotonic_ns()
        ack = self.rpc('trim_ready_pages', payload)
        ack_ns = time.monotonic_ns()
        if fresh:
            tokens = ack.get('tokens')
            if not isinstance(tokens, list) or len(tokens) != count or any(
                    type(token) is not int or token < 0 for token in tokens):
                raise RuntimeError('Invalid Worker READY trim candidates')
            expected['tokens'] = tokens
        if ack != expected:
            raise RuntimeError('Worker READY trim acknowledgement mismatch')
        self.draft_pool.free_blocks(blocks[keep:])
        holdings[rid] = blocks[:keep]
        ready['kv_valid_upto'] = ack['valid_inputs']
        emit('p2_ready_draft_trim', req_id=rid, keep=keep, released=ack['released'],
             kv_valid_upto=ack['valid_inputs'], ack_ns=ack_ns,
             ack_wall_ns=ack_ns - start_ns, same_window=fresh)
        return ack

    def discard_cached(self,ids,reason):
        if not ids:return
        observe = getattr(self, "_staged_prefill_shadow", False)
        if observe:
            start_ns = time.monotonic_ns()
        ack=self.rpc('drop',{'ids':ids})
        if ack['dropped']!=ids:raise RuntimeError('Cache drop acknowledgement mismatch')
        if observe:
            ack_ns = time.monotonic_ns()
            released = {}
        for rid in ids:
            # Keep the cache ownership record until validation and allocator
            # release both succeed. This makes failed cleanup retryable/auditable.
            bs=self.cached_leases[rid]
            if any(b.ref_cnt!=1 or b.is_null for b in bs):
                raise RuntimeError('Cached lease ownership lost')
            self.draft_pool.free_blocks(bs)
            self.cached_leases.pop(rid)
            self.commits.pop(rid,None)
            emit('reuse_lease_release',req_id=rid,reason=reason,blocks=[b.block_id for b in bs])
            if observe:
                released[rid] = len(bs)
        if observe:
            logger.info("[CDB_STAGED_PREFILL] %s", json.dumps(dict(
                event="natural_cached_release", reason=reason,
                at_ns=time.monotonic_ns(), ack_ns=ack_ns, rpc_start_ns=start_ns,
                released=released, draft_free=self.draft_pool.get_num_free_blocks())))

    def reconcile(self):
        meter = getattr(self, "_cycle_service", None)
        measure = meter and meter.scheduled is None and meter.dispatched is None
        if measure:
            started = time.monotonic_ns()
        super().reconcile()
        invalid=[rid for rid in self.cached_leases if rid not in self.s.requests
            or self.s.requests[rid].is_finished() or self.s.requests[rid].status!=RequestStatus.RUNNING]
        self.discard_cached(invalid,'ended_or_preempted')
        committed = getattr(self, '_target_committed_slots', None)
        if committed:
            for rid in tuple(committed):
                if rid not in self.s.requests:
                    del committed[rid]
        debt = getattr(self, "_verify_cache_debt", {})
        for rid in tuple(debt):
            if rid not in self.s.requests:
                del debt[rid]
        waiting = getattr(self, "_target_page_wait", {})
        for rid in tuple(waiting):
            if rid not in self.ready:
                del waiting[rid]
        if getattr(self, "_draft_deadline", None) is not None:
            states = self._draft_deadline.last_commit
            for rid in tuple(states):
                request = self.s.requests.get(rid)
                if request is None or request.is_finished():
                    self._draft_deadline.forget(rid)
                    if getattr(self, "_mixed_prefill_budgets", ()):
                        self._mixed_prefill_first.pop(rid, None)
                        self._delivery_ack.pop(rid, None)
                        cost = self._delivery_cost.pop(rid, None)
                        if cost is not None:
                            logger.info("[CDB_DELIVERY_DOMAINS] %s", json.dumps(dict(
                                id=rid, seconds=cost["seconds"], intervals=cost["count"],
                                output=cost["output"], missed=cost["missed"],
                                peer_targets=cost["peers"], first_ttft=cost["first_ttft"])))
                        self._first_delivery_moves.pop(rid, None)
                        self._continuation_draft.pop(rid, None)
                        getattr(self, "_verified_depths", {}).pop(rid, None)
                        self._best_delivery_pace.pop(rid, None)
                        self._mixed_prefill_awaiting_verify.discard(rid)
        if getattr(self, "_joint_prefill_delivery", False):
            self._joint_prefill_deferred.difference_update(
                rid for rid in tuple(self._joint_prefill_deferred) if rid not in self.s.requests)
        if getattr(self, "_prefill_draft_handoff", False):
            for rid in tuple(self._first_target_commit):
                if rid not in self.s.requests:
                    del self._first_target_commit[rid]
        if getattr(self, "_priced_prefill_draft", False):
            for observations in (self._first_draft_started, self._first_draft_ready):
                for rid in tuple(observations):
                    if rid not in self.s.requests:
                        del observations[rid]
        if getattr(self, "_target_batch_cost", None) is not None:
            self._mixed_price_deferred.intersection_update(self.s.requests.keys())
        if getattr(self, "_two_target_order_pricing", False):
            for head, quote in tuple(self._target_orders_pending.items()):
                other = head if quote["verify_first"] else quote["extra"]
                if other not in self.s.requests:
                    del self._target_orders_pending[head]

        if meter and meter.awaiting_extension:
            for rid, (req, _) in tuple(meter.awaiting_extension.items()):
                if self.s.requests.get(rid) is not req or req.is_finished():
                    del meter.awaiting_extension[rid]
        if measure:
            meter.charge("reconcile", started)

    def finish_window(self):
        super().finish_window()
        self.__dict__.pop("_priced_draft_episode", None)
        self.__dict__.pop("_mixed_price_episode", None)
        if not getattr(self, "_joint_draft_boundary_shadow", False):
            return
        priced = self.__dict__.pop("_draft_delivery_priced", None)
        if priced is not None and priced[0] == self.window:
            self._draft_delivery_boundary = (
                self.window, priced[1], self._p3_steps, self._online_end_reason,
            )
        else:
            self.__dict__.pop("_draft_delivery_boundary", None)

    def _observe_target_shape(self, output):
        verify = output.scheduled_spec_decode_tokens
        if (getattr(self, "_draft_deadline", None) is None or not verify):
            return
        measure_rows = (getattr(self, "_joint_phase_delivery_shadow", False)
                        or getattr(self, "_priced_prefill_draft", False)
                        or getattr(self, "_mixed_prefill_budgets", None))
        rows = len(verify) if measure_rows and len(verify) == len(output.num_scheduled_tokens) else None
        self._draft_deadline.begin_target(time.monotonic(), rows)

    def before_target(self,output):
        self.__dict__.pop("_mixed_price_episode", None)
        priced_target = self.__dict__.pop("_mixed_price_target", None)
        if priced_target is not None:
            head, planned, window = priced_target
            actual = tuple(output.scheduled_spec_decode_tokens)
            prefill = tuple(output.num_scheduled_tokens.keys()-output.scheduled_spec_decode_tokens.keys())
            logger.info("[CDB_PRICED_TARGET_MIX_EXECUTED] %s", json.dumps(dict(
                id=head, planned=planned, verify=actual, prefill=prefill, window=self.window,
                matched=window == self.window and set(actual) == set(planned) and not prefill)))
        episode = getattr(self, "_priced_draft_episode", None)
        if episode is not None and episode[0] > self.window:
            self.__dict__.pop("_priced_draft_episode", None)
            self.__dict__.pop("_prefill_draft_priority", None)
        super().before_target(output)
        if getattr(self, "_mixed_prefill_budgets", ()):
            tokens, verify = output.num_scheduled_tokens, output.scheduled_spec_decode_tokens
            prefill = tokens.keys() - verify.keys()
            if getattr(self, "_verify_order", None):
                self._observe_verify_order(verify)
            self._record_retained_verify(verify, prefill)
            chunk = self.__dict__.pop("_chunk_offer", None)
            for rid in prefill:
                req = self.s.requests[rid]
                if req.num_prompt_tokens <= self.s.max_num_scheduled_tokens or req.num_output_tokens:
                    continue
                offer = chunk if chunk and chunk["head"] == rid else None
                matched = bool(offer and set(offer["verify"]) == set(verify)
                               and tokens[rid] == offer["first"] and offer["window"] == self.window)
                if matched:
                    self._mixed_prefill_awaiting_verify.add(offer["displaced"])
                logger.info("[CDB_LONG_PROMPT_STEP] %s", json.dumps(dict(
                    head=rid, epoch=self.target_epoch, prompt=req.num_prompt_tokens,
                    inputs=tokens[rid], batch=dict(tokens), verify=list(verify),
                    offer=offer, matched=matched, at=time.time())))
            retained = self.__dict__.pop("_overlap_offer", None)
            if retained and retained["window"] == self.window:
                proposed = {*retained["verify"], retained["retained"]}
                logger.info("[CDB_MIXED_OVERLAP] %s", json.dumps(dict(
                    retained, actual=list(verify), prefill=sorted(prefill),
                    matched=proposed == set(verify) and not prefill)))
            offer = self.__dict__.pop("_cohort_offer", None)
            if offer and offer["window"] == self.window:
                matched = set(offer["verify"]) == set(verify) and prefill == {offer["head"]}
                if matched:
                    self._mixed_prefill_awaiting_verify.add(offer["displaced"])
                logger.info("[CDB_COHORT_PREFILL] %s", json.dumps(dict(offer, matched=matched)))
            exchange = self.__dict__.pop("_continuation_target", None)
            if exchange and exchange[0]["window"] == self.window and set(exchange[1]) == set(verify):
                self._confirm_continuation(exchange[0])
            quote = self.__dict__.pop("_mixed_prefill_quote", None)
            self.__dict__.pop("_mixed_prefill_observation", None)
            arrival = self.__dict__.pop("_arrival_turn", None)
            if arrival and arrival["window"] == self.window:
                logger.info("[CDB_ARRIVAL_TARGET] %s", json.dumps(dict(
                    arrival, verify=list(verify), prefill=sorted(prefill),
                    served=arrival["head"] in prefill)))
            if len(prefill) == 1:
                head, = prefill
                request = self.s.requests[head]
                if not request.num_output_tokens and tokens[head] == request.num_prompt_tokens:
                    shape = len(verify), (tokens[head] - 1) // 64
                    self._mixed_prefill_observation = head, shape, time.monotonic()
                    if quote and quote["head"] == head and set(quote["verify"]) == set(verify):
                        self._mixed_prefill_awaiting_verify.add(quote["displaced"])
                        logger.info("[CDB_MIXED_PREFILL_DEADLINE_EXECUTED] %s", json.dumps(quote))
        if getattr(self, "_skip_repeat_empty_target", False):
            self._remember_empty_target(output)
        boundary = self.__dict__.pop("_draft_delivery_boundary", None)
        if boundary is not None:
            window, priced_step, step, reason = boundary
            logger.info("[CDB_DRAFT_BOUNDARY_TARGET] %s", json.dumps(dict(
                window=window, priced_step=priced_step, step=step, reason=reason,
                verify=list(output.scheduled_spec_decode_tokens),
                prefill=sorted(output.num_scheduled_tokens.keys()
                               - output.scheduled_spec_decode_tokens.keys()),
                at_ns=time.monotonic_ns())))
        allocation = self.__dict__.pop("_target_release_allocation", None)
        self.__dict__.pop("_target_release_ticket", None)
        if allocation is not None:
            rid, released_at, reserved_at = allocation
            if rid not in output.scheduled_spec_decode_tokens:
                raise RuntimeError("Target page handoff was reserved without a Verify")
            logger.info("[CDB_TARGET_RELEASE_TO_FORWARD] %s", json.dumps(dict(
                id=rid, released_at_ns=released_at, reserved_at_ns=reserved_at,
                dispatch_ready_at_ns=time.monotonic_ns())))
        for rid in output.scheduled_spec_decode_tokens:
            record = self.inflight[rid]
            rebuild = self.target_rebuild_inputs(rid, record)
            if rebuild:
                logger.info("[CDB_TARGET_FOLDED_REBUILD] %s", json.dumps(dict(
                    id=rid, rebuild=rebuild,
                    deferred_inputs=getattr(self, "_verify_cache_debt", {}).get(rid, 0),
                    candidates=len(record["tokens"]),
                    query=output.num_scheduled_tokens[rid], at_ns=time.monotonic_ns())))
        self._observe_target_shape(output)
        if getattr(self, "_target_batch_cost", None) is not None:
            from vllm.v1.spec_decode.cdb_av_draft_deadline import TargetBatchObservation

            verify = tuple(output.scheduled_spec_decode_tokens)
            tokens = output.num_scheduled_tokens
            prefill = tuple(tokens.keys()-output.scheduled_spec_decode_tokens.keys())
            self.__dict__.pop("_target_batch_observation", None)
            ordered = getattr(self, "_two_target_order_pricing", False)
            if (verify or (ordered and prefill)) and len(prefill) <= 1 and all(
                    not self.s.requests[r].num_output_tokens for r in prefill):
                self._target_batch_observation = TargetBatchObservation(
                    verify, prefill, sum(tokens[r] for r in verify),
                    sum(tokens[r] for r in prefill), time.monotonic())
            if ordered:
                self._record_target_order_dispatch(verify, prefill)
        if meter := getattr(self, "_cycle_service", None):
            meter.dispatch(output)
        # The parent just validated a STRICT superset of these same pages,
        # including audit/replay/pending owners, refcounts and null blocks.
        # This is same-call reuse only: the parent still runs on EVERY call.
        if (getattr(self, "_reuse_parent_ownership_check", False)
                or self.model_domains_enabled):
            return
        owned=[b for rows in [*self.leases.values(),*self.cached_leases.values()] for b in rows]
        ids=[b.block_id for b in owned]
        formal={b for req in self.s.running for group in self.s.kv_cache_manager.get_block_ids(req.request_id) for b in group}
        if len(set(ids))!=len(ids) or formal.intersection(ids) or any(b.ref_cnt!=1 for b in owned):
            raise RuntimeError('Reuse cached/active KV ownership collision')

    def _record_target_order_dispatch(self, verify, prefill):
        quote = self.__dict__.pop("_target_order_quote", None)
        if quote is None or quote["window"] != self.window:
            return
        head = quote["head"]
        expected_verify, expected_prefill = (
            (quote["pure"], ()) if quote["verify_first"] else (quote["mixed"], (head,)))
        if set(expected_verify) == set(verify) and expected_prefill == prefill:
            self._target_orders_pending[head] = quote | dict(observed_forwards=0, observed_output=0)

    def committed(self,req,drafts,generated):
        record=self.inflight.get(req.request_id)
        super().committed(req,drafts,generated)
        if (meter := getattr(self, "_cycle_service", None)) and meter.awaiting_extension:
            ack = meter.awaiting_extension.pop(req.request_id, None)
            if ack and ack[0] is req and drafts and len(drafts) == ack[1]:
                meter.extensions["verified"] += 1
                if generated and len(generated) > len(drafts):
                    meter.extensions["accepted_with_bonus"] += 1
        if getattr(self, "_mixed_prefill_budgets", ()) and drafts and generated:
            if hasattr(self, "_verified_depths"):
                depths = self._verified_depths
                if req.request_id not in depths:
                    depths[req.request_id] = deque(maxlen=self.max_k)
                depths[req.request_id].append(len(drafts))
            lengths = self._observed_draft_lengths
            lengths[len(drafts)] = lengths.get(len(drafts), 0) + 1
            self._mixed_prefill_awaiting_verify.discard(req.request_id)
            stream = self._mixed_prefill_first.get(req.request_id)
            if stream is not None:
                samples = stream[2]
                now = time.monotonic()
                self._observe_delivery_cost(req.request_id, samples[-1][0], record, now, len(generated))
                samples.append((now, req.num_output_tokens + len(generated)))
                if len(samples) == samples.maxlen:
                    start, old = samples[0]
                    end, new = samples[-1]
                    if new > old and end > start:
                        pace = (end - start) / (new - old)
                        best = self._best_delivery_pace
                        best[req.request_id] = min(pace, best.get(req.request_id, pace))
        if getattr(self, "_mixed_prefill_budgets", ()) and generated and not drafts and not req.num_output_tokens:
            now = time.monotonic()
            elapsed = time.time() - req.arrival_time
            possible = tuple(tpot for ttft, tpot in self._mixed_prefill_budgets if elapsed <= ttft)
            if possible:
                samples = deque([(now, len(generated))], maxlen=self.max_k + 1)
                self._mixed_prefill_first[req.request_id] = now, min(possible), samples
                self._delivery_cost[req.request_id] = self._new_delivery_cost(elapsed)
            sample = getattr(self, "_mixed_prefill_observation", None)
            if sample is not None and sample[0] == req.request_id:
                _, shape, started = self.__dict__.pop("_mixed_prefill_observation")
                observed = now - started
                if observed > 0:
                    count, previous = self._mixed_prefill_cost.get(shape, (0, observed))
                    self._mixed_prefill_cost[shape] = count + 1, self._draft_deadline._mean(previous, observed)
        if (getattr(self, "_prefill_draft_handoff", False)
                and not drafts and generated and not req.num_output_tokens):
            self._first_target_commit[req.request_id] = time.monotonic_ns()
        if getattr(self, "_draft_deadline", None) is not None and generated:
            self._draft_deadline.observe_commit(
                req.request_id, time.monotonic(), len(drafts or ()), len(generated),
            )
            if drafts and getattr(self, "_priced_prefill_draft", False):
                first = self._first_draft_ready.pop(req.request_id, None)
                if first is not None:
                    self._draft_deadline.observe_first_draft(*first, len(drafts), len(generated))
                    prefix, elapsed, steps = first
                    logger.info("[CDB_FIRST_DRAFT_PRICE_SAMPLE] %s", json.dumps(dict(
                        id=req.request_id, prefix=prefix, elapsed_ms=elapsed*1000,
                        steps=steps, proposed=len(drafts), committed=len(generated))))
        if req.is_finished():
            if req.request_id in self.cached_leases:
                self.discard_cached(
                    [req.request_id], "aborted_during_verification"
                )
            return
        if record is None:return
        if (getattr(self, "_combined_prefill_reclaim", False)
                or getattr(self, "_target_verify_deferred_cache", False)) and generated:
            self._target_committed_slots[req.request_id] = max(0, len(drafts) - len(generated) + 1)
            getattr(self, "_verify_cache_debt", {}).pop(req.request_id, None)
        if req.request_id not in self.cached_leases:raise RuntimeError('Verified request lost its cache lease')
        a=len(generated)-1
        self.commits[req.request_id]=dict(
            source_fp=record['fingerprint'],
            old_prefix=list(record['old_prefix']),
            drafts=list(drafts),
            generated=list(generated),
            branch='all' if a==len(drafts) else ('zero' if a==0 else 'partial'),
            accepted=a,
            k=len(drafts),
        )
        if 'kv_valid_upto' in record:
            self.commits[req.request_id]['kv_valid_upto'] = record['kv_valid_upto']
        if record.get('packed_ready_recovery'):
            self.commits[req.request_id]['packed_ready_recovery'] = True

    def _rollback_allocations(self, allocations):
        """Free temporary allocations, retaining ownership records on failure."""
        pool=self.draft_pool
        for blocks in allocations:
            if not blocks:
                continue
            try:
                if any(b.is_null or b.ref_cnt != 1 for b in blocks):
                    raise RuntimeError('P2 temporary allocation ownership lost during rollback')
                pool.free_blocks(blocks)
            except BaseException:
                # Do not silently lose block IDs if validation/free fails.
                self.pending_allocations.append(list(blocks))

    def plans(self):
        meter = getattr(self, "_cycle_service", None)
        if meter:
            started = time.monotonic_ns()
        result = self._plan_rows()
        if meter:
            meter.charge("draft_plan" if result else "empty_plan", started)
        return result

    def _plan_rows(self):
        plans=[];planned_prefill_tokens=0;pool=self.draft_pool
        requests = self.draft_plan_requests()
        if not requests:
            return plans
        refill_progress = getattr(self, '_kv_progress_request_id', None)
        fully_reserved = self.progress_kv_enabled and self._complete_domain_reservations_fit()
        if fully_reserved:
            # For a fixed resident set, actual growth decreases free and total
            # remaining need by the same amount. This mode remains fully
            # reserved throughout this planning call; no pin slot is needed.
            refill_progress = None
        ordered = self._deadline_draft_order(requests, refill_progress)
        swapped_id = ordered[self._cdb_admit_limit - 1].request_id if ordered is not requests else None
        previous = ordered
        ordered = self._first_delivery_order(previous)
        exchange = None
        limit = self._cdb_admit_limit
        if (ordered is previous and getattr(self, "_mixed_prefill_budgets", None)
                and self.draft_wait_enabled and limit and limit < len(ordered)):
            ids = [req.request_id for req in ordered]
            exchange = self._continuation_swap(ids[:limit], ids[limit:], ready=False)
            if exchange:
                ordered = list(previous)
                i, j = ids.index(exchange["id"]), ids.index(exchange["displaced"])
                ordered[i], ordered[j] = ordered[j], ordered[i]
        if ordered is not previous and not exchange:
            slot = self._cdb_admit_limit - 1
            moved = ordered[slot].request_id
            displaced = previous[slot].request_id
        for req in ordered:
            if (self._cdb_admit_limit is not None
                    and len(plans) >= self._cdb_admit_limit):
                break
            rid=req.request_id
            if (rid in self.leases or rid in self.ready or rid in self.inflight or req.status!=RequestStatus.RUNNING
                    or req.is_finished() or not req.num_output_tokens or req.spec_token_ids
                    or not self.has_confirmed_draft_context(req)):continue
            if self.progress_kv_enabled:
                from vllm.v1.spec_decode.cdb_av_kv_progress import can_refill_with_progress
                active = getattr(self, '_draft_admission_active_ids', self.carry)
                if not can_refill_with_progress(
                        self.s.max_num_running_reqs, active,
                        [plan['req_id'] for plan in plans], rid,
                        progress=refill_progress):
                    continue
            reason = self.unsupported_reason(req)
            if reason is not None:
                emit(
                    'p2_skip_unsupported',
                    window=self.window,
                    req_id=rid,
                    reason=reason,
                )
                continue
            ctx = RefillQueue.context(req) if self.acceptance_replay else None
            cap, k_source = self.resolve_k_cap(req, ctx)
            if cap == 0:
                continue  # Cached leases follow existing finish/preempt cleanup.
            cached_owner = self.cached_leases.get(rid)
            cached = cached_owner if cached_owner is not None else []
            from vllm.v1.spec_decode.cdb_av_config import (
                can_verify_ready_tokens,
            )
            if not can_verify_ready_tokens(
                cap, self.s.max_num_scheduled_tokens
            ):
                self.discard_cached(
                    [rid] if cached_owner is not None else [], "target_verify_token_budget"
                )
                emit(
                    "p2_skip_target_verify_budget",
                    window=self.window,
                    req_id=rid,
                    k_cap=cap,
                    required_tokens=cap + 1,
                    target_token_budget=self.s.max_num_scheduled_tokens,
                )
                continue
            if req.num_tokens+cap>=self.s.max_model_len:
                self.discard_cached([rid] if cached_owner is not None else [],'length_limit');continue

            if ctx is None:
                ctx=RefillQueue.context(req)
            prefix=list(req.prompt_token_ids)+list(req.output_token_ids)
            commit=self.commits.get(rid) if cached_owner is not None else None
            reuse_start=0
            reuse_reason="no_cached_lease"
            if commit is not None:
                old_prefix, drafts = commit["old_prefix"], commit["drafts"]
                reuse_start, reuse_reason, reuse_detail = reuse_span_diagnostic(
                    _PROJECTED_INPUTS, prefix, old_prefix, drafts, commit,
                )
                reuse_start = min(reuse_start, commit.get('kv_valid_upto', reuse_start))
            else:
                reuse_detail = "no_prior_commit"
            prefill_cost=len(prefix)-reuse_start
            emit(
                "p2_reuse_plan",
                window=self.window,
                req_id=rid,
                reused_tokens=reuse_start,
                prefill_tokens=prefill_cost,
                reason=reuse_reason,
                detail=reuse_detail,
            )
            token_limit = self._cdb_admit_token_limit
            budget = self.s.max_num_scheduled_tokens
            charge = prefill_cost
            if (commit and commit.get('packed_ready_recovery')
                    and planned_prefill_tokens + prefill_cost > (
                        token_limit if token_limit is not None else budget - self.s.max_num_running_reqs + 1)):
                continue
            if (os.getenv('CDB_AV_CHUNKED_DRAFT_PREFILL') == '1'
                    and token_limit and prefill_cost > token_limit):
                if plans or (commit and commit.get('packed_ready_recovery')):
                    continue
                charge = token_limit
            if charge > budget:
                self.discard_cached([rid] if cached_owner is not None else [], "prefill_token_limit")
                emit(
                    "p2_skip_prefill_too_large",
                    window=self.window,
                    req_id=rid,
                    prefill_tokens=prefill_cost,
                    target_token_budget=self.s.max_num_scheduled_tokens,
                )
                continue

            from vllm.v1.spec_decode.cdb_av_config import (
                can_admit_prefill_tokens,
            )
            if not can_admit_prefill_tokens(
                planned_prefill_tokens,
                charge,
                token_limit,
                self.s.max_num_scheduled_tokens,
            ):
                emit(
                    "p2_defer_prefill_budget",
                    window=self.window,
                    req_id=rid,
                    prefill_tokens=prefill_cost,
                    planned_tokens=planned_prefill_tokens,
                    token_limit=token_limit,
                    target_token_budget=self.s.max_num_scheduled_tokens,
                )
                continue

            audit=os.getenv('CDB_AV_REUSE_VALIDATE','0')=='1'
            packed_recovery = getattr(self, "_packed_ready_recovery", False) and not audit
            on_demand = packed_recovery and getattr(self, "_draft_on_demand", False)
            necessary_inputs = req.num_tokens if on_demand else req.num_tokens + cap - int(packed_recovery)
            n = (necessary_inputs + self.block_size - 1) // self.block_size
            extra = max(0, n - len(cached))
            alloc_floor = extra + (n if audit else 0) + self._kv_progress_margin()
            short = ((not packed_recovery or extra > 0)
                     and pool.get_num_free_blocks() < alloc_floor)
            # Transferring a resident lease with zero growth cannot change the
            # just-proved joint balance. Keep all real growth and audit checks.
            unchanged = fully_reserved and on_demand and not extra and cached_owner is not None
            denied = short or (self.safe_kv_enabled and not unchanged
                               and not self.draft_allocation_fits_kv(req, extra))
            funded = False
            if denied:
                if (getattr(self, '_resident_draft_funding', False) and not audit
                        and prefill_cost + self.s.max_num_running_reqs - 1 <= budget):
                    if getattr(self, "_exact_reclaim_deficit", False):
                        funded = self._fund_blocked_resident_draft(
                            req, extra, cap, first_draft=commit is None and req.num_output_tokens == 1)
                    else:
                        funded = self._fund_blocked_resident_draft(req, extra, cap)
                if not funded:
                    local_cap = self._draft_cap_on_retained_pages(len(prefix), len(cached), cap) if packed_recovery else 0
                    if (local_cap and (not self.safe_kv_enabled
                                      or self.draft_allocation_fits_kv(req, 0))):
                        logger.info('[CDB_DRAFT_PAGE_CAP] %s', json.dumps(dict(
                            id=rid, position=req.num_tokens, cap=cap, local_cap=local_cap,
                            window=self.window, held=len(cached))))
                        cap, k_source = local_cap, 'draft_page_limit'
                        n, extra = len(cached), 0
                    else:
                        if short and not packed_recovery:
                            self.discard_cached([rid] if cached_owner is not None else [], 'capacity_fallback')
                        continue

            # Stage all fallible work before transferring cached lease ownership,
            # publishing an active lease, or consuming the commit certificate.
            new_blocks=[]
            audit_blocks=[]
            try:
                if extra:
                    new_blocks=pool.get_new_blocks(extra)
                    if len(new_blocks) != extra:
                        raise RuntimeError('P2 allocator returned an incomplete new lease')
                blocks=list(cached)+list(new_blocks)
                if len(blocks) < n:
                    raise RuntimeError('P2 staged lease has insufficient block capacity')
                if any(b.ref_cnt!=1 or b.is_null for b in blocks):
                    raise RuntimeError('P2 new lease not exclusive')
                if audit:
                    audit_blocks=pool.get_new_blocks(n)
                    if len(audit_blocks) != n:
                        raise RuntimeError('P2 allocator returned an incomplete audit lease')
                    if any(b.ref_cnt!=1 or b.is_null for b in audit_blocks):
                        raise RuntimeError('P2 audit lease not exclusive')
                plan=dict(req_id=rid,prefix=prefix,cap=cap,k_source=k_source,
                    blocks=[b.block_id for b in blocks],
                    audit_blocks=[b.block_id for b in audit_blocks],
                    reuse=bool(cached),commit=commit,**ctx)
                if packed_recovery:
                    plan['exact_draft_input_slots'] = True
                if on_demand:
                    plan['draft_on_demand'] = True
            except BaseException:
                self._rollback_allocations([audit_blocks,new_blocks])
                raise

            # Commit the staged ownership transition only after every allocation,
            # ownership check, context construction, and plan construction succeeds.
            if cached_owner is not None:
                if self.cached_leases.get(rid) is not cached_owner:
                    self._rollback_allocations([audit_blocks,new_blocks])
                    raise RuntimeError('P2 cached lease changed during plan staging')
                self.cached_leases.pop(rid)
            self.leases[rid]=blocks
            self.admit_draft_wait(rid)
            self.history_pages.update(b.block_id for b in blocks)
            self.contexts[rid]={'context':ctx,'computed':req.num_computed_tokens}
            if audit_blocks:
                self.audit_leases[rid]=audit_blocks
                self._audit_staged = True
            if commit is not None:
                self.commits.pop(rid,None)
            if rid == swapped_id:
                plan["deadline_reordered"] = True
            plans.append(plan)
            if funded:
                plan['ready_funded'] = True
                logger.info('[CDB_DRAFT_FUNDING_PLAN] %s', json.dumps(dict(
                    receiver=rid, position=req.num_tokens, window=self.window,
                    forward_inputs=prefill_cost, growth=extra, cap=cap)))
            planned_prefill_tokens+=prefill_cost
        if exchange:
            admitted = {plan["req_id"] for plan in plans}
            if exchange["id"] in admitted and exchange["displaced"] not in admitted:
                self._continuation_draft[exchange["id"]] = exchange
        if getattr(self, "_mixed_prefill_first", None):
            for plan in plans:
                rid = plan["req_id"]
                if rid in self._mixed_prefill_first and self.s.requests[rid].num_output_tokens == 1:
                    shifted = (not exchange and ordered is not previous and rid == moved
                               and all(row["req_id"] != displaced for row in plans))
                    self._first_delivery_moves[rid] = displaced if shifted else None
        return plans

    def _observe_first_delivery_step(self, result):
        for rid in tuple(self._first_delivery_moves):
            if result["progress"].get(rid, 0) > 0:
                displaced = self._first_delivery_moves.pop(rid)
                if displaced is not None:
                    self._mixed_prefill_awaiting_verify.add(displaced)
                started = self._mixed_prefill_first[rid][0]
                logger.info("[CDB_FIRST_DELIVERY_DRAFT] %s", json.dumps(dict(
                    id=rid, displaced=displaced, window=self.window, elapsed=time.monotonic() - started)))

    def _window_ready_offers(self):
        window, step, counts = getattr(self, "_window_ready_counts", (None, None, {}))
        if (window, step) != (self.window, self._p3_steps):
            return {}
        return {
            rid: {**self.contexts[rid]["context"], "candidate_count": count}
            for rid, count in counts.items()
            if rid in self.leases and rid in self.contexts and rid not in self._window_ready_trims
        }

    def _publish_window_ready_trims(self, boundary):
        trims = self._window_ready_trims
        records = [record for record in boundary["records"] if record["req_id"] in trims]
        if {record["req_id"] for record in records} != trims.keys() & self.leases.keys():
            raise RuntimeError("Worker boundary lost an owned READY trim")
        for record in records:
            trim = trims[record["req_id"]]
            if any(record[key] != trim[key] for key in ("tokens", "fingerprint", "context_tokens")):
                raise RuntimeError("Worker boundary changed acknowledged READY trim candidates")
        for record in records:
            trim = trims[record["req_id"]]
            record["kv_valid_upto"] = trim["kv_valid_upto"]
            if trim.get("packed_ready_recovery"):
                record["packed_ready_recovery"] = True
        trims.clear()

    def _prepare_next_draft_pages(self, temporary=None):
        previous_window, progress = getattr(self, "_demand_draft_progress", (None, {}))
        if previous_window != self.window:
            progress = {rid: state["progress"] for rid, state in self.carry.items()}
        candidates = []
        backed_peer = False
        pin = getattr(self, "_kv_progress_request_id", None)
        for rid, count in progress.items():
            if count < 1 or rid not in self.leases:
                continue
            request = self.s.requests[rid]
            position = request.num_tokens - 1 + count
            if position >= len(self.leases[rid]) * self.block_size:
                if position != len(self.leases[rid]) * self.block_size:
                    raise RuntimeError("On-demand Draft skipped a physical page")
                candidates.append((rid, position, count))
            else:
                backed_peer = True
        if not candidates:
            return []
        candidates.sort(key=lambda item: item[0] != pin)
        same_window = (backed_peer and getattr(self, "_same_window_ready_funding", False)
                       and bool(self._window_ready_offers()))
        plan = []
        for rid, position, count in candidates:
            current = self.leases[rid]
            old = [b.block_id for b in current]
            request = self.s.requests[rid]
            fit = (self.draft_pool.get_num_free_blocks() > 0
                   and self.draft_allocation_fits_kv(request, 1))
            if not fit:
                verify_k = min(self.max_k, count + 1)
                if getattr(self, "_exact_reclaim_deficit", False):
                    fit = self._fund_blocked_resident_draft(
                        request, 1, verify_k, same_window=same_window, packed_decode=backed_peer)
                else:
                    fit = self._fund_blocked_resident_draft(request, 1, verify_k)
                    if not fit and same_window:
                        fit = self._fund_blocked_resident_draft(request, 1, verify_k, same_window=True)
            replacement = None
            if fit:
                block, = self.draft_pool.get_new_blocks(1)
                current.append(block)
                self.history_pages.add(block.block_id)
                replacement = block.block_id
            plan.append((rid, position, old, replacement))
        if (temporary is not None and backed_peer and previous_window == self.window
                and self.draft_pool.get_num_free_blocks() > 0):
            for index, (rid, position, old, replacement) in enumerate(plan):
                if replacement is not None:
                    continue
                request = self.s.requests[rid]
                count = progress[rid]
                # Pay only for a candidate the following exact Verify can use.
                query = count + 2 + self._verify_cache_debt.get(rid, 0)
                if (request.max_tokens - request.num_output_tokens <= count + 1
                        or request.num_computed_tokens + query > self.s.max_model_len - 1
                        or query > self.s.max_num_scheduled_tokens
                        or self.s.max_num_scheduled_tokens - self.s.max_num_running_reqs < 2
                        or not self.target_allocation_fits_kv(request, query, lookahead=0)):
                    continue
                block, = self.draft_pool.get_new_blocks(1)
                self.leases[rid].append(block)
                self.history_pages.add(block.block_id)
                plan[index] = rid, position, old, block.block_id
                temporary.update(request=rid, page=block.block_id, kv_valid_upto=position,
                                 count=count + 1)
                break
        return plan

    def _settle_temporary_draft_page(self, expected, status):
        rid = expected["request"]
        context = self.contexts[rid]["context"]
        ack = status.get("temporary_draft_ack") or {}
        tokens = ack.get("tokens")
        if (status["window"] != self.window or status["steps_completed"] != self._p3_steps + 1
                or rid not in status["ready_req_ids"] or rid in status["active_req_ids"]
                or status["progress"].get(rid) != expected["count"]
                or not isinstance(tokens, list) or len(tokens) != expected["count"]
                or any(type(token) is not int or token < 0 for token in tokens)):
            raise RuntimeError("Invalid temporary Draft page acknowledgement")
        valid = expected["kv_valid_upto"]
        proof = dict(request=rid, page=expected["page"], kv_valid_upto=valid,
                     fingerprint=context["fingerprint"], tokens=tokens)
        blocks = self.leases[rid]
        if (ack != proof or blocks[-1].block_id != expected["page"]
                or (len(blocks) - 1) * self.block_size != valid):
            raise RuntimeError("Temporary Draft page ownership acknowledgement mismatch")
        self.draft_pool.validate_owned(blocks[-1:])
        self.draft_pool.free_blocks(blocks[-1:])
        blocks.pop()
        self._window_ready_trims[rid] = {
            **context, "tokens": tokens, "kv_valid_upto": valid, "packed_ready_recovery": True}
        logger.info("[CDB_TEMPORARY_DRAFT_PAGE_RETURN] %s", json.dumps(dict(
            request=rid, page=expected["page"], k_actual=len(tokens), window=self.window,
            step=self._p3_steps + 1, recovery_inputs=1)))

    def _arrival_before_drain(self, status):
        """Price a spare first-token row at an acknowledged Draft boundary."""
        s = self.s
        capacity = s.max_num_running_reqs
        if (not s.waiting or len(s.running) > capacity
                or status.get("prefill_pending") or not status["active_req_ids"]
                or any(not r.num_output_tokens for r in s.running)):
            return False
        head = s.waiting.peek_request()
        age = time.time() - head.arrival_time
        history = self._draft_deadline
        step = history.draft_step_s
        if (age < 0 or age >= self._mixed_prefill_budgets[-1][0] or not step
                or not history.target_s or not self._observed_draft_lengths
                or head.status != RequestStatus.WAITING or head.has_encoder_inputs
                or head.lora_request is not None or head.num_computed_tokens or head.num_output_tokens):
            return False
        prompt = head.num_prompt_tokens
        threshold = s.scheduler_config.long_prefill_token_threshold
        if prompt <= 0 or (threshold and prompt > threshold):
            return False
        progress = status["progress"]
        fresh = {rid: progress[rid] for rid in status["ready_req_ids"]}
        ready = (*self.ready, *fresh)
        full = len(s.running) == capacity
        if full:
            # Active Draft rows stay frozen on Target. Require a real mixed
            # batch and account for every resident before using its spare row.
            cohort = (*ready, *status["active_req_ids"])
            if (not 0 < len(ready) < capacity or len(cohort) != capacity
                    or set(cohort) != {r.request_id for r in s.running}):
                return False
        # Estimate the longest remaining service, conditioning each row on
        # having survived its current depth. Never force a Worker stop.
        steps = 0.
        for rid in status["active_req_ids"]:
            depth = progress[rid]
            total = work = 0
            for k, n in self._observed_draft_lengths.items():
                if k > depth:
                    total += n
                    work += (k - depth) * n
            steps = max(steps, work / total if total else 1.)
        if ready:
            oldest = min(self._online_ready_since[r] if r in fresh else self.ready[r]["ready_at"]
                         for r in ready)
            steps = min(steps, max(0., (oldest + self._online_ready_wait - time.monotonic()) / step))
        service = self._first_token_service(prompt, len(ready))
        # Allow one observed step for the boundary and client handoff.
        soon = age + service + step
        later = soon + steps * step
        tier = next((t for t, _ in self._mixed_prefill_budgets if soon <= t < later), None)
        if tier is None or not self.target_refill_demand_allows():
            return False
        budget = s.max_num_scheduled_tokens - prompt
        if (budget < 0 or (ready and len(self._durable_verify_batch(
                ready, budget, worker_ready=fresh)) != len(ready))
                or not self.target_allocation_fits_kv(head, prompt, computed=0, lookahead=0)):
            return False
        self._arrival_turn = dict(window=self.window, head=head.request_id, age=age, tier=tier,
                                  soon=soon, later=later, draft_step=step, steps=steps,
                                  service=service, planned=ready, active=list(status["active_req_ids"]),
                                  full_cohort=full)
        return True

    def online_target_reason(self, status, admitted):
        reason = super().online_target_reason(status, admitted)
        if (reason == "prefill_wait" and getattr(self, "_settled_verify_admission", False)
                and self.s.waiting and all(req.num_output_tokens for req in self.s.running)):
            waiting = self.s.waiting.peek_request()
            if not self._can_supply_another_first_draft(waiting, self.draft_pool.get_num_free_blocks()):
                reason = None
        backed = getattr(self, "_draft_before_verify", None)
        if backed is not None and backed[0] == self.window and self._p3_steps >= 1:
            self._draft_before_verify = None
            if reason is None and any(rid in status["ready_req_ids"] for rid in backed[1]):
                reason = "draft_verify_ready"
        episode = getattr(self, "_priced_draft_episode", None)
        if (reason is None and episode is not None
                and episode[0] == self.window
                and (self.ready or status["ready_req_ids"])):
            if episode[2] in status["ready_req_ids"]:
                reason = "first_draft_quote_ready"
            elif self._p3_steps >= episode[1]:
                reason = "first_draft_quote_expired"
        mix_episode = getattr(self, "_mixed_price_episode", None)
        if (reason in (None, "prefill_wait") and mix_episode is not None
                and mix_episode[0] == self.window and (self.ready or status["ready_req_ids"])):
            if mix_episode[2] <= set(status["ready_req_ids"]):
                reason = "priced_carry_ready"
            elif self._p3_steps >= mix_episode[1]:
                reason = "priced_carry_wait_expired"
            else:
                reason = None
        if (getattr(self, "_skip_repeat_empty_target", False)
                and reason in ("ready_wait", "ready_batch", "prefill_wait")
                and self._can_continue_after_empty_target(status, admitted)):
            emit("p2_repeat_empty_target_skipped", window=self.window, reason=reason)
            reason = None
        if (reason is None and not admitted and not status.get("prefill_pending")
                and status.get("page_limited_ready")):
            reason = "draft_page_limit"
        if (reason is None and not admitted and getattr(self, "_mixed_prefill_budgets", None)
                and self._arrival_before_drain(status)):
            reason = "arrival_before_drain"
        if (getattr(self, "_joint_draft_boundary_shadow", False)
                and not status.get("prefill_pending") and status.get("delivery_active")
                and (status["ready_req_ids"] or self.ready)):
            self._observe_draft_boundary_delivery(status, reason)
        if (reason is None and not admitted and getattr(self, "_draft_extension_enabled", False)
                and status.get("draft_extension_offers") and status.get("slots")
                and self.s.waiting and self._uses_mixed_prefill and self.draft_wait_enabled):
            # Prefill, Verify and ordinary refill retain their decisions.
            self.offer_draft_extension(status, continuing=True)
        return reason

    def _empty_target_state(self, worker_ready):
        """Compare a real empty schedule against a later state without reserving pages."""
        s = self.s
        if not self.leases or any(not request.num_output_tokens for request in s.running):
            return None
        head = None
        if s.waiting:
            request = s.waiting.peek_request()
            if (request.status != RequestStatus.WAITING or request.has_encoder_inputs
                    or request.lora_request is not None or request.num_computed_tokens
                    or request.num_output_tokens):
                return None
            head = request.request_id, request.num_prompt_tokens, request.max_tokens
        now = time.monotonic()
        ready = {
            rid: (len(row["tokens"]), self.target_rebuild_inputs(rid, row),
                  row.get("kv_valid_upto"), now - row["ready_at"] >= self._online_ready_wait)
            for rid, row in self.ready.items()
        }
        for rid, count in worker_ready.items():
            trim = self._window_ready_trims.get(rid, {})
            age = now - self._online_ready_since.get(rid, now)
            ready[rid] = (count, self.target_rebuild_inputs(rid, trim),
                          trim.get("kv_valid_upto"), age >= self._online_ready_wait)
        claims = tuple(sorted(self._safe_kv_claims(), key=lambda claim: claim.request_id))
        positions = tuple(sorted((r.request_id, r.num_tokens, r.num_computed_tokens)
                                 for r in s.running))
        return (
            self.target_epoch, head, self._live_progress_id(claims), self._target_release_at,
            s.kv_cache_manager.block_pool.get_num_free_blocks(),
            self.draft_pool.get_num_free_blocks(),
            claims, positions, tuple(sorted(ready.items())),
            frozenset(self.leases.keys() - worker_ready.keys()), frozenset(self.draft_wait),
            frozenset(self._target_page_wait),
        )

    def _remember_empty_target(self, output):
        self._last_empty_target_state = None
        reason = getattr(self, "_online_end_reason", None)
        if not output.total_num_scheduled_tokens and reason in ("ready_wait", "ready_batch", "prefill_wait"):
            self._last_empty_target_state = self._empty_target_state({})
            if self._last_empty_target_state is not None:
                emit("p2_empty_target_witness", window=self.window, reason=reason)

    def _can_continue_after_empty_target(self, status, admitted):
        previous = getattr(self, "_last_empty_target_state", None)
        if previous is None or admitted or status.get("prefill_pending"):
            return False
        progress = status["progress"]
        backed = any(
            rid in self.leases and progress[rid] > 0
            and self.s.requests[rid].num_tokens - 1 + progress[rid] <
            len(self.leases[rid]) * self.block_size
            for rid in status["active_req_ids"])
        if not backed:
            return False
        worker_ready = {rid: progress[rid] for rid in status["ready_req_ids"]}
        return previous == self._empty_target_state(worker_ready)

    def _draft_successor_rows(self):
        return len((self.carry.keys() | self.draft_wait.keys()) - self.ready.keys())

    def _durable_verify_batch(self, ready_order, token_budget, *, worker_ready=None,
                              draft_growth=None):
        """Preview rows that fit together before any speculative transfer."""
        from dataclasses import replace

        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth

        s = self.s
        capacity = s.max_num_running_reqs
        budget = s.max_num_scheduled_tokens if token_budget is None else token_budget
        claims = {c.request_id: c for c in self._safe_kv_claims()}
        pin = self._live_progress_id(claims.values())
        free = s.kv_cache_manager.block_pool.get_num_free_blocks()
        draft_free = self.draft_pool.get_num_free_blocks()
        if draft_growth is not None:
            rid, pages = draft_growth
            claim = claims[rid]
            additional = max(0, pages-claim.draft)
            if additional > draft_free or pages > claim.max_draft:
                return []
            claims[rid] = replace(claim, draft=claim.draft+additional)
            draft_free -= additional
        planned, provisional = [], []
        for rid in sorted(ready_order, key=lambda rid: rid != pin):
            if len(planned) == capacity:
                break
            req = s.requests[rid]
            record = self.ready.get(rid, {})
            count = worker_ready[rid] if worker_ready is not None and rid in worker_ready else len(record["tokens"])
            rebuild = self.target_rebuild_inputs(rid, record)
            work = count + 1 + rebuild
            end = req.num_computed_tokens + work
            if (work > budget or req.is_finished()
                    or end > s.max_model_len - 1 or rid not in claims):
                continue
            claim = claims[rid]
            growth = max(0, (end + self.block_size - 1) // self.block_size - claim.target)
            if not growth or (growth <= claim.max_target - claim.target and progress_after_growth(
                    free, draft_free, claims.values(), rid, target=growth,
                    margin=self._kv_progress_margin(), progress=pin) is not None):
                claims[rid] = replace(claim, target=claim.target + growth)
                free -= growth
                budget -= work
                planned.append(rid)
            elif getattr(self, "_settled_verify_admission", False):
                provisional.append((rid, work, growth, rebuild))
        if not planned:
            return planned
        for rid, work, growth, rebuild in provisional:
            if len(planned) == capacity:
                break
            if work > budget:
                continue
            claim = claims[rid]
            req = s.requests[rid]
            keep = self._verified_rebuild_floor(req, claim.target, rebuild)
            if not self._verify_growth_can_settle(req, work, claim.target, keep, free):
                continue
            if keep > claim.target and progress_after_growth(
                    free, draft_free, claims.values(), rid, target=keep - claim.target,
                    margin=self._kv_progress_margin(), progress=pin) is None:
                continue
            claims[rid] = replace(claim, target=claim.target + growth)
            free -= growth
            budget -= work
            planned.append(rid)
        return planned

    def online_continue_target(self):
        joint = getattr(self, "_joint_reclaim_batch", False)
        normal = False if joint else super().online_continue_target()
        if not getattr(self, "_coordinate_verify_recovery", False):
            return normal
        released_at = getattr(self, "_target_release_at", None)
        wait = getattr(self, "_target_page_wait", {})
        retry_at = self.__dict__.pop("_target_retry_at", None)
        retry_ready = ({rid for rid in wait.keys() & self.ready.keys() if wait[rid] <= retry_at}
                       if retry_at is not None else set())
        debt_ready = self._verify_cache_debt.keys() & self.ready.keys()
        if joint and not self.ready:
            return normal
        if not retry_ready and (normal or not self._online_target_verify_rows
                                   or len(self.ready) < 2 or not debt_ready) and not joint:
            return normal
        s = self.s
        capacity, budget = s.max_num_running_reqs, s.max_num_scheduled_tokens
        if (not retry_ready and len(self.ready) < capacity
                and time.monotonic() - next(iter(self.ready.values()))["ready_at"]
                < self._online_ready_wait and not joint):
            return normal
        ready_order = sorted(self.ready, key=lambda rid: (rid not in retry_ready, wait.get(rid, 0)))
        planned = self._durable_verify_batch(ready_order, budget)
        executable = retry_ready & set(planned)
        if executable:
            winner = min(executable, key=wait.__getitem__)
            self._target_released_batch = tuple(planned), winner, released_at
            self._target_release_at = None
            return True
        if joint:
            if len(planned) == capacity:
                return True
            if not planned:
                return normal
            urgent = any(time.monotonic() - self.ready[rid]["ready_at"] >= self._online_ready_wait
                         or s.requests[rid].max_tokens - s.requests[rid].num_output_tokens == 1
                         for rid in planned)
            balanced = getattr(self, "_balanced_prefill_draft", False)
            if not balanced and not urgent and self._handoff_first_draft():
                return False
            occupied = set(self.leases) | set(self.inflight) | set(self.draft_wait)
            if (getattr(self, "_online_mix_waiting_prefill", False)
                    and self.online_prefill_fits(planned, occupied, budget)):
                if not urgent and self._prefer_backed_carry_to_mix(planned, budget):
                    return False
                incumbent = None if urgent else self._prefill_incumbent(
                    self._prefill_draft_successors(planned, budget))
                if incumbent is None:
                    return True
                self._defer_prefill_for(incumbent, "draft_successor")
                return False
            continue_target = urgent or len(planned) + self._draft_successor_rows() < capacity
            if balanced and not continue_target:
                self._handoff_first_draft()
            if continue_target and not urgent and self._price_first_draft(planned, budget):
                return False
            if (continue_target and not urgent
                    and getattr(self, "_settled_verify_admission", False)
                    and self._observe_phase_delivery(planned, continue_target, one_step=True)):
                return False
            if not urgent and getattr(self, "_joint_phase_delivery_shadow", False):
                self._observe_phase_delivery(planned, continue_target)
            return continue_target
        debt_rows = debt_ready & set(planned)
        if not debt_rows or len(planned) < 2:
            return normal
        # Keep productive Draft windows and waiting Prefill competitive.
        occupied = set(self.leases) | set(self.inflight) | set(self.draft_wait)
        terminal = any(s.requests[r].max_tokens - s.requests[r].num_output_tokens == 1
                       for r in planned)
        prefill = len(planned) < capacity and self.online_prefill_fits(
            planned, occupied, s.max_num_scheduled_tokens)
        if len(planned) < capacity and not (terminal or prefill):
            return normal
        logger.info("[CDB_TARGET_RECOVERY_PHASE] %s", json.dumps(dict(
            ready=planned, debt_rows=sorted(debt_rows), carry=len(self.carry),
            waiting_prefill=len(s.waiting), terminal=terminal, compatible_prefill=prefill,
            at_ns=time.monotonic_ns())))
        return True

    def _observe_phase_delivery(self, planned, continue_target, *, one_step=False):
        """Price one more already-backed Draft interval on the settled snapshot."""
        from vllm.v1.spec_decode.cdb_av_draft_deadline import (
            DraftDelivery, prefer_draft, projected_tokens,
        )

        history = self._draft_deadline
        if history is None:
            return
        step_s = history.draft_step_s
        target_s = history.target_seconds_by_rows.get(len(planned))
        if not self.carry or step_s is None or target_s is None:
            return
        now = time.monotonic()
        s = self.s
        output = []
        slack = self._online_ready_wait
        for rid in planned:
            request = s.requests[rid]
            record = self.ready[rid]
            value = projected_tokens(history.service.get(rid), len(record["tokens"]),
                                     request.max_tokens - request.num_output_tokens)
            if value is None:
                return
            slack = min(slack, record["ready_at"] + self._online_ready_wait - now)
            output.append(value)
        if slack <= step_s:
            return
        deliveries, expected_ready = [], {}
        for rid, state in self.carry.items():
            if ("prefill_cursor" in state or rid not in self.leases
                    or state["progress"] >= state["cap"]):
                continue
            request = s.requests[rid]
            previous = history.last_commit.get(rid)
            if previous is None:
                continue
            k = min(previous[1], state["cap"])
            steps = max(1, k - state["progress"])
            k = state["progress"] + steps
            end = request.num_tokens + k
            if ((one_step and steps != 1)
                    or state["next_position"] + steps > len(self.leases[rid]) * self.block_size
                    or end > s.max_model_len - 1
                    or end > len(s.kv_cache_manager.get_block_ids(rid)[0]) * self.block_size):
                continue
            value = projected_tokens(history.service.get(rid), k,
                                     request.max_tokens - request.num_output_tokens)
            if value is not None:
                expected_ready[rid] = k
                deliveries.append(DraftDelivery(rid, steps * step_s, value))
        choice = prefer_draft(immediate_tokens=sum(output), target_seconds=target_s,
                              waiting_budget_seconds=slack, deliveries=deliveries,
                              current_rows=len(planned),
                              spare_rows=s.max_num_running_reqs-len(planned),
                              target_seconds_by_rows=history.target_seconds_by_rows)
        if one_step:
            if choice is None:
                return False
            extra = {rid: expected_ready[rid] for rid in choice.verify_requests}
            proposed = {*planned, *extra}
            executable = self._durable_verify_batch(
                (*planned, *extra), s.max_num_scheduled_tokens, worker_ready=extra)
            if proposed != set(executable):
                return False
            self._draft_before_verify = self.window + 1, frozenset(extra)
            logger.info("[CDB_BACKED_DRAFT_BEFORE_VERIFY] %s", json.dumps(dict(
                target=planned, next_verify=choice.verify_requests, draft_ms=step_s * 1000,
                target_tok_s=sum(output) / target_s, projected_tok_s=choice.tokens_per_s,
                window=self.window)))
            return True
        if deliveries:
            logger.info("[CDB_JOINT_PHASE_DELIVERY_SHADOW] %s", json.dumps(dict(
                target=planned, continue_target=continue_target,
                ready_slack_s=slack, target_tok_s=sum(output) / target_s,
                draft_wait_s=choice.draft_wait_s if choice else None,
                draft_next_verify=choice.verify_requests if choice else (),
                projected_tok_s=choice.tokens_per_s if choice else None,
                at_ns=time.monotonic_ns())))

    def _observe_draft_boundary_delivery(self, status, reason):
        """Price the next phase using the just-acknowledged Draft step."""
        from vllm.v1.spec_decode.cdb_av_draft_deadline import (
            DraftDelivery, prefer_draft, projected_tokens,
        )

        history = self._draft_deadline
        draft_s = history.draft_step_s
        if draft_s is None or not history.target_seconds_by_rows:
            return
        s = self.s
        capacity, budget = s.max_num_running_reqs, s.max_num_scheduled_tokens
        progress = status["progress"]
        fresh = {rid: progress[rid] for rid in status["ready_req_ids"] if 0 < progress[rid] <= self.max_k}
        planned = self._durable_verify_batch((*self.ready, *fresh), budget, worker_ready=fresh)
        target_s = history.target_seconds_by_rows.get(len(planned))
        if not planned or len(planned) == capacity or target_s is None:
            return
        now = time.monotonic()
        slack = self._online_ready_wait
        immediate = 0
        for rid in planned:
            request = s.requests[rid]
            record = self.ready.get(rid, {})
            if rid in fresh:
                k = fresh[rid]
                ready_at = self._online_ready_since[rid]
            else:
                k = len(record["tokens"])
                ready_at = record["ready_at"]
            remaining = request.max_tokens - request.num_output_tokens
            expected = projected_tokens(history.service.get(rid), k, remaining)
            if expected is None:
                return
            immediate += expected
            budget -= k + 1 + self.target_rebuild_inputs(rid, record)
            slack = min(slack, ready_at + self._online_ready_wait - now)
        if slack <= draft_s or budget <= 0:
            return
        deliveries = []
        for rid, (cap, position) in status["delivery_active"].items():
            if rid not in self.leases or rid in planned:
                continue
            request = s.requests[rid]
            observed = history.last_commit.get(rid)
            if observed is None or progress[rid] >= cap:
                continue
            steps = max(1, min(observed[1], cap) - progress[rid])
            if status["remaining_steps"] is not None and steps > status["remaining_steps"]:
                continue
            k = progress[rid] + steps
            end = request.num_tokens + k
            if (position + steps > len(self.leases[rid]) * self.block_size
                    or end > s.max_model_len - 1
                    or end > len(s.kv_cache_manager.get_block_ids(rid)[0]) * self.block_size):
                continue
            expected = projected_tokens(history.service.get(rid), k,
                                        request.max_tokens - request.num_output_tokens)
            if expected is not None:
                deliveries.append(DraftDelivery(
                    rid, steps * draft_s, expected, end - request.num_computed_tokens))
        if not deliveries:
            return
        choice = prefer_draft(immediate_tokens=immediate, target_seconds=target_s,
                              waiting_budget_seconds=slack, spare_rows=capacity-len(planned),
                              deliveries=deliveries, current_rows=len(planned),
                              target_seconds_by_rows=history.target_seconds_by_rows,
                              spare_verify_tokens=budget)
        self._draft_delivery_priced = self.window, self._p3_steps
        logger.info("[CDB_DRAFT_BOUNDARY_DELIVERY_SHADOW] %s", json.dumps(dict(
            window=self.window, step=self._p3_steps, target=planned,
            worker_ready=sorted(fresh), phase_reason=reason,
            ready_slack_s=slack, target_tok_s=immediate / target_s,
            draft_wait_s=choice.draft_wait_s if choice else None,
            draft_next_verify=choice.verify_requests if choice else (),
            projected_tok_s=choice.tokens_per_s if choice else None,
            at_ns=time.monotonic_ns())))

    def rpc(self,operation,payload=None):
        staged = getattr(self, '_audit_staged', False)
        if operation == 'open' and staged:
            # Plans allocate audit pages before the new Worker window opens.
            # They are not yet visible to the Worker and must remain staged.
            pass
        elif operation not in ('prepare', 'drop', 'reset') and self.audit_leases:
            if staged or not self._audit_cleanup_safe:
                raise RuntimeError(
                    'Cannot advance Worker while audit leases await Prepare/Drop/Reset'
                )
            self._release_audit_leases()
        if operation == 'drop' and self.audit_leases and (
            staged or not self._audit_cleanup_safe
        ):
            dropping = set((payload or {}).get('ids', ()))
            if not set(self.audit_leases).issubset(dropping):
                raise RuntimeError('Failed Prepare audit leases require a complete Worker Drop')

        if operation == 'prepare' and self.audit_leases:
            self._audit_staged = False
            self._audit_cleanup_safe = False
        deadline = getattr(self, "_draft_deadline", None)
        measure_step = operation == "step" and deadline is not None
        on_demand = operation == "step" and getattr(self, "_draft_on_demand", False)
        same_window_funding = getattr(self, "_same_window_ready_funding", False)
        temporary_draft = getattr(self, "_temporary_draft_page", False)
        temporary = None
        page_plan = None
        if on_demand:
            if temporary_draft and not getattr(self, "_draft_prefill_pending", False):
                temporary = {}
            rows = (self._prepare_next_draft_pages() if temporary is None
                    else self._prepare_next_draft_pages(temporary))
            if rows:
                page_plan = dict(window=self.window, step=self._p3_steps, rows=rows)
                if temporary:
                    page_plan["temporary"] = temporary["request"]
                payload = dict(payload or {}, draft_page_plan=page_plan)
                if any(row[-1] is None for row in rows):
                    # Early READY may remove the normal row whose existing
                    # forward made optional extension worthwhile.
                    payload.pop("draft_extension", None)
                extension = payload.get("draft_extension")
                if (same_window_funding and extension
                        and extension[0] in self._window_ready_trims):
                    payload.pop("draft_extension")
        priced = getattr(self, "_priced_prefill_draft", False)
        measure_prepare = operation == "prepare" and (priced or getattr(self, "_mixed_prefill_first", None))
        started = time.monotonic() if measure_step or measure_prepare else 0
        meter = getattr(self, "_cycle_service", None)
        timed = meter and operation in ("step", "open", "prepare", "boundary")
        if timed:
            rpc_start = time.monotonic_ns()
        result=super().rpc(operation,payload)
        if timed:
            meter.charge(operation, rpc_start)
        if operation == "step" and meter and result.get("draft_extension") and self.s.waiting:
            ack = result["draft_extension"]
            rid = ack["request"]
            meter.extensions["ack"] += 1
            meter.extensions[f"rows_{1 + len(ack['normal_rows'])}"] += 1
            meter.awaiting_extension[rid] = self.s.requests[rid], ack["after"]
        if operation == "step" and priced:
            self._priced_step += 1
        if (operation == "step" and getattr(self, "_prefill_draft_handoff", False)
                and result.get("forwarded_prefill")):
            for rid in result["forwarded_prefill"]:
                at = self._first_target_commit.pop(rid, None)
                if at is not None:
                    if priced:
                        self._first_draft_started.setdefault(
                            rid, (self.s.requests[rid].num_tokens, self._priced_step, started))
                    logger.info("[CDB_PREFILL_DRAFT_EXECUTED] %s", json.dumps(dict(
                        id=rid, first_commit_at_ns=at, window=self.window,
                        at_ns=time.monotonic_ns())))
        if operation == "step" and priced:
            for rid in result.get("newly_completed_req_ids", ()):
                first = self._first_draft_started.pop(rid, None)
                if first is not None:
                    prefix, step, opened = first
                    self._first_draft_ready[rid] = (
                        prefix, time.monotonic()-opened, self._priced_step-step+1)
        if on_demand:
            if page_plan is not None:
                if result.get("draft_pages_ack") != page_plan["rows"]:
                    raise RuntimeError("Draft page plan acknowledgement mismatch")
                if temporary:
                    self._settle_temporary_draft_page(temporary, result)
                stopped = sum(row[-1] is None for row in rows)
                logger.info("[CDB_DRAFT_ON_DEMAND] %s", json.dumps(dict(
                    window=self.window, rows=[dict(id=r, position=p, page=b) for r,p,_,b in rows],
                    stops=stopped)))
            self._demand_draft_progress = (
                self.window, {rid: result["progress"][rid] for rid in result["active_req_ids"]})
            if temporary_draft:
                self._draft_prefill_pending = result.get("prefill_pending", False)
            if same_window_funding:
                if result["window"] != self.window or result["steps_completed"] != self._p3_steps + 1:
                    raise RuntimeError("Stale Worker step for same-window READY funding")
                ready = {rid: result["progress"][rid] for rid in result["ready_req_ids"]}
                if any(rid not in self.leases or not 1 <= count <= self.max_k
                       for rid, count in ready.items()):
                    raise RuntimeError("Invalid Worker READY candidates for Draft funding")
                self._window_ready_counts = self.window, self._p3_steps + 1, ready
        if (operation == "boundary" and (same_window_funding or temporary_draft)
                and self._window_ready_trims):
            self._publish_window_ready_trims(result)

        if operation == "step" and getattr(self, "_continuation_draft", None):
            for rid in tuple(self._continuation_draft):
                if result["progress"].get(rid, 0) > 0:
                    self._confirm_continuation(self._continuation_draft.pop(rid))
        if operation == "step" and getattr(self, "_first_delivery_moves", None):
            self._observe_first_delivery_step(result)
        if (measure_step and not result.get("prefill_pending")
                and (result.get("active_req_ids") or result.get("newly_completed_req_ids"))):
            deadline.observe_step(time.monotonic() - started)
        if operation == 'prepare':
            expected = [plan['req_id'] for plan in (payload or {}).get('plans', ())]
            if result.get('prepared') != expected:
                raise RuntimeError(
                    f'Incomplete Worker Prepare acknowledgement: expected={expected}, '
                    f'prepared={result.get("prepared")}'
                )
            turns = self.__dict__.pop("_draft_turn_offer", None)
            if turns and expected:
                for rid in turns:
                    if rid in expected:
                        logger.info("[CDB_DEFERRED_PREPARE_ACK] %s", json.dumps(dict(
                            id=rid, window=self.window, epoch=self.target_epoch, at=time.time())))
            if expected and getattr(self, "_mixed_prefill_first", None):
                stamp = time.monotonic()
                for rid in expected:
                    if rid in self._mixed_prefill_first:
                        self._delivery_ack[rid] = started, stamp, self.target_epoch
            if temporary_draft and expected:
                self._draft_prefill_pending = True
            if priced:
                for rid in self._first_target_commit.keys() & set(expected):
                    self._first_draft_started[rid] = (
                        self.s.requests[rid].num_tokens, self._priced_step+1, started)
            self._audit_cleanup_safe = True
            self._audit_staged = False
            if getattr(self, "_coordinate_verify_recovery", False):
                debt_rows = self._verify_cache_debt.keys() & set(expected)
                if debt_rows:
                    logger.info("[CDB_TARGET_RECOVERY_DRAFT_ACK] %s", json.dumps(dict(
                        requests={r: self._verify_cache_debt[r] for r in sorted(debt_rows)},
                        window=self.window, at_ns=time.monotonic_ns())))
            if deadline is not None and any(plan.get("deadline_reordered") for plan in (payload or {}).get("plans", ())):
                emit("p2_draft_deadline_worker_admitted")
        elif operation == 'drop' and (staged or not self._audit_cleanup_safe):
            expected = set((payload or {}).get('ids', ()))
            dropped = set(result.get('dropped', ()))
            if dropped != expected:
                raise RuntimeError(
                    f'Incomplete Worker Drop acknowledgement for failed Prepare '
                    f'audit leases: expected={sorted(expected)}, dropped={sorted(dropped)}'
                )
            self._audit_cleanup_safe = True
            self._audit_staged = False
        elif operation == 'reset':
            if not result.get('reset'):
                raise RuntimeError('Worker Reset did not acknowledge completion; audit KV leases remain owned')
            self._audit_cleanup_safe = True
            self._audit_staged = False

        if operation=='prepare' and os.getenv('CDB_AV_REUSE_REPLAY','0')=='1':
            keys={(p['commit']['k'],p['commit']['accepted']) for p in payload['plans'] if p.get('commit')}
            if keys-self.replayed:
                self.replay_blocks=self.draft_pool.get_new_blocks(len(self.history_pages))
                mapping={k:b.block_id for k,b in zip(sorted(self.history_pages),self.replay_blocks)}
                super().rpc('replay',{'mapping':mapping})
                self.draft_pool.free_blocks(self.replay_blocks)
                self.replay_blocks=[];self.replayed.update(keys)
        if operation in ('prepare', 'drop') and self.audit_leases:
            # Reset owns its allocation snapshot; it releases pages after ACK.
            self._release_audit_leases()
        return result

    def close(self):
        # Use the same preflight -> Worker reset ACK -> CPU free transaction as
        # the base queue. This also clears Worker-only cached/suspended state,
        # not just IDs still present in the CPU lease dictionaries.
        self.reset()

    def advance(self, model_executed):
        # The base queue owns the transactional reset-on-failure path.
        return super().advance(model_executed)
