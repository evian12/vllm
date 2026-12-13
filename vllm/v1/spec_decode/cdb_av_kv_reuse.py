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
from collections import Counter
import torch
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue, PersistentDraftSession
from vllm.v1.spec_decode.cdb_av_refill_queue import RefillQueue
from vllm.v1.spec_decode.cdb_av_refill import emit
from vllm.v1.spec_decode.cdb_av_fingerprint import token_fingerprint, BATCH_ENABLED
from vllm.v1.spec_decode.cdb_av_kv_metrics import kv_segment_errors

logger = init_logger(__name__)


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
    if prefix[:len(certified_prefix)] != certified_prefix:
        mismatch = next(
            (i for i, (actual, expected) in enumerate(
                zip(prefix, certified_prefix)
            ) if actual != expected),
            min(len(prefix), len(certified_prefix)),
        )
        return 0, 'commit_prefix', f'target_prefix_diverged_at_{mismatch}'

    # The final predicted candidate has no KV unless separately forwarded.
    # Only inputs actually forwarded by Draft can be reused.
    if cached_inputs != old_prefix + drafts[:-1]:
        return 0, 'cached_input_lineage', 'forwarded_input_sequence_mismatch'

    common = 0
    for cached_token, current_token in zip(cached_inputs, prefix[:-1]):
        if cached_token != current_token:
            break
        common += 1

    # The final candidate and Target bonus token are not cached Draft inputs.
    bound = len(old_prefix) + accepted
    return min(common, bound), None, None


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
        self._draft_boundary_delivery = (
            os.getenv("CDB_AV_JOINT_DRAFT_BOUNDARY_SHADOW") == "1"
            or (os.getenv("CDB_AV_PHYSICAL_ONLY_ADMISSION") == "1"
                and os.getenv("CDB_AV_TARGET_COMPOSITION") == "1"))
        self._prefill_draft_handoff = os.getenv("CDB_AV_PREFILL_DRAFT_HANDOFF") == "1"
        self._fresh_extension_offers = ()

    def _forward(self, ids, positions, cad, last_indices, req_ids, phase):
        result = super()._forward(ids, positions, cad, last_indices, req_ids, phase)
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
                prefix=prefix, kv_inputs=list(prefix[:start]),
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
        status = super().step()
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
            member['kv_inputs'] = list(prefix[:end])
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
                         window=None, step=None, candidate_count=None, host=None, host_store=None,
                         prior_valid_inputs=None, prior_host=None):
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
        if prior_host is not None and (same_window or prior_valid_inputs is None or host_store is None):
            raise RuntimeError("CDB Draft host suffix requires an acknowledged predecessor")
        if host is not None:
            from vllm.v1.spec_decode.cdb_av_host_kv import host_trim_metadata

            valid, old_valid = host["valid_inputs"], len(member['kv_inputs'])
            if valid > old_valid or (same_window and valid != old_valid):
                raise RuntimeError("CDB host KV Draft lineage changed")
            incoming = host_trim_metadata(host, self.block_size, keep, len(blocks))
            proof["host"] = incoming
            if prior_host is not None:
                if (incoming["ticket"] != prior_host["ticket"]
                        or incoming["valid_inputs"] != prior_valid_inputs
                        or incoming["positions"][-1] + 1 != prior_host["positions"][0]):
                    raise RuntimeError("CDB Draft host suffix is no longer contiguous")
                proof["host"] = dict(ticket=incoming["ticket"],
                                     positions=incoming["positions"] + prior_host["positions"],
                                     valid_inputs=prior_host["valid_inputs"])
        elif prior_host is not None:
            proof["discarded_host_ticket"] = prior_host["ticket"]
        # A repeated identical request can recover a lost reply.
        previous = member.get('ready_trim')
        if previous == proof and member['blocks'] == proof['kept']:
            return proof
        if prior_valid_inputs is None:
            valid_owner = previous is None
        else:
            valid_owner = (not same_window and (host is None or prior_host is not None)
                           and previous is not None and previous.get('host') == prior_host
                           and previous['kept'] == blocks
                           and previous['valid_inputs'] == prior_valid_inputs
                           and member.get('kv_valid_upto') == prior_valid_inputs
                           and proof['valid_inputs'] <= prior_valid_inputs)
        if not valid_owner or member['blocks'] != blocks:
            raise RuntimeError('Stale or repeated Worker READY trim')
        if host is not None:
            if host_store is None or not host_store.save(
                    "Draft", request, incoming["ticket"],
                    blocks[keep:keep + len(incoming["positions"])], keep, host["deficit"],
                    previous_positions=None if prior_host is None else prior_host["positions"]):
                return {"declined": True, "request": request}
        torch.cuda.synchronize(self.p.device)
        if prior_host is not None and host is None:
            host_store.drop("Draft", request, prior_host["ticket"])
        member['blocks'] = proof['kept']
        member['kv_valid_upto'] = proof['valid_inputs']
        member['ready_trim'] = proof
        return proof

    def drop(self, ids):
        result = super().drop(ids)

        for rid in ids:
            self.cached.pop(rid, None)

        return result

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

    def offer_draft_extension(self, status):
        # The normal in-window planner has already returned no plans.
        if (self.s.waiting or not status['active_req_ids'] or status['slots'] < 1
                or len(status['active_req_ids']) >= self.s.max_num_scheduled_tokens
                or status['remaining_steps'] == 0):
            return
        for ticket in status.get('draft_extension_offers', ()):
            rid, _, _, progress = ticket
            request = self.s.requests[rid]
            if (request.max_tokens - request.num_output_tokens < progress + 2
                    or request.num_tokens + progress + 2 > self.s.max_model_len
                    or not self.draft_allocation_fits_kv(request, 0)):
                continue
            if (getattr(self, "_draft_on_demand", False)
                    and request.num_tokens - 1 + progress >= len(self.leases[rid]) * self.block_size):
                continue
            self._draft_extension_pending = (tuple(ticket), self._draft_extension_snapshot())
            return

    def take_draft_extension(self):
        pending = self.__dict__.pop('_draft_extension_pending', None)
        if pending is None or self.s.waiting:
            return None
        ticket, snapshot = pending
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

    def _note_physical_refill_pressure(self, side):
        if not getattr(self, "_physical_refill_pressure", False):
            self._physical_refill_pressure = True
            logger.info("[CDB_PHYSICAL_REFILL_PRESSURE] %s", json.dumps(dict(
                side=side, running=len(self.s.running), window=self.window)))

    def _physical_prefill_overloaded(self):
        return (getattr(self, "_physical_refill_pressure", False)
                and len(self.s.running) >= self.s.max_num_running_reqs)

    def target_refill_demand_allows(self):
        from vllm.v1.spec_decode.cdb_av_kv_progress import has_refill_demand

        if self._physical_prefill_overloaded():
            return False
        ready_in_worker = set(getattr(self, '_worker_step_ready_ids', ()))
        active = set(self.leases) - ready_in_worker
        owned = set(self.leases) | set(self.ready) | set(self.inflight)
        staged = {r.request_id for r in self.s.running} - owned
        physical_only = getattr(self, "_physical_only_admission", False)
        if physical_only:
            verifying = (self.ready.keys() | self.inflight.keys() | ready_in_worker) - active
            staged.update(req.request_id for req in self.s.running
                          if req.request_id in verifying and req.max_tokens - req.num_output_tokens > 1)
        return has_refill_demand(
            self.s.max_num_running_reqs, active, staged,
            progress=None if physical_only else getattr(self, '_kv_progress_request_id', None),
            fully_reserved=physical_only or self._complete_domain_reservations_fit())

    def backed_idle_prefill_demand(self):
        """Use an idle Target row to supply a vacant next Draft row."""
        if not getattr(self, "_backed_draft_supply", False):
            return False
        capacity = self.s.max_num_running_reqs
        if len(self.s.running) >= 2 * capacity or self._physical_prefill_overloaded():
            return False
        worker_ready = getattr(self, "_worker_step_ready_ids", ())
        active = self.leases.keys() - set(worker_ready)
        occupied = self.leases.keys() | self.ready.keys() | self.inflight.keys()
        staged = sum(
            request.request_id not in occupied and request.max_tokens > 1
            and (not request.num_output_tokens or request.request_id in self.draft_wait)
            for request in self.s.running
        )
        if len(active) + staged >= capacity:
            return False
        if not getattr(self, "_price_backed_draft_supply", False):
            return True
        allowed = self._backed_prefill_preserves_delivery(time.monotonic())
        self._backed_supply_delivery_quotes += 1
        self._backed_supply_delivery_vetoes += not allowed
        return allowed

    def _backed_prefill_preserves_delivery(self, now):
        """Compare each established stream's next measured delivery under extra load."""
        history = self._draft_deadline
        residents = self.s.running
        if len(residents) < self.s.max_num_running_reqs or not history.target_cycle_s:
            return True
        earliest = now + (history.target_s or history.target_cycle_s)
        for request in residents:
            rid = request.request_id
            interval_start = self._simple_stream.get(rid)
            service = history.service.get(rid)
            delivered = history.last_delivery.get(rid)
            remaining = request.max_tokens - request.num_output_tokens
            if interval_start is None or service is None or delivered is None or remaining < 1:
                continue
            first, output = interval_start
            calls, _, tokens = service
            if calls < 2 or tokens < calls:
                continue
            last, _ = delivered
            period = max(history.target_cycle_s, (last - first) / calls)
            before = max(earliest, last + period)
            after = max(earliest, last + period * (1 + 1 / len(residents)))
            projected = output + min(remaining, tokens / calls)
            if any(before <= first + multiplier * self._composition_tpot * projected < after
                   for multiplier in (1., 1.5, 2.)):
                return False
        return True

    def late_sole_prefill_allowed(self):
        """Quote the single late waiting request even with a stocked Draft queue."""
        if not getattr(self, "_price_backed_prefill_drain", False) or len(self.s.waiting) != 1:
            return False
        if (len(self.s.running) >= 2 * self.s.max_num_running_reqs
                or self._physical_prefill_overloaded()):
            return False
        head = self.s.waiting.peek_request()
        return (time.time() - head.arrival_time >= 2 * self._composition_ttft
                and self._backed_prefill_preserves_delivery(time.monotonic()))

    def physical_idle_prefill_fits(self, request, computed, count, *, allow_initial_chunk=False):
        """Use a Target idle row only when both prompt operations have backing."""
        if (request.status != RequestStatus.WAITING or request.num_computed_tokens
                or request.num_output_tokens or request.has_encoder_inputs
                or request.lora_request is not None or count <= 0):
            return False
        prompt = request.num_prompt_tokens
        split = computed + count != prompt
        if split:
            if not allow_initial_chunk or computed:
                return False
            scheduler = self.s
            budget = scheduler.max_num_scheduled_tokens
            max_chunk = min(budget, scheduler.scheduler_config.long_prefill_token_threshold or budget)
            verify_room = (scheduler.max_num_running_reqs - 1) * (self.max_k + 1)
            second_budget = min(max_chunk, budget - verify_room)
            # An already chunked prompt may start here if one ordinary mixed
            # Target batch can still finish it.
            if not (prompt > max_chunk and count <= max_chunk and 0 < prompt - count <= second_budget):
                return False
        # The first Draft must still fit the complete confirmed prefix. For
        # split Target Prefill, account for its first committed token as well.
        draft_pages = (prompt + split + self.block_size - 1) // self.block_size
        free = self.draft_pool.get_num_free_blocks()
        if request.max_tokens == 1:
            return True
        backed = (draft_pages <= free
                  and (not getattr(self, "_backed_draft_supply", False)
                       or self._can_supply_another_first_draft(
                           request, free, require_single_forward=not split)))
        if not backed or not getattr(self, "_price_backed_draft_kv", False):
            return backed
        target, draft = self._backed_prefill_kv_pressure(request, free)
        self._backed_supply_kv_quotes += 1
        self._backed_supply_kv_vetoes += bool(target or draft)
        return not (target or draft)

    def _backed_prefill_kv_pressure(self, request, draft_free):
        """Quote extra resident pressure through the next expected natural page release."""
        import math

        service = self._draft_deadline.service
        running = [row for row in self.s.running if row.num_output_tokens < row.max_tokens]
        rates = {}
        for row in running:
            observed = service.get(row.request_id)
            if observed is not None and observed[0] > 0:
                rates[row.request_id] = observed[2] / observed[0]
        if not rates:
            return 0, 0
        default_rate = sum(rates.values()) / len(rates)
        rounds = min((row.max_tokens - row.num_output_tokens)
                     / rates.get(row.request_id, default_rate) for row in running)
        claims = {claim.request_id: claim for claim in self._safe_kv_claims()}
        target_growth, draft_growth = 0, 0
        for row in (*running, request):
            rid = row.request_id
            committed = min(row.max_tokens - row.num_output_tokens,
                            math.ceil(rounds * rates.get(rid, default_rate)))
            inputs = min(self.s.max_model_len, row.num_tokens + committed)
            pages = (inputs + self.block_size - 1) // self.block_size
            claim = claims.get(rid)
            target_growth += max(0, pages - (claim.target if claim else 0))
            draft_growth += max(0, pages - (claim.draft if claim else 0))
        target_free = self.s.kv_cache_manager.block_pool.get_num_free_blocks()
        return max(0, target_growth - target_free), max(0, draft_growth - draft_free)

    def _simple_tpot_deadline(self, rid, now, candidate_count=None):
        history = self._draft_deadline
        delivery = history.last_delivery.get(rid)
        if delivery is None:
            ready = self.ready.get(rid)
            since = (ready["ready_at"] if ready is not None else
                     self._online_ready_since.get(rid, now))
            delivery = since, 1
        at, tokens = delivery
        stream = self._simple_stream.get(rid)
        if stream is None:
            return at + history.budget_s * tokens
        if candidate_count is None and rid in self.ready:
            candidate_count = len(self.ready[rid]["tokens"])
        projected = tokens if candidate_count is None else min(tokens, candidate_count + 1)
        first_at, delivered = stream
        return first_at + history.budget_s * (delivered + projected)

    def _simple_target_due(self, ready_ids, now, worker_progress=None):
        history = self._draft_deadline
        verify_now = now + (history.target_s or 0.)
        verify_after_draft = verify_now + (history.draft_step_s or 0.)
        if len(ready_ids) >= self.s.max_num_running_reqs:
            return "simple_ready_batch"
        progress = worker_progress or {}
        for rid in ready_ids:
            deadline = self._simple_tpot_deadline(rid, now, progress.get(rid))
            if verify_now <= deadline <= verify_after_draft:
                return "simple_tpot"
        wall = time.time()
        if any(not request.num_output_tokens and history.prefill_would_miss_from_waiting(
                wall - request.arrival_time, self._simple_ttft) for request in self.s.running):
            return "simple_ttft"
        if self.s.waiting:
            head = self.s.waiting.peek_request()
            if (history.prefill_would_miss_from_waiting(wall - head.arrival_time, self._simple_ttft)
                    and self.target_refill_demand_allows()):
                threshold = self.s.scheduler_config.long_prefill_token_threshold
                count = min(head.num_prompt_tokens, threshold or head.num_prompt_tokens)
                if self.target_allocation_fits_kv(head, count, computed=0, lookahead=0):
                    return "simple_ttft"
        # Preserve a bounded READY wait when the deadline is already missed.
        oldest_allowed = now - self._online_ready_wait
        for rid in ready_ids:
            ready = self.ready.get(rid)
            since = ready["ready_at"] if ready is not None else self._online_ready_since.get(rid, now)
            if since <= oldest_allowed:
                return "simple_ready_wait"
        return None

    def _simple_target_ready(self, running_ids, ready_ids, token_budget):
        now = time.monotonic()
        pin = None if self._complete_domain_reservations_fit() else self._kv_progress_request_id
        self._simple_target_finisher = pin
        live = set(running_ids)
        candidates = sorted((rid for rid in ready_ids if rid in live),
                            key=lambda rid: (rid != pin, self._simple_tpot_deadline(rid, now)))
        capacity = self.s.max_num_running_reqs
        if len(candidates) >= capacity and self.s.waiting and self.target_refill_demand_allows():
            head = self.s.waiting.peek_request()
            slack = head.arrival_time + self._simple_ttft - time.time()
            target_time = self._draft_deadline.target_s or 0.
            if slack <= target_time and now + slack < self._simple_tpot_deadline(candidates[capacity-1], now):
                threshold = self.s.scheduler_config.long_prefill_token_threshold
                count = min(head.num_prompt_tokens, threshold or head.num_prompt_tokens)
                verify = candidates[:capacity-1]
                work = sum(len(self.ready[rid]["tokens"]) + 1 + self.target_rebuild_inputs(rid, self.ready[rid])
                           for rid in verify)
                if (head.status == RequestStatus.WAITING and not head.num_computed_tokens
                        and not head.num_output_tokens and not head.has_encoder_inputs
                        and head.lora_request is None and count > 0
                        and (token_budget is None or work + count <= token_budget)
                        and self.target_allocation_fits_kv(head, count, computed=0, lookahead=0)):
                    candidates = verify
        rank = {rid: index for index, rid in enumerate(candidates)}
        self.s.running.sort(key=lambda req: (rank.get(req.request_id, len(rank)), req.arrival_time))
        return tuple(candidates)

    def select_target_ready(self, running_ids, ready_ids, occupied, token_budget):
        if not self.progress_kv_enabled:
            return super().select_target_ready(running_ids, ready_ids, occupied, token_budget)
        from vllm.v1.spec_decode.cdb_av_kv_progress import select_progress_ready

        capacity = self.s.max_num_running_reqs
        progress = getattr(self, '_kv_progress_request_id', None)
        handoff = self.__dict__.pop("_target_released_batch", None)
        if handoff is not None:
            offered, priority, released_at = handoff
            if offered and set(offered) <= set(ready_ids) & set(running_ids):
                rank = {rid: index for index, rid in enumerate(offered)}
                self.s.running.sort(key=lambda req: rank.get(req.request_id, capacity))
                self._target_release_ticket = priority, released_at
                return offered
        if getattr(self, "_simple_carry", False):
            return self._simple_target_ready(running_ids, ready_ids, token_budget)
        if getattr(self, "_joint_reclaim_batch", False) and ready_ids:
            # Finalize the durable rows before evaluating a temporary loan.
            # The live allocator still validates each row and acknowledges each
            # transfer. This preview never reserves or relinquishes a page.
            planned = self._durable_verify_batch(
                [rid for rid in ready_ids if rid in running_ids], token_budget)
            planned_ids = set(planned)
            candidates = [*planned, *(rid for rid in ready_ids if rid not in planned_ids)]
            composition = self._choose_target_composition(planned, occupied, token_budget)
            if composition is not None:
                return composition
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

        selected = select_progress_ready(
            running_ids, ready_ids, occupied, capacity,
            costs={rid: len(record['tokens']) + 1 + self.target_rebuild_inputs(rid, record)
                   for rid, record in self.ready.items()},
            token_budget=token_budget, progress=progress)
        if getattr(self, '_ready_progress_handoff_enabled', False):
            handoff = self._blocked_ready_progress_handoff(selected, occupied, token_budget)
            if handoff:
                return handoff
        composition = self._choose_target_composition(selected, occupied, token_budget)
        if composition is not None:
            return composition
        if (getattr(self, "_online_mix_waiting_prefill", False)
                and capacity > 1 and len(selected) == capacity
                and self.online_prefill_fits(selected[:-1], occupied, token_budget)):
            return selected[:-1]
        return selected

    def _choose_target_composition(self, verify, occupied, token_budget):
        costs = getattr(self, "_composition_costs", None)
        s = self.s
        if (costs is None or not costs.profiles or not s.waiting or token_budget is None
                or len(verify) != s.max_num_running_reqs
                or any(req.request_id not in self.ready and req.request_id not in occupied
                       for req in s.running)):
            return None
        if getattr(self, "_physical_only_admission", False):
            return self._price_physical_early_prefill(verify, token_budget)
        from dataclasses import replace
        from itertools import islice
        from vllm.v1.spec_decode.cdb_av_draft_deadline import price_target_compositions
        from vllm.v1.spec_decode.cdb_av_kv_progress import has_refill_demand, progress_sequence

        verify = tuple(verify)
        first = []
        max_chunk = s.scheduler_config.long_prefill_token_threshold or token_budget
        for request in islice(s.waiting, 2):
            if (request.status != RequestStatus.WAITING or request.num_computed_tokens
                    or request.num_output_tokens or request.has_encoder_inputs
                    or request.lora_request is not None
                    or not 0 < request.num_prompt_tokens <= max_chunk):
                break
            first.append(request)
        if not first:
            return None

        verify_inputs = tuple(len(self.ready[rid]["tokens"]) + 1 +
                              self.target_rebuild_inputs(rid, self.ready[rid]) for rid in verify)
        prefill_inputs = tuple(req.num_prompt_tokens for req in first)
        priced = []
        for n in range(len(first)+1):
            split = len(verify)-n
            if (costs.estimate(verify_inputs[:split], prefill_inputs[:n]) is not None
                    and costs.estimate(verify_inputs[split:], prefill_inputs[n:]) is not None):
                priced.append(n)
        if len(priced) < 2:
            return None
        margin, page = self._kv_progress_margin(), self.block_size
        target_free = s.kv_cache_manager.block_pool.get_num_free_blocks()
        draft_free = self.draft_pool.get_num_free_blocks()
        claims = {claim.request_id: claim for claim in self._safe_kv_claims()}
        pin = self._live_progress_id(claims.values())
        growth = tuple(max(0, (s.requests[rid].num_computed_tokens+count+page-1)//page
                               - claims[rid].target) for rid, count in zip(verify, verify_inputs, strict=True))
        first_claims = [self._safe_kv_claims(req)[-1] for req in first]
        active = set(self.leases)
        staged = {r.request_id for r in s.running} - (active | self.ready.keys() | self.inflight.keys())
        fully_reserved = self._complete_domain_reservations_fit()

        feasible = []
        for n in priced:
            split = len(verify)-n
            if (sum(verify_inputs[:split])+sum(prefill_inputs[:n]) > token_budget
                    or sum(verify_inputs[split:])+sum(prefill_inputs[n:]) > token_budget):
                continue
            shadow = claims.copy()
            for rid, extra in zip(verify[:split], growth[:split], strict=True):
                shadow[rid] = replace(claims[rid], target=claims[rid].target+extra)
            target_left = target_free - sum(growth[:split])
            draft_left = draft_free
            staged_now = staged.copy()
            for claim, prompt in zip(first_claims[:n], prefill_inputs[:n], strict=True):
                if not has_refill_demand(s.max_num_running_reqs, active, staged_now,
                                         progress=pin, fully_reserved=fully_reserved):
                    break
                target = (prompt+page-1)//page
                draft = (prompt+page)//page
                target_left -= target
                draft_left -= draft
                shadow[claim.request_id] = replace(claim, target=target, draft=draft)
                staged_now.add(claim.request_id)
            else:
                if (target_left >= 0 and draft_left >= 0
                        and all(claim.target <= claim.max_target and claim.draft <= claim.max_draft
                                for claim in shadow.values())
                        and progress_sequence(target_left, draft_left, shadow.values(),
                                              margin=margin, progress=pin) is not None):
                    feasible.append(n)
        history = self._draft_deadline
        if not feasible or history.draft_step_s is None:
            return None
        seconds = time.monotonic()
        wall = time.time()
        multipliers = (1., 1.5, 2.)
        verify_slack = []
        for rid in verify:
            stream = self._simple_stream.get(rid)
            delivery = history.last_delivery.get(rid)
            if stream is None or delivery is None:
                return None
            start, delivered = stream
            count = min(delivery[1], len(self.ready[rid]["tokens"])+1)
            verify_slack.append(tuple(start+history.budget_s*m*(delivered+count)-seconds
                                      for m in multipliers))
        prefill_slack = [tuple(req.arrival_time+self._composition_ttft*m-wall for m in multipliers)
                         for req in first]
        baseline = int(self.online_prefill_fits(verify[:-1], occupied, token_budget))
        selected = price_target_compositions(
            costs, verify_inputs, prefill_inputs, feasible=feasible, baseline=baseline,
            gap=history.draft_step_s, verify_slack=verify_slack, prefill_slack=prefill_slack)
        if selected is None:
            return None
        planned = verify[:len(verify)-selected]
        rank = {rid: i for i, rid in enumerate(planned)}
        s.running.sort(key=lambda request: rank.get(request.request_id, len(rank)))
        logger.info("[CDB_TARGET_COMPOSITION] %s", json.dumps(dict(
            window=self.window, old_prefill=baseline, prefill=selected, verify=planned,
            first=[req.request_id for req in first[:selected]])))
        return planned

    def _price_physical_early_prefill(self, verify, token_budget):
        """Offer one queued prompt when its measured gain pays for the delayed Verify."""
        from vllm.v1.spec_decode.cdb_av_draft_deadline import price_early_prefill, projected_tokens

        s = self.s
        history = self._draft_deadline
        cycle = history.target_cycle_s
        if cycle is None:
            return None
        queue_has_draft_demand = (getattr(self, "_price_backed_prefill_drain", False)
                                  and self.backed_idle_prefill_demand())
        late_sole_prefill = not queue_has_draft_demand and self.late_sole_prefill_allowed()
        if len(s.running) != len(verify) and not (queue_has_draft_demand or late_sole_prefill):
            return None
        head = s.waiting.peek_request()
        prompt = head.num_prompt_tokens
        if (prompt > (s.scheduler_config.long_prefill_token_threshold or token_budget)
                or not self.physical_idle_prefill_fits(head, 0, prompt)):
            return None

        manager = s.kv_cache_manager
        block = self.block_size
        growth = (prompt + block - 1) // block
        now = time.monotonic()
        ttft = head.arrival_time - time.time()
        rows = []
        for rid in verify:
            request = s.requests[rid]
            record = self.ready[rid]
            stream = self._simple_stream.get(rid)
            count = len(record["tokens"])
            service = history.service.get(rid)
            remaining = request.max_tokens - request.num_output_tokens
            if (stream is None or service is None or self.target_rebuild_inputs(rid, record)
                    or request.num_computed_tokens != request.num_tokens - 1):
                return None
            expected = projected_tokens(service, count, remaining)
            if expected is None:
                return None
            work = count + 1
            pages = (request.num_computed_tokens + work + block - 1) // block
            growth += max(0, pages - len(manager.get_block_ids(rid)[0]))
            started, delivered = stream
            slack = tuple(started - now + factor * self._composition_tpot * (delivered + expected)
                          for factor in (1., 1.5, 2.))
            rows.append((rid, work, slack, remaining * cycle / expected))
        if growth > manager.block_pool.get_num_free_blocks():
            return None

        costs = self._composition_costs
        pure = costs.estimate(tuple(work for _, work, _, _ in rows), ())
        if pure is None:
            return None
        release = min(finish for _, _, _, finish in rows)
        first_slack = tuple(ttft + self._composition_ttft * factor for factor in (1., 1.5, 2.))
        advancing_late_queue = queue_has_draft_demand and first_slack[-1] <= 0
        choices = []
        for deferred in rows:
            mixed_rows = [row for row in rows if row is not deferred]
            work = tuple(row[1] for row in mixed_rows)
            if sum(work) + prompt > token_budget:
                continue
            mixed = costs.estimate_ordinary_mix(work, prompt)
            followup = costs.estimate((deferred[1],), ())
            if mixed is None or followup is None:
                continue
            if price_early_prefill(
                    pure=pure, mixed=mixed, followup=followup, releases_in=release,
                    first_slack=first_slack, verify_slack=[row[2] for row in (*mixed_rows, deferred)],
                    draining=len(s.waiting) == 1 or advancing_late_queue):
                quote = dict(pure_s=pure, mixed_s=mixed, next_verify_s=followup, slot_s=release)
                if advancing_late_queue:
                    quote["advancing_late_queue"] = True
                if late_sole_prefill:
                    quote["late_sole_prefill"] = True
                choices.append((mixed + followup, -deferred[2][0], deferred[0], mixed_rows, quote))
        if not choices:
            return None
        _, _, deferred_id, chosen, quote = min(choices)
        planned = tuple(row[0] for row in chosen)
        self._physical_prefill_quote = head.request_id, planned, deferred_id, quote
        return planned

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

    def online_prefill_fits(self, verify, occupied, token_budget, *, replacing_verify=False):
        """Check whether giving one Verify row to a waiting Prefill can fill the batch."""
        if not self.s.waiting or token_budget is None:
            return False
        request = self.s.waiting.peek_request()
        if (request.status != RequestStatus.WAITING
                or request.num_computed_tokens or request.num_output_tokens
                or request.has_encoder_inputs or request.lora_request is not None
                or time.time() - request.arrival_time < self._online_prefill_wait):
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
        if prompt_tokens <= 0 or prompt_tokens > available:
            return False
        if (not replacing_verify and verify and self.backed_idle_prefill_demand()
                and len(self.ready) < self.s.max_num_running_reqs
                and self.physical_idle_prefill_fits(request, 0, prompt_tokens)):
            return self.target_allocation_fits_kv(request, prompt_tokens, computed=0, lookahead=0)
        if not self.target_refill_demand_allows():
            return False
        # The scheduler repeats the safety test against the actual live allocation.
        if not self.target_allocation_fits_kv(
                request, prompt_tokens, computed=0, lookahead=0,
                require_complete_reservation=True):
            return False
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

    def _can_supply_another_first_draft(self, request, free, *, require_single_forward=True):
        """Allow one pending first Draft, then require real pages for the next cohort."""
        awaiting = getattr(self, "_first_target_commit", {})
        pending = [req for req in self.s.running if req is not request
                   and (req.request_id in awaiting or not req.num_output_tokens)]
        if not pending:
            return True
        inputs = [req.num_prompt_tokens + 1 for req in (*pending, request)]
        pages = sum((count + self.block_size - 1) // self.block_size for count in inputs)
        return (pages <= free
                and (not require_single_forward or sum(inputs) <= self.s.max_num_scheduled_tokens))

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

    def _safe_kv_claims(self, candidate=None):
        from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
        manager = self.s.kv_cache_manager
        requests = list(self.s.running)
        if candidate is not None and all(r is not candidate for r in requests):
            if any(r.request_id == candidate.request_id for r in requests):
                raise RuntimeError('KV candidate request identity mismatch')
            requests.append(candidate)
        claims = []
        lookahead = self.s.num_lookahead_tokens
        # READY Verify uses its actual candidate query without lookahead.
        # Ordinary Target work may use lookahead, without a candidate query.
        target_extra = (max(self.max_k, lookahead) if getattr(self, "_exact_reclaim_deficit", False)
                        else self.max_k + lookahead)
        for request in requests:
            rid = request.request_id
            end = request.num_prompt_tokens + request.max_tokens
            def pages(tokens):
                return (min(tokens, self.s.max_model_len) + self.block_size - 1) // self.block_size
            target_blocks, = manager.get_blocks(rid).blocks
            draft_blocks = self.leases.get(rid) or self.cached_leases.get(rid, ())
            claims.append(KVClaim(rid, len(target_blocks), len(draft_blocks),
                                  pages(end + target_extra),
                                  pages(end+self.max_k)))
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
        if getattr(self, "_physical_only_admission", False):
            progress = getattr(self, "_kv_progress_request_id", None)
            if getattr(self, "_physical_refill_pressure", False):
                continuing = [req for req in self.s.running
                              if req.num_output_tokens and not req.is_finished()]
                if not any(req.request_id == progress for req in continuing):
                    next_finish = min(continuing, default=None, key=lambda req: (
                        req.max_tokens - req.num_output_tokens, req.request_id))
                    progress = next_finish.request_id if next_finish is not None else None
                    if progress is not None:
                        logger.info("[CDB_PHYSICAL_PROGRESS_OWNER] %s", json.dumps(dict(
                            id=progress, remaining=next_finish.max_tokens-next_finish.num_output_tokens,
                            window=self.window)))
            self._kv_progress_request_id = progress
            running = sorted(self.s.running, key=lambda req: req.request_id != progress)
            return {req.request_id: i for i, req in enumerate(running)}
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

        margin = 2 * self.s.max_num_running_reqs
        if complete_reservations_fit(target_free, draft_free, claims, margin=margin):
            return True

        members = (*self.s.running, candidate)
        remaining = [max(0, req.max_tokens - req.num_output_tokens)
                     for req in members]
        horizon = min((tokens for tokens in remaining if tokens), default=0)
        target_room = target_free - margin
        draft_room = draft_free - margin
        for req, claim, tokens in zip(members, claims, remaining, strict=True):
            assert req.request_id == claim.request_id
            length = (req.num_prompt_tokens + req.num_output_tokens
                      + min(tokens, horizon) + self.max_k)
            target_length = min(length + self.s.num_lookahead_tokens, self.s.max_model_len)
            draft_length = min(length, self.s.max_model_len)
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
            lookahead=self.s.num_lookahead_tokens)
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
                or (getattr(self, "_physical_only_admission", False)
                    and not self.target_refill_demand_allows())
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
        pool = self.s.kv_cache_manager.block_pool
        exact = getattr(self, "_exact_reclaim_deficit", False)
        released = 0
        for rid, take in taken.items():
            deficit = target_free + short - pool.get_num_free_blocks()
            if exact and take > deficit:
                return False
            computed, owned, _ = holding[rid]
            keep = len(owned) - take
            rebuild = max(0, computed - keep * block)
            host_saved = False
            if rebuild and getattr(self, "_host_target_prefill", False) and 0 < take <= deficit:
                host_saved = self._release_target_suffix(
                    rid, keep, owned, host_deficit=deficit, valid_inputs=computed)
            if not host_saved and not self._release_target_suffix(rid, keep, owned):
                # Earlier acknowledgements remain valid on an incomplete transfer.
                return False
            self.s.requests[rid].num_computed_tokens = computed - rebuild
            self.ready[rid]["target_rebuild"] = rebuild
            released += take
            logger.info("[CDB_TARGET_PREFILL_RECLAIM] %s", json.dumps(dict(
                head=head, donor=rid, pages=take, rebuild=rebuild, physical_deficit=short,
                host_saved=host_saved, free_before=target_free, prior_forward_settled_at_ns=committed,
                ending_verify=[], at_ns=time.monotonic_ns())))
        return released == sum(taken.values())

    def _release_target_suffix(self, rid, keep, owned, *, host_deficit=None, valid_inputs=None,
                               verify_escape=False, extend_host=False):
        manager = self.s.kv_cache_manager
        self._prefill_trim_serial = getattr(self, "_prefill_trim_serial", 0) + 1
        ids = [b.block_id for b in owned]
        payload = dict(serial=self._prefill_trim_serial, request=rid, pages=ids, keep=keep)
        if verify_escape:
            payload["verify_escape"] = True
        expected = dict(serial=self._prefill_trim_serial, request=rid, released=ids[keep:])
        if host_deficit is not None:
            from vllm.v1.spec_decode.cdb_av_host_kv import host_trim_metadata, merge_target_host_trim

            previous = self._target_host.get(rid)
            if (previous is not None) != extend_host:
                raise RuntimeError("Target host KV ownership changed before trim")
            ticket = self._prefill_trim_serial if previous is None else previous["ticket"]
            payload["host"] = dict(ticket=ticket, deficit=host_deficit, valid_inputs=valid_inputs)
            if extend_host:
                payload["host"]["previous"] = previous
            saved = host_trim_metadata(payload["host"], self.block_size, keep, len(ids))
            expected["host"] = merge_target_host_trim(saved, previous, self.block_size)
        try:
            ack = self.rpc("trim_target_suffix_for_prefill", payload)
        except (TimeoutError, ConnectionError):
            ack = self.rpc("trim_target_suffix_for_prefill", payload)
        if ack == {"declined": True, "serial": self._prefill_trim_serial}:
            return False
        if ack != expected:
            raise RuntimeError("Target Prefill suffix acknowledgement mismatch")
        authoritative, = manager.coordinator.get_blocks(rid)
        if (authoritative is not owned or [b.block_id for b in owned] != ids
                or any(b.ref_cnt != 1 or b.is_null for b in owned[keep:])):
            raise RuntimeError("Target Prefill suffix ownership changed")
        tail = owned[keep:]
        manager.block_pool.free_blocks(tail)
        del owned[keep:]
        if host_deficit is not None:
            self._target_host[rid] = ack["host"]
        return True

    def _drop_host_kv(self, domain, rid, snapshots):
        if not (snapshot := snapshots.get(rid)):
            return
        payload = dict(domain=domain, request=rid, ticket=snapshot["ticket"])
        try:
            ack = self.rpc("drop_host_kv", payload)
        except (TimeoutError, ConnectionError):
            ack = self.rpc("drop_host_kv", payload)
        if ack != {"dropped": True}:
            raise RuntimeError("Host KV drop acknowledgement mismatch")
        del snapshots[rid]

    def materialize_target_ready_prefix(self, request, count):
        """Restore confirmed inputs after this Verify has reserved its full extent."""
        rid = request.request_id
        snapshot = self._target_host.get(rid)
        if snapshot is None:
            return 0
        positions = snapshot["positions"]
        start = request.num_computed_tokens
        rebuild = snapshot["valid_inputs"] - start
        if (rid in self._verify_temporary or start != positions[0] * self.block_size
                or rebuild <= 0 or rebuild != self.ready[rid].get("target_rebuild")
                or start + rebuild != request.num_tokens - 1
                or count != rebuild + len(self.ready[rid]["tokens"]) + 1):
            self._drop_host_kv("Target", rid, self._target_host)
            return 0
        owned, = self.s.kv_cache_manager.get_block_ids(rid)
        destination = owned[positions[0]:positions[-1] + 1]
        if len(destination) != len(positions):
            raise RuntimeError("Target host KV lost its complete reservation")
        payload = dict(domain="Target", request=rid, ticket=snapshot["ticket"],
                       positions=positions, destination=list(destination))
        try:
            ack = self.rpc("restore_host_kv", payload)
        except (TimeoutError, ConnectionError):
            ack = self.rpc("restore_host_kv", payload)
        if ack == {"restored": False}:
            self._drop_host_kv("Target", rid, self._target_host)
            return 0
        if ack != dict(restored=True, **payload):
            raise RuntimeError("Target host KV restore acknowledgement mismatch")
        self._drop_host_kv("Target", rid, self._target_host)
        request.num_computed_tokens += rebuild
        self.ready[rid]["target_rebuild"] = 0
        logger.info("[CDB_TARGET_HOST_KV_RESTORED] %s", json.dumps(dict(
            id=rid, pages=len(destination), inputs=rebuild, at_ns=time.monotonic_ns())))
        return rebuild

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
        missing = growth - free[0]
        if missing <= 0:
            return False
        margin = self._kv_progress_margin()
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
                donor=donor, receiver=rid, returned=missing, valid=valid, growth=growth,
                physical_deficit=missing, free_before=free[0],
                prior_rejected=committed[donor], at_ns=time.monotonic_ns())))
            return True
        return False

    def target_rebuild_inputs(self, rid, record):
        return record.get("target_rebuild", 0) + getattr(self, "_verify_cache_debt", {}).get(rid, 0)

    def _physical_ready_progress_handoff(self, request, growth):
        """Let a ready recipient itself witness progress after using free pages."""
        if (not getattr(self, "_physical_ready_handoff", False)
                or self._verify_temporary
                or request.request_id not in self.ready
                or request.status != RequestStatus.RUNNING):
            return None
        free = self.s.kv_cache_manager.block_pool.get_num_free_blocks()
        if growth > free:
            return None

        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth

        claims = self._safe_kv_claims()
        rid = request.request_id
        previous = self._live_progress_id(claims)
        if (previous is None or previous == rid
                or getattr(self, "_ready_progress_handoff", None) == previous):
            return None
        claim = next(c for c in claims if c.request_id == rid)
        if claim.target + growth > claim.max_target:
            return None
        draft_free = self.draft_pool.get_num_free_blocks()
        order = progress_after_growth(free, draft_free, claims, rid, target=growth,
                                      margin=self._kv_progress_margin(), progress=rid)
        return (previous, free, draft_free) if order else None

    def _fund_stalled_verify_from_host(self, request, needed, scheduled):
        """Fund an otherwise blocked Verify after current work has settled."""
        if not getattr(self, "_target_verify_host_escape", False) or scheduled:
            return None
        rid = request.request_id
        manager = self.s.kv_cache_manager
        free = manager.block_pool.get_num_free_blocks()
        claims = {claim.request_id: claim for claim in self._safe_kv_claims()}
        receiver = claims[rid]
        missing = needed - receiver.target - free
        if missing <= 0 or needed > receiver.max_target:
            return None
        physical_only = getattr(self, "_physical_only_admission", False)
        both_empty = physical_only and free == 0 and self.draft_pool.get_num_free_blocks() == 0
        if both_empty:
            self._note_physical_refill_pressure("Target")
        if physical_only:
            budget = self.s.max_num_scheduled_tokens
            for other in getattr(self, "_target_ready_candidates", set()) - {rid}:
                peer = self.s.requests[other]
                record = self.ready[other]
                if (peer.is_finished() or peer.status != RequestStatus.RUNNING
                        or peer.num_output_placeholders):
                    continue
                work = len(record["tokens"]) + 1 + self.target_rebuild_inputs(other, record)
                if not (work <= budget and peer.num_computed_tokens + work <= self.s.max_model_len - 1):
                    continue
                chosen = self.target_ready_query_within_pages(peer, work)
                end = peer.num_computed_tokens + chosen
                needed_pages = (end + self.block_size - 1) // self.block_size
                if needed_pages <= claims[other].target + free:
                    return None
        if (not physical_only and (needed != receiver.max_target
                or receiver.max_draft - receiver.draft > self.draft_pool.get_num_free_blocks())):
            return None
        unavailable = self.leases.keys() | self.inflight.keys() | {rid}
        possible = self.ready.keys() - unavailable
        idle = set()
        if physical_only:
            idle = ((self.cached_leases.keys() & self.commits.keys() & claims.keys())
                    - unavailable - self.ready.keys() - self._target_host.keys())
        folded = []
        now = time.monotonic()
        pin = self._live_progress_id(claims.values()) if physical_only else None
        retry_folded_idle = both_empty and pin == rid
        ranked = sorted(possible | idle, key=lambda r: (
            r in idle, r == pin, self._ready_reclaim_urgency(r, now) if physical_only else 0.,
            self.s.requests[r].num_computed_tokens))
        for donor in ranked:
            peer = self.s.requests[donor]
            owned, = manager.coordinator.get_blocks(donor)
            keep = len(owned) - missing
            resident_end = peer.num_computed_tokens
            logical_end = peer.num_tokens - 1
            record = self.ready.get(donor)
            waiting = getattr(self, "draft_wait", {}).get(donor)
            prior_idle_debt = self._verify_cache_debt.get(donor, 0)
            repeat = (retry_folded_idle and donor in idle
                      and 0 < prior_idle_debt == logical_end - resident_end)
            if record is None and (peer.spec_token_ids or (resident_end != logical_end and not repeat)
                                   or peer.has_encoder_inputs or peer.lora_request is not None):
                continue
            if waiting is not None and (waiting["request"] is not peer
                    or waiting["computed"] != resident_end
                    or waiting["context"] != RefillQueue.context(peer)):
                continue
            cap = (len(record["tokens"]) if record is not None else self.max_k) + 1
            if (keep < 0 or len(owned) != claims[donor].target or peer.is_finished()
                    or peer.status != RequestStatus.RUNNING or peer.num_output_placeholders
                    or not keep*self.block_size < resident_end <= len(owned)*self.block_size
                    or any(b.ref_cnt != 1 or b.is_null for b in owned[keep:])):
                continue
            rebuild = logical_end - keep*self.block_size
            if rebuild + cap > self.s.max_num_scheduled_tokens:
                continue
            snapshot = self._target_host.get(donor)
            can_extend = (physical_only and snapshot is not None
                          and snapshot["valid_inputs"] == logical_end
                          and resident_end == snapshot["positions"][0]*self.block_size)
            host_candidate = record is not None and (can_extend or (
                snapshot is None and resident_end == logical_end))
            if host_candidate and self._release_target_suffix(
                    donor, keep, owned, host_deficit=missing, valid_inputs=resident_end,
                    verify_escape=True, extend_host=can_extend):
                peer.num_computed_tokens = keep*self.block_size
                self.ready[donor]["target_rebuild"] = rebuild
                if can_extend:
                    logger.info("[CDB_TARGET_HOST_KV_EXTENDED] %s", json.dumps(dict(
                        donor=donor, receiver=rid, pages=missing, window=self.window)))
                return donor, missing, free, True
            # Fold known inputs into the donor's ordinary Verify when host
            # storage cannot fund this real shortage. Its candidates stay live.
            existing_debt = record.get("target_rebuild", 0) if record is not None else prior_idle_debt
            if (physical_only and keep > 0 and logical_end - resident_end == existing_debt
                    and (repeat or donor not in self._verify_cache_debt)):
                cost = rebuild + self._ready_reclaim_urgency(donor, now)
                folded.append((repeat, donor == pin, cost, donor, keep, owned, rebuild, waiting))
        for repeat, _, _, donor, keep, owned, rebuild, waiting in sorted(folded):
            if not self._release_target_suffix(donor, keep, owned):
                continue
            self._drop_host_kv("Target", donor, self._target_host)
            computed = keep*self.block_size
            self.s.requests[donor].num_computed_tokens = computed
            if waiting is not None:
                waiting["computed"] = computed
            if donor in self.ready:
                self.ready[donor]["target_rebuild"] = rebuild
            else:
                old_debt = self._verify_cache_debt.get(donor, 0)
                self._verify_cache_debt[donor] = rebuild
                logger.info("[CDB_TARGET_IDLE_KV_DONOR] %s", json.dumps(dict(
                    donor=donor, receiver=rid, pages=missing, rebuild=rebuild, window=self.window)))
                if repeat:
                    logger.info("[CDB_TARGET_REPEAT_IDLE_RECLAIM] %s", json.dumps(dict(
                        id=rid, donor=donor, pages=missing, free_before=free, old_debt=old_debt,
                        rebuild=rebuild, window=self.window, at_ns=time.monotonic_ns())))
            return donor, missing, free, False
        return None

    def target_ready_query_within_pages(self, request, count):
        """Verify a real proposal prefix before reclaiming pages for its tail."""
        rid = request.request_id
        candidates = self.ready[rid]["tokens"]
        if (count != len(candidates) + 1 or request.num_output_placeholders
                or request.num_computed_tokens != request.num_tokens - 1
                or self.target_rebuild_inputs(rid, self.ready[rid])):
            return count
        manager = self.s.kv_cache_manager
        owned = len(manager.get_block_ids(rid)[0])
        available = owned + manager.block_pool.get_num_free_blocks()
        backed = available * self.block_size - request.num_computed_tokens
        return backed if 2 <= backed < count else count

    def reserve_target_ready(self, request, count, scheduled, scheduled_verify, *,
                             untrimmed_count=None):
        """An offered row is committed only after its complete query has pages."""
        rid = request.request_id
        if untrimmed_count is not None and (
                not getattr(self, "_physical_only_admission", False)
                or untrimmed_count != len(self.ready[rid]["tokens"]) + 1
                or not 2 <= count < untrimmed_count):
            raise RuntimeError("Invalid physical Target proposal reservation")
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
        durable = (temporary or needed <= held
                   or self.target_allocation_fits_kv(request, count, lookahead=0))
        handoff = None if durable else self._physical_ready_progress_handoff(request, needed - held)
        funded = (durable or handoff or self.reclaim_unwritten_after_verify(request, count, scheduled)
                  or (not settle and self.admit_temporary_verify_page(request, count, scheduled_verify)))
        escape = None if funded else self._fund_stalled_verify_from_host(request, needed, scheduled)
        if not (funded or escape):
            if rid not in self._target_page_wait:
                at = self._target_page_wait[rid] = time.monotonic_ns()
                logger.info("[CDB_TARGET_READY_PAGE_WAIT] %s", json.dumps(dict(
                    id=rid, held=held, needed=needed, query=count,
                    free=manager.block_pool.get_num_free_blocks(), at_ns=at)))
            return None
        blocks = manager.allocate_slots(request, count, num_lookahead_tokens=0)
        if blocks is None:
            raise RuntimeError("Target READY promise lost before a completed reservation")
        if untrimmed_count is not None:
            self.__dict__.setdefault("_target_page_short_verify", {})[rid] = count - 1
            logger.info("[CDB_TARGET_PAGE_SHORT_VERIFY] %s", json.dumps(dict(
                id=rid, original=untrimmed_count - 1, verify=count - 1, window=self.window)))
        if handoff:
            previous, target_free, draft_free = handoff
            self._kv_progress_request_id = self._ready_progress_handoff = rid
            logger.info("[CDB_PHYSICAL_READY_HANDOFF] %s", json.dumps(dict(
                id=rid, previous=previous, growth=needed - held, target_free=target_free,
                draft_free=draft_free, query=count, peer_rows=len(scheduled_verify),
                at_ns=time.monotonic_ns())))
        if escape is not None:
            donor, missing, free, host_saved = escape
            pin = None
            if getattr(self, "_physical_only_admission", False):
                previous = self.s.requests.get(getattr(self, "_kv_progress_request_id", None))
                if previous is not None and not previous.is_finished() and previous.request_id != donor:
                    pin = previous.request_id
            self._kv_progress_request_id = pin or rid
            event = "CDB_TARGET_VERIFY_HOST_ESCAPE" if host_saved else "CDB_TARGET_VERIFY_FOLDED_ESCAPE"
            logger.info("[%s] %s", event, json.dumps(dict(
                id=rid, donor=donor, deficit=missing, free_before=free, window=self.window,
                progress=self._kv_progress_request_id)))
        if temporary:
            self._verify_temporary[rid] = keep
        self._target_page_wait.pop(rid, None)
        ticket = getattr(self, "_target_release_ticket", None)
        if ticket is not None and rid == ticket[0]:
            self._target_release_allocation = rid, ticket[1], time.monotonic_ns()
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
        free_after = self.s.kv_cache_manager.block_pool.get_num_free_blocks()
        if free_after > free_before and self._target_page_wait:
            self._target_release_at = self._target_forward_settled_ns
        sample = self.__dict__.pop("_target_batch_observation", None)
        composition = getattr(self, "_composition_costs", None)
        if sample is not None and composition is not None:
            elapsed = self._target_forward_settled_ns/1e9 - sample.started
            if elapsed > 0 and sample.received.keys() == set((*sample.verify, *sample.prefill)):
                composition.observe(len(sample.verify), len(sample.prefill), sample.verify_inputs,
                                    sample.prefill_inputs, elapsed)
        elif sample is not None:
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
                or request.num_output_placeholders or rid in self._verify_cache_debt):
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
        if (rid == pin or free < 1 or needed != current.target + 1
                or current.target == 0 or request.num_computed_tokens > current.target * block
                or needed > current.max_target
                or max_rebuild + self.max_k + 1 > self.s.max_num_scheduled_tokens):
            return False
        # The existing proof must hold if this one temporary page is returned.
        # Counting the new page here would turn it into a durable reservation.
        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

        if progress_sequence(free, self.draft_pool.get_num_free_blocks(), claims,
                             margin=self._kv_progress_margin(), progress=pin) is None:
            return False
        self._verify_temporary[rid] = current.target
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

        if pin is None or pin not in verify_ids:
            return False
        rid = receiver.request_id
        waiting = self._target_page_wait.keys() | self._verify_cache_debt.keys()
        if not self.ready.keys() & (waiting - {rid}):
            return False
        incumbent = self.s.requests[pin]
        remaining = receiver.max_tokens - receiver.num_output_tokens
        incumbent_remaining = incumbent.max_tokens - incumbent.num_output_tokens
        if remaining <= 0 or remaining + self.block_size > incumbent_remaining:
            return False
        if progress_sequence(*free, claims, margin=0, progress=rid) is None:
            return False
        self._kv_progress_request_id = rid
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
        if getattr(self, "_physical_only_admission", False):
            manager = self.s.kv_cache_manager
            held = len(manager.get_block_ids(request.request_id)[0])
            return pages <= held + manager.block_pool.get_num_free_blocks()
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

    def _draft_refill_progress_witness(self, request, extra, active, planned):
        """Prove Draft growth from current pages with another executable finisher."""
        from vllm.v1.spec_decode.cdb_av_kv_progress import (
            can_refill_with_progress, progress_after_growth,
        )

        claims = self._safe_kv_claims()
        pin = self._live_progress_id(claims)
        free = (self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
                self.draft_pool.get_num_free_blocks())
        if pin is None or extra > free[1]:
            return None
        owned = set(active) | (self.ready.keys() - self.inflight.keys())
        ready = (self.s.requests[rid] for rid in owned - {pin, request.request_id})
        ordered = sorted((r for r in ready if not r.is_finished()),
                         key=lambda r: r.max_tokens-r.num_output_tokens)
        for peer in ordered:
            witness = peer.request_id
            if (can_refill_with_progress(self.s.max_num_running_reqs, active, planned,
                                         request.request_id, progress=witness)
                    and progress_after_growth(*free, claims, request.request_id, draft=extra,
                                               margin=self._kv_progress_margin(),
                                               progress=witness) is not None):
                return witness
        return None

    def draft_allocation_fits_kv(self, request, extra):
        if getattr(self, "_physical_only_admission", False):
            return 0 <= extra <= self.draft_pool.get_num_free_blocks()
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
        self.__dict__.pop("_physical_prefill_quote", None)
        if self.safe_kv_enabled:
            # The resource proof must have a scheduling opportunity. Preserve
            # original request order among feasible finishers; blocked requests
            # cannot occupy every Ready slot ahead of the progress request.
            order = self._safe_kv_order()
            self.s.running.sort(key=lambda request: order[request.request_id])
        result = super().begin_target_schedule(token_budget)
        if getattr(self, "_simple_carry", False):
            now = time.monotonic()
            wall = time.time()
            cutoff = wall + (self._draft_deadline.target_s or 0.)
            pin = getattr(self, "_simple_target_finisher", None)

            def priority(request):
                rid = request.request_id
                if rid in self._target_ready_candidates:
                    return (rid != pin, self._simple_tpot_deadline(rid, now) - now)
                if not request.num_output_tokens and request.arrival_time + self._simple_ttft <= cutoff:
                    return True, request.arrival_time + self._simple_ttft - wall
                return True, float("inf")

            self.s.running.sort(key=priority)
        elif getattr(self, "_physical_refill_pressure", False):
            self._prefer_lower_target_deficit()
        return result

    def _prefer_lower_target_deficit(self):
        candidates = getattr(self, "_target_ready_candidates", set())
        if len(candidates) < 2:
            return
        manager = self.s.kv_cache_manager
        free = manager.block_pool.get_num_free_blocks()
        order = [request for request in self.s.running if request.request_id in candidates]
        deficits = {}
        for request in order:
            rid = request.request_id
            record = self.ready[rid]
            work = len(record["tokens"]) + 1 + self.target_rebuild_inputs(rid, record)
            work = self.target_ready_query_within_pages(request, work)
            end = request.num_computed_tokens + work
            needed = (end + self.block_size - 1) // self.block_size
            deficits[rid] = max(0, needed - len(manager.get_block_ids(rid)[0]) - free)
        self.s.running.sort(key=lambda request: (
            request.request_id not in candidates, deficits.get(request.request_id, 0)))
        first, selected = order[0].request_id, self.s.running[0].request_id
        if first != selected:
            emit("p2_target_physical_cost_order", window=self.window, previous=first,
                 selected=selected, previous_deficit=deficits[first], selected_deficit=deficits[selected])

    def draft_plan_requests(self):
        requests = super().draft_plan_requests()
        if getattr(self, "_simple_carry", False):
            now = time.monotonic()
            return sorted(requests, key=lambda req: (
                req.request_id not in self.carry, self._simple_tpot_deadline(req.request_id, now)))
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
        return requests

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
        self._draft_refill_progress_transfer = is_enabled("CDB_AV_DRAFT_REFILL_PROGRESS_TRANSFER")
        if self._draft_refill_progress_transfer and not (
                self.online_phase_enabled and self.progress_kv_enabled):
            raise ValueError("Draft progress transfer requires online two-domain progress")
        self._simple_carry = is_enabled("CDB_AV_SIMPLE_CARRY")
        composition = is_enabled("CDB_AV_TARGET_COMPOSITION")
        if self._simple_carry or composition:
            self._simple_stream: dict[str, tuple[float, int]] = {}
        if composition:
            from vllm.v1.spec_decode.cdb_av_draft_deadline import TargetCompositionCosts
            from vllm.v1.spec_decode.cdb_av_online_phase import online_wait_seconds

            if self._draft_deadline is None or not self.progress_kv_enabled or not self.online_phase_enabled:
                raise ValueError("Target composition requires online two-domain delivery history")
            self._composition_costs = TargetCompositionCosts()
            self._composition_ttft = online_wait_seconds("CDB_AV_TARGET_COMPOSITION_TTFT_MS", 0)
            if is_enabled("CDB_AV_PHYSICAL_ONLY_ADMISSION"):
                self._composition_tpot = online_wait_seconds("CDB_AV_TARGET_COMPOSITION_TPOT_MS", 0)
        if self._simple_carry:
            from vllm.v1.spec_decode.cdb_av_online_phase import online_wait_seconds

            if (self._draft_deadline is None or not self.online_phase_enabled
                    or not self.progress_kv_enabled):
                raise ValueError("Simple CARRY priority requires online exact delivery history")
            self._simple_ttft = online_wait_seconds("CDB_AV_SIMPLE_CARRY_TTFT_MS", 0)
            if self._simple_ttft <= 0:
                raise ValueError("Simple CARRY priority requires a positive TTFT budget")
            logger.info("[CDB_SIMPLE_CARRY_POLICY] %s", json.dumps(dict(
                ttft_s=self._simple_ttft, tpot_s=self._draft_deadline.budget_s,
                tpot_mode="cumulative_recoverable", ttft_mode="recoverable")))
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
        self._physical_ready_handoff = is_enabled("CDB_AV_PHYSICAL_READY_HANDOFF")
        if self._physical_ready_handoff and (
                not self.progress_kv_enabled or not self._exact_reclaim_deficit):
            raise ValueError("Physical READY handoff requires exact two-pool progress")
        self._settled_verify_admission = is_enabled("CDB_AV_SETTLED_VERIFY_ADMISSION")
        if self._settled_verify_admission and not self._target_verify_deferred_cache:
            raise ValueError("Settled Verify admission requires deferred cache")
        self._coordinate_verify_recovery = is_enabled("CDB_AV_COORDINATE_VERIFY_RECOVERY")
        self._post_forward_reclaim = is_enabled("CDB_AV_POST_FORWARD_RECLAIM")
        self._host_target_prefill = is_enabled("CDB_AV_HOST_TARGET_PREFILL")
        self._target_verify_host_escape = is_enabled("CDB_AV_TARGET_VERIFY_HOST_ESCAPE")
        if self._target_verify_host_escape and not (
                self._host_target_prefill and self._target_verify_deferred_cache and self._exact_reclaim_deficit):
            raise ValueError("Target host Verify escape requires exact deferred Verify and Target host KV")
        self._physical_only_admission = is_enabled("CDB_AV_PHYSICAL_ONLY_ADMISSION")
        self._backed_draft_supply = is_enabled("CDB_AV_BACKED_DRAFT_SUPPLY")
        if self._backed_draft_supply and not self._physical_only_admission:
            raise ValueError("Backed Draft supply requires physical-only admission")
        self._price_backed_draft_supply = is_enabled("CDB_AV_PRICE_BACKED_DRAFT_SUPPLY")
        if self._price_backed_draft_supply and not (self._backed_draft_supply and composition):
            raise ValueError("Priced Draft supply requires backed Draft supply and delivery budgets")
        self._backed_supply_delivery_quotes = 0
        self._backed_supply_delivery_vetoes = 0
        self._price_backed_draft_kv = is_enabled("CDB_AV_PRICE_BACKED_DRAFT_KV")
        if self._price_backed_draft_kv and not (self._backed_draft_supply and composition):
            raise ValueError("Priced Draft KV requires backed Draft supply and delivery history")
        self._backed_supply_kv_quotes = 0
        self._backed_supply_kv_vetoes = 0
        self._price_backed_prefill_drain = is_enabled("CDB_AV_PRICE_BACKED_PREFILL_DRAIN")
        if self._price_backed_prefill_drain and not (
                self._price_backed_draft_kv and self._price_backed_draft_supply):
            raise ValueError("Priced Prefill drain requires both delivery and KV supply estimates")
        if self._physical_only_admission and not self._target_verify_host_escape:
            raise ValueError("Physical-only admission needs recovery for a stalled Target Verify")
        self._host_draft_cached = is_enabled("CDB_AV_HOST_DRAFT_CACHED")
        self._target_host, self._draft_host = {}, {}
        if self._host_draft_cached and not (
                self.progress_kv_enabled and self._exact_reclaim_deficit and self._resident_draft_funding
                and int(os.getenv("CDB_AV_HOST_KV_PAGES", "0")) > 0):
            raise ValueError("Draft host KV requires exact two-pool funding and host capacity")
        if self._host_target_prefill and not (
                self._coordinate_verify_recovery and self._post_forward_reclaim
                and self._combined_prefill_reclaim and self._exact_reclaim_deficit
                and int(os.getenv("CDB_AV_HOST_KV_PAGES", "0")) > 0):
            raise ValueError("Target host KV requires coordinated exact Prefill reclaim and host capacity")
        self._joint_reclaim_batch = is_enabled("CDB_AV_JOINT_RECLAIM_BATCH")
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
                                     first_draft=False, packed_decode=False, continuation_prefill=False):
        """Fund real Draft growth with READY pages or idle host-backed cache."""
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
        physical_only = getattr(self, "_physical_only_admission", False)
        if exact and extra <= free[1]:
            return False
        if physical_only and free == (0, 0):
            self._note_physical_refill_pressure("Draft")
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
                    or (physical_only and did in getattr(self, "_draft_host", {}))
                    or did == pin or ('kv_valid_upto' in row and not physical_only)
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
                    logical_valid = row["context_tokens"] + candidates - 1
                    resident_valid = row.get("kv_valid_upto", logical_valid)
                    priority = 0. if terminal else self._ready_reclaim_urgency(did, now)
                    offer = ReadySuffix(
                        did, len(pages), expendable, 0 if terminal else resident_valid, priority)
                    exact_offers.append((offer, growth, 0 if terminal else logical_valid + 2))
        if exact:
            receiver_growth = verify_growth(request, 1 if first_draft else cap)
            if physical_only:
                from vllm.v1.spec_decode.cdb_av_staged_prefill import physical_draft_funding_plan

                plan = physical_draft_funding_plan(
                    exact_offers, extra-free[1], self.block_size,
                    self.s.max_num_scheduled_tokens, self.s.max_num_running_reqs)
            else:
                plan = exact_draft_funding_plan(
                    free, claims, rid, extra, exact_offers, block=self.block_size, progress=pin,
                    target_growth=receiver_growth, budget=self.s.max_num_scheduled_tokens,
                    capacity=self.s.max_num_running_reqs, packed_decode=packed_decode)
        else:
            plan = ready_funding_plan(free, claims, rid, extra, offers, margin=margin,
                                      progress=pin, target_growth=verify_growth(request,cap))
        marker = (request.num_tokens, extra, bool(self.ready), bool(offers), bool(plan),
                  first_draft, packed_decode, continuation_prefill)
        if same_window:
            logger.info('[CDB_WINDOW_READY_FUNDING] %s', json.dumps(dict(
                receiver=rid, position=request.num_tokens, window=self.window,
                step=self._p3_steps, donors=list(window_ready), offers=offers, plan=plan,
                free=free, physical=extra > free[1])))
        if getattr(request, '_cdb_ready_funding_offer', None) != marker:
            request._cdb_ready_funding_offer = marker
            exact_quote = (dict(target_growth=receiver_growth, packed_decode=packed_decode,
                                first_draft=first_draft, continuation_prefill=continuation_prefill)
                           if exact else {})
            logger.info('[CDB_DRAFT_FUNDING_OFFER] %s', json.dumps(dict(
                id=rid, position=request.num_tokens, extra=extra, free=free, ready=len(self.ready),
                offers=offers, plan=plan, pin=pin, physical=extra>free[1], **exact_quote)))
        if not plan:
            return bool(exact and (physical_only or first_draft or packed_decode or continuation_prefill)
                        and getattr(self, "_host_draft_cached", False)
                        and self._fund_draft_from_host_snapshot(request, extra, receiver_growth))
        for did, keep in plan:
            row = window_ready[did] if did in window_ready else self.ready[did]
            candidates = row['candidate_count'] if did in window_ready else len(row['tokens'])
            previous_valid = row.get('kv_valid_upto', row['context_tokens'] + candidates - 1)
            ack = self._ack_ready_suffix(
                did, keep, physical_requirement=extra if physical_only else None,
                window_ready=window_ready.get(did))
            if ack is None:
                raise RuntimeError('Prechecked READY Draft funding lost ownership')
            tokens = ack["tokens"] if did in window_ready else row["tokens"]
            discarded = previous_valid - ack['valid_inputs']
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

    def _fund_draft_from_host_snapshot(self, receiver, extra, target_growth):
        """Use idle verified Draft pages after the READY path cannot fund real growth."""
        from dataclasses import replace
        from vllm.v1.spec_decode.cdb_av_host_kv import host_trim_metadata
        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth

        available = self.draft_pool.get_num_free_blocks()
        deficit = extra - available
        if deficit <= 0:
            return False
        target_free = self.s.kv_cache_manager.block_pool.get_num_free_blocks()
        claims = {claim.request_id: claim for claim in self._safe_kv_claims()}
        rid = receiver.request_id
        pin = self._live_progress_id(claims.values())
        physical_only = getattr(self, "_physical_only_admission", False)
        receiver_claim = claims[rid]
        if physical_only:
            if extra + receiver_claim.draft > receiver_claim.max_draft:
                return False
        elif target_growth > target_free or target_growth + receiver_claim.target > receiver_claim.max_target:
            return False
        retry_staged = (physical_only and rid == pin and not self.ready
                        and target_free == available == 0)
        idle = ((self.cached_leases.keys() & self.commits.keys() & claims.keys())
                - self.ready.keys() - self.inflight.keys() - self.leases.keys() - {rid, pin})
        if not retry_staged:
            idle -= self._draft_host.keys()
        offers = []
        now = time.monotonic()
        for donor in idle:
            req = self.s.requests[donor]
            owned = self.cached_leases[donor]
            keep = len(owned) - deficit
            commit = self.commits[donor]
            previous_valid = commit.get("kv_valid_upto")
            if (keep < 0 or len(owned) != claims[donor].draft or req.is_finished()
                    or req.status != RequestStatus.RUNNING or req.spec_token_ids):
                continue
            old_prefix, tokens = commit["old_prefix"], commit["drafts"]
            prefix = list(req.prompt_token_ids) + list(req.output_token_ids)
            valid, _ = reuse_span(old_prefix + tokens[:-1], prefix, old_prefix, tokens, commit)
            if previous_valid is not None:
                valid = min(valid, previous_valid)
            retained = keep * self.block_size
            if valid <= retained:
                continue
            staged = self._draft_host.get(donor)
            extend = (staged is not None and keep > 0 and previous_valid == valid
                      and valid == staged["positions"][0] * self.block_size)
            host_candidate = keep > 0 and (previous_valid is None or extend)
            recoverable = (physical_only and len(prefix) - retained
                           <= self.s.max_num_scheduled_tokens - self.s.max_num_running_reqs + 1)
            if not (host_candidate or recoverable):
                continue
            if not physical_only:
                revised = dict(claims)
                revised[donor] = replace(claims[donor], draft=keep)
                if progress_after_growth(target_free, available + deficit, revised.values(), rid,
                                         target=target_growth, draft=extra, margin=0, progress=pin) is None:
                    continue
            rebuild = max(valid, staged["valid_inputs"] if staged else 0) - retained
            urgency = self._ready_reclaim_urgency(donor, now)
            rank = (True, rebuild, urgency) if staged else (False, urgency, rebuild)
            offers.append((*rank, donor, keep, valid, host_candidate, recoverable))
        for _, _, _, donor, keep, valid, host_candidate, recoverable in sorted(offers):
            owned = self.cached_leases[donor]
            self.draft_pool.validate_owned(owned)
            commit = self.commits[donor]
            old_inputs = len(commit["old_prefix"]) + len(commit["drafts"]) - 1
            ids = [page.block_id for page in owned]
            payload = dict(request=donor, fingerprint=commit["source_fp"], blocks=ids,
                           keep=keep, candidates=commit["drafts"])
            expected = dict(request=donor, fingerprint=commit["source_fp"], kept=ids[:keep],
                            released=ids[keep:], valid_inputs=min(keep * self.block_size, old_inputs))
            previous = self._draft_host.get(donor)
            if "kv_valid_upto" in commit:
                payload["prior_valid_inputs"] = commit["kv_valid_upto"]
            if previous is not None:
                payload["prior_host"] = previous
            attempts = []
            if host_candidate:
                if previous is None:
                    self._draft_host_serial = getattr(self, "_draft_host_serial", 0) + 1
                ticket = previous["ticket"] if previous else self._draft_host_serial
                host = dict(ticket=ticket, deficit=deficit, valid_inputs=valid)
                metadata = host_trim_metadata(host, self.block_size, keep, len(owned))
                if previous is not None:
                    metadata["positions"] += previous["positions"]
                    metadata["valid_inputs"] = previous["valid_inputs"]
                attempts.append((payload | {"host": host}, expected | {"host": metadata}))
            if recoverable:
                folded = expected if previous is None else expected | {"discarded_host_ticket": previous["ticket"]}
                attempts.append((payload, folded))
            for quote, proof in attempts:
                try:
                    ack = self.rpc('trim_ready_pages', quote)
                except (TimeoutError, ConnectionError):
                    ack = self.rpc('trim_ready_pages', quote)
                if ack == {"declined": True, "request": donor}:
                    continue
                if ack != proof:
                    raise RuntimeError("Draft idle KV trim acknowledgement mismatch")
                snapshot = ack.get("host")
                if snapshot is not None:
                    self._draft_host[donor] = snapshot
                else:
                    if previous is not None:
                        del self._draft_host[donor]
                    commit["packed_ready_recovery"] = True
                self.draft_pool.free_blocks(owned[keep:])
                del owned[keep:]
                commit["kv_valid_upto"] = ack["valid_inputs"]
                event = "CDB_DRAFT_HOST_KV_SAVED" if snapshot is not None else "CDB_DRAFT_IDLE_KV_FOLDED"
                logger.info("[%s] %s", event, json.dumps(dict(
                    receiver=rid, donor=donor, deficit=deficit,
                    pages=(len(snapshot["positions"]) if snapshot is not None and previous is None
                           else deficit),
                    free_before=available, target_growth=target_growth, at_ns=time.monotonic_ns())))
                if previous is not None:
                    logger.info("[CDB_DRAFT_REPEAT_IDLE_RECLAIM] %s", json.dumps(dict(
                        id=rid, donor=donor, deficit=deficit, free_before=available,
                        host_extended=snapshot is not None, at_ns=time.monotonic_ns())))
                return True
        return False

    def _restore_draft_host_for_plan(self, plan, reuse_start):
        rid = plan["req_id"]
        snapshot = self._draft_host.get(rid)
        if snapshot is None:
            return reuse_start
        positions = snapshot["positions"]
        valid = snapshot["valid_inputs"]
        if (plan["commit"] is None or not reuse_start < valid < len(plan["prefix"])
                or positions[-1] >= len(plan["blocks"])):
            self._drop_host_kv("Draft", rid, self._draft_host)
            return reuse_start
        payload = dict(domain="Draft", request=rid, ticket=snapshot["ticket"], positions=positions,
                       destination=plan["blocks"][positions[0]:positions[-1]+1],
                       attach=True, valid_inputs=valid)
        try:
            ack = self.rpc("restore_host_kv", payload)
        except (TimeoutError, ConnectionError):
            ack = self.rpc("restore_host_kv", payload)
        if ack == {"restored": False}:
            self._drop_host_kv("Draft", rid, self._draft_host)
            return reuse_start
        expected = dict(restored=True, **{key: value for key, value in payload.items() if key != "attach"})
        if ack != expected:
            raise RuntimeError("Draft host KV restore acknowledgement mismatch")
        plan["commit"]["kv_valid_upto"] = valid
        self._drop_host_kv("Draft", rid, self._draft_host)
        logger.info("[CDB_DRAFT_HOST_KV_RESTORED] %s", json.dumps(dict(
            id=rid, pages=len(positions), inputs=valid - reuse_start, at_ns=time.monotonic_ns())))
        return valid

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
        physical_only = getattr(self, "_physical_only_admission", False)
        if (ready is None or not blocks or (physical_only and rid in getattr(self, "_draft_host", {}))
                or ('kv_valid_upto' in ready and (not physical_only or fresh))
                or type(keep) is not int or not 0 <= keep < len(blocks)):
            return None
        claims = self._safe_kv_claims()
        pin = self._live_progress_id(claims)
        if rid == pin or not any(c.request_id == rid and c.draft == len(blocks) for c in claims):
            return None
        draft_free = self.draft_pool.get_num_free_blocks()
        released = len(blocks) - keep
        if physical_only:
            if physical_requirement is None or released > physical_requirement - draft_free:
                return None
        else:
            if physical_requirement is not None and not draft_free < physical_requirement <= draft_free + released:
                return None
            target_free = self.s.kv_cache_manager.block_pool.get_num_free_blocks()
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
        if 'kv_valid_upto' in ready:
            payload['prior_valid_inputs'] = ready['kv_valid_upto']
        if fresh:
            payload.update(window=self.window, step=self._p3_steps, candidate_count=count)
            expected.update(window=self.window, step=self._p3_steps)
        start_ns = time.monotonic_ns()
        host = None
        if (physical_only and not fresh and keep and getattr(self, "_host_draft_cached", False)
                and 'kv_valid_upto' not in ready and rid not in self._draft_host
                and ready['context_tokens'] // self.block_size > keep):
            from vllm.v1.spec_decode.cdb_av_host_kv import host_trim_metadata

            self._draft_host_serial = getattr(self, "_draft_host_serial", 0) + 1
            offer = dict(ticket=self._draft_host_serial, deficit=physical_requirement - draft_free,
                         valid_inputs=ready['context_tokens'])
            host = host_trim_metadata(offer, self.block_size, keep, len(blocks))
            quote = payload | {'host': offer}
            try:
                ack = self.rpc('trim_ready_pages', quote)
            except (TimeoutError, ConnectionError):
                ack = self.rpc('trim_ready_pages', quote)
            if ack == {'declined': True, 'request': rid}:
                host = None
            else:
                expected['host'] = host
        if host is None:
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
        if host is not None:
            self._draft_host[rid] = host
            logger.info("[CDB_DRAFT_READY_HOST_KV_SAVED] %s", json.dumps(dict(
                id=rid, pages=len(host["positions"]), valid_inputs=host["valid_inputs"],
                free_before=draft_free, at_ns=ack_ns)))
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
            if getattr(self, "_host_draft_cached", False):
                self._drop_host_kv("Draft", rid, self._draft_host)
            emit('reuse_lease_release',req_id=rid,reason=reason,blocks=[b.block_id for b in bs])
            if observe:
                released[rid] = len(bs)
        if observe:
            logger.info("[CDB_STAGED_PREFILL] %s", json.dumps(dict(
                event="natural_cached_release", reason=reason,
                at_ns=time.monotonic_ns(), ack_ns=ack_ns, rpc_start_ns=start_ns,
                released=released, draft_free=self.draft_pool.get_num_free_blocks())))

    def reconcile(self):
        super().reconcile()
        if getattr(self, "_physical_refill_pressure", False) and not (self.s.running or self.s.waiting):
            self._physical_refill_pressure = False
        if getattr(self, "_host_target_prefill", False):
            for rid in self._target_host.keys() - self.ready.keys():
                self._drop_host_kv("Target", rid, self._target_host)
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
                    if hasattr(self, "_simple_stream"):
                        self._simple_stream.pop(rid, None)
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
        verify = output.scheduled_spec_decode_tokens
        paced = self.__dict__.pop("_last_priced_draft_step", None)
        if paced is not None:
            window, peer, planned = paced
            logger.info("[CDB_PHYSICAL_LAST_DRAFT_STEP_VERIFY] %s", json.dumps(dict(
                id=peer, window=window, matched=window == self.window and set(planned) <= verify.keys(),
                verify_rows=len(verify), at_ns=time.monotonic_ns())))
        followup = self.__dict__.pop("_physical_prefill_followup", None)
        if followup is not None:
            head, deferred, started = followup
            logger.info("[CDB_PHYSICAL_PREFILL_VERIFY_FOLLOWUP] %s", json.dumps(dict(
                id=head, deferred=deferred, matched=deferred in verify, verify_rows=len(verify),
                elapsed_s=(time.monotonic_ns() - started) / 1e9)))
        quote = self.__dict__.pop("_physical_prefill_quote", None)
        if quote is not None:
            head, planned, deferred, cost = quote
            if set(planned) == verify.keys() and output.num_scheduled_tokens.keys() - verify.keys() == {head}:
                started = time.monotonic_ns()
                self._physical_prefill_followup = head, deferred, started
                logger.info("[CDB_PHYSICAL_PRICED_PREFILL] %s", json.dumps(dict(
                    id=head, verify=planned, deferred=deferred, at_ns=started, **cost)))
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
        if getattr(self, "_draft_deadline", None) is not None and output.scheduled_spec_decode_tokens:
            rows = (len(output.scheduled_spec_decode_tokens)
                    if (getattr(self, "_joint_phase_delivery_shadow", False)
                        or getattr(self, "_priced_prefill_draft", False))
                    and len(output.scheduled_spec_decode_tokens) == len(output.num_scheduled_tokens)
                    else None)
            self._draft_deadline.begin_target(time.monotonic(), rows)
        composition = getattr(self, "_composition_costs", None) is not None
        if composition or getattr(self, "_target_batch_cost", None) is not None:
            from vllm.v1.spec_decode.cdb_av_draft_deadline import TargetBatchObservation

            verify = tuple(output.scheduled_spec_decode_tokens)
            tokens = output.num_scheduled_tokens
            prefill = tuple(tokens.keys()-output.scheduled_spec_decode_tokens.keys())
            self.__dict__.pop("_target_batch_observation", None)
            ordered = getattr(self, "_two_target_order_pricing", False)
            physical_mix = composition and getattr(self, "_physical_only_admission", False)
            if ((verify or ((ordered or composition) and prefill))
                    and len(prefill) <= (2 if composition else 1)
                    and all(not self.s.requests[r].num_output_tokens for r in prefill)
                    and (not physical_mix or all(
                        tokens[r] == len(output.scheduled_spec_decode_tokens[r]) + 1 for r in verify))):
                self._target_batch_observation = TargetBatchObservation(
                    verify, prefill, sum(tokens[r] for r in verify),
                    sum(tokens[r] for r in prefill), time.monotonic())
            if ordered:
                self._record_target_order_dispatch(verify, prefill)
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
        if (getattr(self, "_prefill_draft_handoff", False)
                and not drafts and generated and not req.num_output_tokens):
            self._first_target_commit[req.request_id] = time.monotonic_ns()
        if getattr(self, "_draft_deadline", None) is not None and generated:
            at = time.monotonic()
            self._draft_deadline.observe_commit(
                req.request_id, at, len(drafts or ()), len(generated),
            )
            if hasattr(self, "_simple_stream"):
                rid = req.request_id
                first = self._simple_stream.get(rid)
                # Match the SSE denominator by excluding the first delivery.
                self._simple_stream[rid] = (at, 0) if first is None else (
                    first[0], first[1] + len(generated))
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
            drafts=list(record.get("draft_proposal", drafts)),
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

    def resolve_k_cap(self, request, context):
        cap, source = super().resolve_k_cap(request, context)
        if (cap <= 1 or not getattr(self, "_physical_refill_pressure", False)
                or request.num_computed_tokens != request.num_tokens - 1):
            return cap, source
        manager = self.s.kv_cache_manager
        if manager.block_pool.get_num_free_blocks():
            return cap, source
        owned = len(manager.get_block_ids(request.request_id)[0])
        backed = owned * self.block_size - request.num_tokens
        # Keep the normal proposal when a transfer is required even for K=1.
        return (backed, "target_page_limit") if 1 <= backed < cap else (cap, source)

    def plans(self):
        plans=[];planned_prefill_tokens=0;pool=self.draft_pool
        requests = self.draft_plan_requests()
        refill_progress = getattr(self, '_kv_progress_request_id', None)
        if (getattr(self, "_physical_only_admission", False)
                or (self.progress_kv_enabled and self._complete_domain_reservations_fit())):
            # For a fixed resident set, actual growth decreases free and total
            # remaining need by the same amount. This mode remains fully
            # reserved throughout this planning call; no pin slot is needed.
            refill_progress = None
        ordered = (requests if getattr(self, "_simple_carry", False)
                   else self._deadline_draft_order(requests, refill_progress))
        swapped_id = ordered[self._cdb_admit_limit - 1].request_id if ordered is not requests else None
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
                expected_cached_inputs = (
                    list(commit["old_prefix"]) + list(commit["drafts"][:-1])
                )
                reuse_start, reuse_reason, reuse_detail = reuse_span_diagnostic(
                    expected_cached_inputs,
                    prefix,
                    list(commit["old_prefix"]),
                    list(commit["drafts"]),
                    commit,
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
            denied = short or (self.safe_kv_enabled and not self.draft_allocation_fits_kv(req, extra))
            witness = None
            if denied and not short and not audit and getattr(self, "_draft_refill_progress_transfer", False):
                active = getattr(self, "_draft_admission_active_ids", self.carry)
                witness = self._draft_refill_progress_witness(
                    req, extra, active, [plan["req_id"] for plan in plans])
                denied = witness is None
            funded = False
            if denied:
                if (getattr(self, '_resident_draft_funding', False) and not audit
                        and prefill_cost + self.s.max_num_running_reqs - 1 <= budget):
                    if getattr(self, "_exact_reclaim_deficit", False):
                        active = getattr(self, "_draft_admission_active_ids", self.carry)
                        continuation = bool(
                            getattr(self, "_host_draft_cached", False) and commit is not None
                            and charge == prefill_cost and (plans or active))
                        funded = self._fund_blocked_resident_draft(
                            req, extra, cap, first_draft=commit is None and req.num_output_tokens == 1,
                            continuation_prefill=continuation)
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
            if getattr(self, "_host_draft_cached", False):
                restored = self._restore_draft_host_for_plan(plan, reuse_start)
                prefill_cost -= restored - reuse_start
            self.leases[rid]=blocks
            self.admit_draft_wait(rid)
            self.history_pages.update(b.block_id for b in blocks)
            self.contexts[rid]={'context':ctx,'computed':req.num_computed_tokens}
            if witness is not None:
                previous = self._kv_progress_request_id
                self._kv_progress_request_id = refill_progress = witness
                logger.info("[CDB_DRAFT_REFILL_PROGRESS] %s", json.dumps(dict(
                    id=rid, previous=previous, witness=witness, pages=extra,
                    free_after=pool.get_num_free_blocks(), window=self.window)))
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
        return plans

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

    def online_target_reason(self, status, admitted):
        if getattr(self, "_simple_carry", False):
            now = time.monotonic()
            self._online_ready_since = {
                rid: self._online_ready_since.get(rid, now) for rid in status["ready_req_ids"]}
            if not status["active_req_ids"] and not admitted:
                return "draft_drained"
            if (not admitted and not status.get("prefill_pending") and status.get("page_limited_ready")):
                return "draft_page_limit"
            return self._simple_target_due(self.ready.keys() | self._online_ready_since.keys(),
                                           now, status.get("progress"))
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
        if (reason == "ready_wait" and not admitted and not status.get("prefill_pending")
                and self._price_last_backed_draft_step(status)):
            reason = None
        if (reason is None and not admitted and not status.get("prefill_pending")
                and status.get("page_limited_ready")):
            reason = "draft_page_limit"
        if (getattr(self, "_joint_draft_boundary_shadow", False)
                and not status.get("prefill_pending") and status.get("delivery_active")
                and (status["ready_req_ids"] or self.ready)):
            self._observe_draft_boundary_delivery(status, reason)
        return reason

    def _price_last_backed_draft_step(self, status):
        """Spend one settled Draft step if it can combine two known Verify batches."""
        from vllm.v1.spec_decode.cdb_av_draft_deadline import projected_tokens

        costs = getattr(self, "_composition_costs", None)
        if (costs is None or not getattr(self, "_physical_only_admission", False)
                or getattr(self, "_last_priced_draft_step_window", None) == self.window
                or status.get("page_limited_ready") or not status.get("delivery_active")
                or status.get("remaining_steps") == 0
                or (self.s.waiting and self.target_refill_demand_allows())):
            return False
        history = self._draft_deadline
        step = history.draft_step_s
        if step is None:
            return False
        progress = status["progress"]
        fresh = {rid: progress[rid] for rid in status["ready_req_ids"] if progress[rid] > 0}
        counts = {rid: len(row["tokens"]) for rid, row in self.ready.items()} | fresh
        if not 0 < len(counts) < self.s.max_num_running_reqs:
            return False
        if any(self.target_rebuild_inputs(rid, self.ready.get(rid, {})) for rid in counts):
            return False
        work = tuple(count + 1 for count in counts.values())
        immediate = costs.estimate(work, ())
        if immediate is None:
            return False

        now = time.monotonic()
        limits = []
        for rid, count in counts.items():
            request = self.s.requests[rid]
            stream = self._simple_stream.get(rid)
            expected = projected_tokens(history.service.get(rid), count,
                                        request.max_tokens - request.num_output_tokens)
            if stream is None or expected is None:
                return False
            started, delivered = stream
            limits.extend(started - now + scale * self._composition_tpot * (delivered + expected)
                          for scale in (1., 1.5, 2.))
        for peer, (cap, position) in status["delivery_active"].items():
            if (peer in counts or not 0 < progress[peer] == cap - 1
                    or position >= len(self.leases.get(peer, ())) * self.block_size
                    or self.target_rebuild_inputs(peer, {})):
                continue
            single = costs.estimate((cap + 1,), ())
            combined = costs.estimate((*work, cap + 1), ())
            if (single is None or combined is None or step + combined >= immediate + single
                    or any(immediate <= slack < step + combined for slack in limits)):
                continue
            planned = (*counts, peer)
            backed = self._durable_verify_batch(planned, None, worker_ready=fresh | {peer: cap})
            if set(backed) != set(planned):
                continue
            self._last_priced_draft_step_window = self.window
            self._last_priced_draft_step = self.window, peer, planned
            logger.info("[CDB_PHYSICAL_LAST_DRAFT_STEP] %s", json.dumps(dict(
                id=peer, planned=planned, window=self.window, draft_s=step,
                target_now_s=immediate, target_solo_s=single, target_combined_s=combined,
                at_ns=time.monotonic_ns())))
            return True
        return False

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
        physical_only = getattr(self, "_physical_only_admission", False)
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
            within_claim = growth <= claim.max_target - claim.target
            fits = not growth or (within_claim and (
                growth <= free if physical_only else progress_after_growth(
                    free, draft_free, claims.values(), rid, target=growth,
                    margin=self._kv_progress_margin(), progress=pin) is not None))
            if fits:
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
        followup = getattr(self, "_physical_prefill_followup", None)
        if followup is not None:
            _, deferred, _ = followup
            if deferred in self.ready and self._durable_verify_batch(
                    (deferred,), self.s.max_num_scheduled_tokens):
                return True
        if getattr(self, "_simple_carry", False) and self.carry:
            return self._simple_target_due(self.ready, time.monotonic()) is not None
        joint = getattr(self, "_joint_reclaim_batch", False)
        normal = False if joint else super().online_continue_target()
        if not getattr(self, "_coordinate_verify_recovery", False):
            return normal
        released_at = getattr(self, "_target_release_at", None)
        wait = getattr(self, "_target_page_wait", {})
        released_ready = wait.keys() & self.ready.keys() if released_at else set()
        debt_ready = self._verify_cache_debt.keys() & self.ready.keys()
        if joint and not self.ready:
            return normal
        if not released_ready and (normal or not self._online_target_verify_rows
                                   or len(self.ready) < 2 or not debt_ready) and not joint:
            return normal
        s = self.s
        capacity, budget = s.max_num_running_reqs, s.max_num_scheduled_tokens
        if (not released_ready and len(self.ready) < capacity
                and time.monotonic() - next(iter(self.ready.values()))["ready_at"]
                < self._online_ready_wait and not joint):
            return normal
        ready_order = sorted(self.ready, key=lambda rid: (rid not in released_ready, wait.get(rid, 0)))
        planned = self._durable_verify_batch(ready_order, budget)
        released = released_ready & set(planned)
        if released:
            winner = min(released, key=wait.__getitem__)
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
        started = time.monotonic() if measure_step or (priced and operation == "prepare") else 0
        result=super().rpc(operation,payload)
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
