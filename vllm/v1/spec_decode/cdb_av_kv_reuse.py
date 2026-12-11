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
            if len(blocks) * self.block_size < len(prefix) + plan['cap']:
                raise RuntimeError('P2 insufficient leased KV capacity')

            start, reason, old_valid = 0, None, 0
            if old is not None:
                old_valid = len(old['kv_inputs'])
                start, reason = reuse_span(
                    old['kv_inputs'], prefix, old['prefix'],
                    old['tokens'], plan.get('commit'))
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
                stale_kv_end=old_valid)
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
        return self._prepare_mixed(plans, requests)

    def _continue_long_prefill(self):
        """Advance one KV-only chunk without consuming a proposal token."""
        if os.getenv('CDB_AV_CHUNKED_DRAFT_PREFILL') != '1' or not self.pending_prefill:
            return None
        budget = self.p.vllm_config.scheduler_config.max_num_batched_tokens
        materialized = sum(end - start for _, start, end, _, _, _ in self.pending_prefill)
        if materialized + len(self.active) <= budget:
            return None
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
                or not member['ready'] or rid in self.active
                or not 0 < progress == member['progress'] < member['cap']
                or member['next_position'] >= len(member['blocks']) * self.block_size):
            raise RuntimeError('CDB Draft Extension must extend a fresh stop in an existing batch')
        member['extension_ready_at'] = member['ready_at']
        member['ready'] = False
        self.active.append(rid)

    def step(self, draft_extension=None):
        if draft_extension is not None:
            draft_extension = tuple(draft_extension)
            self._extend_fresh_stop(draft_extension)
        if getattr(self, '_draft_extension_enabled', False):
            self._fresh_extension_offers = ()
        partial = self._continue_long_prefill()
        if partial is not None:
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
                if rid != extended_id
                and 0 < status['progress'][rid] < self.members[rid]['cap'])
            status['draft_extension_offers'] = self._fresh_extension_offers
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
            margin=2*self.s.max_num_running_reqs)

    def target_refill_demand_allows(self):
        from vllm.v1.spec_decode.cdb_av_kv_progress import has_refill_demand
        ready_in_worker = set(getattr(self, '_worker_step_ready_ids', ()))
        active = set(self.leases) - ready_in_worker
        owned = set(self.leases) | set(self.ready) | set(self.inflight)
        staged = {r.request_id for r in self.s.running} - owned
        return has_refill_demand(
            self.s.max_num_running_reqs, active, staged,
            progress=getattr(self, '_kv_progress_request_id', None),
            fully_reserved=self._complete_domain_reservations_fit())

    def select_target_ready(self, running_ids, ready_ids, occupied, token_budget):
        if not self.progress_kv_enabled:
            return super().select_target_ready(running_ids, ready_ids, occupied, token_budget)
        from vllm.v1.spec_decode.cdb_av_kv_progress import select_progress_ready

        capacity = self.s.max_num_running_reqs
        progress = getattr(self, '_kv_progress_request_id', None)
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
            costs={rid: len(record['tokens'])+1 for rid, record in self.ready.items()},
            token_budget=token_budget, progress=progress)
        release_selection = self._offer_prefill_after_release(selected, token_budget)
        if release_selection is not None:
            return release_selection
        if getattr(self, '_ready_progress_handoff_enabled', False):
            handoff = self._blocked_ready_progress_handoff(selected, occupied, token_budget)
            if handoff:
                return handoff
        if (getattr(self, "_online_mix_waiting_prefill", False)
                and capacity > 1 and len(selected) == capacity
                and self.online_prefill_fits(selected[:-1], occupied, token_budget)):
            return selected[:-1]
        return selected

    def mark_target_finisher_freed(self, request_id):
        if (getattr(self, "_ack_prefill", False) and self.s.waiting
                and request_id == getattr(self, "_kv_progress_request_id", None)):
            self._ack_prefill_target_freed = request_id

    def _offer_prefill_after_release(self, selected, token_budget):
        released = self.__dict__.pop("_ack_prefill_ready", None)
        if released is None or token_budget is None or not self.s.waiting:
            return None
        completed, head, released_at = released
        request = self.s.waiting.peek_request()
        s = self.s
        count = request.num_prompt_tokens
        chunk = s.scheduler_config.long_prefill_token_threshold
        if (request.request_id != head or request.num_computed_tokens
                or request.num_output_tokens or request.status != RequestStatus.WAITING
                or request.has_encoder_inputs or request.lora_request is not None
                or not 0 < count <= s.max_model_len or chunk and count > chunk):
            return None
        from dataclasses import replace

        claims = self._safe_kv_claims(request)
        pin = self._live_progress_id(claims)
        if pin is None or pin == completed:
            return None
        full = len(selected) == s.max_num_running_reqs
        kept = selected[:-1] if full else selected
        if full and selected[-1] == pin:
            return None
        costs = {rid: len(self.ready[rid]["tokens"]) + 1 for rid in kept}
        if sum(costs.values()) + count > token_budget:
            return None

        target_used = 0
        projected = []
        for claim in claims:
            if claim.request_id in costs:
                rid = claim.request_id
                end = s.requests[rid].num_computed_tokens + costs[rid] + s.num_lookahead_tokens
                target = (min(end, s.max_model_len) + self.block_size - 1) // self.block_size
                if target > claim.max_target:
                    return None
                target_used += max(0, target - claim.target)
                claim = replace(claim, target=max(claim.target, target))
            projected.append(claim)
        free = (s.kv_cache_manager.block_pool.get_num_free_blocks() - target_used,
                self.draft_pool.get_num_free_blocks())
        pages = (count + self.block_size - 1) // self.block_size
        if min(free) < 0 or not self._first_prefill_can_stage(
                request, count, projected, free, pages):
            return None
        self._ack_prefill_selected = head
        logger.info("[CDB_ACK_PREFILL_OFFER] %s", json.dumps(dict(
            head=head, released=completed, deferred=selected[-1] if full else None,
            kept=list(kept), prospective_free=free, window=self.window,
            released_at_ns=released_at, at_ns=time.monotonic_ns())))
        return kept

    def ack_prefill_matches(self, request, count, computed, lookahead):
        return (request.request_id == getattr(self, "_ack_prefill_selected", None)
                and not computed and not lookahead and count == request.num_prompt_tokens)

    def ack_prefill_allocated(self, request, count):
        self._ack_prefill_selected = None
        logger.info("[CDB_ACK_PREFILL_ALLOCATED] %s", json.dumps(dict(
            head=request.request_id, tokens=count, window=self.window, at_ns=time.monotonic_ns())))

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
            length = min(request.num_computed_tokens + tokens + scheduler.num_lookahead_tokens,
                         scheduler.max_model_len)
            pages = (length + self.block_size - 1) // self.block_size
            offers.append(ReadyVerifyGrowth(rid, tokens, max(0, pages - by_id[rid].target),
                                            request.max_tokens - request.num_output_tokens))
        free = (scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
                self.draft_pool.get_num_free_blocks())
        pinned = running[progress]
        handoff = blocked_ready_progress_handoff(
            free, claims, offers, margin=2 * scheduler.max_num_running_reqs, progress=progress,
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

    def online_prefill_fits(self, verify, occupied, token_budget):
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
        available = token_budget - sum(len(self.ready[rid]["tokens"]) + 1 for rid in verify)
        threshold = self.s.scheduler_config.long_prefill_token_threshold
        prompt_tokens = min(request.num_prompt_tokens, threshold or request.num_prompt_tokens)
        if (prompt_tokens <= 0 or prompt_tokens > available
                or not self.target_refill_demand_allows()):
            return False
        # The scheduler repeats the safety test against the actual live allocation.
        return self.target_allocation_fits_kv(
            request, prompt_tokens, computed=0, lookahead=0,
            require_complete_reservation=True,
        )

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
        for request in requests:
            rid = request.request_id
            end = request.num_prompt_tokens + request.max_tokens
            def pages(tokens):
                return (min(tokens, self.s.max_model_len) + self.block_size - 1) // self.block_size
            target_blocks, = manager.get_blocks(rid).blocks
            draft_blocks = self.leases.get(rid) or self.cached_leases.get(rid, ())
            claims.append(KVClaim(rid, len(target_blocks), len(draft_blocks),
                                  pages(end+self.max_k+self.s.num_lookahead_tokens),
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
        from vllm.v1.spec_decode.cdb_av_kv_safety import safe_sequence
        if self.progress_kv_enabled:
            from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence
            claims = self._safe_kv_claims()
            free = (self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
                    self.draft_pool.get_num_free_blocks())
            margin = 2 * self.s.max_num_running_reqs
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
                margin=2*self.s.max_num_running_reqs)
        else:
            order = safe_sequence(self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
                                  self._safe_kv_claims(), margin=2*self.s.max_num_running_reqs)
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
        margin = 2 * self.s.max_num_running_reqs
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

    def _fund_normal_ready_query(self, request, count, claims, free, pin, draft_growth):
        """Fund one full Verify page with the original finisher and bounded Draft growth."""
        from dataclasses import replace
        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth

        manager = self.s.kv_cache_manager
        rid = request.request_id
        owners = {claim.request_id: claim for claim in claims}
        cap = self.block_size
        end = request.num_computed_tokens + count
        nominal = min(self.s.max_model_len, end + self.s.num_lookahead_tokens)
        new_capacity = (owners[rid].target + 1) * cap
        lookahead = self.s.num_lookahead_tokens
        clipped = nominal > new_capacity and new_capacity - cap < end <= new_capacity
        if clipped:
            # Only defer lookahead beyond this page. All Verify input positions fit.
            lookahead = new_capacity - end
        elif (nominal + cap - 1) // cap - owners[rid].target != 1:
            return None
        margin = 2 * self.s.max_num_running_reqs
        def fits(resources, revised):
            return progress_after_growth(*resources, revised, rid, target=1, draft=draft_growth,
                                         margin=margin, progress=pin) is not None

        if fits(free, claims):
            if not clipped:
                return None
            blocks = manager.allocate_slots(request, count, num_lookahead_tokens=lookahead)
            if blocks is not None:
                if manager.block_pool.get_num_free_blocks() != free[0]-1:
                    raise RuntimeError("Bounded lookahead did not consume exactly one Target page")
                logger.info("[CDB_QUERY_PAGE_ALLOC] %s", json.dumps(dict(
                    receiver=rid, end=end, count=count, lookahead=lookahead,
                    held_before=owners[rid].target, draft_growth=draft_growth)))
            return blocks
        choices = []
        for donor in self.s.running:
            did = donor.request_id
            if (did == pin or did in self.ready or did in self.inflight
                    or donor.is_finished() or donor.num_output_tokens < 1
                    or getattr(donor, "_cdb_tail_donated", False)):
                continue
            claim = owners[did]
            retained = (claim.target - 1) * cap
            valid = max(donor.num_tokens - 1, donor.num_computed_tokens)
            if valid > retained:
                continue
            pages, = manager.coordinator.get_blocks(did)
            if (len(pages) != claim.target or not pages or pages[-1].is_null
                    or pages[-1].ref_cnt != 1):
                continue
            revised = dict(owners)
            revised[did] = replace(claim, target=claim.target - 1)
            if fits((free[0]+1, free[1]), revised.values()):
                choices.append((valid-retained, did, donor, pages))
        marker = (end, bool(choices))
        if getattr(request, "_tail_joint_last_offer", None) != marker:
            request._tail_joint_last_offer = marker
            logger.info("[CDB_TARGET_TAIL_OFFER] %s", json.dumps(dict(
                receiver=rid, end=end, donors=len(choices), needed=1, lookahead=lookahead, clipped=clipped)))
        if not choices:
            return None
        _, did, donor, pages = min(choices, key=lambda item: item[:2])
        self._target_trim_serial += 1
        serial = self._target_trim_serial
        payload = dict(serial=serial, request=did, pages=[p.block_id for p in pages])
        started = time.monotonic_ns()
        try:
            ack = self.rpc("trim_target_tail", payload)
        except (TimeoutError, ConnectionError):
            ack = self.rpc("trim_target_tail", payload)
        ack_ns = time.monotonic_ns()
        if ack == {"declined": True, "serial": serial}:
            return None
        tail = pages[-1]
        if ack != {"serial":serial, "request":did, "page":tail.block_id}:
            raise RuntimeError("Target trim ACK mismatch")
        owned, = manager.coordinator.get_blocks(did)
        if owned is not pages or tail.ref_cnt != 1 or owned[-1] is not tail:
            raise RuntimeError("Target tail ownership changed during trim")
        manager.block_pool.free_blocks([owned.pop()])
        donor._cdb_tail_donated = True
        donor._cdb_tail_wait_started = started
        blocks = manager.allocate_slots(request, count, num_lookahead_tokens=lookahead)
        if blocks is None or manager.block_pool.get_num_free_blocks() != free[0]:
            raise RuntimeError("Target trim transfer did not fund exactly one page")
        logger.info("[CDB_TARGET_TAIL_TRANSFER] %s", json.dumps(dict(serial=serial, donor=did,
                    receiver=rid, page=tail.block_id, held=len(owned), valid=max(donor.num_tokens-1, donor.num_computed_tokens), count=count,
                    lookahead=lookahead, clipped=clipped, ack_us=(ack_ns-started)/1000)))
        return blocks

    def _ready_fill_candidates(self, denied, token_room, claims):
        scheduler = self.s
        for req, count in denied:
            rid = req.request_id
            record = self.ready.get(rid)
            if (not record or rid not in claims or req.status != RequestStatus.RUNNING
                    or req.is_finished() or req.num_output_placeholders or req.has_encoder_inputs
                    or req.lora_request is not None or rid in self.leases or rid in self.inflight):
                continue
            candidates = req.spec_token_ids
            if (not candidates or list(candidates) != list(record["tokens"])
                    or count != len(candidates) + 1 or count > token_room
                    or req.num_computed_tokens != req.num_tokens - 1):
                continue
            end = req.num_computed_tokens + count
            claim = claims[rid]
            # Charge full acceptance, the bonus and the next bounded Draft.
            next_end = min(scheduler.max_model_len, end + 1 + self.max_k)
            next_pages = (next_end + self.block_size - 1) // self.block_size
            if next_pages > claim.max_draft:
                continue
            if end > scheduler.max_model_len:
                continue
            yield req, count, end, claim, max(0, next_pages - claim.draft)

    def try_fill_ready_batch(self, denied, token_room, row_room):
        """Cover the next bounded Draft of every added row in one resource proof."""
        from dataclasses import replace
        from itertools import combinations

        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

        if row_room < 2:
            return ()
        claims = self._safe_kv_claims()
        pin = self._live_progress_id(claims)
        if pin is None:
            return ()
        manager = self.s.kv_cache_manager
        target_free = manager.block_pool.get_num_free_blocks()
        draft_free = self.draft_pool.get_num_free_blocks()
        margin = 2 * self.s.max_num_running_reqs
        local = [(req, count, growth) for req, count, end, claim, growth in
                 self._ready_fill_candidates(denied, token_room,
                                             {c.request_id: c for c in claims})
                 if end <= claim.target * self.block_size]

        for width in range(min(row_room, len(local)), 1, -1):
            for group in combinations(local, width):
                if sum(count for _, count, _ in group) > token_room:
                    continue
                growth = {req.request_id: pages for req, _, pages in group}
                left = draft_free - sum(growth.values())
                if left < 0:
                    continue
                after = [replace(c, draft=c.draft + growth[c.request_id])
                         if c.request_id in growth else c for c in claims]
                if progress_sequence(target_free, left, after,
                                     margin=margin, progress=pin) is None:
                    continue

                selected = []
                for req, count, _ in group:
                    blocks = manager.allocate_slots(req, count, num_lookahead_tokens=0)
                    if blocks is None or manager.block_pool.get_num_free_blocks() != target_free:
                        raise RuntimeError("Locally funded READY batch changed Target page usage")
                    self._target_selected_ready.add(req.request_id)
                    selected.append((req, count, blocks))
                logger.info("[CDB_JOINT_READY_FILL] %s", json.dumps(dict(
                    ids=list(growth), query_tokens=[count for _, count, _ in group],
                    draft_growth=growth, input_room=row_room, pin=pin)))
                return selected
        return ()

    def try_ready_query_fill(self, denied, token_room):
        """Append one whole READY query on its existing pages after both scheduling passes."""
        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth

        scheduler = self.s
        manager = scheduler.kv_cache_manager
        claims = self._safe_kv_claims()
        pin = self._live_progress_id(claims)
        if pin is None:
            return None
        by_id = {claim.request_id: claim for claim in claims}
        free = manager.block_pool.get_num_free_blocks(), self.draft_pool.get_num_free_blocks()
        short_queries = []
        for req, count, end, claim, draft_growth in self._ready_fill_candidates(denied, token_room, by_id):
            rid = req.request_id
            if end > claim.target * self.block_size:
                if getattr(self, "target_tail_joint", False):
                    short_queries.append((req, count, draft_growth))
                continue
            if progress_after_growth(*free, claims, rid, draft=draft_growth,
                                     margin=2 * scheduler.max_num_running_reqs, progress=pin) is None:
                continue
            blocks = manager.allocate_slots(req, count, num_lookahead_tokens=0)
            if blocks is None:
                continue
            if manager.block_pool.get_num_free_blocks() != free[0]:
                raise RuntimeError("READY query fill allocated unexpected Target pages")
            self._target_selected_ready.add(rid)
            logger.info("[CDB_READY_QUERY_FILL] %s", rid)
            return req, count, blocks
        # Only consider a transfer after every eligible whole query on existing
        # pages has had a scheduling opportunity under the same successor proof.
        for req, count, draft_growth in short_queries:
            blocks = self._fund_normal_ready_query(req, count, claims, free, pin, draft_growth)
            if blocks is not None:
                self._target_selected_ready.add(req.request_id)
                logger.info("[CDB_READY_QUERY_FILL] %s", req.request_id)
                return req, count, blocks
        return None

    def _first_prefill_can_stage(self, request, count, claims, free, target):
        """Preserve the current finisher and preflight the full first Draft lease."""
        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth

        if count != request.num_prompt_tokens or not target:
            return False
        pin = self._live_progress_id(claims)
        if pin is None or pin == request.request_id:
            return False
        # Bound prefill supply even across consecutive Target ticks. A new
        # request with no published Draft work already occupies this allowance.
        published = self.ready.keys() | self.leases.keys() | self.inflight.keys()
        if any(resident.num_output_tokens <= 1 and resident.request_id not in published
               for resident in self.s.running):
            return False

        first_draft_length = min(count + 1 + self.max_k, self.s.max_model_len)
        draft = (first_draft_length + self.block_size - 1) // self.block_size
        return progress_after_growth(
            *free, claims, request.request_id, target=target, draft=draft,
            margin=2 * self.s.max_num_running_reqs, progress=pin) is not None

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
        if self.progress_kv_enabled:
            from vllm.v1.spec_decode.cdb_av_kv_progress import (
                complete_reservations_fit, progress_after_growth,
            )
            target_free = self.s.kv_cache_manager.block_pool.get_num_free_blocks()
            draft_free = self.draft_pool.get_num_free_blocks()
            margin = 2 * self.s.max_num_running_reqs
            # A speculative replacement of Ready work must leave every
            # resident and the new Prefill fully reserved in both domains.
            if require_complete_reservation:
                if not complete_reservations_fit(target_free, draft_free, claims, margin=margin):
                    return False
            elif (waiting_admission and self.s.running
                    and getattr(self, '_preserve_prefill_kv_headroom', False)
                    and not request.num_output_tokens
                    and all(req is not request for req in self.s.running)
                    and not self._prefill_cohort_fits(request, claims, target_free, draft_free)):
                free = (target_free, draft_free)
                target_growth = max(0, pages - claim.target)
                if getattr(self, "_staged_prefill_shadow", False):
                    self._observe_staged_prefill(request, claims, free, target_growth, num_new_tokens)
                if (not (getattr(self, "_bounded_staged_prefill", False)
                             or self.ack_prefill_matches(request, num_new_tokens, computed, lookahead))
                        or computed != 0 or lookahead != 0 or claim.target or claim.draft
                        or not self._first_prefill_can_stage(
                            request, num_new_tokens, claims, free, target_growth)):
                    return False
                logger.info("[CDB_BOUNDED_STAGED_PREFILL] %s", json.dumps(dict(
                    id=request.request_id, at_ns=time.monotonic_ns(), wall_s=time.time(),
                    window=self.window, target_growth=target_growth, free=free,
                    pin=self._live_progress_id(claims))))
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
                margin=2*self.s.max_num_running_reqs)
        else:
            order = sequence_after_growth(
                self.s.kv_cache_manager.block_pool.get_num_free_blocks(), claims,
                request.request_id, target=max(0, pages-claim.target),
                margin=2*self.s.max_num_running_reqs)
        started = getattr(request, "_cdb_tail_wait_started", None)
        if started is not None and not waiting_admission and request.request_id in self.ready:
            logger.info("[CDB_TARGET_DONOR_PROOF] %s", json.dumps(dict(
                id=request.request_id, allowed=order is not None,
                since_transfer_ms=(time.monotonic_ns()-started)/1e6)))
            if order is not None:
                del request._cdb_tail_wait_started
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
                draft=extra, margin=2*self.s.max_num_running_reqs,
                progress=self._live_progress_id(claims)) is not None
        if self.model_domains_enabled:
            from vllm.v1.spec_decode.cdb_av_kv_domain_safety import domain_sequence_after_growth
            return domain_sequence_after_growth(
                self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
                self.draft_pool.get_num_free_blocks(), self._safe_kv_claims(),
                request.request_id, draft=extra,
                margin=2*self.s.max_num_running_reqs) is not None
        return sequence_after_growth(
            self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
            self._safe_kv_claims(), request.request_id, draft=extra,
            margin=2*self.s.max_num_running_reqs) is not None

    def begin_target_schedule(self, token_budget=None):
        if getattr(self, "_ack_prefill", False):
            self._ack_prefill_selected = None
        if self.safe_kv_enabled:
            # The resource proof must have a scheduling opportunity. Preserve
            # original request order among feasible finishers; blocked requests
            # cannot occupy every Ready slot ahead of the progress request.
            order = self._safe_kv_order()
            self.s.running.sort(key=lambda request: order[request.request_id])
        return super().begin_target_schedule(token_budget)

    def draft_plan_requests(self):
        requests = super().draft_plan_requests()
        if self.safe_kv_enabled:
            order = self._safe_kv_order()
            requests.sort(key=lambda request: order[request.request_id])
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
        if (self.max_k + 1 > budget or self.draft_pool.get_num_free_blocks() < 2 * self.s.max_num_running_reqs):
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
        self._ack_prefill = is_enabled("CDB_AV_ACK_PREFILL", default=False)
        if self._ack_prefill and not (self.online_phase_enabled and self.progress_kv_enabled):
            raise ValueError("ACK Prefill requires synchronous online progress KV")

        self.ready_query_fill = is_enabled("CDB_AV_READY_QUERY_FILL")
        self.joint_ready_fill = self.ready_query_fill and is_enabled("CDB_AV_JOINT_READY_FILL", default=False)
        self.target_tail_joint = is_enabled("CDB_AV_TARGET_TAIL_JOINT")
        self._target_trim_serial = 0
        if self.target_tail_joint and not self.ready_query_fill:
            raise ValueError("Target tail donation requires READY query fill")

        if self.ready_query_fill and not (self.online_phase_enabled and self.progress_kv_enabled):
            raise ValueError("READY query fill requires online phase and independent progress KV")
        self._bounded_staged_prefill = is_enabled("CDB_AV_BOUNDED_STAGED_PREFILL")
        if self._bounded_staged_prefill and (
                not self.online_phase_enabled or not self.progress_kv_enabled
                or not self._preserve_prefill_kv_headroom):
            raise ValueError("Bounded staged Prefill needs online domain_refill and the cohort gate")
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
            if rid == getattr(self, "_ack_prefill_target_freed", None):
                del self._ack_prefill_target_freed
                if bs and self.s.waiting:
                    self._ack_prefill_ready = (rid, self.s.waiting.peek_request().request_id,
                                               time.monotonic_ns())
        if observe:
            logger.info("[CDB_STAGED_PREFILL] %s", json.dumps(dict(
                event="natural_cached_release", reason=reason,
                at_ns=time.monotonic_ns(), ack_ns=ack_ns, rpc_start_ns=start_ns,
                released=released, draft_free=self.draft_pool.get_num_free_blocks())))

    def reconcile(self):
        super().reconcile()
        invalid=[rid for rid in self.cached_leases if rid not in self.s.requests
            or self.s.requests[rid].is_finished() or self.s.requests[rid].status!=RequestStatus.RUNNING]
        self.discard_cached(invalid,'ended_or_preempted')
        if getattr(self, "_draft_deadline", None) is not None:
            states = self._draft_deadline.last_commit
            for rid in tuple(states):
                request = self.s.requests.get(rid)
                if request is None or request.is_finished():
                    self._draft_deadline.forget(rid)

    def before_target(self,output):
        super().before_target(output)
        if getattr(self, "_draft_deadline", None) is not None and output.scheduled_spec_decode_tokens:
            self._draft_deadline.begin_target(time.monotonic())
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

    def committed(self,req,drafts,generated):
        record=self.inflight.get(req.request_id)
        super().committed(req,drafts,generated)
        if getattr(self, "_draft_deadline", None) is not None and generated:
            self._draft_deadline.observe_commit(
                req.request_id, time.monotonic(), len(drafts or ()), len(generated),
            )
        if req.is_finished():
            if req.request_id in self.cached_leases:
                self.discard_cached(
                    [req.request_id], "aborted_during_verification"
                )
            return
        if record is None:return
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
        plans=[];planned_prefill_tokens=0;pool=self.draft_pool
        requests = self.draft_plan_requests()
        refill_progress = getattr(self, '_kv_progress_request_id', None)
        if self.progress_kv_enabled and self._complete_domain_reservations_fit():
            # For a fixed resident set, actual growth decreases free and total
            # remaining need by the same amount. This mode remains fully
            # reserved throughout this planning call; no pin slot is needed.
            refill_progress = None
        ordered = self._deadline_draft_order(requests, refill_progress)
        swapped_id = ordered[self._cdb_admit_limit - 1].request_id if ordered is not requests else None
        for req in ordered:
            if (self._cdb_admit_limit is not None
                    and len(plans) >= self._cdb_admit_limit):
                break
            rid=req.request_id
            if (rid in self.leases or rid in self.ready or rid in self.inflight or req.status!=RequestStatus.RUNNING
                    or req.is_finished() or not req.num_output_tokens or req.spec_token_ids
                    or req.num_computed_tokens!=req.num_tokens-1):continue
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
            cached=self.cached_leases.get(rid,[])
            from vllm.v1.spec_decode.cdb_av_config import (
                can_verify_ready_tokens,
            )
            if not can_verify_ready_tokens(
                cap, self.s.max_num_scheduled_tokens
            ):
                self.discard_cached(
                    [rid] if cached else [], "target_verify_token_budget"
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
                self.discard_cached([rid] if cached else [],'length_limit');continue

            if ctx is None:
                ctx=RefillQueue.context(req)
            prefix=list(req.prompt_token_ids)+list(req.output_token_ids)
            commit=self.commits.get(rid) if cached else None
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
            if (os.getenv('CDB_AV_CHUNKED_DRAFT_PREFILL') == '1'
                    and token_limit and prefill_cost > token_limit):
                if plans:
                    continue
                charge = token_limit
            if charge > budget:
                self.discard_cached([rid] if cached else [], "prefill_token_limit")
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

            n=(req.num_tokens+cap+self.block_size-1)//self.block_size
            extra=max(0,n-len(cached))
            audit=os.getenv('CDB_AV_REUSE_VALIDATE','0')=='1'
            if pool.get_num_free_blocks()<extra+(n if audit else 0)+self.s.max_num_running_reqs*2:
                self.discard_cached([rid] if cached else [],'capacity_fallback');continue

            if self.safe_kv_enabled and not self.draft_allocation_fits_kv(req, extra):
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
            except BaseException:
                self._rollback_allocations([audit_blocks,new_blocks])
                raise

            # Commit the staged ownership transition only after every allocation,
            # ownership check, context construction, and plan construction succeeds.
            if cached:
                if self.cached_leases.get(rid) is not cached:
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
            planned_prefill_tokens+=prefill_cost
        return plans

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
        started = time.monotonic() if measure_step else 0
        result=super().rpc(operation,payload)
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
            self._audit_cleanup_safe = True
            self._audit_staged = False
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
