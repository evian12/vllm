# SPDX-License-Identifier: Apache-2.0

"""Worker adapter for the independently guarded two-query Draft path."""

from dataclasses import dataclass
from time import monotonic_ns

import torch

from vllm.v1.spec_decode.cdb_av_draft_query_transaction import DraftFrame, DraftRow, QueryPair


@dataclass(frozen=True)
class DraftQueryPayload:
    """Host greedy/HF payload for one original logical Draft step."""

    rows: tuple[tuple[int, float], ...]


def next_token_hint(materialized, current):
    """Use the latest previous match for the longest same-request suffix."""
    suffix = [*materialized[-3:], current]
    best = None
    longest = 1
    for end in range(len(materialized), 1, -1):
        if materialized[end - 1] != current:
            continue
        for length in range(min(len(suffix), end), longest, -1):
            if materialized[end - length:end] == suffix[-length:]:
                best = materialized[end] if end < len(materialized) else current
                longest = length
                if longest == len(suffix):
                    return best
                break
    return best


class DraftQueryWorker:
    def __init__(self, vocab_size, max_context, pack, trace):
        self.vocab_size = vocab_size
        self.max_context = max_context
        self.pack = pack
        self.trace = trace
        self.stepping = False
        self.pending = None
        # Keep member objects alive until their tentative writes are resolved.
        self.owners = ()

    def frame(self, session, ids, *, ordinary=True):
        rows = []
        for rid in ids:
            member = session.members[rid]
            rows.append(DraftRow(rid, id(member), tuple(member['blocks']), member['next_position'],
                                 member['next_token'], len(member['kv_inputs']), member['progress'], member['cap']))
        return DraftFrame(session.window, session.target_epoch, session.steps_completed,
                          tuple(rows), session.block_size, self.vocab_size, ordinary)

    @staticmethod
    def clear(session, slots):
        if slots:
            blocks, offsets = zip(*(divmod(slot, session.block_size) for slot in slots), strict=True)
            blocks = torch.tensor(blocks, device=session.p.device)
            offsets = torch.tensor(offsets, device=session.p.device)
            for _, kv in session.layers():
                kv[:, blocks, offsets] = 0
            session.counters['draft_query_invalidated_slots'] += len(slots)

    def cancel(self, session):
        if self.pending is None:
            return
        live = self.frame(session, session.members, ordinary=False)
        self.clear(session, self.pending.slots_to_discard(live))
        self.pending = None
        self.owners = ()
        if self.trace is not None:
            self.trace('draft_query_discarded', window=session.window, step=session.steps_completed,
                       at_ns=monotonic_ns())

    def forward(self, session, base_forward, ids, cad, req_ids, phase):
        if not self.stepping:
            return None
        ordinary = (phase == 'decode' and 1 <= len(req_ids) <= 2 and cad.max_query_len == 1
                    and ids.numel() == len(req_ids) and tuple(req_ids) == tuple(session.active)
                    and session.horizon is None and not session.pending_prefill
                    and not any('extension_ready_at' in session.members[rid] for rid in req_ids))
        if not ordinary:
            self.cancel(session)
            return None
        frame = self.frame(session, req_ids)
        if self.pending is not None:
            outputs = self.pending.redeem(frame)
            if outputs is not None:
                self.pending = None
                self.owners = ()
                session.counters['draft_query_redeemed'] += 1
                if self.trace is not None:
                    self.trace('draft_query_redeemed', window=session.window, step=session.steps_completed + 1,
                               request_ids=list(req_ids), real_forward=False, at_ns=monotonic_ns())
                return DraftQueryPayload(tuple((proposal.token, proposal.confidence) for proposal in outputs))
            self.cancel(session)
        if (2 * len(req_ids) > session.p.input_ids.shape[0]
                or any(row.position + 1 >= self.max_context for row in frame.rows)):
            return None
        hints = {rid: next_token_hint(session.members[rid]['kv_inputs'], session.members[rid]['next_token'])
                 for rid in req_ids}
        plan = QueryPair.plan(frame, hints)
        if plan is None:
            return None

        slots = [query.slot for pair in plan.inputs for query in pair]
        positions = [query.position for pair in plan.inputs for query in pair]
        tokens = [query.token for pair in plan.inputs for query in pair]
        device = session.p.device
        metadata = session._metadata([list(row.blocks) for row in frame.rows],
                                     [row.position + 2 for row in frame.rows], [2] * len(req_ids), slots)
        ids = torch.tensor(tokens, dtype=torch.int32, device=device)
        pos = torch.tensor(positions, dtype=torch.int64, device=device)
        indices = torch.arange(len(tokens), dtype=torch.int64, device=device)
        try:
            logits = base_forward(ids, pos, metadata, indices, req_ids, 'draft_query_pair')
            if logits is None or logits.ndim != 2 or logits.shape[0] != len(tokens):
                raise RuntimeError('Dual-query Draft returned an invalid logits shape')
            packet = [(int(row[0]), float(row[1])) for row in self.pack(logits).cpu().tolist()]
            resolved = plan.resolve_first(frame, packet[::2], packet[1::2], session.threshold)
            self.clear(session, plan.slots_to_discard(resolved, frame))
        except Exception:
            self.clear(session, plan.slots_after_failed_forward(frame))
            raise
        self.pending = resolved.continuation
        if self.pending is not None:
            self.owners = tuple(session.members[rid] for rid in req_ids)
        session.counters['draft_query_wide_forwards'] += 1
        if self.trace is not None:
            self.trace('draft_query_wide_forward', window=session.window, step=session.steps_completed + 1,
                       request_ids=list(req_ids), real_forward=True, reusable_second=self.pending is not None,
                       at_ns=monotonic_ns())
        return DraftQueryPayload(tuple((proposal.token, proposal.confidence) for proposal in resolved.proposals))
