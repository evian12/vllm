# SPDX-License-Identifier: Apache-2.0

"""Reference contract for a tentative second Draft query and two logical ACKs."""

from dataclasses import dataclass, field, replace

from vllm.v1.spec_decode.cdb_av_config import confidence_stop_flags, get_k_stop_reason


@dataclass(frozen=True)
class DraftRow:
    request_id: str
    lease_generation: int
    blocks: tuple[int, ...]
    position: int
    input_token: int
    valid_length: int
    progress: int
    cap: int


@dataclass(frozen=True)
class DraftFrame:
    window: int
    target_epoch: int
    completed_steps: int
    rows: tuple[DraftRow, ...]
    block_size: int
    vocab_size: int
    ordinary_decode: bool = True


@dataclass(frozen=True)
class QueryInput:
    request_id: str
    lease_generation: int
    position: int
    slot: int
    token: int


@dataclass(frozen=True)
class Proposal:
    token: int
    confidence: float
    stop_reason: str | None


@dataclass
class Continuation:
    expected: DraftFrame
    proposals: tuple[Proposal, ...]
    writes: tuple[QueryInput, ...]
    _redeemed: bool = field(default=False, init=False, repr=False)

    def redeem(self, next_frame):
        """Only the exact next ordinary decode may use the stored outcomes."""
        if self._redeemed or next_frame != self.expected:
            return None
        self._redeemed = True
        return self.proposals

    def slots_to_discard(self, live):
        return checked_discard(self.expected, self.writes, live)


@dataclass(frozen=True)
class FirstAck:
    proposals: tuple[Proposal, ...]
    discard: tuple[QueryInput, ...]
    continuation: Continuation | None


def valid_token(token, size):
    return type(token) is int and 0 <= token < size


def slot_at(row, position, block_size):
    index, offset = divmod(position, block_size)
    if not 0 <= index < len(row.blocks) or row.blocks[index] <= 0:
        return None
    return row.blocks[index] * block_size + offset


def checked_discard(original, writes, live):
    """Resolve physical addresses only under the original, still-owned lease."""
    if (live.window, live.target_epoch, live.block_size) != (
            original.window, original.target_epoch, original.block_size):
        raise RuntimeError('Discard tentative Draft KV before changing the window or Target epoch')
    current = {row.request_id: row for row in live.rows}
    owners = {row.request_id: row for row in original.rows}
    live_blocks = [block for row in live.rows for block in row.blocks]
    if len(current) != len(live.rows) or len(set(live_blocks)) != len(live_blocks):
        raise RuntimeError('Duplicate Draft owners in the discard snapshot')
    released_slots = []
    for write in writes:
        row = current.get(write.request_id)
        owner = owners.get(write.request_id)
        if (row is None or owner is None or row.blocks != owner.blocks
                or row.lease_generation != owner.lease_generation or write.lease_generation != row.lease_generation
                or row.valid_length > write.position
                or slot_at(row, write.position, live.block_size) != write.slot):
            raise RuntimeError('Cannot discard Draft KV with changed ownership or committed input')
        released_slots.append(write.slot)
    return tuple(released_slots)


@dataclass(frozen=True)
class QueryPair:
    frame: DraftFrame
    inputs: tuple[tuple[QueryInput, QueryInput], ...]

    @classmethod
    def plan(cls, frame, hints):
        if (not frame.ordinary_decode or not frame.rows or frame.block_size <= 0
                or frame.vocab_size <= 0 or len({row.request_id for row in frame.rows}) != len(frame.rows)):
            return None
        owned = set()
        inputs = []
        for row in frame.rows:
            hint = hints.get(row.request_id)
            if (not valid_token(hint, frame.vocab_size) or not valid_token(row.input_token, frame.vocab_size)
                    or not 0 <= row.progress <= row.cap - 2 or row.position != row.valid_length
                    or not row.blocks or len(set(row.blocks)) != len(row.blocks) or owned.intersection(row.blocks)):
                return None
            first_slot = slot_at(row, row.position, frame.block_size)
            second_slot = slot_at(row, row.position + 1, frame.block_size)
            if first_slot is None or second_slot is None:
                return None
            inputs.append((QueryInput(row.request_id, row.lease_generation, row.position, first_slot, row.input_token),
                           QueryInput(row.request_id, row.lease_generation, row.position + 1, second_slot, hint)))
            owned.update(row.blocks)
        return cls(frame, tuple(inputs))

    def resolve_first(self, live, first, second, threshold):
        if live != self.frame:
            raise RuntimeError('Draft step changed before the first proposal acknowledgement')
        if len(first) != len(self.inputs) or len(second) != len(self.inputs):
            raise ValueError('Draft query outputs must match the actual batch rows')

        def proposals(payload, distance):
            stops = confidence_stop_flags([confidence for _, confidence in payload], threshold)
            out = []
            for row, (token, confidence), stop in zip(self.frame.rows, payload, stops, strict=True):
                if not valid_token(token, self.frame.vocab_size):
                    raise ValueError('Draft candidate is outside the runtime vocabulary')
                reason = get_k_stop_reason(row.progress + distance, row.cap, stop)
                out.append(Proposal(token, confidence, reason))
            return tuple(out)

        first_ack = proposals(first, 1)
        speculative = tuple(pair[1] for pair in self.inputs)
        if any(ack.stop_reason is not None or ack.token != guessed.token
               for ack, guessed in zip(first_ack, speculative, strict=True)):
            return FirstAck(first_ack, speculative, None)

        try:
            second_ack = proposals(second, 2)
        except ValueError:
            # The first positions are independently valid. A bad result at a
            # tentative position only removes the opportunity to reuse it.
            return FirstAck(first_ack, speculative, None)
        next_rows = tuple(replace(row, position=row.position + 1, valid_length=row.valid_length + 1,
                                  progress=row.progress + 1, input_token=ack.token)
                          for row, ack in zip(self.frame.rows, first_ack, strict=True))
        expected = replace(self.frame, completed_steps=self.frame.completed_steps + 1, rows=next_rows)
        return FirstAck(first_ack, (), Continuation(expected, second_ack, speculative))

    def slots_after_failed_forward(self, live):
        """Both positions remain outside the valid prefix when the call fails."""
        return checked_discard(self.frame, tuple(write for pair in self.inputs for write in pair), live)

    def slots_to_discard(self, resolution, live):
        return checked_discard(self.frame, resolution.discard, live)
