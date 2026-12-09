# SPDX-License-Identifier: Apache-2.0

"""Verify that each logical ACK keeps exactly its own Draft KV input."""

from dataclasses import replace
from itertools import product

import pytest

from vllm.v1.spec_decode.cdb_av_draft_query_transaction import DraftFrame, DraftRow, QueryPair
from vllm.v1.spec_decode.cdb_av_config import (
    confidence_stop_flags, get_k_stop_reason, validate_draft_step_status, validate_draft_worker_status,
)


def initial():
    return DraftFrame(2, 3, 4, (DraftRow('a', 11, (15, 16), 15, 4, 15, 1, 4),
                                DraftRow('b', 12, (18, 19), 29, 7, 29, 2, 4)), 16, 900)


def opaque_write(physical, queries):
    for q in queries:
        physical[q.slot] = q.token


def apply_step(frame, proposals, histories, states):
    assert len(frame.rows) == len(proposals)
    for row, proposal in zip(frame.rows, proposals, strict=True):
        histories[row.request_id].append(row.input_token)
        states[row.request_id] = replace(row, input_token=proposal.token, progress=row.progress + 1,
                                         position=row.position + 1, valid_length=row.valid_length + 1)
    continuing = tuple(states[row.request_id] for row, proposal in zip(frame.rows, proposals, strict=True)
                       if proposal.stop_reason is None)
    return replace(frame, completed_steps=frame.completed_steps + 1, rows=continuing)


def check_ack(before, after, states, ready):
    leases = set(states)
    active = [row.request_id for row in after.rows]
    assert set(active) | set(ready) == leases
    ack = dict(window=after.window, steps_completed=after.completed_steps, remaining_steps=None,
               active_req_ids=active, ready_req_ids=ready, progress={rid: row.progress for rid, row in states.items()},
               slots=4-len(active), pending=True, done=False)
    validate_draft_step_status(ack, before.window, before.completed_steps + 1, None)
    validate_draft_worker_status(leases, active, ready, ack['progress'].keys(), 4, ack['slots'])


def test_two_acks_match_exact_sequential_lineage_at_cross_page():
    frame = initial()
    hints = {'a': 8, 'b': 11}
    pair = QueryPair.plan(frame, hints)
    assert pair is not None
    physical = {10: 23, 15 * 16 + 14: 71}
    before = physical.copy()
    opaque_write(physical, [q for row in pair.inputs for q in row])
    first = ((8, .8), (11, .92))
    second = ((10, .78), (15, .99))
    result = pair.resolve_first(frame, first, second, .8)
    history, states = {'a': [1] * 15, 'b': [2] * 29}, {}
    after = apply_step(frame, result.proposals, history, states)
    check_ack(frame, after, states, [])
    assert not result.discard and len(history['a']) == 16 and physical[16 * 16] == 8
    assert all(physical[slot] == value for slot, value in before.items())
    continuation = result.continuation
    assert continuation is not None
    outputs = continuation.redeem(after)
    assert outputs is not None and continuation.redeem(after) is None
    assert [x.stop_reason for x in outputs] == ['low_confidence', 'max_k']
    last = apply_step(after, outputs, history, states)
    check_ack(after, last, states, ['a', 'b'])
    assert [history[r][-2:] for r in ('a', 'b')] == [[4, 8], [7, 11]]
    assert [states[r].input_token for r in ('a', 'b')] == [10, 15]
    with pytest.raises(RuntimeError, match='committed input'):
        continuation.slots_to_discard(replace(last, rows=tuple(states.values())))


@pytest.mark.parametrize('match_a,match_b,hf_a,hf_b', list(product((False, True), repeat=4)))
def test_first_ack_never_depends_on_speculative_second(match_a, match_b, hf_a, hf_b):
    frame = initial()
    pair = QueryPair.plan(frame, {'a': 8, 'b': 11})
    first = ((8 if match_a else 19, .8 if hf_a else .79), (11 if match_b else 12, .81 if hf_b else .1))
    stops = confidence_stop_flags([v for _, v in first], .8)
    expected = [get_k_stop_reason(row.progress + 1, row.cap, stop)
                for row, stop in zip(frame.rows, stops, strict=True)]
    result = pair.resolve_first(frame, first, ((10, .83), (14, .99)), .8)
    assert tuple((a.token, a.confidence) for a in result.proposals) == first
    assert [a.stop_reason for a in result.proposals] == expected
    if match_a and match_b and hf_a and hf_b:
        assert result.continuation is not None and not result.discard
    else:
        assert result.continuation is None
        physical = {}
        opaque_write(physical, [q for row in pair.inputs for q in row])
        for slot in pair.slots_to_discard(result, frame):
            physical.pop(slot)
        assert physical == {pair[0].slot: pair[0].token for pair in pair.inputs}


def test_discard_current_bytes_before_refill_target_or_reuse():
    frame = initial()
    pair = QueryPair.plan(frame, {'a': 8, 'b': 11})
    continuation = pair.resolve_first(frame, ((8, .9), (11, .99)), ((1, .81), (2, .81)), .8).continuation
    current = continuation.expected
    writes = tuple(row[1].slot for row in pair.inputs)
    physical = {}
    opaque_write(physical, [q for row in pair.inputs for q in row])
    discard = continuation.slots_to_discard(current)
    assert discard == writes
    for slot in discard:
        physical.pop(slot)
    assert physical == {row[0].slot: row[0].token for row in pair.inputs}
    for incompatible in (replace(current, rows=current.rows[::-1]), replace(current, ordinary_decode=False),
                         replace(current, completed_steps=current.completed_steps+1),
                         replace(current, target_epoch=current.target_epoch+1),
                         replace(current, window=current.window+1)):
        assert continuation.redeem(incompatible) is None
    for changed in (replace(current, target_epoch=current.target_epoch+1),
                    replace(current, rows=(replace(current.rows[0], lease_generation=13), current.rows[1])),
                    replace(current, rows=(current.rows[0], replace(current.rows[1], blocks=(16, 19))))):
        with pytest.raises(RuntimeError):
            continuation.slots_to_discard(changed)


def test_no_write_past_cap_or_allocated_page_and_both_slots_rollback():
    frame = initial()
    pair = QueryPair.plan(frame, {'a': 8, 'b': 11})
    assert pair.slots_after_failed_forward(frame) == tuple(q.slot for row in pair.inputs for q in row)
    with pytest.raises(RuntimeError):
        pair.slots_after_failed_forward(replace(frame, rows=(replace(frame.rows[0], valid_length=16), frame.rows[1])))
    for bad in (replace(frame.rows[0], blocks=(15,)), replace(frame.rows[0], cap=2),
                replace(frame.rows[0], blocks=(15, 18)), replace(frame.rows[0], input_token=950)):
        assert QueryPair.plan(replace(frame, rows=(bad, frame.rows[1])), {'a': 8, 'b': 11}) is None
    assert QueryPair.plan(frame, {'a': 8}) is None
    assert QueryPair.plan(frame, {'a': 8, 'b': True}) is None
    assert QueryPair.plan(replace(frame, ordinary_decode=False), {'a': 8, 'b': 11}) is None


def test_bad_first_payload_leaves_no_published_ack():
    frame = initial()
    pair = QueryPair.plan(frame, {'a': 8, 'b': 11})
    for first in (((8, float('nan')), (11, .9)), ((902, .8), (11, .9)), ((8, .9),)):
        with pytest.raises(ValueError):
            pair.resolve_first(frame, first, ((1, .8), (2, .8)), .8)
    # Rollback addresses remain available under the original lease.
    assert len(pair.slots_after_failed_forward(frame)) == 4


@pytest.mark.parametrize('unusable', [((1, float('nan')), (2, .8)), ((905, .8), (2, .8))])
def test_bad_tentative_payload_keeps_original_first_step(unusable):
    frame = initial()
    pair = QueryPair.plan(frame, {'a': 8, 'b': 11})
    first = ((8, .8), (11, .9))
    result = pair.resolve_first(frame, first, unusable, .8)
    assert tuple((row.token, row.confidence) for row in result.proposals) == first
    assert result.continuation is None
    assert pair.slots_to_discard(result, frame) == tuple(row[1].slot for row in pair.inputs)


@pytest.mark.parametrize('width', [1, 2, 3, 4])
def test_each_legal_row_count_uses_original_order_and_two_step_budget(width):
    frame = replace(initial(), rows=tuple(DraftRow(str(i), i + 1, (i + 20,), i, i + 4, i, i, i + 2)
                                           for i in range(width)))
    first = tuple((row.input_token + 1, .8) for row in frame.rows)
    second = tuple((token + 1, .8) for token, _ in first)
    hints = {row.request_id: token for row, (token, _) in zip(frame.rows, first, strict=True)}
    pair = QueryPair.plan(frame, hints)
    assert [queries[0].request_id for queries in pair.inputs] == [row.request_id for row in frame.rows]
    assert len({query.slot for queries in pair.inputs for query in queries}) == 2 * width
    hold = pair.resolve_first(frame, first, second, .8).continuation
    assert hold is not None
    assert all(proposal.stop_reason == 'max_k' for proposal in hold.redeem(hold.expected))
