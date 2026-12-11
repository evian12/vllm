# SPDX-License-Identifier: Apache-2.0
"""Read-only alternatives at a rejected fresh Target Prefill."""

from dataclasses import dataclass, replace

from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth


@dataclass(frozen=True)
class DraftHolding:
    request_id: str
    phase: str
    valid_inputs_upper: int
    remaining_output: int
    candidate_tokens: int


def cohort_room(free, claims, members, *, block, context, k, lookahead):
    """Return raw room after all rows make equal progress to a completion."""
    remaining = [max(0, req.max_tokens - req.num_output_tokens) for req in members]
    horizon = min((tokens for tokens in remaining if tokens), default=0)
    target_room, draft_room = free

    def pages(length):
        return (min(length, context) + block - 1) // block

    for request, claim, tokens in zip(members, claims, remaining, strict=True):
        if request.request_id != claim.request_id:
            raise RuntimeError("Prefill cohort and KV claims are misaligned")
        length = request.num_prompt_tokens + request.num_output_tokens + min(tokens, horizon) + k
        target_room -= max(0, pages(length + lookahead) - claim.target)
        draft_room -= max(0, pages(length) - claim.draft)
    return (target_room, draft_room), horizon


def project_first_draft(free, claims, newcomer, *, target, draft, margin,
                        progress, holdings, block):
    """Compare first leases while retaining every live request's recovery claim."""
    def proof(balances, ledger, draft_growth, pin):
        return progress_after_growth(*balances, ledger, newcomer, target=target,
                                     draft=draft_growth, margin=margin, progress=pin)

    by_id = {claim.request_id: claim for claim in claims}
    result = {
        "target_fits_physical": target <= free[0],
        "draft_fits_physical": draft <= free[1],
        "draft_deficit_pages": max(0, draft - free[1]),
        "draft_deficit_with_margin_pages": max(0, draft + margin - free[1]),
        "target_order": proof(free, claims, 0, progress),
        "first_draft_order": None,
        "after_finisher_order": None,
        "reclaim": [],
    }
    if not result["target_order"]:
        return result
    order = result["first_draft_order"] = proof(free, claims, draft, progress)
    if order:
        return result

    # This balance exists only after real completion and Worker release ACK.
    if progress is not None:
        pin = by_id[progress]
        others = [claim for claim in claims if claim.request_id != progress]
        after = (free[0] + pin.target, free[1] + pin.draft)
        result["after_finisher_order"] = proof(after, others, draft, None)
        result["after_finisher_free"] = after

    minimum = result["draft_deficit_with_margin_pages"]
    if minimum <= 0 or not result["draft_deficit_pages"]:
        return result
    for victim in holdings:
        rid = victim.request_id
        if rid in (newcomer, progress):
            continue
        held = by_id[rid]
        if held.draft < minimum:
            continue

        def prove_release(released):
            revised = [replace(c, draft=c.draft-released) if c.request_id == rid else c
                       for c in claims]
            return proof((free[0], free[1] + released), revised, draft, progress)

        # The first-lease proof is monotone as Draft-only pages become available
        # earlier. After this owner completes it releases the same total pages.
        if not prove_release(held.draft):
            continue
        left, right = minimum, held.draft
        while left < right:
            middle = (left + right) // 2
            if prove_release(middle):
                right = middle
            else:
                left = middle + 1
        restoration = max(0, victim.valid_inputs_upper - (held.draft - left) * block)
        result["reclaim"].append(dict(
            id=rid, phase=victim.phase, released_pages=left,
            retained_pages=held.draft-left, candidate_tokens=victim.candidate_tokens,
            restore_kv_inputs_upper=restoration,
            remaining_output=victim.remaining_output, order=prove_release(left)))
    rank = {"ready": 0, "carry": 1, "parked": 2}
    result["reclaim"].sort(key=lambda row: (
        rank[row["phase"]], row["restore_kv_inputs_upper"],
        -row["remaining_output"], row["id"]))
    return result
