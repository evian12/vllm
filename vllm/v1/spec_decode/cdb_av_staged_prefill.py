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
    confirmed_inputs: int | None = None


@dataclass(frozen=True)
class ReadySuffix:
    request_id: str
    held: int
    expendable: int
    valid_inputs: int
    urgency: float = 0.


def choose_ready_suffixes(offers, deficit, block, feasible):
    """Price contiguous tails and accept only an exact, usable physical transfer."""
    from heapq import heapify, heappop, heappush

    if deficit <= 0 or sum(offer.expendable for offer in offers) < deficit:
        return {}
    choices = {offer.request_id: offer for offer in offers}

    def page_cost(offer, already):
        boundary = (offer.held - already - 1) * block
        replay = min(block, max(0, offer.valid_inputs - boundary))
        return replay + offer.urgency

    if deficit == 1:
        ranked = sorted(choices.values(), key=lambda offer: (page_cost(offer, 0), offer.request_id))
        for offer in ranked:
            taken = {offer.request_id: 1}
            if feasible(taken):
                return taken
        return {}

    def fill(excluded):
        heap = [(page_cost(offer, 0), rid) for rid, offer in choices.items() if rid != excluded]
        heapify(heap)
        taken = {}
        total_cost = 0.
        for _ in range(deficit):
            if not heap:
                return None
            price, rid = heappop(heap)
            total_cost += price
            count = taken[rid] = taken.get(rid, 0) + 1
            if count < choices[rid].expendable:
                heappush(heap, (page_cost(choices[rid], count), rid))
        return total_cost, taken

    first = fill(None)
    if first is None:
        return {}
    if feasible(first[1]):
        return first[1]
    # A cheap donor may consume a scarce Verify page or block the finisher.
    # Price the alternatives with that donor omitted before giving up.
    alternatives = [trial for rid in first[1] if (trial := fill(rid)) is not None]
    for _, taken in sorted(alternatives, key=lambda trial: (trial[0], sorted(trial[1]))):
        if feasible(taken):
            return taken
    return {}


def exact_draft_funding_plan(free, claims, receiver, draft_growth, offers, *,
                             block, progress, target_growth, budget, capacity,
                             packed_decode=False, packed_prefill=False,
                             owned_verify_donors=(), failures=None):
    """Pay the actual shortfall while retaining each row's next Verify path."""
    from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

    deficit = draft_growth - free[1]
    owners = {claim.request_id: claim for claim in claims}

    def reject(stage, rid, reason):
        if failures is not None:
            failures.add((stage, rid, reason))
        return False

    if deficit <= 0 or progress not in owners or receiver not in owners:
        reject('transfer', receiver, 'no_physical_deficit_or_live_completion_claim')
        return ()
    rec = owners[receiver]
    if rec.draft + draft_growth > rec.max_draft:
        reject('transfer', receiver, 'receiver_draft_claim')
        return ()
    if rec.target + target_growth > rec.max_target:
        reject('verify', receiver, 'receiver_target_claim')
        return ()
    by_id = {offer.request_id: (offer, growth, restore)
             for offer, growth, restore in offers if offer.request_id not in (progress, receiver)}

    def usable(taken, *, separate_verify=False, owned_prefix=False):
        stage = ('owned_prefix_verify' if owned_prefix else
                 'separate_verify' if separate_verify else 'joint_verify')
        if len(taken) > capacity:
            return reject(stage, receiver, 'donor_row_budget')
        revised = dict(owners)
        revised[receiver] = replace(rec, draft=rec.draft + draft_growth)
        growths = {receiver: target_growth}
        inputs = capacity
        for rid, count in taken.items():
            offer, growth, restore = by_id[rid]
            claim = owners[rid]
            if claim.target + growth > claim.max_target:
                if not (owned_prefix and rid in owned_verify_donors):
                    return reject(stage, rid, 'donor_target_claim')
                growth = 0
            keep = offer.held - count
            if restore:
                inputs += max(0, restore - keep * block) - 1
            growths[rid] = growth
            revised[rid] = replace(claim, draft=keep)
        if inputs > budget:
            return reject(stage, receiver, 'rebuild_token_budget')

        def prove(target_growths, rid):
            remaining_target = free[0] - sum(target_growths.values())
            if remaining_target < 0:
                return reject(stage, rid, 'physical_target_pages')
            projected = (replace(claim, target=claim.target + target_growths.get(cid, 0))
                         for cid, claim in revised.items())
            if progress_sequence(remaining_target, 0, projected, margin=0, progress=progress) is not None:
                return True
            if failures is not None:
                witness = revised[progress]
                witness_target = witness.max_target - witness.target - target_growths.get(progress, 0)
                if witness_target > remaining_target:
                    reject(stage, rid, 'pinned_target_completion')
                if witness.max_draft > witness.draft:
                    reject(stage, rid, 'pinned_draft_completion')
                if witness_target <= remaining_target and witness.max_draft == witness.draft:
                    reject(stage, rid, 'remaining_completion_order')
            return False

        if separate_verify:
            # Check the ACK-backed transfer plus each Verify independently.
            return all(prove({rid: growth}, rid)
                       or (owned_prefix and rid in owned_verify_donors and prove({rid: 0}, rid))
                       for rid, growth in growths.items())
        return prove(growths, receiver)

    suffixes = [offer for offer, _, _ in by_id.values()]
    taken = choose_ready_suffixes(suffixes, deficit, block, usable)
    if not taken and deficit == 1 and (packed_decode or packed_prefill):
        # The recipient joins a Draft forward already backed by another row.
        # Verify does not have to put the donor and recipient in the same batch.
        taken = choose_ready_suffixes(suffixes, deficit, block,
                                     lambda plan: usable(plan, separate_verify=True))
        if not taken and owned_verify_donors:
            # Try the shorter Verify only once every full-query option failed.
            taken = choose_ready_suffixes(
                suffixes, deficit, block,
                lambda plan: usable(plan, separate_verify=True, owned_prefix=True))
    return tuple((rid, by_id[rid][0].held - count) for rid, count in taken.items())


def draft_page_partition(held_pages, valid_inputs, confirmed_inputs, block):
    """Count distinct full physical pages at the end of a Draft block table."""
    if not 0 <= confirmed_inputs <= valid_inputs <= held_pages * block or block <= 0:
        raise ValueError("Draft KV coverage exceeds its physical page table")
    confirmed_pages = (confirmed_inputs + block - 1) // block
    materialized_pages = (valid_inputs + block - 1) // block
    return confirmed_pages, materialized_pages - confirmed_pages, held_pages - materialized_pages


def ready_rebuild_query(confirmed, proposed, accepted, retained_pages, block):
    """Draft query lengths after a normal nonterminal Verify, before/after trimming.

    The new Draft step inputs the complete Target-confirmed suffix, including
    the correction or bonus. Only already-forwarded, accepted-prefix KV can
    be reused. Finishing Verify has no subsequent Draft query.
    """
    if not (confirmed > 0 and proposed > 0 and 0 <= accepted <= proposed
            and retained_pages >= 0 and block > 0):
        raise ValueError("Invalid READY rebuild inputs")
    reused = confirmed + min(accepted, proposed - 1)
    length = confirmed + accepted + 1
    retained = min(reused, retained_pages * block)
    return length - reused, length - retained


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
    # No Draft transfer can repair a Target physical or margin deficit.
    # Other failed two-pool checks must be retried using the revised claims.
    if free[0] - target < margin:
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
        retained = held.draft - left
        restoration = max(0, victim.valid_inputs_upper - retained * block)
        confirmed = (victim.valid_inputs_upper if victim.confirmed_inputs is None
                     else victim.confirmed_inputs)
        prefix_pages, candidate_pages, unused_pages = draft_page_partition(
            held.draft, victim.valid_inputs_upper, confirmed, block)
        ready_queries = None
        if victim.phase == "ready" and victim.confirmed_inputs is not None:
            ready_queries = [
                ready_rebuild_query(confirmed, victim.candidate_tokens, accepted, retained, block)
                for accepted in range(victim.candidate_tokens + 1)
            ]
        result["reclaim"].append(dict(
            id=rid, phase=victim.phase, released_pages=left,
            retained_pages=retained, candidate_tokens=victim.candidate_tokens,
            complete_candidate_only_pages=candidate_pages,
            unused_reserved_pages=unused_pages,
            max_pages_preserving_confirmed_prefix=candidate_pages + unused_pages,
            confirmed_prefix_pages_released=max(0, prefix_pages - retained),
            restore_kv_inputs_upper=restoration,
            ready_queries_by_accepted_count=ready_queries,
            remaining_output=victim.remaining_output, order=prove_release(left)))
    rank = {"ready": 0, "carry": 1, "parked": 2}
    result["reclaim"].sort(key=lambda row: (
        rank[row["phase"]], row["confirmed_prefix_pages_released"] > 0,
        row["restore_kv_inputs_upper"],
        -row["remaining_output"], row["id"]))
    return result


def ready_funding_plan(free, claims, receiver, draft_growth, offers, *, margin, progress,
                       target_growth=0):
    """Fund a blocked admission from READY suffixes, keeping the original finisher.

    Each offer gives (request id, expendable page count, ordinary Verify growth).
    A terminal READY can lend its full lease. Other offers exclude every valid KV input.
    Reserve the receiver's upcoming Target growth as well as the donors' Verify growth.
    """
    from itertools import combinations
    from vllm.v1.spec_decode.cdb_av_kv_progress import progress_sequence

    owners = {c.request_id: c for c in claims}
    if progress not in owners or receiver not in owners or draft_growth <= 0:
        return ()
    rec = owners[receiver]
    if rec.draft + draft_growth > rec.max_draft or rec.target + target_growth > rec.max_target:
        return ()
    if progress_after_growth(*free, claims, receiver, draft=draft_growth,
                             margin=margin, progress=progress) is not None:
        return ()
    pin = owners[progress]
    needed = max(1, margin + draft_growth - free[1] + pin.max_draft - pin.draft
                 - (draft_growth if progress == receiver else 0))
    eligible = sorted((rid, pages, growth) for rid, pages, growth in offers
                      if rid not in (receiver, progress) and 0 < pages <= owners[rid].draft
                      and owners[rid].target + growth <= owners[rid].max_target)
    if sum(pages for _, pages, _ in eligible) < needed:
        return ()
    for size in range(1, len(eligible) + 1):
        for group in combinations(eligible, size):
            if sum(item[1] for item in group) < needed:
                continue
            revised = owners.copy()
            revised[receiver] = replace(rec, target=rec.target + target_growth,
                                        draft=rec.draft + draft_growth)
            left = needed
            plan = []
            total_target = target_growth
            for rid, pages, growth in group:
                if not left:
                    break
                take = min(left, pages)
                c = revised[rid]
                revised[rid] = replace(c, draft=c.draft-take, target=c.target+growth)
                total_target += growth
                plan.append((rid, c.draft-take))
                left -= take
            if total_target <= free[0] and progress_sequence(
                    free[0]-total_target, free[1]+needed-draft_growth, revised.values(),
                    margin=margin, progress=progress) is not None:
                return tuple(plan)
    return ()
