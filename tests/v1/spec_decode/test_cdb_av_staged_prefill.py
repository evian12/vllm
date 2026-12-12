# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
import json

import pytest

from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from vllm.v1.spec_decode.cdb_av_staged_prefill import (
    DraftHolding,
    cohort_room,
    project_first_draft,
)


def test_first_draft_waits_for_the_same_finisher_or_minimum_reclaim():
    claims = [
        KVClaim("pin", 4, 6, 9, 9),
        KVClaim("ready", 6, 12, 12, 20),
        KVClaim("carry", 6, 12, 12, 20),
        KVClaim("new", 0, 0, 9, 16),
    ]
    holdings = [
        DraftHolding("ready", "ready", 170, 20, 8),
        DraftHolding("carry", "carry", 120, 10, 3),
        DraftHolding("pin", "ready", 96, 1, 2),
    ]
    proof = project_first_draft(
        (24, 12), claims, "new", target=9, draft=14, margin=2,
        progress="pin", holdings=holdings, block=16)
    assert proof["target_order"][0] == "pin"
    assert not proof["first_draft_order"]
    assert proof["draft_deficit_pages"] == 2
    assert proof["after_finisher_free"] == (28, 18)
    assert proof["after_finisher_order"][0] == "new"
    ready, carry = proof["reclaim"]
    assert (ready["id"], carry["id"]) == ("ready", "carry")
    assert ready["released_pages"] == carry["released_pages"] == 7
    assert ready["restore_kv_inputs_upper"] == 90
    assert carry["restore_kv_inputs_upper"] == 40
    assert set(ready["order"]) == set(c.request_id for c in claims)
    assert ready["order"][0] == "pin"
    assert claims[1].draft == 12


def test_margin_only_does_not_trigger_draft_reclaim():
    claims = [KVClaim("pin", 3, 3, 3, 3), KVClaim("new", 0, 0, 7, 10)]
    proof = project_first_draft(
        (12, 11), claims, "new", target=7, draft=10, margin=2,
        progress="pin", holdings=[], block=16)
    assert proof["target_order"] and proof["draft_fits_physical"]
    assert proof["draft_deficit_with_margin_pages"] == 1
    assert proof["first_draft_order"] is None and proof["reclaim"] == []
    assert proof["after_finisher_order"] == ("new",)


def test_shadow_preserves_the_actual_fifo_rejection(caplog):
    resident = SimpleNamespace(
        request_id="pin", max_tokens=900, num_output_tokens=54,
        num_prompt_tokens=16)
    newcomer = SimpleNamespace(
        request_id="new", max_tokens=120, num_output_tokens=0,
        num_prompt_tokens=16)
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.s = SimpleNamespace(
        running=[resident], max_num_running_reqs=4, num_lookahead_tokens=8,
        max_model_len=1024, kv_cache_manager=SimpleNamespace(
            block_pool=SimpleNamespace(get_num_free_blocks=lambda: 80)))
    queue._kv_reservation_policy = "domain_refill"
    queue._model_domain_pool = SimpleNamespace(get_num_free_blocks=lambda: 14)
    queue._preserve_prefill_kv_headroom = True
    queue._staged_prefill_shadow = True
    queue._kv_progress_request_id = "pin"
    queue.block_size = 16
    queue.max_k = 8
    claims = [KVClaim("pin", 6, 4, 59, 58), KVClaim("new", 0, 0, 10, 9)]
    queue._safe_kv_claims = lambda request: claims
    queue.ready, queue.carry, queue.inflight, queue.leases = {}, {}, {}, {}
    queue.cached_leases = {}
    queue.window = 1
    with caplog.at_level("INFO"):
        assert not queue.target_allocation_fits_kv(newcomer, 16, computed=0, lookahead=0)
    marker = "[CDB_STAGED_PREFILL] "
    observation = next(json.loads(record.getMessage().split(marker, 1)[1])
                       for record in caplog.records if marker in record.getMessage())
    assert observation["event"] == "cohort_reject"
    assert observation["id"] == "new" and observation["target"] == 1
    assert observation["cohort_room_before_margin"] == [63, -4]
    assert cohort_room(
        (80, 14), claims, (resident, newcomer), block=16, context=1024,
        k=8, lookahead=8) == ((63, -4), 120)


def test_eight_ready_tokens_do_not_imply_a_separate_candidate_page():
    from vllm.v1.spec_decode.cdb_av_staged_prefill import draft_page_partition

    # L=25, K=8. Only seven candidates have Draft KV. They fill the
    # existing prefix page exactly. The separately reserved page is unused.
    assert draft_page_partition(3, 25 + 8 - 1, 25, 16) == (2, 0, 1)
    assert draft_page_partition(2, 25 + 8 - 1, 25, 16) == (2, 0, 0)
    # Move the prefix one token. The last materialized candidate now spills.
    assert draft_page_partition(3, 26 + 8 - 1, 26, 16) == (2, 1, 0)
    # Aligned confirmed prefix: even one materialized candidate opens a page.
    assert draft_page_partition(3, 32 + 2 - 1, 32, 16) == (2, 1, 0)


def test_ready_with_real_suffix_page_ranks_ahead_even_with_fewer_candidates():
    claims = [
        KVClaim("pin", 4, 6, 4, 6),
        KVClaim("shared", 4, 2, 4, 3),
        KVClaim("separate", 4, 2, 4, 3),
        KVClaim("new", 0, 0, 4, 7),
    ]
    proof = project_first_draft(
        (12, 6), claims, "new", target=4, draft=7, margin=0, progress="pin",
        holdings=[
            DraftHolding("shared", "ready", 32, 10, 8, 25),
            DraftHolding("separate", "ready", 17, 10, 2, 16),
        ], block=16)
    separate, shared = proof["reclaim"]
    assert separate["candidate_tokens"] < shared["candidate_tokens"]
    assert separate["id"] == "separate" and separate["released_pages"] == 1
    assert separate["confirmed_prefix_pages_released"] == 0
    assert shared["id"] == "shared" and shared["confirmed_prefix_pages_released"] == 1



def test_ready_shared_page_restore_charges_only_verified_suffix_inputs():
    from vllm.v1.spec_decode.cdb_av_staged_prefill import ready_rebuild_query

    assert ready_rebuild_query(25, 8, 0, 1, 16) == (1, 10)
    assert ready_rebuild_query(25, 8, 4, 1, 16) == (1, 14)
    assert ready_rebuild_query(25, 8, 8, 1, 16) == (2, 18)
    assert ready_rebuild_query(25, 8, 8, 2, 16) == (2, 2)
    assert ready_rebuild_query(26, 8, 8, 2, 16) == (2, 3)


def test_joint_reclaim_recovers_a_previously_failed_target_order():
    # Target has ample slack; the old pre-transfer order failed on Draft.
    claims = [KVClaim("pin", 2, 1, 4, 8), KVClaim("r", 5, 12, 9, 14),
              KVClaim("new", 0, 0, 4, 4)]
    proof = project_first_draft((18, 3), claims, "new", target=3, draft=4,
        margin=2, progress="pin", holdings=[DraftHolding("r","ready",180,40,2)], block=16)
    assert proof["target_order"] is None and proof["reclaim"][0]["order"][0]=="pin"


def test_joint_resident_funding_checks_both_successor_verifies():
    from vllm.v1.spec_decode.cdb_av_staged_prefill import ready_funding_plan
    claims = [KVClaim("pin",2,2,5,8), KVClaim("r",4,3,8,8),
              KVClaim("d1",4,4,8,8), KVClaim("d2",4,4,8,8)]
    offers = [("d1",1,0),("d2",1,0)]
    plan = ready_funding_plan((9,8), claims,"r",2, offers,margin=2,progress="pin",target_growth=1)
    assert plan == (("d1",3),("d2",3))
    assert not ready_funding_plan((5,8), claims,"r",2, offers,margin=2,progress="pin",target_growth=1)
    assert not ready_funding_plan((9,10), claims,"r",2,offers,margin=2,progress="pin")
    assert not ready_funding_plan((9,8), claims,"r",2,[("pin",2,0)],margin=2,progress="pin")


def test_exact_draft_deficit_uses_two_cheapest_ready_tails_without_extra_pages():
    from vllm.v1.spec_decode.cdb_av_staged_prefill import ReadySuffix, exact_draft_funding_plan

    claims = [KVClaim("pin", 2, 10, 2, 10), KVClaim("next", 1, 1, 2, 3),
              KVClaim("a", 2, 2, 2, 2), KVClaim("b", 2, 2, 2, 2),
              KVClaim("terminal", 2, 1, 2, 1)]
    offers = [
        (ReadySuffix("a", 2, 1, 17), 0, 19),
        (ReadySuffix("b", 2, 1, 31), 0, 33),
        (ReadySuffix("terminal", 1, 1, 0), 0, 0),
    ]
    arguments = dict(block=16, progress="pin", target_growth=1, budget=40, capacity=4)
    assert exact_draft_funding_plan((1, 0), claims, "next", 2, offers, **arguments) == (
        ("terminal", 0), ("a", 1))
    assert exact_draft_funding_plan((1, 2), claims, "next", 2, offers, **arguments) == ()
    assert exact_draft_funding_plan((1, 0), claims, "next", 2, offers,
                                    **(arguments | {"budget": 4})) == ()


def test_exact_draft_deficit_uses_alternative_when_donor_verify_cannot_fit():
    from vllm.v1.spec_decode.cdb_av_staged_prefill import ReadySuffix, exact_draft_funding_plan

    claims = [KVClaim("pin", 2, 10, 2, 10), KVClaim("next", 1, 1, 2, 2),
              KVClaim("cheap", 2, 2, 3, 2), KVClaim("alternate", 2, 2, 2, 2)]
    offers = [(ReadySuffix("cheap", 2, 1, 17), 1, 19),
              (ReadySuffix("alternate", 2, 1, 20), 0, 22)]
    assert exact_draft_funding_plan(
        (1, 0), claims, "next", 1, offers, block=16, progress="pin",
        target_growth=1, budget=40, capacity=4) == (("alternate", 1),)


@pytest.mark.parametrize("packed_forward", ["packed_decode", "packed_prefill"])
def test_one_real_page_can_widen_a_backed_draft_forward_with_separate_target_verifies(
    packed_forward,
):
    from vllm.v1.spec_decode.cdb_av_staged_prefill import ReadySuffix, exact_draft_funding_plan

    claims = [KVClaim("pin", 1, 1, 1, 1), KVClaim("next", 1, 1, 2, 2),
              KVClaim("donor", 2, 3, 3, 3)]
    offers = [(ReadySuffix("donor", 3, 1, 33), 1, 35)]
    args = dict(block=16, progress="pin", target_growth=1, budget=40, capacity=4)
    assert not exact_draft_funding_plan((1, 0), claims, "next", 1, offers, **args)
    active = {packed_forward: True}
    assert exact_draft_funding_plan((1, 0), claims, "next", 1, offers, **args,
                                    **active) == (("donor", 2),)
    assert not exact_draft_funding_plan((0, 0), claims, "next", 1, offers, **args,
                                        **active)
    blocked = [KVClaim("pin", 1, 1, 1, 2), *claims[1:]]
    failures = set()
    assert not exact_draft_funding_plan((1, 0), blocked, "next", 1, offers, **args,
                                        **active, failures=failures)
    assert failures == {("joint_verify", "next", "physical_target_pages"),
                        ("separate_verify", "next", "pinned_draft_completion")}
    target_reserved = [KVClaim("pin", 1, 1, 2, 1), *claims[1:]]
    failures.clear()
    assert not exact_draft_funding_plan((1, 0), target_reserved, "next", 1, offers, **args,
                                        **active, failures=failures)
    assert ("separate_verify", "next", "pinned_target_completion") in failures
    assert not exact_draft_funding_plan((1, 0), claims, "next", 1, offers,
                                        **(args | {"budget": 5}), **active)


def test_ready_donation_can_use_a_backed_owned_verify_after_full_attempts_fail():
    from vllm.v1.spec_decode.cdb_av_staged_prefill import ReadySuffix, exact_draft_funding_plan

    claims = [KVClaim('pin', 1, 1, 1, 1), KVClaim('next', 2, 1, 2, 2),
              KVClaim('donor', 2, 3, 3, 3), KVClaim('blocked', 2, 1, 3, 1),
              KVClaim('alternate', 2, 2, 2, 2)]
    offer = (ReadySuffix('donor', 3, 1, 33), 1, 35)
    blocked_alternative = (ReadySuffix('blocked', 1, 1, 2), 1, 4)
    full_alternative = (ReadySuffix('alternate', 2, 1, 25), 0, 27)
    args = dict(block=16, progress='pin', target_growth=0, budget=40, capacity=4,
                packed_prefill=True)
    assert not exact_draft_funding_plan((0, 0), claims, 'next', 1, [offer], **args)
    assert exact_draft_funding_plan((0, 0), claims, 'next', 1, [offer], **args,
                                    owned_verify_donors={'donor'}) == (('donor', 2),)
    assert exact_draft_funding_plan((0, 0), claims, 'next', 1,
                                    [offer, blocked_alternative, full_alternative], **args,
                                    owned_verify_donors={'donor'}) == (('alternate', 1),)
    assert not exact_draft_funding_plan((0, 0), claims, 'next', 1, [offer],
                                        **(args | {'target_growth': 1}), owned_verify_donors={'donor'})
    blocked = [KVClaim('pin', 1, 1, 2, 1), *claims[1:]]
    assert not exact_draft_funding_plan((0, 0), blocked, 'next', 1, [offer], **args,
                                        owned_verify_donors={'donor'})


def test_exact_target_claim_does_not_add_prefill_lookahead_to_verify_suffix():
    from types import SimpleNamespace as NS
    from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
    from vllm.v1.spec_decode.cdb_av_staged_prefill import ReadySuffix, exact_draft_funding_plan

    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.block_size, queue.max_k = 16, 8
    requests = [NS(request_id="pin", num_prompt_tokens=552, max_tokens=2048),
                NS(request_id="next", num_prompt_tokens=32, max_tokens=128),
                NS(request_id="donor", num_prompt_tokens=32, max_tokens=128)]
    holdings = {"pin": 163, "next": 9, "donor": 9}
    queue.s = NS(running=requests, max_model_len=4096, num_lookahead_tokens=8,
                 kv_cache_manager=NS(get_blocks=lambda rid: NS(blocks=(range(holdings[rid]),))))
    queue.leases, queue.cached_leases = {"pin": range(163), "next": range(9), "donor": range(9)}, {}
    offers = [(ReadySuffix("donor", 9, 1, 130), 1, 132)]
    args = dict(block=16, progress="pin", target_growth=1, budget=40, capacity=4)

    old = queue._safe_kv_claims()
    assert old[0] == KVClaim("pin", 163, 163, 164, 163)
    assert not exact_draft_funding_plan((2, 0), old, "next", 1, offers, **args)

    queue._exact_reclaim_deficit = True
    actual = queue._safe_kv_claims()
    assert actual[0] == KVClaim("pin", 163, 163, 163, 163)
    assert exact_draft_funding_plan((2, 0), actual, "next", 1, offers, **args) == (("donor", 8),)
