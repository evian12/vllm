# SPDX-License-Identifier: Apache-2.0

import pytest

from vllm.v1.spec_decode.cdb_av_kv_batch import KVBatchRow, target_batch_fits
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim


@pytest.mark.parametrize("shared", [None, (4, 1)])
def test_individual_rows_fit_but_joint_growth_can_exhaust_the_pool(shared):
    claims = [KVClaim(request_id, 1, 1, 3, 1) for request_id in ("a", "b", "c")]
    same_claims = list(claims)
    rows = [KVBatchRow("a", 4, 2), KVBatchRow("b", 4, 2)]
    options = dict(row_limit=4, token_budget=8, margin=1, shared_page_bytes=shared)
    assert all(target_batch_fits((4, 1), claims, [row], **options) for row in rows)
    assert not target_batch_fits((4, 1), claims, rows, **options)
    assert claims == same_claims


def test_shared_budget_and_candidate_selection_are_complementary():
    claims = [KVClaim("a", 0, 1, 2, 1), KVClaim("b", 0, 1, 2, 1),
              KVClaim("c", 0, 1, 1, 1)]
    a, b, cheaper = KVBatchRow("a", 5, 2), KVBatchRow("b", 5, 2), KVBatchRow("c", 5, 1)
    options = dict(row_limit=2, token_budget=10, margin=1, progress="a")
    assert not target_batch_fits((3, 5), claims, [a, b], **options)
    assert not target_batch_fits((3, 5), claims, [a, cheaper], **options)
    options["shared_page_bytes"] = (4, 1)
    assert not target_batch_fits((3, 5), claims, [a, b], **options)
    assert target_batch_fits((3, 5), claims, [a, cheaper], **options)


def test_pin_and_newcomer_constraints_remain_in_the_shared_proof():
    pinned = KVClaim("a", 1, 1, 4, 1)
    newcomer = KVClaim("b", 0, 0, 2, 0)
    rows = [KVBatchRow("b", 3, 2, newcomer=newcomer)]
    options = dict(row_limit=1, token_budget=3, margin=1, shared_page_bytes=(4, 1))
    assert target_batch_fits((4, 4), [pinned], rows, **options)
    assert not target_batch_fits((4, 4), [pinned], rows, progress="a", **options)
    assert not target_batch_fits((4, 4), [pinned], rows, **{**options, "token_budget": 2})
    with pytest.raises(ValueError, match="repeated"):
        target_batch_fits((4, 4), [pinned], rows * 2, **{**options, "row_limit": 2, "token_budget": 6})
