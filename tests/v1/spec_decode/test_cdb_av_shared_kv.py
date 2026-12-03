# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import ThreadPoolExecutor

import pytest

from vllm.v1.spec_decode.cdb_av_kv_batch import KVBatchRow, target_batch_fits
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from vllm.v1.spec_decode.cdb_av_shared_kv import (
    KVDomain, KVPageRequest, KVPoolSnapshot, SharedKVResources,
)


def test_reserved_pages_consumed_only_by_the_same_owner_and_domain():
    manager = SharedKVResources(19, (4, 1), (1, 1))
    reservation = KVPageRequest(KVDomain.DRAFT, "carry", 6)
    assert manager.set_reservation(reservation, revision=0)
    snap = manager.snapshot()
    assert snap.available_bytes == 8
    target = KVPageRequest(KVDomain.TARGET, "target", 2)
    too_much = KVPageRequest(KVDomain.DRAFT, "other", 1)
    assert manager.allocate([target, too_much], revision=snap.revision) is None
    assert manager.snapshot() == snap
    leases = manager.allocate([target, reservation], revision=snap.revision)
    assert leases is not None and len(leases) == 2
    assert manager.snapshot().available_bytes == 0
    assert not manager.snapshot().reservations


def test_fails_shared_commit_when_snapshot_is_stale():
    manager = SharedKVResources(13, (4, 1), (1, 1))
    snap = manager.snapshot()
    rows = [KVPageRequest(KVDomain.TARGET, "r", 1)]
    with ThreadPoolExecutor(max_workers=2) as threads:
        results = list(threads.map(lambda _: manager.allocate(rows, revision=snap.revision), range(2)))
    assert sum(result is not None for result in results) == 1
    assert manager.snapshot().available_bytes == 4


def test_release_requires_confirmation_and_rejects_foreign_lease():
    pool = SharedKVResources(10, (4, 1), (1, 1))
    other = SharedKVResources(10, (4, 1), (1, 1))
    row = KVPageRequest(KVDomain.TARGET, "r", 1)
    lease, = pool.allocate([row], revision=0)
    foreign, = other.allocate([row], revision=0)
    with pytest.raises(ValueError, match="Foreign"):
        pool.defer_release(foreign)
    with pytest.raises(ValueError, match="marked"):
        pool.confirm_release(lease)
    pool.defer_release(lease)
    assert pool.snapshot().available_bytes == 1
    pool.confirm_release(lease)
    assert pool.snapshot().available_bytes == 5
    with pytest.raises(ValueError, match="Foreign or released"):
        pool.confirm_release(lease)


def test_reserved_capacity_not_double_charged_in_joint_preflight():
    carry = KVClaim("carry", 0, 1, 0, 6)
    verify = KVClaim("verify", 0, 0, 1, 0)
    reserve = KVPageRequest(KVDomain.DRAFT, "carry", 5)
    snap = KVPoolSnapshot(1, 14, (4, 1), (1, 1), (reserve,))
    assert snap.available_bytes == 4
    assert snap.completion_fits([carry, verify], progress="verify")
    opts = dict(row_limit=2, token_budget=2, margin=1, shared_snapshot=snap, progress="carry")
    rows = [KVBatchRow("carry", 1, 0, 5), KVBatchRow("verify", 1, 1)]
    assert target_batch_fits((1, 10), [carry, verify], rows, **opts)
    assert snap.reservations == (reserve,)
