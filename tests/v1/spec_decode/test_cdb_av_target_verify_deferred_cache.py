from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.request import RequestStatus
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from vllm.v1.spec_decode.cdb_av_persistent import PersistentDraftQueue


def make_queue(other_pages=None):
    pool = BlockPool(30, False, 16)
    owned = pool.get_new_blocks(3)
    ending = pool.get_new_blocks(3)
    donor = pool.get_new_blocks(other_pages) if other_pages else []
    pool.get_new_blocks(pool.get_num_free_blocks() - 9)
    gold = NS(request_id="row", num_tokens=47, num_computed_tokens=46,
              num_output_placeholders=0, is_finished=lambda: False)
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    q._target_verify_deferred_cache = True
    q._verify_temporary = {}
    q._verify_cache_debt = {}
    q._target_committed_slots = {}
    q._kv_progress_request_id = "pin"
    q.ready = {"row": {"tokens": list(range(7))}}
    q.cached_leases, q.commits = {}, {}
    q.block_size, q.max_k = 16, 8
    q._model_domain_pool = NS(get_num_free_blocks=lambda: 16)
    q.s = NS(requests={"row": gold}, max_num_scheduled_tokens=64,
             max_num_running_reqs=4,
             kv_cache_manager=NS(block_pool=pool, coordinator=NS(
                 get_blocks=lambda rid: (owned if rid == "row" else donor,))))
    q._safe_kv_claims = lambda: [
        KVClaim("pin", 12, 1, 13, 1), KVClaim("row", len(owned), 1, 4, 1),
        *([KVClaim("donor", len(donor), 1, 4, 1)] if donor else []),
    ]
    q.rpc = Mock(side_effect=lambda _, p: dict(
        serial=p["serial"], request=p["request"], released=p["pages"][p["keep"]:]))
    return q, gold, owned, ending, pool


@pytest.mark.parametrize(
    ("accepted", "ends", "other_frees", "held", "debt"),
    [(0, False, False, 3, 0), (4, False, False, 3, 3),
     (4, False, True, 4, 0), (7, True, True, 0, 0)],
)
def test_verify_settles_after_rejection_and_finished_release(
    accepted, ends, other_frees, held, debt,
):
    q, row, owned, ending, pool = make_queue()
    assert q.admit_temporary_verify_page(row, 8, {"pin": [1, 2]})
    page, = pool.get_new_blocks(1)
    owned.append(page)
    if other_frees:
        pool.free_blocks(ending)
    row.num_computed_tokens += 8 - (7 - accepted)
    row.num_tokens += accepted + 1
    if ends:
        pool.free_blocks(owned)
        owned.clear()
        q.s.requests.pop("row")
    q.settle_temporary_verify_page()
    assert not q._verify_temporary and len(owned) == held
    assert q._verify_cache_debt.get("row", 0) == debt
    assert q.rpc.called is (held == 3)
    if not ends:
        assert row.num_computed_tokens == row.num_tokens - 1 - debt
        assert q.has_confirmed_draft_context(row)
        assert q.target_rebuild_inputs("row", q.ready["row"]) == debt


@pytest.mark.parametrize("barrier", ["solo", "pin", "no_free", "two_pages"])
def test_temporary_verify_cannot_take_existing_pages_or_sacrifice_progress(barrier):
    q, row, _, _, pool = make_queue()
    if barrier == "pin":
        q._kv_progress_request_id = "row"
    if barrier == "no_free":
        pool.get_new_blocks(pool.get_num_free_blocks())
    count = 19 if barrier == "two_pages" else 8
    others = {} if barrier == "solo" else {"pin": [1, 2]}
    assert not q.admit_temporary_verify_page(row, count, others)
    assert not q.rpc.called and not q._verify_temporary


@pytest.mark.parametrize("donor_valid, kept", [(48, True), (49, False)])
def test_current_batch_rejection_funds_durable_retention_only_if_all_tail_inputs_invalid(
    donor_valid, kept,
):
    q, row, owned, _, pool = make_queue(other_pages=4)
    q._coordinate_verify_recovery = True
    donor = NS(num_computed_tokens=donor_valid, is_finished=lambda: False)
    q.s.requests["donor"] = donor
    assert q.admit_temporary_verify_page(row, 8, {"pin": [1]})
    owned.extend(pool.get_new_blocks(1))
    row.num_computed_tokens = 51
    row.num_tokens = 52
    q._target_committed_slots["donor"] = 2
    q.settle_temporary_verify_page({"donor": [1, 2], "row": list(range(7))})
    expect = "donor" if kept else "row"
    assert q.rpc.call_args.args[1]["request"] == expect
    assert q._verify_cache_debt.get("row", 0) == (0 if kept else 3)
    assert donor.num_computed_tokens == donor_valid


@pytest.mark.parametrize("physical_free, continues", [(9, False), (10, True)])
def test_phase_continues_only_for_a_jointly_executable_verify_batch(
    monkeypatch, physical_free, continues,
):
    monkeypatch.setattr(PersistentDraftQueue, "online_continue_target", lambda self: False)
    q, _, _, _, _ = make_queue()
    q._coordinate_verify_recovery = True
    q._online_target_verify_rows, q._online_ready_wait = 3, .05
    q._verify_cache_debt["row"] = 3
    q.s.kv_cache_manager.block_pool = NS(get_num_free_blocks=lambda: physical_free)
    q.s.max_model_len, q.s.num_lookahead_tokens = 256, 8
    q.s.waiting, q.leases, q.inflight, q.carry, q.draft_wait = [], {}, {}, {}, {}
    ids = ["pin", "row", "other1", "other2"]
    q.ready = {r: dict(tokens=list(range(7)), ready_at=0) for r in ids}
    q.s.requests = {
        r: NS(num_computed_tokens=48 if r == "row" else 42,
              max_tokens=100, num_output_tokens=20, is_finished=lambda: False)
        for r in ids
    }
    q._safe_kv_claims = lambda: [
        KVClaim("pin", 12, 1, 13, 1), KVClaim("row", 3, 1, 4, 1),
        KVClaim("other1", 4, 1, 4, 1), KVClaim("other2", 4, 1, 4, 1),
    ]
    assert q.online_continue_target() is continues


def test_ready_row_commits_only_after_it_gets_all_pages():
    q, row, owned, _, pool = make_queue()
    manager = q.s.kv_cache_manager
    manager.get_block_ids = lambda _: ([p.block_id for p in owned],)
    reserved = object()
    manager.allocate_slots = Mock(return_value=reserved)
    q._target_page_wait = {}
    q.target_allocation_fits_kv = Mock(return_value=False)
    q.reclaim_unwritten_after_verify = Mock(return_value=False)
    q.admit_temporary_verify_page = Mock(return_value=False)

    assert q.reserve_target_ready(row, 2, {}, {}) is reserved
    q.target_allocation_fits_kv.assert_not_called()
    manager.allocate_slots.reset_mock()

    assert q.reserve_target_ready(row, 8, {}, {}) is None
    assert "row" in q._target_page_wait
    manager.allocate_slots.assert_not_called()
    q.reclaim_unwritten_after_verify.return_value = True
    assert q.reserve_target_ready(row, 8, {}, {}) is reserved
    manager.allocate_slots.assert_called_once_with(row, 8, num_lookahead_tokens=0)
    assert "row" not in q._target_page_wait


@pytest.mark.parametrize(
    ("state", "reserved", "new_progress"),
    [("ordinary", True, "pin"), ("handoff", True, "row"),
     ("disabled", False, "pin"), ("no_physical_room", False, "pin"),
     ("no_draft_completion", False, "pin"), ("prior_handoff", False, "pin"),
     ("outstanding_loan", False, "pin")],
)
def test_physical_ready_growth_hands_off_only_to_a_live_two_pool_finisher(
    state, reserved, new_progress,
):
    q, row, owned, _, pool = make_queue()
    row.status = RequestStatus.RUNNING
    q._physical_ready_handoff = state != "disabled"
    q._kv_reservation_policy = "domain_refill"
    q._exact_reclaim_deficit = True
    q.s.max_model_len = 256
    q.s.running = [row]
    q._target_page_wait = {}
    if state == "prior_handoff":
        q._ready_progress_handoff = "pin"
    if state == "outstanding_loan":
        q._verify_temporary["peer"] = 1
    free = 2 if state == "ordinary" else int(state != "no_physical_room")
    pool.get_new_blocks(pool.get_num_free_blocks() - free)
    draft_max = 18 if state == "no_draft_completion" else 1
    q._safe_kv_claims = lambda request=None: [
        KVClaim("pin", 12, 1, 13, 1), KVClaim("row", len(owned), 1, 4, draft_max),
    ]
    manager = q.s.kv_cache_manager
    manager.get_block_ids = lambda _: ([p.block_id for p in owned],)

    def allocate_slots(request, count, *, num_lookahead_tokens):
        assert (request, count, num_lookahead_tokens) == (row, 8, 0)
        assert q._kv_progress_request_id == "pin"
        allocated = pool.get_new_blocks(1)
        owned.extend(allocated)
        return allocated

    manager.allocate_slots = allocate_slots
    q.reclaim_unwritten_after_verify = Mock(return_value=False)
    q.admit_temporary_verify_page = Mock(return_value=False)
    assert bool(q.reserve_target_ready(row, 8, {}, {})) is reserved
    assert pool.get_num_free_blocks() == free - int(reserved)
    assert q._kv_progress_request_id == new_progress
    assert q.reclaim_unwritten_after_verify.called is not reserved
    assert q.admit_temporary_verify_page.called is not reserved
    q.rpc.assert_not_called()
    if reserved:
        assert q._safe_kv_order()[new_progress] == 0


@pytest.mark.parametrize("free, expected", [(0, True), (1, False)])
def test_verify_reclaims_other_target_pages_only_for_a_real_deficit(free, expected):
    q, row, _, _, pool = make_queue(other_pages=3)
    q._exact_reclaim_deficit = True
    q._target_committed_slots["donor"] = 1
    donor = NS(request_id="donor", num_computed_tokens=32, is_finished=lambda: False)
    q.s.running = [donor, row]
    q._safe_kv_claims = lambda: [
        KVClaim("pin", 12, 1, 12, 1), KVClaim("row", 3, 1, 4, 1),
        KVClaim("donor", 3, 1, 4, 1),
    ]
    pool.get_new_blocks(pool.get_num_free_blocks() - free)
    assert q.reclaim_unwritten_after_verify(row, 8, {}) is expected
    assert q.rpc.called is expected
    assert pool.get_num_free_blocks() == free + int(expected)


def test_released_page_wakes_ready_row_before_batch_age_threshold(monkeypatch):
    monkeypatch.setattr(PersistentDraftQueue, "online_continue_target", lambda self: False)
    q, row, _, ending, pool = make_queue()
    q._coordinate_verify_recovery = True
    q._online_target_verify_rows = 1
    q._target_page_wait = {"row": 100}
    q.ready["row"]["ready_at"] = 10**12
    q._online_ready_wait = 60
    q.s.max_model_len = 256
    row.max_tokens, row.num_output_tokens = 100, 20
    assert not q.online_continue_target()
    free = pool.get_num_free_blocks()
    pool.free_blocks(ending)
    q.note_target_pages_available(free)
    released = q._target_release_at
    assert q.online_continue_target()
    assert q._target_released_batch == (("row",), "row", released)


@pytest.mark.parametrize("draft_rows, prefill, ready_at, admit", [
    (2, False, 100.0, False),
    (0, False, 100.0, True),
    (2, False, 0.0, True),
    (0, True, 0.0, False),
])
def test_joint_batch_prices_temporary_row_against_prefill_and_draft(
    monkeypatch, draft_rows, prefill, ready_at, admit,
):
    import time

    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    q, row, _, _, _ = make_queue()
    q._joint_reclaim_batch = True
    q._online_mix_waiting_prefill = True
    q._online_ready_wait = .05
    q.ready["row"]["ready_at"] = ready_at
    q.leases, q.inflight, q.draft_wait = {}, {}, {}
    q.carry = {f"draft{i}": None for i in range(draft_rows)}
    q.online_prefill_fits = Mock(return_value=prefill)
    verified = {"pin": [1], "other": [2], "third": [3]} if prefill else {"pin": [1]}
    assert q.admit_temporary_verify_page(row, 8, verified) is admit


def test_joint_phase_can_continue_a_physically_full_batch(monkeypatch):
    monkeypatch.setattr(PersistentDraftQueue, "online_continue_target", lambda self: False)
    q, _, _, _, _ = make_queue()
    q._coordinate_verify_recovery = q._joint_reclaim_batch = True
    q._online_target_verify_rows, q._online_ready_wait = 2, 10
    q.leases, q.inflight, q.draft_wait, q.carry = {}, {}, {}, {"draft": None}
    q.ready["row"]["ready_at"] = 10**12
    q.s.requests["row"].max_tokens, q.s.requests["row"].num_output_tokens = 100, 20
    q._durable_verify_batch = Mock(return_value=["row"])
    q.s.max_num_running_reqs = 2
    assert not q.online_continue_target()
    q._durable_verify_batch.return_value = ["row", "pin"]
    assert q.online_continue_target()


@pytest.mark.parametrize("pin_draft_growth, fits", [(0, True), (1, False)])
def test_settled_profile_uses_one_free_draft_page_without_a_fixed_reserve(
    pin_draft_growth, fits,
):
    q, row, _, _, _ = make_queue()
    q._kv_reservation_policy = "domain_refill"
    q._model_domain_pool = NS(get_num_free_blocks=lambda: 1)
    q._safe_kv_claims = lambda: [
        KVClaim("pin", 1, 1, 1, 1 + pin_draft_growth),
        KVClaim("row", 3, 1, 4, 2),
    ]
    assert not q.draft_allocation_fits_kv(row, 1)
    q._settled_verify_admission = True
    assert q.draft_allocation_fits_kv(row, 1) is fits


@pytest.mark.parametrize("release_in_same_forward", [True, False])
def test_verify_uses_exact_page_and_settles_it_after_other_batch_releases(
    release_in_same_forward,
):
    q, row, owned, ending, pool = make_queue(other_pages=4)
    q._settled_verify_admission = True
    q._target_page_wait = {}
    q._safe_kv_claims = lambda: [
        KVClaim("pin", 1, 1, 2, 1), KVClaim("row", len(owned), 1, 4, 1),
    ]
    pool.get_new_blocks(pool.get_num_free_blocks() - 1)
    manager = q.s.kv_cache_manager
    manager.get_block_ids = lambda _: ([p.block_id for p in owned],)

    def allocate(*args, **kwargs):
        new = pool.get_new_blocks(1)
        owned.extend(new)
        return new

    manager.allocate_slots = allocate
    q.target_allocation_fits_kv = Mock(return_value=False)
    original_page, = q.reserve_target_ready(row, 8, {}, {"pin": [1]})
    q.target_allocation_fits_kv.assert_not_called()
    assert len(owned) == 4 and pool.get_num_free_blocks() == 0
    assert not q.rpc.called
    row.num_computed_tokens, row.num_tokens = 51, 52
    if release_in_same_forward:
        pool.free_blocks(ending[:1])
    q.settle_temporary_verify_page({"row": list(range(7))})
    assert not q._verify_temporary
    assert q.rpc.called is not release_in_same_forward
    assert (original_page in owned) is release_in_same_forward
    assert q._verify_cache_debt.get("row", 0) == (0 if release_in_same_forward else 3)


@pytest.mark.parametrize("pin_needs, expected_kept", [(1, 4), (2, 3)])
def test_verify_restores_old_confirmed_prefix_only_when_it_can_keep_it(
    pin_needs, expected_kept,
):
    q, row, owned, _, pool = make_queue()
    q._settled_verify_admission = q._coordinate_verify_recovery = True
    q._kv_reservation_policy = "domain_refill"
    q._target_page_wait = {}
    q._verify_cache_debt["row"] = 14
    row.num_computed_tokens, row.num_tokens = 48, 63
    q.s.running = [row]
    q.s.requests["pin"] = NS(num_tokens=12, num_computed_tokens=11, is_finished=lambda: False)
    q.ready["pin"] = {"tokens": [4]}
    q.s.num_lookahead_tokens, q.s.max_model_len = 8, 128
    q._safe_kv_claims = lambda *args: [
        KVClaim("pin", 1, 1, 1 + pin_needs, 1), KVClaim("row", len(owned), 1, 5, 1),
    ]
    pool.get_new_blocks(pool.get_num_free_blocks() - 2)
    manager = q.s.kv_cache_manager
    manager.get_block_ids = lambda _: ([p.block_id for p in owned],)

    def allocate(request, count, *, num_lookahead_tokens):
        assert num_lookahead_tokens == 0
        pages = pool.get_new_blocks(2)
        owned.extend(pages)
        return pages

    manager.allocate_slots = Mock(side_effect=allocate)
    q.reclaim_unwritten_after_verify = Mock(return_value=False)
    ready = q._durable_verify_batch(["row", "pin"], 64)
    assert ready == (["pin", "row"] if pin_needs == 1 else ["pin"])
    assert not q._durable_verify_batch(["row"], 64)
    granted = q.reserve_target_ready(row, 22, {}, {"pin": [4]})
    if pin_needs == 1:
        assert granted and q._verify_temporary == {"row": 4}
        # Commit consumes the old debt before posting any newly deferred inputs.
        q._verify_cache_debt.clear()
        row.num_computed_tokens, row.num_tokens = 67, 68
        q.settle_temporary_verify_page({"row": list(range(7))})
        assert q._verify_cache_debt["row"] == 3
        assert row.num_computed_tokens == 64
    else:
        assert granted is None and not q._verify_temporary
        manager.allocate_slots.assert_not_called()
        assert q._verify_cache_debt["row"] == 14
    assert len(owned) == expected_kept


def test_settlement_releases_finished_draft_lease_before_current_target_retention():
    q, row, owned, _, pool = make_queue()
    q._settled_verify_admission = True
    q._verify_temporary["row"] = 3
    owned.extend(pool.get_new_blocks(1))
    row.num_computed_tokens, row.num_tokens = 51, 52
    q.cached_leases = {"finished_pin": [object()]}
    q.s.requests["finished_pin"] = NS(is_finished=lambda: True)
    q._model_domain_pool = NS(get_num_free_blocks=lambda: int(not q.cached_leases))
    q._safe_kv_claims = lambda *args: [KVClaim("row", len(owned), 1, 4, 2)]
    q.discard_cached = Mock(side_effect=lambda ids, _: [q.cached_leases.pop(rid) for rid in ids])
    q.settle_temporary_verify_page({"finished_pin": [1], "row": list(range(7))})
    q.discard_cached.assert_called_once_with(["finished_pin"], "target_finished_before_verify_settlement")
    assert len(owned) == 4 and not q._verify_cache_debt and not q.rpc.called


@pytest.mark.parametrize("fits", [True, False])
def test_narrow_target_yields_only_for_one_backed_step_and_joint_verify(monkeypatch, fits):
    now = 40.0
    monkeypatch.setattr("time.monotonic", lambda: now)
    q, row, _, _, _ = make_queue()
    q.window = 12
    q._online_ready_wait = .05
    q.ready["row"]["ready_at"] = now
    q.s.requests["carry"] = NS(num_tokens=35, max_tokens=64, num_output_tokens=15)
    q.s.kv_cache_manager.get_block_ids = lambda rid: ([1, 2, 3],)
    q.s.max_model_len = 128
    row.max_tokens, row.num_output_tokens = 64, 12
    q.leases = {"carry": [1, 2, 3]}
    q.carry = {"carry": {"progress": 6, "cap": 8, "next_position": 40}}
    q._draft_deadline = NS(draft_step_s=.002,
        target_seconds_by_rows={1: .010, 2: .014},
        last_commit={"carry": (0, 7)}, service={"row": (1, 7, 8), "carry": (1, 7, 8)})
    q._durable_verify_batch = Mock(return_value=["row", "carry"] if fits else ["row"])
    assert q._observe_phase_delivery(["row"], True, one_step=True) is fits
    if fits:
        assert q._draft_before_verify == (13, {"carry"})
    else:
        assert not hasattr(q, "_draft_before_verify")
    q.carry["carry"]["progress"] = 5
    q._durable_verify_batch.reset_mock()
    assert not q._observe_phase_delivery(["row"], True, one_step=True)
    q._durable_verify_batch.assert_not_called()


def test_first_prefill_can_wait_once_and_add_funded_draft_in_same_cohort():
    q, _, _, _, _ = make_queue()
    q.s.running = []
    request = NS(request_id="next", num_prompt_tokens=14)
    assert q._can_supply_another_first_draft(request, 0)
    first = NS(request_id="first", num_output_tokens=1, num_prompt_tokens=31)
    q.s.running = [first]
    q._first_target_commit = {"first": 1.0}
    assert not q._can_supply_another_first_draft(request, 2)
    assert q._can_supply_another_first_draft(request, 3)
    q.s.max_num_scheduled_tokens = 32
    assert not q._can_supply_another_first_draft(request, 3)
    q._first_target_commit.clear()
    assert q._can_supply_another_first_draft(request, 0)


@pytest.mark.parametrize(
    ("now_valid", "pin_remains", "waiter", "row_max", "next_finisher", "retained"),
    [(49, 80, True, 4, "row", True), (48, 80, True, 4, "pin", False),
     (49, 58, True, 4, "pin", False), (49, 80, False, 4, "pin", False),
     (49, 80, True, 5, "pin", False)],
)
def test_exact_settlement_reselects_finisher_only_for_accepted_writes_and_waiting_peers(
    now_valid, pin_remains, waiter, row_max, next_finisher, retained,
):
    q, row, owned, _, pool = make_queue()
    q._exact_reclaim_deficit = True
    q._release_finished_draft_for_verify = Mock()
    q._target_page_wait = {}
    if waiter:
        q.ready["waiting"] = {"tokens": [1]}
        q._target_page_wait["waiting"] = 1
    row.max_tokens, row.num_output_tokens = 100, 48
    q.s.requests["pin"] = NS(max_tokens=100, num_output_tokens=100 - pin_remains)
    q._safe_kv_claims = lambda: [
        KVClaim("pin", 12, 1, 13, 1), KVClaim("row", len(owned), 1, row_max, 1),
    ]
    pool.get_new_blocks(pool.get_num_free_blocks() - 1)
    assert q.admit_temporary_verify_page(row, 8, {"pin": [1]})
    owned.extend(pool.get_new_blocks(1))
    row.num_computed_tokens, row.num_tokens = now_valid, now_valid + 1
    q.settle_temporary_verify_page(("pin", "row"))
    assert q._kv_progress_request_id == next_finisher
    assert len(owned) == (4 if retained else 3)
    assert q.rpc.called is (not retained)
    assert q._verify_cache_debt.get("row", 0) == (1 if now_valid == 49 and not retained else 0)


def test_physical_verify_can_fold_another_ready_donors_host_debt():
    q, row, _, _, pool = make_queue(other_pages=3)
    q._target_verify_host_escape = q._physical_only_admission = True
    q.leases, q.inflight = {}, {}
    q._target_host = {"donor": {"ticket": 1, "positions": [3], "valid_inputs": 62}}
    q.ready["donor"] = {"tokens": [4, 5], "target_rebuild": 14}
    donor = NS(num_computed_tokens=48, num_tokens=63, status=RequestStatus.RUNNING,
               num_output_placeholders=0, is_finished=lambda: False)
    q.s.requests["donor"] = donor
    pool.get_new_blocks(pool.get_num_free_blocks())
    trim = q.rpc.side_effect

    def acknowledge(operation, payload):
        if operation == "drop_host_kv":
            assert pool.get_num_free_blocks() == 1
            return {"dropped": True}
        assert pool.get_num_free_blocks() == 0
        if "host" in payload:
            return {"declined": True, "serial": payload["serial"]}
        return trim(operation, payload)

    q.rpc.side_effect = acknowledge
    assert q._fund_stalled_verify_from_host(row, 3, {}) is None
    assert q._fund_stalled_verify_from_host(row, 4, {"already_scheduled": 2}) is None
    q.s.max_num_scheduled_tokens = 32
    assert q._fund_stalled_verify_from_host(row, 4, {}) is None
    assert not q.rpc.called

    q.s.max_num_scheduled_tokens = 33
    assert q._fund_stalled_verify_from_host(row, 4, {}) == ("donor", 1, 0, False)
    assert donor.num_computed_tokens == 32 and not q._target_host
    assert q.ready["donor"] == {"tokens": [4, 5], "target_rebuild": 30}
    assert pool.get_num_free_blocks() == 1


def test_physical_verify_batch_preview_matches_actual_free_page():
    q, row, _, _, pool = make_queue()
    q.s.max_model_len = 128
    pool.get_new_blocks(pool.get_num_free_blocks() - 1)
    assert q._durable_verify_batch(["row"], 64) == []

    q._physical_only_admission = True
    assert q._durable_verify_batch(["row"], 64) == ["row"]
    assert pool.get_num_free_blocks() == 1 and not q.rpc.called
    pool.get_new_blocks(1)
    assert q._durable_verify_batch(["row"], 64) == []
    assert not q.rpc.called


@pytest.mark.parametrize("donor, expected", [("peer", "pin"), ("pin", "row")])
def test_physical_verify_handoff_uses_existing_finisher_until_it_donates(donor, expected):
    q, row, owned, _, pool = make_queue()
    q._physical_only_admission = True
    q.window = 1
    q._target_page_wait = {}
    q.s.requests["pin"] = NS(request_id="pin", is_finished=lambda: False)
    q.s.max_model_len = 128
    filler = pool.get_new_blocks(pool.get_num_free_blocks())
    manager = q.s.kv_cache_manager
    manager.get_block_ids = lambda _: ([p.block_id for p in owned],)

    def fund(*args):
        pool.free_blocks(filler[:1])
        return donor, 1, 0, True

    q._fund_stalled_verify_from_host = Mock(side_effect=fund)
    q.reclaim_unwritten_after_verify = Mock(return_value=False)
    manager.allocate_slots = Mock(side_effect=lambda *args, **kwargs: pool.get_new_blocks(1))
    assert q.reserve_target_ready(row, 8, {}, {})
    assert q._kv_progress_request_id == expected


def test_verify_shortens_only_when_a_real_proposal_fits_without_a_new_page():
    q, row, owned, _, pool = make_queue()
    manager = q.s.kv_cache_manager
    manager.get_block_ids = lambda _: ([p.block_id for p in owned],)
    q._physical_only_admission = True
    assert q.target_ready_query_within_pages(row, 8) == 8
    withheld = pool.get_new_blocks(pool.get_num_free_blocks())
    backed = q.target_ready_query_within_pages(row, 8)
    assert backed == 2
    q._target_page_wait = {}
    q.window = 1
    manager.allocate_slots = Mock(return_value=[])
    assert q.reserve_target_ready(row, backed, {}, {}, untrimmed_count=8) == []
    assert q._target_page_short_verify == {"row": 1}
    assert pool.get_num_free_blocks() == 0
    row.num_computed_tokens, row.num_tokens = 47, 48
    assert q.target_ready_query_within_pages(row, 8) == 8
    row.num_computed_tokens, row.num_tokens = 45, 47
    q._verify_cache_debt["row"] = 1
    assert q.target_ready_query_within_pages(row, 8) == 8
    pool.free_blocks(withheld)
    assert not q.rpc.called


def test_draft_proposes_the_target_backed_prefix_during_measured_pressure(monkeypatch):
    q, row, owned, _, pool = make_queue()
    manager = q.s.kv_cache_manager
    manager.get_block_ids = lambda _: ([p.block_id for p in owned],)
    monkeypatch.setattr(PersistentDraftQueue, "resolve_k_cap", lambda *args: (8, "configured"))
    row.num_computed_tokens, row.num_tokens = 41, 42
    assert q.resolve_k_cap(row, None) == (8, "configured")
    q._physical_refill_pressure = True
    assert q.resolve_k_cap(row, None) == (8, "configured")

    withheld = pool.get_new_blocks(pool.get_num_free_blocks())
    assert q.resolve_k_cap(row, None) == (6, "target_page_limit")
    row.num_computed_tokens, row.num_tokens = 47, 48
    assert q.resolve_k_cap(row, None) == (8, "configured")
    row.num_computed_tokens, row.num_tokens = 40, 42
    assert q.resolve_k_cap(row, None) == (8, "configured")
    pool.free_blocks(withheld)



def test_stalled_target_can_take_one_page_from_an_idle_verified_request():
    from vllm.v1.spec_decode.cdb_av_refill_queue import RefillQueue

    q, row, _, _, pool = make_queue(other_pages=3)
    q._target_verify_host_escape = q._physical_only_admission = True
    q._target_host, q.leases, q.inflight = {}, {}, {}
    q.cached_leases = {"donor": [object()]}
    q.commits = {"donor": {"generated": [7]}}
    q.window = 1
    donor = NS(request_id="donor", num_computed_tokens=47, num_tokens=48,
               status=RequestStatus.RUNNING, num_output_placeholders=0,
               is_finished=lambda: False, spec_token_ids=[], has_encoder_inputs=False,
               lora_request=None, prompt_token_ids=list(range(47)), output_token_ids=[99])
    q.s.requests["donor"] = donor
    context = RefillQueue.context(donor)
    q.draft_wait_enabled = True
    q.draft_wait = {"donor": dict(request=donor, context=context, computed=47)}
    pool.get_new_blocks(pool.get_num_free_blocks())
    q.s.max_num_scheduled_tokens = 23
    assert q._fund_stalled_verify_from_host(row, 4, {}) is None
    assert not q.rpc.called

    q.s.max_num_scheduled_tokens = 24
    assert q._fund_stalled_verify_from_host(row, 4, {}) == ("donor", 1, 0, False)
    assert donor.num_computed_tokens == 32 and pool.get_num_free_blocks() == 1
    assert q.has_confirmed_draft_context(donor)
    assert q.target_rebuild_inputs("donor", {}) == 15
    assert set(q.ready) == {"row"}
    q.refresh_draft_wait(enroll=False)
    assert q.draft_wait["donor"] == dict(request=donor, context=context, computed=32)


def test_physical_verify_defers_loan_when_an_offered_peer_is_already_backed():
    q, row, owned, _, pool = make_queue(other_pages=3)
    q._target_verify_host_escape = q._physical_only_admission = True
    q._target_host, q.leases, q.inflight = {}, {}, {}
    q.s.max_model_len = 128
    q.window = 1
    q._target_ready_candidates = {"row", "donor"}
    q.ready["donor"] = {"tokens": [1, 2]}
    q.s.requests["donor"] = NS(request_id="donor", num_computed_tokens=41, num_tokens=42,
                              status=RequestStatus.RUNNING, num_output_placeholders=0,
                              is_finished=lambda: False)
    manager = q.s.kv_cache_manager
    manager.get_block_ids = lambda rid: tuple(
        [p.block_id for p in group] for group in manager.coordinator.get_blocks(rid))
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert len(owned) == 3
    assert q._fund_stalled_verify_from_host(row, 4, {}) is None
    q.rpc.assert_not_called()
    assert pool.get_num_free_blocks() == 0


def test_pressure_orders_verified_ready_rows_by_real_physical_deficit():
    q, row, _, _, pool = make_queue(other_pages=3)
    q.window = 1
    q._target_ready_candidates = {"row", "donor"}
    q.ready["row"]["target_rebuild"] = 20
    q.ready["donor"] = {"tokens": [1, 2]}
    donor = NS(request_id="donor", num_computed_tokens=47, num_tokens=48,
               num_output_placeholders=0)
    q.s.running = [row, donor, NS(request_id="prefill")]
    manager = q.s.kv_cache_manager
    manager.get_block_ids = lambda rid: tuple(
        [p.block_id for p in group] for group in manager.coordinator.get_blocks(rid))
    pool.get_new_blocks(pool.get_num_free_blocks())
    q._prefer_lower_target_deficit()
    assert [req.request_id for req in q.s.running] == ["donor", "row", "prefill"]
    assert pool.get_num_free_blocks() == 0
    q.rpc.assert_not_called()


def test_prefill_with_an_idle_target_row_needs_a_complete_prompt_and_free_draft_pages():
    from vllm.v1.request import RequestStatus

    q, _, _, _, pool = make_queue()
    q._model_domain_pool = pool
    prompt = NS(status=RequestStatus.WAITING, num_computed_tokens=0,
                num_output_tokens=0, has_encoder_inputs=False, lora_request=None,
                num_prompt_tokens=33, max_tokens=128)
    held = pool.get_new_blocks(pool.get_num_free_blocks() - 2)
    assert not q.physical_idle_prefill_fits(prompt, 0, 33)
    pool.free_blocks(held[:1])
    assert q.physical_idle_prefill_fits(prompt, 0, 33)
    assert q.physical_idle_prefill_fits(prompt, 16, 17)
    assert not q.physical_idle_prefill_fits(prompt, 0, 32)
    prompt.status = RequestStatus.PREEMPTED
    assert not q.physical_idle_prefill_fits(prompt, 0, 33)
    assert not q.rpc.called


def test_target_can_retrim_a_folded_idle_donor_for_the_blocked_ready_owner(monkeypatch):
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_persistent import worker_rpc
    from vllm.v1.spec_decode.cdb_av_refill_queue import RefillQueue

    q, row, _, _, pool = make_queue(other_pages=3)
    q._target_verify_host_escape = q._physical_only_admission = True
    q._target_host, q.leases, q.inflight = {}, {}, {}
    q.cached_leases = {"donor": [object()]}
    q.commits = {"donor": {"generated": [7]}}
    q.window = 1
    q._target_ready_candidates = {"row"}
    q._kv_progress_request_id = "row"
    donor = NS(request_id="donor", num_computed_tokens=47, num_tokens=48,
               status=RequestStatus.RUNNING, num_output_placeholders=0,
               is_finished=lambda: False, spec_token_ids=[], has_encoder_inputs=False,
               lora_request=None, prompt_token_ids=list(range(47)), output_token_ids=[99])
    q.s.requests["donor"] = donor
    context = RefillQueue.context(donor)
    q.draft_wait = {"donor": dict(request=donor, context=context, computed=47)}
    q._model_domain_pool = NS(get_num_free_blocks=lambda: 0)
    q.s.running = [row, donor]
    pool.get_new_blocks(pool.get_num_free_blocks())
    cpu_pages, = q.s.kv_cache_manager.coordinator.get_blocks("donor")
    original = [page.block_id for page in cpu_pages]
    runner_donor = NS(block_ids=[list(original)])
    runner = NS(requests={"donor": runner_donor}, input_batch=NS(req_id_to_index={}))
    syncs = []

    def synchronize():
        assert pool.get_num_free_blocks() == 0
        syncs.append(tuple(runner_donor.block_ids[0]))

    def rpc(operation, payload):
        ack = worker_rpc(runner, "p2_" + operation, payload)
        assert worker_rpc(runner, "p2_" + operation, payload) == ack
        return ack

    monkeypatch.setattr("torch.cuda.synchronize", synchronize)
    q.rpc = rpc
    assert q._fund_stalled_verify_from_host(row, 4, {}) == ("donor", 1, 0, False)
    assert pool.get_num_free_blocks() == 1
    assert q._verify_cache_debt == {"donor": 15}
    assert donor.num_computed_tokens == q.draft_wait["donor"]["computed"] == 32
    pool.get_new_blocks(1)

    q._kv_progress_request_id = "pin"
    assert q._fund_stalled_verify_from_host(row, 4, {}) is None
    q._kv_progress_request_id = "row"
    q.s.max_num_scheduled_tokens = 39
    assert q._fund_stalled_verify_from_host(row, 4, {}) is None
    q.s.max_num_scheduled_tokens = 40
    q.draft_wait["donor"]["computed"] = 47
    assert q._fund_stalled_verify_from_host(row, 4, {}) is None
    q.draft_wait["donor"]["computed"] = 32
    assert len(syncs) == 1 and pool.get_num_free_blocks() == 0
    assert q._fund_stalled_verify_from_host(row, 4, {}) == ("donor", 1, 0, False)
    assert pool.get_num_free_blocks() == 1
    assert q._verify_cache_debt == {"donor": 31}
    assert donor.num_computed_tokens == q.draft_wait["donor"]["computed"] == 16
    assert [p.block_id for p in cpu_pages] == runner_donor.block_ids[0] == original[:1]
    assert syncs == [tuple(original), tuple(original[:2])]


def test_backed_idle_prefill_counts_next_draft_supply_not_verifying_residents():
    q, _, _, _, pool = make_queue()
    q._backed_draft_supply = True
    q._model_domain_pool = pool
    q.leases = {'active': [], 'worker-ready': []}
    q._worker_step_ready_ids = {'worker-ready'}
    q.ready = {'verify-a': {}, 'verify-b': {}}
    q.inflight = {'inflight': {}}
    q.draft_wait = {}
    q.s.running = [NS(request_id=rid, max_tokens=40, num_output_tokens=4)
                   for rid in ('active', 'worker-ready', 'verify-a', 'verify-b', 'inflight')]
    assert q.backed_idle_prefill_demand()

    prompt = NS(request_id='head', status=RequestStatus.WAITING, num_computed_tokens=0,
                num_output_tokens=0, num_prompt_tokens=31, max_tokens=40,
                has_encoder_inputs=False, lora_request=None)
    staged = NS(request_id='staged', num_output_tokens=0, num_prompt_tokens=31, max_tokens=40)
    q.s.running.append(staged)
    held = pool.get_new_blocks(pool.get_num_free_blocks() - 3)
    assert q.backed_idle_prefill_demand()
    assert not q.physical_idle_prefill_fits(prompt, 0, 31)
    pool.free_blocks(held[:1])
    assert q.physical_idle_prefill_fits(prompt, 0, 31)

    q.s.running.append(NS(request_id='next-draft', max_tokens=40, num_output_tokens=4))
    q.draft_wait['next-draft'] = {}
    assert q.backed_idle_prefill_demand()
    q._worker_step_ready_ids.clear()
    assert not q.backed_idle_prefill_demand()
    q._worker_step_ready_ids = {'worker-ready'}
    q._physical_refill_pressure = True
    assert not q.backed_idle_prefill_demand()


def test_backed_supply_preview_keeps_a_complete_ready_batch():
    q, _, _, _, _ = make_queue()
    head = NS(status=RequestStatus.WAITING, num_computed_tokens=0, num_output_tokens=0,
              has_encoder_inputs=False, lora_request=None, arrival_time=0., num_prompt_tokens=16)
    q.s.waiting = NS(peek_request=lambda: head)
    q.s.running = []
    q.s.scheduler_config = NS(long_prefill_token_threshold=0)
    q._online_prefill_wait = .02
    q.target_refill_demand_allows = Mock(return_value=False)
    q.backed_idle_prefill_demand = Mock(return_value=True)
    q.physical_idle_prefill_fits = Mock(return_value=True)
    q.target_allocation_fits_kv = Mock(return_value=True)
    q.ready = {str(r): {"tokens": [1, 2]} for r in range(4)}

    assert not q.online_prefill_fits(("0", "1", "2"), set(), 64)
    q.physical_idle_prefill_fits.assert_not_called()
    q.ready.pop("3")
    assert q.online_prefill_fits(("0", "1", "2"), set(), 64)
    assert not q.online_prefill_fits(("0", "1", "2"), set(), 64, replacing_verify=True)


def test_backed_prefill_protects_measured_delivery_across_frozen_tiers():
    q, _, _, _, _ = make_queue()
    q._composition_tpot = .02
    q.s.running = [
        NS(request_id=str(r), num_output_tokens=501, max_tokens=600) for r in range(5)
    ]
    q._draft_deadline = NS(target_cycle_s=.04, target_s=.02,
                           last_delivery={'0': (99.9, 5)}, service={'0': (55, 220, 275)})
    q._simple_stream = {'0': (90., 500)}
    assert not q._backed_prefill_preserves_delivery(100.)
    q._simple_stream['0'] = (89.5, 500)
    assert q._backed_prefill_preserves_delivery(100.)
    q._simple_stream['0'] = (90., 500)
    q._composition_tpot = .02 / 1.5
    assert not q._backed_prefill_preserves_delivery(100.)
    q._composition_tpot = .01
    assert not q._backed_prefill_preserves_delivery(100.)
    q._draft_deadline.service['0'] = (1, 4, 5)
    assert q._backed_prefill_preserves_delivery(100.)


def test_backed_prefill_prices_expected_contention_in_each_physical_pool():
    q, _, _, _, pool = make_queue()
    q.s.running = [
        NS(request_id=rid, num_tokens=64, num_output_tokens=100, max_tokens=106)
        for rid in ('a', 'b')
    ]
    q.s.max_model_len = 256
    q.s.kv_cache_manager.block_pool.get_num_free_blocks = Mock(return_value=5)
    q._draft_deadline = NS(service={'a': (3, 15, 12), 'b': (3, 9, 6)})
    q._safe_kv_claims = lambda: [KVClaim(r, 4, 4, 8, 8) for r in ('a', 'b')]
    head = NS(request_id='head', num_tokens=32, num_output_tokens=0, max_tokens=100)
    assert q._backed_prefill_kv_pressure(head, 5) == (0, 0)
    assert q._backed_prefill_kv_pressure(head, 3) == (0, 2)
    q.s.kv_cache_manager.block_pool.get_num_free_blocks.return_value = 4
    assert q._backed_prefill_kv_pressure(head, 5) == (1, 0)
    q._draft_deadline.service.clear()
    assert q._backed_prefill_kv_pressure(head, 1) == (0, 0)


def test_late_idle_row_starts_only_a_prompt_that_already_needs_two_target_calls():
    q, _, _, _, _ = make_queue()
    q._backed_draft_supply = True
    q.s.running = []
    q.s.max_num_scheduled_tokens = 1024
    q.s.scheduler_config = NS(long_prefill_token_threshold=0)
    free = 77
    q._model_domain_pool = NS(get_num_free_blocks=lambda: free)
    prompt = NS(request_id="head", status=RequestStatus.WAITING, num_computed_tokens=0,
                num_output_tokens=0, has_encoder_inputs=False, lora_request=None,
                num_prompt_tokens=1216, max_tokens=2048)

    assert not q.physical_idle_prefill_fits(prompt, 0, 1000)
    assert q.physical_idle_prefill_fits(prompt, 0, 1000, allow_initial_chunk=True)
    assert not q.physical_idle_prefill_fits(prompt, 0, 218, allow_initial_chunk=True)
    assert not q.physical_idle_prefill_fits(prompt, 16, 984, allow_initial_chunk=True)
    free -= 1
    assert not q.physical_idle_prefill_fits(prompt, 0, 1000, allow_initial_chunk=True)
    free += 1
    prompt.num_prompt_tokens = 1014
    assert not q.physical_idle_prefill_fits(prompt, 0, 1000, allow_initial_chunk=True)
    assert q.physical_idle_prefill_fits(prompt, 0, 1014)
