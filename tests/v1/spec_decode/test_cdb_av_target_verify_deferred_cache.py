from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from vllm.v1.core.block_pool import BlockPool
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


@pytest.mark.parametrize('invalidate', [False, True])
def test_real_scheduler_reuses_current_target_suffix_only_until_reallocated(tmp_path, invalidate):
    from transformers import OPTConfig

    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_fingerprint import token_fingerprint
    from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool

    OPTConfig(max_position_embeddings=128).save_pretrained(tmp_path)
    scheduler = create_scheduler(model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=64,
                                 max_model_len=128, num_blocks=8, skip_tokenizer_init=True)
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    scheduler._cdb_p2 = q
    q.s, q.window, q.target_epoch, q.block_size, q.max_k = scheduler, 1, 0, 16, 8
    q._coordinate_verify_recovery = q._target_verify_deferred_cache = True
    q._exact_reclaim_deficit = q.online_phase_enabled = True
    q._kv_reservation_policy, q._kv_progress_request_id = 'domain_refill', 'pin'
    q._model_domain_pool = DraftDomainBlockPool(16, False, 16)
    q._verify_temporary, q._verify_cache_debt, q._target_page_wait = {}, {}, {}
    q._target_committed_slots, q._released_verify_prefixes = {}, {}
    q.ready, q.cached_leases, q.commits, q.carry, q.contexts, q.leases, q.inflight = (
        {}, {}, {}, {}, {}, {}, {})
    q.draft_wait = {'pin': {}}
    q.rpc = Mock(side_effect=lambda _, payload: dict(
        serial=payload['serial'], request=payload['request'],
        released=payload['pages'][payload['keep']:]))
    for rid, maximum, outputs in [('pin', 16, 8), ('peer', 8, 4), ('borrower', 32, 16)]:
        req, = create_requests(num_requests=1, num_tokens=16, max_tokens=maximum, req_ids=[rid])
        assert manager.allocate_slots(req, 32) is not None
        req.append_output_token_ids([90] * outputs)
        req.num_computed_tokens = req.num_tokens - 1
        req.status = RequestStatus.RUNNING
        scheduler.requests[rid] = req
        scheduler.running.append(req)
        q.cached_leases[rid] = q.draft_pool.get_new_blocks(2)
    row = scheduler.requests['borrower']
    q.ready['borrower'] = {'tokens': list(range(7))}
    assert q.admit_temporary_verify_page(row, 8, {'peer': [90, 91]})
    page_id, = manager.allocate_slots(row, 8, num_lookahead_tokens=0).get_block_ids()[0]
    row.append_output_token_ids([0, 91])
    row.num_computed_tokens = 33
    q.settle_temporary_verify_page(('peer', 'borrower'))
    assert q._verify_cache_debt == {'borrower': 1}
    assert q.rpc.call_args.args[1]['request'] == 'borrower'
    assert pool.get_num_free_blocks() == 1
    if invalidate:
        other, = pool.get_new_blocks(1)
        assert other.block_id == page_id
        pool.free_blocks([other])
        assert page_id not in pool.cdb_released_target_tags
    for rid, offered in (('peer', [91, 90]), ('borrower', list(range(7, 14)))):
        req = scheduler.requests[rid]
        req.spec_token_ids = offered.copy()
        q.ready[rid] = dict(tokens=offered, context_tokens=req.num_tokens,
                            fingerprint=token_fingerprint(list(req.all_token_ids)), window=1, ready_at=1)
    result = scheduler.schedule()
    assert result.scheduled_spec_decode_tokens['peer'] == [91, 90]
    assert not result.preempted_req_ids
    if invalidate:
        assert 'borrower' not in result.scheduled_spec_decode_tokens
        assert q._verify_cache_debt == {'borrower': 1} and pool.get_num_free_blocks() == 1
    else:
        assert result.scheduled_spec_decode_tokens['borrower'] == list(range(7, 14))
        assert result.num_scheduled_tokens['borrower'] == 8
        position = result.scheduled_cached_reqs.req_ids.index('borrower')
        assert result.scheduled_cached_reqs.num_computed_tokens[position] == 33
        assert result.scheduled_cached_reqs.new_block_ids[position] == ([page_id],)
        assert pool.get_num_free_blocks() == 0
        assert q._verify_temporary == {'borrower': 2} and not q._verify_cache_debt


@pytest.mark.parametrize('enabled, extra_owned, admitted', [
    (False, True, False), (True, False, False), (True, True, True),
])
def test_real_scheduler_fills_an_unnominated_ready_row_only_on_owned_pages(
    tmp_path, enabled, extra_owned, admitted,
):
    from transformers import OPTConfig

    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.request import RequestStatus
    from vllm.v1.spec_decode.cdb_av_fingerprint import token_fingerprint
    from vllm.v1.spec_decode.cdb_av_kv_domains import DraftDomainBlockPool

    OPTConfig(max_position_embeddings=128).save_pretrained(tmp_path)
    scheduler = create_scheduler(model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=64,
                                 max_model_len=128, num_blocks=8, skip_tokenizer_init=True)
    manager = scheduler.kv_cache_manager
    q = ReuseDraftQueue.__new__(ReuseDraftQueue)
    scheduler._cdb_p2 = q
    q.s, q.window, q.target_epoch, q.block_size, q.max_k = scheduler, 1, 0, 16, 8
    q._coordinate_verify_recovery = q._target_verify_deferred_cache = True
    q._exact_reclaim_deficit = q.online_phase_enabled = True
    q.target_owned_ready_late_fill = enabled
    q._kv_reservation_policy, q._kv_progress_request_id = 'domain_refill', 'pin'
    q._model_domain_pool = DraftDomainBlockPool(16, False, 16)
    q._verify_temporary, q._verify_cache_debt, q._target_page_wait, q._target_committed_slots = {}, {}, {}, {}
    q.ready, q.cached_leases, q.commits, q.carry, q.contexts, q.leases, q.inflight = {}, {}, {}, {}, {}, {}, {}
    q.draft_wait = {'pin': {}}
    candidate = list(range(7))
    for rid, maximum, outputs, offered in [
        ('pin', 16, 8, []), ('peer', 8, 4, [90, 91]),
        ('backfill', 32, 6 if extra_owned else 16, candidate),
    ]:
        req, = create_requests(num_requests=1, num_tokens=16, max_tokens=maximum, req_ids=[rid])
        assert manager.allocate_slots(req, 32) is not None
        req.append_output_token_ids([90] * outputs)
        req.num_computed_tokens = req.num_tokens - 1
        req.status, req.spec_token_ids = RequestStatus.RUNNING, offered.copy()
        scheduler.requests[rid] = req
        scheduler.running.append(req)
        q.cached_leases[rid] = q.draft_pool.get_new_blocks(2)
        if offered:
            q.ready[rid] = dict(tokens=offered, context_tokens=req.num_tokens,
                                fingerprint=token_fingerprint(list(req.all_token_ids)), window=1, ready_at=1)
    q.select_target_ready = Mock(return_value=('peer',))
    free = manager.block_pool.get_num_free_blocks()
    result = scheduler.schedule()
    expected = {'peer': [90, 91]} | ({'backfill': candidate} if admitted else {})
    assert result.scheduled_spec_decode_tokens == expected and not result.preempted_req_ids
    assert manager.block_pool.get_num_free_blocks() == free
    q.before_target(result)
    assert set(q.inflight) == set(expected)


@pytest.mark.parametrize("available, already_staged, remaining_demand, streaming_rows, expected", [
    (4, False, True, 3, True), (3, False, True, 3, False),
    (4, True, True, 3, False), (4, False, False, 3, False),
    (4, False, True, 4, False),
])
def test_staged_prefill_relaxes_cohort_only_with_funded_first_draft(
    available, already_staged, remaining_demand, streaming_rows, expected,
):
    from vllm.v1.request import RequestStatus

    q, _, _, _, pool = make_queue()
    q._kv_reservation_policy = "domain_refill"
    q._exact_reclaim_deficit = q._combined_prefill_reclaim = q._post_forward_reclaim = True
    q._funded_first_draft_prefill = True
    q._staged_first_draft_id = "waiting_for_worker" if already_staged else None
    q._first_target_commit = {}
    q._model_domain_pool = NS(get_num_free_blocks=lambda: available)
    q.s.max_model_len = 128
    q.s.running = [NS(num_output_tokens=1, is_finished=lambda: False) for _ in range(streaming_rows)]
    q.leases, q.carry, q.draft_wait = {}, {}, {}
    q.target_refill_demand_allows = Mock(return_value=remaining_demand)
    q._fund_prefill_after_target_commit = Mock(return_value=False)
    q._safe_kv_claims = lambda head: [KVClaim("pin", 1, 1, 2, 2), KVClaim("head", 0, 0, 5, 5)]
    head = NS(request_id="head", status=RequestStatus.WAITING, num_computed_tokens=0,
              num_output_tokens=0, has_encoder_inputs=False, lora_request=None, num_prompt_tokens=32)
    free_before = pool.get_num_free_blocks()
    assert q.fund_target_prefill(head, 32, {}) is expected
    assert not q.rpc.called and pool.get_num_free_blocks() == free_before
    if expected:
        assert q._staged_first_draft_quote == ("head", 32)
        q._fund_prefill_after_target_commit.assert_not_called()
    else:
        assert not hasattr(q, "_staged_first_draft_quote")
        q._fund_prefill_after_target_commit.assert_called_once()
