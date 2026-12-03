# SPDX-License-Identifier: Apache-2.0

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.request import RequestStatus


class Admission:
    safe_kv_enabled = progress_kv_enabled = True

    def __init__(self):
        self.frozen = set()
        self.preempt_protected = set()
        self.ready = {}
        self.allowed = {"second", "third", "outside"}
        self.checked = []
        self.demand = True

    def begin_target_schedule(self, token_budget):
        pass

    def can_schedule_verify(self, *args):
        return True

    def target_refill_demand_allows(self):
        return self.demand

    def target_allocation_fits_kv(self, request, work, **kwargs):
        self.checked.append(request.request_id)
        return request.request_id in self.allowed

    def update_target_selection(self, *args):
        pass


@pytest.fixture
def pending(tmp_path, monkeypatch):
    monkeypatch.setenv("CDB_AV_PREFILL_CHOICE", "1")
    OPTConfig(max_position_embeddings=4096).save_pretrained(tmp_path)
    scheduler = create_scheduler(model=str(tmp_path), max_num_seqs=4,
                                 max_num_batched_tokens=64, max_model_len=512,
                                 skip_tokenizer_init=True)
    rows = create_requests(num_requests=5, num_tokens=8, max_tokens=16,
                           req_ids=["head", "second", "third", "fourth", "outside"])
    for row in rows:
        scheduler.add_request(row)
    gate = Admission()
    scheduler._cdb_p2 = gate
    return scheduler, gate, rows


def test_one_successful_bypass_keeps_head_first_and_blocks_further_overtakes(pending):
    scheduler, gate, rows = pending
    first = scheduler.schedule()
    assert list(first.num_scheduled_tokens) == ["second"]
    assert list(scheduler.waiting) == [rows[0], *rows[2:]]
    assert scheduler._cdb_prefill_bypassed == {"head"}
    assert gate.checked == ["head", "second", "head"]

    gate.frozen = {"second"}
    gate.checked.clear()
    assert not scheduler.schedule().num_scheduled_tokens
    assert gate.checked == ["head"]

    gate.allowed.add("head")
    assert scheduler.schedule().scheduled_new_reqs[0].req_id == "head"
    assert "head" not in scheduler._cdb_prefill_bypassed


@pytest.mark.parametrize("case", ["no_demand", "out_of_range", "disabled", "prefix_cache"])
def test_choice_respects_scope_and_scan_budget(pending, case):
    scheduler, gate, rows = pending
    if case == "no_demand":
        gate.demand = False
    elif case == "out_of_range":
        gate.allowed = {"outside"}
    elif case == "disabled":
        scheduler._cdb_prefill_choice = False
    else:
        scheduler.cache_config.enable_prefix_caching = True
    assert not scheduler.schedule().num_scheduled_tokens
    assert list(scheduler.waiting) == rows
    assert gate.checked == {"no_demand": [], "out_of_range": [r.request_id for r in rows[:4]],
                            "disabled": ["head"], "prefix_cache": ["head"]}[case]


def test_failed_allocation_does_not_reorder_or_charge_fairness(pending, monkeypatch):
    scheduler, gate, rows = pending
    attempted = []

    def fail(request, *args, **kwargs):
        attempted.append(request.request_id)
        return None

    monkeypatch.setattr(scheduler.kv_cache_manager, "allocate_slots", fail)
    assert not scheduler.schedule().num_scheduled_tokens
    assert attempted == ["second"]
    assert list(scheduler.waiting) == rows
    assert all(row.status == RequestStatus.WAITING for row in rows)
    assert not scheduler._cdb_prefill_bypassed
