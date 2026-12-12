from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftQueue
from vllm.v1.spec_decode.cdb_av_persistent import detach_finished_prompt_page


def prompt(**overrides):
    fields = dict(request_id='request', prompt_token_ids=list(range(35)), prompt_embeds=None,
                  has_encoder_inputs=False, lora_request=None, skip_reading_prefix_cache=False,
                  cache_salt=None, sampling_params=NS(prompt_logprobs=None),
                  num_prompt_tokens=35, num_computed_tokens=35, num_output_tokens=1, num_output_placeholders=0)
    return NS(**(fields | overrides))


class Manager:
    def __init__(self):
        self.block_pool = BlockPool(8, False, 16)
        self.owned = {}

    def get_blocks(self, request_id):
        return NS(blocks=(self.owned.get(request_id, []),))

    def allocate_slots(self, request, num_new_tokens, *, num_new_computed_tokens):
        assert num_new_tokens + num_new_computed_tokens == 35
        self.owned[request.request_id] = self.block_pool.get_new_blocks(3)
        return self.get_blocks(request.request_id)


def setup():
    queue = ReuseDraftQueue.__new__(ReuseDraftQueue)
    queue.block_size = 16
    manager = Manager()
    queue.s = NS(kv_cache_manager=manager)
    queue._exclusive_target_prompt_pages = {}
    queue._prompt_page_serial = 0
    return queue, manager


@pytest.mark.parametrize('overwrite', [False, True])
def test_released_prompt_page_is_reused_only_while_untouched(overwrite):
    queue, manager = setup()
    donor = prompt(request_id='done')
    page, = manager.block_pool.get_new_blocks(1)
    manager.owned[donor.request_id] = [page]
    queue.rpc = Mock(return_value=dict(serial=1, request='done', pages=[page.block_id]))
    offer = queue.detach_finished_target_prompt_page(donor)
    assert offer == (tuple(range(16)), (page,))
    manager.block_pool.free_blocks(manager.owned.pop(donor.request_id))
    queue.remember_released_target_prompt_page(offer)
    if overwrite:
        pool = manager.block_pool
        blocks = pool.get_new_blocks(pool.get_num_free_blocks())
        pool.free_blocks(blocks)
    blocks, count = queue.allocate_target_prefill_from_prompt_page(prompt(), 35)
    if overwrite:
        assert blocks is None and not count
    else:
        assert count == 16 and blocks.blocks[0][0] is page and page.ref_cnt == 1


@pytest.mark.parametrize('change', [
    dict(cache_salt='private'), dict(skip_reading_prefix_cache=True),
    dict(sampling_params=NS(prompt_logprobs=2)), dict(lora_request=object()),
    dict(prompt_token_ids=list(range(16))),
])
def test_prompt_page_respects_request_context_and_cache_isolation(change):
    queue, _ = setup()
    assert queue._exclusive_prompt_page_key(prompt(**change)) is None


def test_worker_detaches_only_the_finished_verified_prompt_mapping(monkeypatch):
    sync = Mock()
    monkeypatch.setattr(torch.cuda, 'synchronize', sync)
    state = NS(prompt_token_ids=list(range(35)), block_ids=([7, 8, 9],))
    table = NS(use_hybrid_blocks=False, num_blocks_per_row=[3],
               block_table=NS(np=torch.tensor([[7, 8, 9]]).numpy()), commit_block_table=Mock())
    batch = NS(req_id_to_index={'done': 0}, block_table=NS(block_tables=[table]), num_reqs=1)
    worker = NS(requests={'done': state}, input_batch=batch)
    payload = dict(serial=1, request='done', pages=[7], tokens=tuple(range(16)), page_size=16)
    wrong = payload | {'tokens': tuple(range(1, 17))}
    assert detach_finished_prompt_page(worker, wrong) == dict(declined=True, serial=1)
    assert state.block_ids[0] == [7, 8, 9]
    ack = detach_finished_prompt_page(worker, payload)
    assert ack == dict(serial=1, request='done', pages=[7])
    assert state.block_ids[0] == table.block_table.np[0].tolist() == [0, 8, 9]
    assert detach_finished_prompt_page(worker, payload) == ack
    assert sync.call_count == 2
    table.commit_block_table.assert_called_once_with(1)


@pytest.mark.parametrize('through_scheduler', [False, True])
def test_real_allocator_counts_cached_page_as_an_exclusive_prefill_slot(tmp_path, through_scheduler):
    from transformers import OPTConfig

    from tests.v1.core.utils import create_requests, create_scheduler

    OPTConfig(max_position_embeddings=128).save_pretrained(tmp_path)
    scheduler = create_scheduler(model=str(tmp_path), max_num_seqs=4, max_num_batched_tokens=64,
                                 max_model_len=128, num_blocks=8, skip_tokenizer_init=True)
    queue, _ = setup()
    queue.s = scheduler
    manager = scheduler.kv_cache_manager
    donor, receiver = create_requests(num_requests=2, num_tokens=35, max_tokens=8, same_prompt=True, req_ids=['done', 'new'])
    assert donor.prompt_token_ids == receiver.prompt_token_ids
    assert manager.allocate_slots(donor, 35) is not None
    page = manager.get_blocks('done').blocks[0][0]
    manager.free(donor)
    queue.remember_released_target_prompt_page((queue._exclusive_prompt_page_key(receiver), (page,)))
    if through_scheduler:
        queue.leases, queue.ready = {}, {}
        queue.begin_target_schedule = Mock()
        queue.exclusive_target_prompt_pages = True
        scheduler._cdb_p2 = queue
        scheduler.add_request(receiver)
        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {'new': 19} and not output.preempted_req_ids
        new, = output.scheduled_new_reqs
        assert new.num_computed_tokens == 16
    else:
        blocks, count = queue.allocate_target_prefill_from_prompt_page(receiver, 35)
        assert blocks is not None and count == 16
    assert manager.get_blocks('new').blocks[0][0] is page
    assert len(manager.get_blocks('new').blocks[0]) == 3
    assert page.ref_cnt == 1 and manager.block_pool.get_num_free_blocks() == 4


@pytest.mark.parametrize('invalidate_tail, replace_tail, expected_pages', [
    (False, False, 2), (True, False, 1), (False, True, 1),
])
def test_exclusive_prompt_reuses_only_the_contiguous_matching_prefix(
    invalidate_tail, replace_tail, expected_pages,
):
    queue, manager = setup()
    queue._multipage_target_prompt_reuse = True
    donor = prompt(request_id='done')
    blocks = manager.block_pool.get_new_blocks(3)
    manager.owned['done'] = blocks
    queue.rpc = Mock(return_value=dict(serial=1, request='done',
                                       pages=[block.block_id for block in blocks[:2]]))
    offer = queue.detach_finished_target_prompt_page(donor)
    assert offer == (tuple(range(32)), tuple(blocks[:2]))
    manager.block_pool.free_blocks(manager.owned.pop('done'))
    queue.remember_released_target_prompt_page(offer)
    if invalidate_tail:
        pool = manager.block_pool
        pool.cdb_preferred_target_block = blocks[1]
        reassigned, = pool.get_new_blocks(1)
        pool.free_blocks([reassigned])
    receiver = prompt()
    if replace_tail:
        receiver.prompt_token_ids[20] = 90
    new, skipped = queue.allocate_target_prefill_from_prompt_page(receiver, 35)
    assert skipped == 16 * expected_pages
    assert new.blocks[0][:expected_pages] == blocks[:expected_pages]
    assert all(block.ref_cnt == 1 for block in new.blocks[0])
