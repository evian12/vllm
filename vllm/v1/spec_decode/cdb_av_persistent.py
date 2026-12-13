# SPDX-License-Identifier: Apache-2.0
"""P2: exclusive Draft pages, persistent members and real Target boundaries.

The scheduler owns KVCacheBlock objects. The worker owns only Draft contents;
release is legal only after the worker acknowledges dropping a member. Target
never sees these pages or unverified tokens as part of the official prefix.
"""
import os
import time
import torch

from vllm.v1.spec_decode.cdb_av_refill import RefillSession, emit
from vllm.v1.spec_decode.cdb_av_fingerprint import token_fingerprint
from vllm.v1.spec_decode.cdb_av_refill_queue import RefillQueue
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.request import RequestStatus


def snapshot(m):
    state = {k: m[k] for k in ('req_id', 'context_tokens', 'fingerprint', 'cap',
        'progress', 'next_token', 'next_position', 'blocks', 'tokens', 'origin_window')}
    if 'prefill_cursor' in m:
        state['prefill_cursor'] = m['prefill_cursor']
    return state


class PersistentDraftSession(RefillSession):
    supports_carry = True

    def __init__(self, proposer):
        super().__init__(proposer, {})
        self.initialized = True
        self.capacity = proposer.vllm_config.scheduler_config.max_num_seqs
        self.suspended = {}
        self.target_epoch = 0
        self.kv_snapshots = {}

    def active_member_ids(self):
        return list(self.active) + [entry[4] for entry in getattr(self, 'pending_prefill', ())]

    def open_window(self, payload, requests):
        if self.window is not None and payload['window'] <= self.window:
            raise RuntimeError('P2 window must advance')
        if payload.get("capacity") != self.capacity:
            raise RuntimeError(
                "P2 CPU/Worker running-capacity mismatch: "
                f"CPU={payload.get('capacity')}, Worker={self.capacity}"
            )
        from vllm.v1.spec_decode.cdb_av_config import validate_server_k_cap
        self.max_k = validate_server_k_cap(
            payload.get("max_k"), payload.get("max_k")
        )
        proposer_max_k = getattr(self.p, "num_speculative_tokens", None)
        if proposer_max_k is not None and proposer_max_k != self.max_k:
            raise RuntimeError(
                "P2 CPU/Worker maximum K mismatch: "
                f"CPU={self.max_k}, Draft proposer={proposer_max_k}"
            )
        if (
            set(self.members) != set(self.suspended)
            or set(self.active_member_ids()) != set(self.suspended)
        ):
            raise RuntimeError("P2 Worker Carry/Active membership mismatch")
        self.window, self.horizon = payload['window'], payload['H']
        if self.horizon is not None and not 1 <= self.horizon <= 64:
            raise ValueError('P2 H must be in [1,64]')
        self.steps_completed = 0
        for rid, old in self.suspended.items():
            m = self.members[rid]
            state = requests[rid]
            prefix = list(state.prompt_token_ids) + list(state.output_token_ids)
            if snapshot(m) != old or token_fingerprint(prefix) != m['fingerprint']:
                raise RuntimeError('P2 Carry state/context changed across Target')
            emit('carry_resume', window=self.window, target_epoch=payload['target_epoch'],
                 previous_target_epoch=self.target_epoch, **snapshot(m))
        if self.kv_snapshots:
            for rid, saved in self.kv_snapshots.items():
                current = self.kv_bytes(self.members[rid])
                if len(saved) != len(current):
                    raise RuntimeError('P2 Carry Draft KV layer count changed across Target')
                if any(not torch.equal(a, b) for a,b in zip(saved,current)):
                    raise RuntimeError('P2 Carry Draft KV bytes changed across Target')
                emit('carry_kv_unchanged', window=self.window, req_id=rid,
                     target_epoch=payload['target_epoch'], previous_target_epoch=self.target_epoch,
                     checked_bytes=sum(t.numel() for t in saved), layers=len(saved))
        self.kv_snapshots = {}
        self.suspended = {}
        self.target_epoch = payload['target_epoch']
        emit('p2_window_begin', window=self.window, H=self.horizon,
             active=list(self.active), target_epoch=self.target_epoch)
        return {
            'opened': True,
            'window': self.window,
            'horizon': self.horizon,
            'capacity': self.capacity,
            'max_k': self.max_k,
        }

    def validate_plan_caps(self, plans):
        from vllm.v1.spec_decode.cdb_av_config import validate_server_k_cap

        for plan in plans:
            validate_server_k_cap(plan.get("cap"), self.max_k)

    def prepare(self, plans, requests):
        self.validate_plan_caps(plans)
        occupied = len(self.active) + len(
            getattr(self, 'pending_prefill', ())
        )
        if occupied + len(plans) > self.capacity:
            raise RuntimeError('P2 active capacity exceeded')
        for plan in plans:
            rid, prefix = plan['req_id'], plan['prefix']
            state = requests[rid]
            actual = list(state.prompt_token_ids) + list(state.output_token_ids)
            if (rid in self.members or not state.output_token_ids or actual != prefix
                    or token_fingerprint(prefix) != plan['fingerprint']):
                raise RuntimeError('P2 requires a matching Target-confirmed context')
            blocks = plan['blocks']
            used = {b for m in self.members.values() for b in m['blocks']}
            if (used.intersection(blocks) or len(set(blocks)) != len(blocks)
                    or any(b <= 0 for b in blocks)):
                raise RuntimeError('Cross-request KV lease collision')
            if len(blocks)*self.block_size < len(prefix)+plan['cap']:
                raise RuntimeError('P2 insufficient leased KV capacity')
            # A once-per-context prefill into exclusively owned Draft pages.
            # It is never repeated for a Carry resume, even after Target ran.
            count = len(prefix)-1
            if count:
                positions = list(range(count))
                slots = [blocks[x//self.block_size]*self.block_size+x%self.block_size for x in positions]
                cad = self._metadata([blocks], [count], [count], slots)
                self._forward(torch.tensor(prefix[:-1], dtype=torch.int32, device=self.p.device),
                    torch.tensor(positions, dtype=torch.int64, device=self.p.device),
                    cad, None, [rid], 'p2_prepare')
            self.members[rid] = dict(req_id=rid, source='target_first',
                context_tokens=len(prefix), fingerprint=plan['fingerprint'],
                cap=plan['cap'], progress=0, tokens=[], blocks=blocks,
                k_source=plan.get('k_source', 'configured'),
                next_position=count, next_token=prefix[-1], ready=False, ready_at=None,
                origin_window=self.window)
            self.active.append(rid)
            emit('p2_prepared', window=self.window, req_id=rid,
                 context_tokens=len(prefix), fingerprint=plan['fingerprint'],
                 blocks=blocks, kv_valid_upto=count, cap=plan['cap'])
        return {'prepared': [p['req_id'] for p in plans]}

    def step(self):
        """Advance exactly one Draft-window step, including Ready-only idle ticks."""
        if self.window is None or self.done:
            raise RuntimeError("P2 Draft step outside a configured window")
        if self.horizon is not None and self.steps_completed >= self.horizon:
            raise RuntimeError(
                f"P2 Draft window already reached H={self.horizon}"
            )

        pending_prefill = getattr(self, "pending_prefill", ())
        if not self.active and not pending_prefill:
            unfinished = [
                rid for rid, member in self.members.items()
                if not member["ready"]
            ]
            if unfinished:
                raise RuntimeError(
                    "P2 unfinished members are missing from the Active batch: "
                    f"{unfinished}"
                )

            self.steps_completed += 1
            ready_ids = [
                rid for rid, member in self.members.items()
                if member["ready"]
            ]
            emit(
                "p2_idle_step",
                window=self.window,
                step=self.steps_completed,
                ready=ready_ids,
                reason="ready_barrier",
            )
            return {
                "pending": True,
                "done": False,
                "window": self.window,
                "steps_completed": self.steps_completed,
                "active_req_ids": [],
                "newly_completed_req_ids": [],
                "ready_req_ids": ready_ids,
                "progress": {
                    rid: member["progress"]
                    for rid, member in self.members.items()
                },
                "slots": self.capacity,
                "remaining_steps": (self.horizon - self.steps_completed
                                    if self.horizon is not None else None),
            }

        status = super().step()
        if status["steps_completed"] != self.steps_completed:
            raise RuntimeError("P2 Worker step counter diverged")
        return status

    def kv_bytes(self, m):
        # Validation only: compare exact bytes, including NaN payload bits in
        # unused slots. Production Carry correctness relies on exclusive leases.
        layers = self.p.vllm_config.compilation_config.static_forward_context
        ids = torch.tensor(m['blocks'], device=self.p.device, dtype=torch.long)
        result = []
        for name in self.p.attn_layer_names:
            kv = layers[name].kv_cache[0]
            if kv.ndim != 5 or kv.shape[0] != 2:
                raise ValueError('Carry byte audit currently requires FLASH_ATTN KV layout')
            result.append(kv.index_select(1, ids).contiguous().view(torch.uint8).clone())
        return result

    def boundary(self, *, online_window=None, online_step=None):
        if not self.initialized or self.done:
            raise RuntimeError("P2 Worker boundary requires an active Draft window")
        if self.horizon is None:
            if (online_window != self.window or type(online_step) is not int
                    or not 0 < online_step == self.steps_completed):
                raise RuntimeError("P2 Worker online phase boundary length mismatch")
        elif (online_window is not None or online_step is not None
              or self.steps_completed != self.horizon):
            raise RuntimeError(
                f"P2 Worker boundary requires exactly H={self.horizon} steps "
                f"(completed {self.steps_completed})"
            )
        # Synchronize before mutating live Member ownership.
        torch.cuda.synchronize(self.p.device)

        now = time.monotonic()
        records = []
        ready_ids = set()

        for rid, m in self.members.items():
            if m['ready']:
                ready_ids.add(rid)
                records.append(dict(
                    req_id=rid,
                    tokens=list(m['tokens']),
                    context_tokens=m['context_tokens'],
                    fingerprint=m['fingerprint'],
                    window=self.window,
                    origin_window=m['origin_window'],
                    ready_at=m['ready_at'],
                    ready_wait=now-m['ready_at'],
                ))

        # Stage snapshots before changing the live dictionaries.
        next_members = {
            rid: m for rid, m in self.members.items()
            if rid not in ready_ids
        }

        next_suspended = {
            rid: snapshot(m)
            for rid, m in next_members.items()
        }
        if set(self.active_member_ids()) != set(next_members):
            raise RuntimeError("P2 Worker Active/Carry boundary mismatch")

        next_kv_snapshots = self.kv_snapshots
        if os.getenv('CDB_AV_CARRY_VALIDATE', '0') == '1':
            next_kv_snapshots = {
                rid: self.kv_bytes(m)
                for rid, m in next_members.items()
            }

        # Commit only after synchronization and snapshot creation succeed.
        self.members = next_members
        self.suspended = next_suspended
        self.kv_snapshots = next_kv_snapshots

        for m in self.suspended.values():
            emit(
                'carry_suspend',
                window=self.window,
                target_epoch=self.target_epoch,
                **m,
            )

        emit(
            'draft_partial',
            window=self.window,
            steps=self.steps_completed,
            ready=[r['req_id'] for r in records],
            carry=self.active_member_ids(),
        )

        result = {'records': records, 'carry': self.suspended}
        if online_step is not None:
            result.update(online_window=self.window, online_step=online_step)
        return result

    def drop(self, ids):
        # Do not discard ownership records before synchronization succeeds.
        torch.cuda.synchronize(self.p.device)

        ids_set = set(ids)
        for rid in ids_set:
            self.members.pop(rid, None)
            self.suspended.pop(rid, None)
            self.kv_snapshots.pop(rid, None)
            if hasattr(self, "cached"):
                self.cached.pop(rid, None)

        if hasattr(self, "pending_prefill"):
            self.pending_prefill = [
                entry for entry in self.pending_prefill if entry[4] not in ids_set
            ]
        if hasattr(self, "ready_records"):
            self.ready_records = [
                record for record in self.ready_records
                if record.get("req_id") not in ids_set
            ]
        self.active = [rid for rid in self.active if rid not in ids_set]
        return {"dropped": ids}

    def reset(self):
        """Synchronously discard all persistent Draft state."""
        ids = set(self.members)
        ids.update(self.suspended)
        ids.update(self.kv_snapshots)
        ids.update(self.active)
        ids.update(getattr(self, 'cached', {}).keys())
        ids = sorted(ids)

        # Synchronize CUDA before discarding Worker ownership.
        ack = self.drop(ids)
        if ack['dropped'] != ids:
            raise RuntimeError('P2 Worker reset acknowledgement mismatch')

        self.pending_prefill.clear()
        self.ready_records.clear()
        if hasattr(self, 'history'):
            self.history.clear()

        self.steps_completed = 0
        self.done = False

        emit('p2_worker_reset', dropped=ids, window=self.window,
             target_epoch=self.target_epoch)

        return {
            'reset': True,
            'dropped': ids,
            'window': self.window,
            'target_epoch': self.target_epoch,
        }


def trim_target_suffix_for_prefill(runner, payload):
    """Synchronously detach an Target suffix from cached Worker mappings."""
    import torch
    rid, operation = payload["request"], payload["serial"]
    expected = payload["pages"]
    keep = payload["keep"]
    host = payload.get("host")
    minimum = 0 if host is not None and payload.get("verify_escape") is True else 1
    if type(keep) is not int or not minimum <= keep < len(expected):
        raise RuntimeError("Invalid Target Prefill suffix")
    ack = {"serial": operation, "request": rid, "released": expected[keep:]}
    if host is not None:
        from vllm.v1.spec_decode.cdb_av_host_kv import host_trim_metadata, merge_target_host_trim

        block_size = runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
        saved = host_trim_metadata(host, block_size, keep, len(expected))
        previous = host.get("previous")
        ack["host"] = merge_target_host_trim(saved, previous, block_size)
    last = getattr(runner, "_cdb_last_prefill_trim", None)
    if last == (payload, ack):
        return ack
    state = runner.requests.get(rid)
    if state is None or len(state.block_ids) != 1 or list(state.block_ids[0]) != expected:
        return {"declined": True, "serial": operation}
    index = runner.input_batch.req_id_to_index.get(rid)
    if index is not None:
        table, = runner.input_batch.block_table.block_tables
        if (table.use_hybrid_blocks or table.num_blocks_per_row[index] != len(expected)
                or table.block_table.np[index, :len(expected)].tolist() != expected):
            return {"declined": True, "serial": operation}
    if host is not None:
        from vllm.v1.spec_decode.cdb_av_host_kv import host_page_store

        store = host_page_store(runner)
        if store is None or not store.save(
                "Target", rid, saved["ticket"], expected[keep:keep + len(saved["positions"])],
                keep, host["deficit"], previous_positions=None if previous is None else previous["positions"]):
            return {"declined": True, "serial": operation}
    torch.cuda.synchronize()
    if index is not None:
        table.add_row(expected[:keep], index)
        table.block_table.np[index, keep:len(expected)] = 0
        table.commit_block_table(runner.input_batch.num_reqs)
        torch.cuda.synchronize()
    del state.block_ids[0][keep:]
    runner._cdb_last_prefill_trim = (payload, ack)
    return ack


def worker_rpc(runner, operation, payload):
    if operation == 'p2_trim_target_suffix_for_prefill':
        return trim_target_suffix_for_prefill(runner, payload)
    if operation == 'p2_restore_host_kv':
        store = getattr(runner, "_cdb_host_page_store", None)
        domain, request, ticket = (payload[key] for key in ("domain", "request", "ticket"))
        positions, destination = (payload[key] for key in ("positions", "destination"))
        if store is None or not positions:
            return {"restored": False}
        attach = payload.get("attach", False)
        ack = dict(restored=True, domain=domain, request=request, ticket=ticket,
                   positions=positions, destination=destination)
        if attach:
            if domain != "Draft":
                return {"restored": False}
            ack["valid_inputs"] = payload["valid_inputs"]
        if domain == "Target":
            owner = runner.requests.get(request)
            if owner is None or len(owner.block_ids[0]) != positions[0]:
                return {"restored": False}
            occupied = {page for state in runner.requests.values() for page in state.block_ids[0]}
        elif domain == "Draft":
            session = getattr(runner, "_cdb_persistent_session", None)
            owner = None if session is None else session.cached.get(request)
            if not attach and owner is None and session is not None:
                owner = session.members.get(request)
            if owner is None or request in session.active or request in session.suspended:
                return {"restored": False}
            if attach:
                if owner.get("host_restore_ack") == ack:
                    if owner["blocks"][positions[0]:] != destination:
                        raise RuntimeError("Restored Draft host pages changed after ACK")
                    return ack
                host = owner.get("ready_trim", {}).get("host")
                if host != dict(ticket=ticket, positions=positions, valid_inputs=payload["valid_inputs"]):
                    return {"restored": False}
            if len(owner["blocks"]) != positions[0]:
                return {"restored": False}
            occupied = {
                page for group in (session.cached, session.members, session.suspended)
                for state in group.values() for page in state["blocks"]
            }
        else:
            return {"restored": False}
        if not store.restore(domain, request, ticket, positions, destination, occupied):
            return {"restored": False}
        if attach:
            owner["blocks"] = owner["blocks"] + destination
            owner["kv_valid_upto"] = payload["valid_inputs"]
            owner["host_restore_ack"] = ack
        return ack
    if operation == 'p2_drop_host_kv':
        store = getattr(runner, "_cdb_host_page_store", None)
        if store is not None:
            store.drop(payload["domain"], payload["request"], payload["ticket"])
        return {"dropped": True}
    if operation == 'p2_kv_domains':
        from vllm.v1.spec_decode.cdb_av_kv_domains import worker_domain_layout
        return worker_domain_layout(runner)
    session = getattr(runner, '_cdb_persistent_session', None)
    if session is None:
        cls = PersistentDraftSession
        if os.getenv('CDB_AV_KV_REUSE', '0') == '1':
            from vllm.v1.spec_decode.cdb_av_kv_reuse import ReuseDraftSession
            cls = ReuseDraftSession
        session = runner._cdb_persistent_session = cls(runner.drafter)
    if operation == 'p2_open':
        return session.open_window(payload, runner.requests)
    if operation == 'p2_prepare':
        return session.prepare(payload['plans'], runner.requests)
    if operation == 'p2_step':
        if (page_plan := payload.get('draft_page_plan')) is not None:
            return session.step(draft_page_plan=page_plan,
                                draft_extension=payload.get('draft_extension'))
        if (extension := payload.get('draft_extension')) is not None:
            return session.step(draft_extension=extension)
        return session.step()
    if operation == 'p2_boundary':
        if 'online_step' in payload:
            return session.boundary(online_window=payload['online_window'],
                                    online_step=payload['online_step'])
        return session.boundary()
    if operation == 'p2_replay':
        return session.replay(payload['mapping'])
    if operation == 'p2_trim_ready_pages':
        if 'host' in payload or 'prior_host' in payload:
            from vllm.v1.spec_decode.cdb_av_host_kv import host_page_store

            store = host_page_store(runner)
            if store is None:
                return {"declined": True, "request": payload["request"]}
            return session.trim_ready_pages(**payload, host_store=store)
        return session.trim_ready_pages(**payload)
    if operation == 'p2_drop':
        return session.drop(payload['ids'])
    if operation == 'p2_reset':
        return session.reset()
    raise ValueError(operation)


class PersistentDraftQueue:
    """CPU owner of exclusive pages and official-context version snapshots."""
    def __init__(self, engine):
        self.engine, self.s = engine, engine.scheduler
        # Reuse the existing allocator compatibility checks; not its fresh queue.
        checked = RefillQueue(self.s)
        self.block_size = checked.block_size
        self.leases, self.contexts, self.carry = {}, {}, {}
        self.ready, self.inflight = {}, {}
        from vllm.v1.spec_decode.cdb_av_config import is_enabled
        self.draft_wait_enabled = is_enabled("CDB_AV_DRAFT_WAIT")
        self.ready_coalesce_enabled = is_enabled("CDB_AV_READY_COALESCE")
        if self.ready_coalesce_enabled and not self.draft_wait_enabled:
            raise ValueError("Ready coalescing requires explicit Draft wait")
        self.draft_wait = {}  # FIFO; formal context only, no Draft KV allocation.
        self._draft_wait_fallbacks = {}
        self.window = self.target_epoch = 0
        from vllm.v1.spec_decode.cdb_av_config import get_window_h
        self.online_phase_enabled = os.getenv("CDB_AV_ONLINE_PHASE", "0") == "1"
        self.horizon = None if self.online_phase_enabled else get_window_h()
        if self.online_phase_enabled:
            from vllm.v1.spec_decode.cdb_av_online_phase import online_wait_seconds

            if (os.getenv("CDB_AV_KV_REUSE", "0") != "1"
                    or getattr(engine, "async_scheduling", False)
                    or getattr(engine, "batch_queue_size", 1) != 1):
                raise ValueError("Online CDB phases require synchronous mixed Draft prefill")
            self._online_ready_wait = online_wait_seconds("CDB_AV_ONLINE_READY_WAIT_MS", 50)
            self._online_prefill_wait = online_wait_seconds("CDB_AV_ONLINE_PREFILL_WAIT_MS", 100)
            self._online_last_target = -float("inf")
            self._online_target_verify_rows = 0
            self._online_ready_since = {}
        self.max_k = self.s.num_spec_tokens
        if type(self.max_k) is not int or self.max_k < 1:
            raise ValueError(
                "CDB-AV persistent mode requires num_speculative_tokens >= 1"
            )
        self.acceptance_replay = None
        self.request_average = None
        k_policy = os.getenv("CDB_AV_K_POLICY", "manual").strip().lower()
        if k_policy == "request_avg_acceptance":
            from vllm.v1.spec_decode.cdb_av_request_average import RequestAverageK
            path = os.getenv("CDB_AV_REQUEST_AVG_FILE")
            if not path:
                raise ValueError("CDB_AV_REQUEST_AVG_FILE is required")
            self.request_average = RequestAverageK.from_jsonl(path, self.max_k)
        if k_policy == "replay_acceptance":
            from vllm.v1.spec_decode.cdb_av_acceptance import AcceptanceReplay
            path = os.getenv("CDB_AV_ACCEPT_REPLAY_FILE")
            if not path:
                raise ValueError(
                    "CDB_AV_ACCEPT_REPLAY_FILE is required for replay_acceptance"
                )
            self.acceptance_replay = AcceptanceReplay.from_jsonl(path, self.max_k)
        emit(
            "p2_runtime_config",
            H=self.horizon,
            max_k=self.max_k,
            k_policy=os.getenv("CDB_AV_K_POLICY", "manual").strip().lower(),
            hf_threshold=os.getenv("CDB_AV_HF_THRESHOLD", "0.4"),
            kv_reuse=os.getenv("CDB_AV_KV_REUSE", "0"),
            intra_window=os.getenv("CDB_AV_INTRA_WINDOW", "1"),
        )
        self._cdb_admit_limit = None
        self._cdb_admit_token_limit = None
        self._uses_mixed_prefill = (
            os.getenv("CDB_AV_KV_REUSE", "0") == "1"
        )
        self._target_selected_ready = set()
        self._worker_boundary_ready_ids = set()
        self._p3_window_open = False
        self._p3_steps = 0
        self._p3_done = True
        self._p3_ready_seen = False
        self._worker_step_ready_ids = frozenset()
        self.s._cdb_p2 = self

    def refresh_draft_wait(self, *, enroll=True):
        """Enroll confirmed contexts before Target selection, without leasing KV.

        Waiting requests cannot advance via AR. They may be cancelled/preempted;
        only allocated leases/Ready/inflight retain preemption protection.
        """
        if not getattr(self, "draft_wait_enabled", False):
            return
        owned = set(self.leases) | set(self.ready) | set(self.inflight)
        if owned.intersection(self.draft_wait):
            raise RuntimeError("Draft-wait overlaps an owned candidate")
        for rid, entry in list(self.draft_wait.items()):
            req = self.s.requests.get(rid)
            if (req is not entry["request"] or req.is_finished()
                    or req.status != RequestStatus.RUNNING):
                del self.draft_wait[rid]
                emit('draft_wait_removed', req_id=rid, reason='invalidated')
                continue
            if (RefillQueue.context(req) != entry["context"]
                    or req.num_computed_tokens != entry["computed"]):
                raise RuntimeError("Target advanced a Draft-wait context")
        if not enroll:
            return
        live = set()
        for req in self.s.running:
            rid = req.request_id
            live.add(rid)
            if rid in owned:
                continue
            reason = self.draft_wait_reason(req)
            if reason is not None:
                if rid in self.draft_wait:
                    del self.draft_wait[rid]
                    emit('draft_wait_removed', req_id=rid, reason=reason)
                if req.num_output_tokens:
                    signature = (reason, req.num_tokens, req.num_computed_tokens)
                    if self._draft_wait_fallbacks.get(rid) != signature:
                        emit('draft_wait_fallback', req_id=rid, reason=reason)
                    self._draft_wait_fallbacks[rid] = signature
                continue
            self._draft_wait_fallbacks.pop(rid, None)
            if rid not in self.draft_wait:
                self.draft_wait[rid] = dict(request=req,
                    context=RefillQueue.context(req), computed=req.num_computed_tokens)
                emit('draft_wait_enqueued', req_id=rid, queued=len(self.draft_wait),
                     official_output_tokens=req.num_output_tokens)
        for rid in set(self._draft_wait_fallbacks) - live:
            del self._draft_wait_fallbacks[rid]

    def target_recompute_limit(self, req, computed):
        """Restore KV without generating an unverified post-prefill token.

        Leave the last confirmed token for the ordinary Draft/Verify handoff.
        The model runner discards sampling while computed < num_tokens, and
        draft-wait enrolls the request once computed == num_tokens - 1.
        Initial prefill and unsupported native-only requests keep their path.
        """
        if (not getattr(self, "draft_wait_enabled", False)
                or not req.num_output_tokens or req.spec_token_ids
                or computed >= req.num_tokens - 1
                or self.unsupported_reason(req) is not None):
            return None
        return req.num_tokens - 1 - computed

    def has_confirmed_draft_context(self, req):
        return req.num_computed_tokens == req.num_tokens - 1

    def draft_wait_reason(self, req):
        """Explicit native-only reasons; lack of a Draft slot is not a fallback."""
        if req.status != RequestStatus.RUNNING or req.is_finished():
            return 'not_running'
        if not req.num_output_tokens:
            return 'target_prefill'
        if req.spec_token_ids or not self.has_confirmed_draft_context(req):
            return 'context_not_confirmed'
        reason = self.unsupported_reason(req)
        if reason is not None:
            return reason
        context = RefillQueue.context(req) if self.acceptance_replay else None
        cap, _ = self.resolve_k_cap(req, context)
        if cap == 0:
            return 'output_budget_tail'
        from vllm.v1.spec_decode.cdb_av_config import can_verify_ready_tokens
        if not can_verify_ready_tokens(cap, self.s.max_num_scheduled_tokens):
            return 'target_verify_budget'
        if req.num_tokens + cap >= self.s.max_model_len:
            return 'model_length'
        on_demand = (getattr(self, "_settled_verify_admission", False)
                     or getattr(self, "_exact_reclaim_deficit", False))
        next_inputs = req.num_tokens if on_demand else req.num_tokens + cap
        nblocks = (next_inputs + self.block_size - 1) // self.block_size
        pool = self.draft_pool
        cached = getattr(self, "cached_leases", {}).get(req.request_id, ())
        # A first mixed Draft prefill must fit its entire confirmed prefix.
        # With no reusable lease, this limit cannot improve by waiting.
        if (
            self._uses_mixed_prefill
            and os.getenv('CDB_AV_CHUNKED_DRAFT_PREFILL') != '1'
            and not cached
            and req.num_tokens > self.s.max_num_scheduled_tokens
        ):
            return 'draft_prefill_token_budget'
        extra = max(0, nblocks - len(cached))
        audit = (hasattr(self, "cached_leases")
                 and os.getenv("CDB_AV_REUSE_VALIDATE", "0") == "1")
        required = extra + (nblocks if audit else 0)
        margin = 0 if on_demand else self.s.max_num_running_reqs * 2
        if pool.get_num_free_blocks() < required + margin:
            return 'kv_resource'
        return None

    def draft_plan_requests(self):
        """Shared FIFO admission source for ordinary and KV-reuse planners."""
        self.refresh_draft_wait()
        if getattr(self, "draft_wait_enabled", False):
            return [entry["request"] for entry in self.draft_wait.values()]
        return self.s.running

    def admit_draft_wait(self, rid):
        if getattr(self, "draft_wait_enabled", False):
            self.draft_wait.pop(rid)
            emit("draft_wait_admitted", req_id=rid, queued=len(self.draft_wait))

    @property
    def frozen(self):
        """Current-window Draft members and unselected published Ready work.

        self.ready contains only candidates published by a completed H
        boundary. They remain eligible for Target scheduling even while a
        later Draft window is open. Members of the current window are still in
        self.leases and cannot enter self.ready until that window hits H.
        """
        from vllm.v1.spec_decode.cdb_av_config import get_frozen_request_ids

        return set(getattr(self, "draft_wait", ())) | get_frozen_request_ids(
            self.leases,
            self.ready,
            getattr(self, "_target_selected_ready", set()),
        )

    @property
    def preempt_protected(self):
        """All P2-owned/in-flight requests whose state must survive preemption."""
        return set(self.leases) | set(self.ready) | set(self.inflight)

    def can_defer_ready_target(self):
        if not getattr(self, "ready_coalesce_enabled", False):
            return False
        from vllm.v1.spec_decode.cdb_av_coalesce import can_defer_ready
        rows = []
        for req in self.s.running:
            record = self.ready.get(req.request_id)
            expected = record["tokens"] if record is not None else []
            healthy = (req.status == RequestStatus.RUNNING
                       and not req.is_finished() and bool(req.num_output_tokens)
                       and req.num_computed_tokens == req.num_tokens - 1
                       and list(req.spec_token_ids) == list(expected))
            rows.append((req.request_id, healthy))
        return can_defer_ready(
            window_open=getattr(self, '_p3_window_open', False),
            steps=getattr(self, '_p3_steps', 0), horizon=self.horizon,
            capacity=self.s.max_num_running_reqs, ready_ids=self.ready,
            worker_ready_ids=getattr(self, '_worker_step_ready_ids', ()),
            leased_ids=self.leases, draft_wait_ids=self.draft_wait,
            inflight_ids=self.inflight, waiting_count=len(self.s.waiting),
            running_rows=rows)

    def can_bypass_ar_target(self):
        from vllm.v1.spec_decode.cdb_av_config import can_bypass_ar_target
        rows = [(req.request_id,
                 req.status == RequestStatus.RUNNING
                 and not req.is_finished() and bool(req.num_output_tokens)
                 and not req.spec_token_ids
                 and self.has_confirmed_draft_context(req))
                for req in self.s.running]
        return can_bypass_ar_target(
            window_open=getattr(self, '_p3_window_open', False),
            steps=getattr(self, '_p3_steps', 0), horizon=self.horizon,
            leased_ids=self.leases, ready_ids=self.ready,
            inflight_ids=self.inflight, waiting_count=len(self.s.waiting),
            running_rows=rows)

    def begin_target_schedule(self, token_budget=None):
        """Select published Ready work within Target request/token capacity.

        Current-window members are still protected by self.leases and are not
        published to self.ready before H. An open Draft window must therefore
        not block verification of Ready work from older windows.
        """
        if self.inflight:
            raise RuntimeError("P2 Target scheduling began with in-flight verification")
        self.refresh_draft_wait()

        running_ids = [req.request_id for req in self.s.running]
        ready_ids = list(self.ready)
        occupied = (set(self.leases) | set(self.inflight)
                    | set(getattr(self, "draft_wait", ())))
        non_ready_running = set(running_ids) - set(ready_ids) - occupied
        online = getattr(self, "online_phase_enabled", False)
        if online:
            # Prefill rows consume the actual Scheduler budget after selected Verify.
            chosen_running = [rid for rid in running_ids if rid in self.ready]
        else:
            chosen_running = running_ids
        selected = self.select_target_ready(chosen_running, ready_ids, occupied, token_budget)
        eligible_ready_ids = {
            req.request_id
            for req in self.s.running
            if req.status == RequestStatus.RUNNING and not req.is_finished()
        }
        selected = [rid for rid in selected if rid in eligible_ready_ids]

        offered = set(selected)
        commit_after_reservation = getattr(self, "_coordinate_verify_recovery", False)
        self._target_ready_candidates = offered if commit_after_reservation else set()
        self._target_selected_ready = set() if commit_after_reservation else offered
        if online and selected:
            # Keep progress order within the group that the allocator may consider.
            self.s.running.sort(key=lambda req: req.request_id not in offered)

        emit(
            "target_ready_candidates" if commit_after_reservation else "target_ready_select",
            window=self.window,
            capacity=self.s.max_num_running_reqs,
            non_ready_running=len(non_ready_running),
            ready_queue=len(ready_ids),
            **({"candidates": selected} if commit_after_reservation else {"selected": selected}),
            deferred=[rid for rid in ready_ids if rid not in offered],
            token_budget=token_budget,
        )

    def select_target_ready(self, running_ids, ready_ids, occupied, token_budget):
        from vllm.v1.spec_decode.cdb_av_config import select_ready_request_ids
        return select_ready_request_ids(
            running_ids, ready_ids, occupied, self.s.max_num_running_reqs,
            ready_token_costs={rid: len(record['tokens'])+1 for rid, record in self.ready.items()},
            token_budget=token_budget)

    def can_schedule_verify(self, request, num_new_tokens):
        """Require the complete candidate sequence in one Target forward."""
        record = self.ready.get(request.request_id)
        if record is None:
            return True

        expected = list(record["tokens"])
        if list(request.spec_token_ids) != expected:
            raise RuntimeError(
                "P2 Ready candidate list changed before Target verification"
            )

        scheduled = (
            num_new_tokens
            + request.num_computed_tokens
            - request.num_tokens
            - request.num_output_placeholders
        )
        required = len(expected)
        if scheduled < required:
            emit(
                "target_verify_deferred",
                req_id=request.request_id,
                required_spec_tokens=required,
                schedulable_spec_tokens=max(0, scheduled),
                ready_window=record["window"],
            )
            return False
        return True

    def update_target_selection(self, scheduled_ready_ids):
        """Publish only Ready rows with assigned query budget and physical pages."""
        scheduled = set(scheduled_ready_ids)
        coordinated = getattr(self, "_coordinate_verify_recovery", False)
        offered = (self._target_ready_candidates if coordinated
                   else getattr(self, "_target_selected_ready", set()))
        if scheduled - offered:
            subset = "candidate" if coordinated else "selected"
            raise RuntimeError(f"P2 Target scheduled Ready requests outside its {subset} subset")
        self._target_selected_ready = scheduled
        if coordinated:
            self._target_ready_candidates.clear()
            emit("target_ready_select", window=self.window, selected=list(scheduled_ready_ids),
                 deferred=sorted(self.ready.keys() - scheduled))

    @property
    def draft_pool(self):
        domain = self.__dict__.get('_model_domain_pool')
        return domain if domain is not None else self.s.kv_cache_manager.block_pool

    def rpc(self, operation, payload=None):
        return self.engine.model_executor.collective_rpc('cdb_refill_rpc',
            args=('p2_'+operation, payload or {}), single_value=True)

    def release(self, rid, reason):
        # Validate and free before removing the ownership record. If validation
        # or free_blocks raises, retain the record so cleanup/reconciliation can
        # still identify the lease instead of silently losing its block IDs.
        blocks = self.leases[rid]
        if any(b.ref_cnt != 1 or b.is_null for b in blocks):
            raise RuntimeError('P2 lease ownership lost')
        self.draft_pool.free_blocks(blocks)
        self.leases.pop(rid)
        self.contexts.pop(rid, None)
        self.carry.pop(rid, None)
        emit('p2_lease_release', window=self.window, req_id=rid, reason=reason,
             live_leases=len(self.leases), blocks=[b.block_id for b in blocks])

    @staticmethod
    def unsupported_reason(req):
        """Return why a request must stay on native Target-only generation."""
        from vllm.v1.spec_decode.cdb_av_config import (
            get_persistent_request_unsupported_reason,
        )

        return get_persistent_request_unsupported_reason(
            req.sampling_params,
            getattr(req, "prompt_token_ids", None),
            prompt_embeds=getattr(req, "prompt_embeds", None),
            mm_features=getattr(req, "mm_features", None),
            has_encoder_inputs=getattr(req, "has_encoder_inputs", False),
            lora_request=getattr(req, "lora_request", None),
            structured_output_request=getattr(req, "structured_output_request", None),
        )

    def rollback_plans(self, req_ids, reason):
        """Drop Worker state before releasing leases staged for a failed window."""
        ids = [rid for rid in req_ids if rid in self.leases]
        if not ids:
            return
        ack = self.rpc("drop", {"ids": ids})
        if ack.get("dropped") != ids:
            raise RuntimeError("P2 plan rollback acknowledgement mismatch")

        pool = self.draft_pool
        for rid in ids:
            self.release(rid, reason)
            commits = getattr(self, "commits", None)
            if commits is not None:
                commits.pop(rid, None)
            audit_leases = getattr(self, "audit_leases", None)
            if audit_leases is not None and rid in audit_leases:
                blocks = audit_leases[rid]
                if any(block.ref_cnt != 1 or block.is_null for block in blocks):
                    raise RuntimeError("P2 audit lease ownership lost during rollback")
                pool.free_blocks(blocks)
                audit_leases.pop(rid)

    def reset(self):
        """Reset persistent Draft state with ownership-safe cleanup."""

        pool = self.draft_pool

        # Phase 1: Preflight every CPU-owned allocation.
        # No Worker or CPU ownership state is modified in this phase.
        owned = []
        seen = {}

        mappings = [
            ("leases", self.leases),
            ("cached_leases", getattr(self, "cached_leases", {})),
            ("audit_leases", getattr(self, "audit_leases", {})),
        ]

        groups = []
        for name, mapping in mappings:
            for rid, blocks in mapping.items():
                groups.append((name, rid, blocks))

        replay_blocks = getattr(self, "replay_blocks", [])
        if replay_blocks:
            groups.append(("replay_blocks", "temporary", replay_blocks))

        for index, blocks in enumerate(
            getattr(self, "pending_allocations", [])
        ):
            groups.append(("pending_allocations", index, blocks))

        for category, owner, blocks in groups:
            for block in blocks:
                bid = block.block_id

                if bid in seen:
                    raise RuntimeError(
                        f"P2 duplicate KV ownership: block={bid}, "
                        f"first={seen[bid]}, second={(category, owner)}"
                    )

                if block.is_null or block.ref_cnt != 1:
                    raise RuntimeError(
                        f"P2 invalid KV ownership before reset: "
                        f"category={category}, owner={owner}, "
                        f"block={bid}, ref_cnt={block.ref_cnt}, "
                        f"is_null={block.is_null}"
                    )

                if (
                    bid < 0
                    or bid >= len(pool.blocks)
                    or pool.blocks[bid] is not block
                ):
                    raise RuntimeError(
                        f"P2 stale KV block reference: "
                        f"category={category}, owner={owner}, block={bid}"
                    )

                seen[bid] = (category, owner)
                owned.append(block)

        # Phase 2: Synchronize and reset Worker state.
        # CPU ownership remains intact until Worker acknowledges.
        ack = self.rpc("reset", {})

        if not ack.get("reset"):
            raise RuntimeError("P2 Worker reset failed")

        from vllm.v1.spec_decode.cdb_av_config import (
            get_expected_worker_request_ids,
            validate_worker_reset_ids,
        )
        expected_worker_ids = get_expected_worker_request_ids(
            self.leases,
            getattr(self, "cached_leases", {}),
            getattr(self, "_worker_boundary_ready_ids", set()),
            getattr(self, "_uses_mixed_prefill", False),
        )
        try:
            validate_worker_reset_ids(
                expected_worker_ids, ack.get("dropped", [])
            )
        except ValueError as exc:
            raise RuntimeError(
                "P2 Worker reset membership mismatch; preserving CPU KV ownership"
            ) from exc

        # Any partially published Ready candidates must be removed before the
        # queue falls back to Target-only generation after a reset.
        reset_req_ids = (
            set(self.leases)
            | set(getattr(self, "cached_leases", {}))
            | set(self.ready)
            | set(self.inflight)
        )
        for rid in reset_req_ids:
            req = self.s.requests.get(rid)
            if req is not None:
                spec_token_ids = getattr(req, "spec_token_ids", None)
                if spec_token_ids is not None:
                    spec_token_ids.clear()

        # Phase 3: Release all validated blocks exactly once.
        if owned:
            pool.free_blocks(owned)

        # Phase 4: Clear CPU-side ownership records.
        for _, mapping in mappings:
            mapping.clear()

        self.contexts.clear()
        self.carry.clear()
        self.ready.clear()
        self.inflight.clear()
        if hasattr(self, "draft_wait"):
            self.draft_wait.clear()
            self._draft_wait_fallbacks.clear()

        if hasattr(self, "replay_blocks"):
            self.replay_blocks.clear()

        if hasattr(self, "pending_allocations"):
            self.pending_allocations.clear()

        if hasattr(self, "commits"):
            self.commits.clear()

        if hasattr(self, "history_pages"):
            self.history_pages.clear()

        if hasattr(self, "replayed"):
            self.replayed.clear()

        self._cdb_admit_limit = None
        self._cdb_admit_token_limit = None
        self._p3_window_open = False
        self._p3_steps = 0
        self._p3_done = True
        self._p3_ready_seen = False
        self._worker_step_ready_ids = frozenset()
        self._target_selected_ready.clear()
        self._worker_boundary_ready_ids.clear()

        emit(
            "p2_reset",
            window=self.window,
            target_epoch=self.target_epoch,
            released_blocks=len(owned),
            live_leases=len(self.leases),
            ready=len(self.ready),
            inflight=len(self.inflight),
            draft_wait=len(getattr(self, "draft_wait", ())),
        )

        return {
            "reset": True,
            "released_blocks": len(owned),
        }

    def close(self):
        """Release persistent Worker state and CPU-owned leases at shutdown."""
        if (
            self.leases
            or getattr(self, "draft_wait", None)
            or self.contexts
            or self.carry
            or self.ready
            or self.inflight
            or self._worker_boundary_ready_ids
            or self._p3_window_open
        ):
            self.reset()

    def reconcile(self):
        if getattr(self, "draft_wait_enabled", False):
            self.refresh_draft_wait(enroll=False)
        invalid = []
        for rid, ctx in self.contexts.items():
            req = self.s.requests.get(rid)
            if req is None or req.is_finished() or req.status != RequestStatus.RUNNING:
                invalid.append(rid)
            elif RefillQueue.context(req) != ctx['context']:
                # A frozen RUNNING context must never advance silently.
                raise RuntimeError('P2 Target advanced a frozen Carry context')
            elif req.num_computed_tokens != ctx['computed']:
                raise RuntimeError('P2 Target changed Carry computed length')
        if invalid:
            ack = self.rpc('drop', {'ids': invalid})
            if ack['dropped'] != invalid:
                raise RuntimeError('P2 invalidation acknowledgement mismatch')
            for rid in invalid:
                req = self.s.requests.get(rid)
                if req is not None:
                    spec_token_ids = getattr(req, "spec_token_ids", None)
                    if spec_token_ids is not None:
                        spec_token_ids.clear()
                self.release(rid, 'invalid')
                emit('p2_invalidated', window=self.window, req_id=rid)
        for rid in list(self.inflight):
            req = self.s.requests.get(rid)
            if req is None or req.is_finished():
                if req is not None:
                    spec_token_ids = getattr(req, "spec_token_ids", None)
                    if spec_token_ids is not None:
                        spec_token_ids.clear()
                self.inflight.pop(rid)
                emit('p2_inflight_cancelled', window=self.window, req_id=rid)
        for rid in list(self.ready):
            req = self.s.requests.get(rid)
            if req is None or req.is_finished() or req.status != RequestStatus.RUNNING:
                if req is not None:
                    spec_token_ids = getattr(req, "spec_token_ids", None)
                    if spec_token_ids is not None:
                        spec_token_ids.clear()
                self.ready.pop(rid)
                emit('p2_ready_invalidated', window=self.window, req_id=rid)

    def before_target(self, output):
        self.reconcile()

        scheduled_ready = set(output.scheduled_spec_decode_tokens)
        # Only candidates published by finish_window() are in self.ready.
        # Current-window members remain in self.leases until H is reached.
        if scheduled_ready - getattr(self, "_target_selected_ready", set()):
            raise RuntimeError("P2 scheduler admitted an unselected Ready request")

        from itertools import chain

        lease_maps = (self.leases, getattr(self, "cached_leases", {}),
                      getattr(self, "audit_leases", {}))
        page_groups = chain.from_iterable(mapping.values() for mapping in lease_maps)
        references = chain(
            chain.from_iterable(page_groups), getattr(self, "replay_blocks", ()),
            chain.from_iterable(getattr(self, "pending_allocations", ())),
        )
        formal = {
            block_id
            for req in self.s.running
            for group in self.s.kv_cache_manager.get_block_ids(req.request_id)
            for block_id in group
        }
        try:
            domain = self.__dict__.get('_model_domain_pool')
            if domain is None:
                from vllm.v1.spec_decode.cdb_av_config import validate_exclusive_kv_ownership
                validate_exclusive_kv_ownership(
                    ((block.block_id, block.ref_cnt, block.is_null) for block in references), formal,
                )
            else:
                from vllm.v1.spec_decode.cdb_av_kv_domains import validate_domain_block_ids
                # The physical domains were proved disjoint at initialization.
                # validate_owned already checks identity, uniqueness, bounds,
                # null and refcount for every live Draft block.
                domain.validate_owned(references)
                validate_domain_block_ids(formal, domain.num_gpu_blocks)
        except ValueError as exc:
            raise RuntimeError(
                "P2 CDB-owned KV pages overlap or lost exclusive ownership"
            ) from exc
        if self.frozen.intersection(output.num_scheduled_tokens):
            raise RuntimeError("P2 scheduled a frozen Draft/Ready request")

        if getattr(self, "online_phase_enabled", False):
            self._online_last_target = time.monotonic()
            self._online_target_verify_rows = len(scheduled_ready)
            emit("p2_online_target", window=self.window, verify=len(scheduled_ready),
                 other=len(output.num_scheduled_tokens) - len(scheduled_ready),
                 tokens=output.total_num_scheduled_tokens)
        if not output.total_num_scheduled_tokens:
            self._target_selected_ready = set()
            return

        self.target_epoch += 1
        for rid, drafts in output.scheduled_spec_decode_tokens.items():
            record = self.ready.pop(rid, None)
            partial = getattr(self, "_target_page_short_verify", {}).pop(rid, None)
            if (record is None or (record["tokens"] != drafts
                    and (partial != len(drafts) or record["tokens"][:partial] != drafts))):
                raise RuntimeError("P2 missing/duplicate Ready handoff")
            if partial is not None:
                if not 0 < partial == len(drafts) < len(record["tokens"]):
                    raise RuntimeError("P2 invalid physical Target proposal prefix")
                record = record | {"tokens": drafts, "draft_proposal": record["tokens"]}
            if RefillQueue.context(self.s.requests[rid]) != {
                "context_tokens": record["context_tokens"],
                "fingerprint": record["fingerprint"],
            }:
                raise RuntimeError("P2 stale Ready context")
            req = self.s.requests[rid]
            old_prefix = list(req.prompt_token_ids) + list(req.output_token_ids)
            self.inflight[rid] = {
                **record,
                "old_prefix": old_prefix,
            }
            emit(
                "target_verify",
                target_epoch=self.target_epoch,
                window=record["window"],
                req_id=rid,
                tokens=drafts,
                fingerprint=record["fingerprint"],
                ready_wait=time.monotonic() - record["ready_at"],
            )

        if set(self.ready).intersection(output.num_scheduled_tokens):
            raise RuntimeError("P2 scheduled Ready without its complete candidates")

        self._target_selected_ready = scheduled_ready
        emit(
            "p2_target_begin",
            target_epoch=self.target_epoch,
            scheduled=dict(output.num_scheduled_tokens),
            frozen=sorted(self.frozen),
            verify=list(output.scheduled_spec_decode_tokens),
            draft_wait=len(getattr(self, "draft_wait", ())),
        )

    def committed(self, req, drafts, generated):
        record = self.inflight.pop(req.request_id, None)
        from vllm.v1.spec_decode.cdb_av_config import (
            validate_verification_commit,
        )
        try:
            accepted = validate_verification_commit(
                record, req.is_finished(), drafts, generated
            )
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        if accepted is None:
            if req.is_finished() and (record is not None or drafts):
                emit(
                    "p2_aborted_verification_ignored",
                    target_epoch=self.target_epoch,
                    req_id=req.request_id,
                    window=None if record is None else record["window"],
                )
            return
        emit('p2_verified', target_epoch=self.target_epoch, req_id=req.request_id,
             window=record['window'], drafts=drafts, generated=generated,
             accepted=accepted, fingerprint=record['fingerprint'],
             context_tokens=record['context_tokens'],
             trace_key=(req.sampling_params.extra_args or {}).get('cdb_trace_key'))

    def resolve_k_cap(self, req, context):
        """Resolve diagnostic historical K, with online HF on a missing match."""
        from vllm.v1.spec_decode.cdb_av_config import (
            bound_output_budget_cap, get_request_k_cap, is_enabled,
        )

        def bounded(cap, source):
            if not is_enabled('CDB_AV_OUTPUT_BUDGET_CAP'):
                return cap, source
            limited = bound_output_budget_cap(cap, req.max_tokens, req.num_output_tokens)
            if limited != cap:
                emit('p2_output_budget_cap', req_id=req.request_id,
                     context_tokens=req.num_tokens, max_tokens=req.max_tokens,
                     output_tokens=req.num_output_tokens, policy_cap=cap,
                     effective_cap=limited,
                     role='target_only_tail' if limited == 0 else 'draft')
            return limited, source

        if self.request_average is not None:
            extra = req.sampling_params.extra_args or {}
            fingerprint = token_fingerprint(req.prompt_token_ids)
            decision = self.request_average.resolve(
                extra.get('cdb_trace_key'), fingerprint)
            emit('k_request_average_decision', req_id=req.request_id,
                 trace_key=extra.get('cdb_trace_key'),
                 prompt_fingerprint=fingerprint, cap=decision.cap,
                 source=decision.source, mean_accepted=decision.mean_accepted,
                 verified_count=decision.verified_count)
            return bounded(decision.cap, ('request_average' if decision.source ==
                                  'request_average' else 'hf_fallback'))
        if self.acceptance_replay is None:
            return bounded(get_request_k_cap(req.sampling_params.extra_args, self.max_k), 'configured')
        extra = req.sampling_params.extra_args or {}
        decision = self.acceptance_replay.resolve(
            extra.get('cdb_trace_key'), context['fingerprint'],
            context['context_tokens'], self.max_k)
        emit('k_replay_decision', req_id=req.request_id,
             trace_key=extra.get('cdb_trace_key'),
             fingerprint=context['fingerprint'], cap=decision.cap,
             source=decision.source, censored=decision.censored)
        return bounded(decision.cap, ('replay' if decision.source == 'replay' else 'hf_fallback'))

    def plans(self):
        plans = []
        planned_prefill_tokens = 0
        pool = self.draft_pool
        for req in self.draft_plan_requests():
            if self._cdb_admit_limit is not None and len(plans) >= self._cdb_admit_limit:
                break
            rid = req.request_id
            if (rid in self.leases or rid in self.ready or rid in self.inflight
                    or req.status != RequestStatus.RUNNING or req.is_finished()
                    or not req.num_output_tokens or req.spec_token_ids
                    or req.num_computed_tokens != req.num_tokens-1):
                continue
            reason = self.unsupported_reason(req)
            if reason is not None:
                emit(
                    "p2_skip_unsupported",
                    window=self.window,
                    req_id=rid,
                    reason=reason,
                )
                continue
            ctx = RefillQueue.context(req) if self.acceptance_replay else None
            cap, k_source = self.resolve_k_cap(req, ctx)
            if cap == 0:
                continue  # Native AR handles the final token; no Draft lease/plan.
            from vllm.v1.spec_decode.cdb_av_config import (
                can_verify_ready_tokens,
            )
            if not can_verify_ready_tokens(
                cap, self.s.max_num_scheduled_tokens
            ):
                emit(
                    "p2_skip_target_verify_budget",
                    window=self.window,
                    req_id=rid,
                    k_cap=cap,
                    required_tokens=cap + 1,
                    target_token_budget=self.s.max_num_scheduled_tokens,
                )
                continue
            # Near length limits, safely use native Target-only generation.
            if req.num_tokens+cap >= self.s.max_model_len:
                continue
            nblocks = (req.num_tokens+cap+self.block_size-1)//self.block_size
            # Preserve room for Target progress. Allocation failure falls back to
            # native Target-only generation, never a fabricated Draft context.
            if pool.get_num_free_blocks() < nblocks + self.s.max_num_running_reqs*2:
                continue
            if ctx is None:
                ctx = RefillQueue.context(req)
            prefix = list(req.prompt_token_ids) + list(req.output_token_ids)
            prefill_cost = (
                ctx["context_tokens"]
                if self._uses_mixed_prefill
                else max(0, ctx["context_tokens"] - 1)
            )
            from vllm.v1.spec_decode.cdb_av_config import (
                can_admit_prefill_tokens,
            )
            token_limit = self._cdb_admit_token_limit
            if not can_admit_prefill_tokens(
                planned_prefill_tokens,
                prefill_cost,
                token_limit,
                self.s.max_num_scheduled_tokens,
            ):
                emit(
                    "p2_defer_prefill_budget",
                    window=self.window,
                    req_id=rid,
                    prefill_tokens=prefill_cost,
                    planned_tokens=planned_prefill_tokens,
                    token_limit=token_limit,
                    target_token_budget=self.s.max_num_scheduled_tokens,
                )
                continue
            blocks = pool.get_new_blocks(nblocks)
            if len(blocks) != nblocks:
                if blocks and all(
                    block.ref_cnt == 1 and not block.is_null for block in blocks
                ):
                    pool.free_blocks(blocks)
                raise RuntimeError("P2 allocator returned an incomplete lease")
            if any(block.ref_cnt != 1 or block.is_null for block in blocks):
                raise RuntimeError("P2 new lease not exclusive")

            self.leases[rid] = blocks
            self.admit_draft_wait(rid)
            self.contexts[rid] = {
                "context": ctx,
                "computed": req.num_computed_tokens,
            }
            plans.append(
                dict(
                    req_id=rid,
                    prefix=prefix,
                    cap=cap,
                    k_source=k_source,
                    blocks=[block.block_id for block in blocks],
                    **ctx,
                )
            )
            planned_prefill_tokens += prefill_cost
            emit('p2_selected', window=self.window, req_id=rid, cap=cap,
                 blocks=[b.block_id for b in blocks], context=ctx,
                 official_output_tokens=req.num_output_tokens)
        return plans

    def online_draft_phase(self):
        return getattr(self, "online_phase_enabled", False) and self._p3_window_open

    def online_target_reason(self, status, admitted):
        from vllm.v1.spec_decode.cdb_av_online_phase import target_reason

        now = time.monotonic()
        self._online_ready_since = {
            rid: self._online_ready_since.get(rid, now)
            for rid in status["ready_req_ids"]
        }
        ready_times = [record["ready_at"] for record in self.ready.values()]
        ready_times.extend(self._online_ready_since.values())
        draft_rows = len(status["active_req_ids"]) + len(admitted)
        capacity = self.s.max_num_running_reqs
        prefill_due = False
        if (0 < draft_rows < capacity
                and now - self._online_last_target >= self._online_prefill_wait):
            arrivals = [req.arrival_time for req in self.s.running
                        if not req.num_output_tokens]
            if self.s.waiting:
                arrivals.append(self.s.waiting.peek_request().arrival_time)
            prefill_due = (bool(arrivals)
                           and time.time() - min(arrivals) >= self._online_prefill_wait
                           and self.target_refill_demand_allows())
        reason = target_reason(
            draft_rows=draft_rows, ready_rows=len(ready_times), capacity=capacity,
            ready_wait=now - min(ready_times, default=now),
            ready_wait_limit=self._online_ready_wait, prefill_due=prefill_due,
        )
        if reason is not None:
            emit("p2_online_draft_to_target", window=self.window, steps=self._p3_steps,
                 reason=reason, draft_rows=draft_rows, ready_rows=len(ready_times),
                 queued_prefill=len(self.s.waiting), queued_draft=len(self.draft_wait))
        return reason

    def online_continue_target(self):
        if not self._online_target_verify_rows or not self.ready:
            return False
        if (len(self.ready) < self.s.max_num_running_reqs
                and time.monotonic() - next(iter(self.ready.values()))["ready_at"]
                < self._online_ready_wait):
            return False
        progress = getattr(self, "_kv_progress_request_id", None)
        rid = progress if progress in self.ready else next(iter(self.ready))
        record = self.ready[rid]
        if getattr(self, "_exact_reclaim_deficit", False):
            work = len(record["tokens"]) + 1 + self.target_rebuild_inputs(rid, record)
            return self.target_allocation_fits_kv(self.s.requests[rid], work, lookahead=0)
        return self.target_allocation_fits_kv(
            self.s.requests[rid], len(record["tokens"]) + 1)

    def begin_window(self, model_executed):
        """Open a Draft phase after a Target scheduling opportunity."""
        if getattr(self, "_p3_window_open", False):
            raise RuntimeError("P3 window already open")
        self.reconcile()
        if self.inflight:
            raise RuntimeError("P2 Target did not return every Ready result")
        if (not model_executed and not self.leases
                and not getattr(self, "draft_wait", None)):
            return False

        if model_executed:
            emit(
                "p2_target_commit",
                target_epoch=self.target_epoch,
                frozen=sorted(self.frozen),
            )

        self.window += 1
        from vllm.v1.spec_decode.cdb_av_config import (
            get_initial_admit_limit,
            is_enabled,
        )
        intra = is_enabled("CDB_AV_INTRA_WINDOW", default=True)
        capacity = self.s.max_num_running_reqs
        first_limit = get_initial_admit_limit(capacity) if intra else capacity

        # Plan only Target-confirmed requests. A new request becomes eligible
        # after Target has prefetched it and produced its first output token.
        self._cdb_admit_limit = max(
            0,
            min(first_limit - len(self.leases), capacity - len(self.leases)),
        )
        self._cdb_admit_token_limit = (
            max(0, self.s.max_num_scheduled_tokens - len(self.carry))
            if self._uses_mixed_prefill
            else None
        )
        if any('prefill_cursor' in carry for carry in self.carry.values()):
            self._cdb_admit_limit = 0
        previous_leases = set(self.leases)
        try:
            plans = self.plans()
        except BaseException:
            staged_ids = sorted(set(self.leases) - previous_leases)
            try:
                self.rollback_plans(staged_ids, "plan_failed")
            except BaseException as cleanup_error:
                raise RuntimeError(
                    "P2 planning failed and staged lease rollback also failed"
                ) from cleanup_error
            self.window -= 1
            raise
        finally:
            self._cdb_admit_limit = None
            self._cdb_admit_token_limit = None

        # Do not create an empty Worker window. A Ready-only queue can continue
        # to be serviced by Target when there is no Draft Carry or new work.
        if not self.leases and not plans:
            self.window -= 1
            self._target_selected_ready = set()
            return False

        staged_ids = [plan["req_id"] for plan in plans]
        try:
            open_ack = self.rpc(
                "open",
                dict(
                    window=self.window,
                    H=self.horizon,
                    target_epoch=self.target_epoch,
                    capacity=capacity,
                    max_k=self.max_k,
                ),
            )
            from vllm.v1.spec_decode.cdb_av_config import (
                validate_draft_open_ack,
            )
            try:
                validate_draft_open_ack(
                    open_ack,
                    self.window,
                    self.horizon,
                    capacity,
                    self.max_k,
                )
            except ValueError as exc:
                raise RuntimeError(
                    "P2 Worker open-window acknowledgement mismatch"
                ) from exc
            if plans:
                ack = self.rpc("prepare", {"plans": plans})
                expected = [plan["req_id"] for plan in plans]
                if ack["prepared"] != expected:
                    raise RuntimeError("P2 preparation acknowledgement mismatch")
                if intra:
                    emit(
                        "p2_intra_admit",
                        window=self.window,
                        after_step=0,
                        req_ids=expected,
                    )
        except BaseException:
            try:
                self.rollback_plans(staged_ids, "window_prepare_failed")
            except BaseException as cleanup_error:
                raise RuntimeError(
                    "P2 Worker preparation failed and staged lease rollback also failed"
                ) from cleanup_error
            raise

        self._p3_window_open = True
        if getattr(self, "online_phase_enabled", False):
            self._online_ready_since.clear()
            self._online_end_reason = None
        self._p3_steps = 0
        self._p3_done = False
        self._p3_ready_seen = False
        self._worker_step_ready_ids = frozenset()
        self._target_selected_ready = set()
        return True

    def advance_one_step(self):
        """Execute one Draft step and refill every newly available Active slot."""
        if not getattr(self, "_p3_window_open", False):
            raise RuntimeError("P3 step outside open window")
        if self.horizon is not None and self._p3_steps >= self.horizon:
            return False

        # Reconcile external aborts/preemptions before checking the Worker
        # membership partition and advancing the next global Draft step.
        self.reconcile()

        # The Worker returns an idle barrier tick when every current member is
        # Ready. This keeps Ready queued until H without issuing an empty GPU
        # forward, and gives Target a chance to prefill new requests meanwhile.
        extension = None
        if getattr(self, '_draft_extension_enabled', False):
            extension = self.take_draft_extension()
        status = (self.rpc("step", {"draft_extension": extension}) if extension
                  else self.rpc("step"))
        self._p3_steps += 1
        from vllm.v1.spec_decode.cdb_av_config import (
            validate_draft_step_status,
            validate_draft_worker_status,
        )
        try:
            validate_draft_step_status(
                status, self.window, self._p3_steps, self.horizon
            )
        except ValueError as exc:
            raise RuntimeError(
                "P2 Worker/Scheduler Draft-step status mismatch"
            ) from exc
        validate_draft_worker_status(
            self.leases,
            status["active_req_ids"],
            status["ready_req_ids"],
            status["progress"].keys(),
            self.s.max_num_running_reqs,
            status["slots"],
        )
        self._p3_ready_seen = bool(status.get("ready_req_ids"))
        if (getattr(self, "ready_coalesce_enabled", False)
                or getattr(self, "progress_kv_enabled", False) is True):
            self._worker_step_ready_ids = frozenset(status["ready_req_ids"])

        for rid, progress in status["progress"].items():
            previous = self.carry.get(rid, {}).get("progress", 0)
            if progress < previous:
                raise RuntimeError("P2 progress regressed")

        admitted = []
        from vllm.v1.spec_decode.cdb_av_config import is_enabled
        intra = is_enabled("CDB_AV_INTRA_WINDOW", default=True)

        # Ready members have left Active, but they stay in the Worker/CPU lease
        # set until H. Their freed Active slots may be filled by other requests
        # whose Target first token was produced in an intervening Target step.
        if (intra and status["remaining_steps"] != 0
                and not status.get('prefill_pending', False)):
            slots = max(0, int(status.get("slots", 0)))
            if slots:
                previous_leases = set(self.leases)
                self._cdb_admit_limit = slots
                self._cdb_admit_token_limit = (
                    max(
                        0,
                        self.s.max_num_scheduled_tokens
                        - len(status["active_req_ids"]),
                    )
                    if self._uses_mixed_prefill
                    else None
                )
                self._draft_admission_active_ids = frozenset(status['active_req_ids'])
                try:
                    plans = self.plans()
                    if not plans and getattr(self, '_draft_extension_enabled', False):
                        self.offer_draft_extension(status)
                    if plans:
                        ack = self.rpc("prepare", {"plans": plans})
                        expected = [p["req_id"] for p in plans]
                        if ack["prepared"] != expected:
                            raise RuntimeError(
                                "P2 intra-window preparation acknowledgement mismatch"
                            )
                        admitted = expected
                        emit(
                            "p2_intra_admit",
                            window=self.window,
                            after_step=self._p3_steps,
                            slots=slots,
                            req_ids=admitted,
                        )
                except BaseException:
                    staged_ids = sorted(set(self.leases) - previous_leases)
                    try:
                        self.rollback_plans(
                            staged_ids, "intra_window_prepare_failed"
                        )
                    except BaseException as cleanup_error:
                        raise RuntimeError(
                            "P2 intra-window preparation failed and staged "
                            "lease rollback also failed"
                        ) from cleanup_error
                    raise
                finally:
                    self.__dict__.pop('_draft_admission_active_ids', None)
                    self._cdb_admit_limit = None
                    self._cdb_admit_token_limit = None

        if getattr(self, "online_phase_enabled", False):
            self._online_end_reason = self.online_target_reason(status, admitted)
        self._p3_done = False
        emit(
            "p2_draft_step",
            window=self.window,
            step=self._p3_steps,
            active=status["active_req_ids"],
            ready=status["ready_req_ids"],
            admitted=admitted,
            slots=status["slots"],
            remaining_steps=status["remaining_steps"],
        )
        return True

    def finish_window(self):
        """Publish Ready candidates only after exactly H Draft steps."""
        if not getattr(self, "_p3_window_open", False):
            raise RuntimeError("P3 finish outside open window")
        online = getattr(self, "online_phase_enabled", False)
        if online and (self._p3_steps < 1 or self._online_end_reason is None):
            raise RuntimeError("P2 online phase cannot seal without a Target decision")
        if not online and self._p3_steps != self.horizon:
            raise RuntimeError(
                f"P2 window must complete exactly H={self.horizon} Draft steps "
                f"(completed {self._p3_steps})"
            )

        # Reconcile aborts/preemptions and re-check frozen context provenance
        # immediately before the Worker commits its H-boundary partition.
        self.reconcile()
        result = (self.rpc("boundary", {"online_window": self.window,
                                        "online_step": self._p3_steps})
                  if online else self.rpc("boundary"))
        records = result["records"]
        self._worker_boundary_ready_ids = {
            record["req_id"]
            for record in records
            if isinstance(record, dict) and "req_id" in record
        }
        if online and (type(result.get("online_step")) is not int
                       or result["online_step"] != self._p3_steps
                       or result.get("online_window") != self.window):
            raise RuntimeError("P2 online phase Worker boundary acknowledgement mismatch")
        record_ids = [record["req_id"] for record in records]
        ready_ids = set(record_ids)
        carry = result["carry"]

        # Validate the complete Worker boundary before publishing any request
        # or transferring/freeing any CPU-owned KV lease.
        if len(ready_ids) != len(record_ids):
            raise RuntimeError("P2 Worker boundary contains duplicate Ready IDs")
        if ready_ids.intersection(self.ready) or ready_ids - set(self.leases):
            raise RuntimeError("P2 duplicate/unowned Ready")
        if set(carry) != set(self.leases) - ready_ids:
            raise RuntimeError("P2 Worker Carry/Ready partition mismatch")

        for record in records:
            rid = record["req_id"]
            context = self.contexts.get(rid)
            if context is None or context["context"] != {
                "context_tokens": record["context_tokens"],
                "fingerprint": record["fingerprint"],
            }:
                raise RuntimeError("P2 handoff provenance mismatch")
            if record["window"] != self.window:
                raise RuntimeError("P2 Ready record belongs to a stale window")
            tokens = record["tokens"]
            if (
                not 1 <= len(tokens) <= self.max_k
                or not isinstance(record["ready_at"], (int, float))
            ):
                raise RuntimeError("P2 Worker returned an invalid Ready record")
            if any(
                block.ref_cnt != 1 or block.is_null
                for block in self.leases[rid]
            ):
                raise RuntimeError("P2 Ready lease ownership lost at boundary")
            if rid in getattr(self, "cached_leases", {}):
                raise RuntimeError("P2 Ready request already has a cached lease")

        # The Worker iterates members in admission order, which is not Ready
        # completion order. Publish by monotonic ready_at so older Ready
        # requests remain ahead of requests that finish in later windows.
        records.sort(key=lambda record: record["ready_at"])
        record_ids = [record["req_id"] for record in records]

        # Publish the entire Ready batch atomically to the Scheduler. This is
        # one CPU-side handoff; Target still verifies each request in a single
        # later forward, subject to its running/token capacity.
        if records:
            self.s.update_draft_token_ids(
                DraftTokenIds(
                    record_ids,
                    [list(record["tokens"]) for record in records],
                    source_context_tokens=[
                        record["context_tokens"] for record in records
                    ],
                    context_fingerprints=[
                        record["fingerprint"] for record in records
                    ],
                )
            )

        self.carry = carry
        for record in records:
            self.ready[record["req_id"]] = record
        for record in records:
            self.release(record["req_id"], "ready_acknowledged")
            emit("p2_handoff", **record)

        if set(self.carry) != set(self.leases):
            raise RuntimeError("P2 Carry/lease membership mismatch")
        emit(
            "p2_boundary",
            window=self.window,
            ready=list(self.ready),
            carry=list(self.carry),
            leases=len(self.leases),
            leased_pages=sum(len(blocks) for blocks in self.leases.values()),
        )
        self._p3_window_open = False
        if online:
            self.__dict__.pop("_draft_extension_pending", None)
        self._p3_done = True
        self._p3_ready_seen = False
        self._worker_step_ready_ids = frozenset()
        self._target_selected_ready = set()
        self._worker_boundary_ready_ids.clear()

    def advance(self, model_executed):
        """Advance one Draft step per EngineCore iteration.

        Target and Draft never execute GPU forwards concurrently. EngineCore
        first completes its Target forward (if any), then this hook executes
        one Draft step. The next EngineCore iteration may process AR/Prefill
        before the next Draft step. Ready verification is released only at H.

        Any protocol/Worker failure resets persistent Draft ownership and
        removes partially published candidates before the engine can continue.
        """
        try:
            online = getattr(self, "online_phase_enabled", False)
            if not getattr(self, "_p3_window_open", False):
                if online:
                    self.reconcile()
                    if model_executed and self.online_continue_target():
                        return
                if not self.begin_window(model_executed):
                    return

            if not online and self._p3_steps >= self.horizon:
                self.finish_window()
                return

            advanced = self.advance_one_step()
            if advanced and (
                (online and self._online_end_reason is not None)
                or (not online and self._p3_steps == self.horizon)
            ):
                self.finish_window()
        except BaseException:
            try:
                self.reset()
            except BaseException as cleanup_error:
                raise RuntimeError(
                    "P2 advance failed and ownership-safe reset also failed"
                ) from cleanup_error
            raise
