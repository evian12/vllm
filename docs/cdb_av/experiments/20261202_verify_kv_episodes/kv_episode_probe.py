"""Observe repeated Target KV denials and their impact on real Verify work."""

from collections import Counter
from functools import wraps
import json
import os
from pathlib import Path
import time


def install(observer):
    root = Path(os.environ["BASELINE_OBSERVE_DIRECTORY"]).parent
    key = "vllm.v1.core.sched.scheduler"
    prior = observer.PATCHES.get(key)
    engine_key = "vllm.v1.engine.core"
    prior_engine = observer.PATCHES.get(engine_key)

    def patch(module):
        if prior:
            prior(module)
        old = module.Scheduler.schedule

        @wraps(old)
        def schedule(self, *args, **kwargs):
            queue = getattr(self, "_cdb_p2", None)
            phase_file = root / "PHASE"
            if queue is None or not phase_file.is_file():
                return old(self, *args, **kwargs)
            if not hasattr(queue, "_cdb_kv_episode_probe"):
                queue._cdb_kv_episode_probe = bind(queue)
            begin, finish, _ = queue._cdb_kv_episode_probe
            begin(phase_file.read_text().strip())
            output = old(self, *args, **kwargs)
            finish(output)
            return output

        module.Scheduler.schedule = schedule

    def bind(queue):
        from vllm.v1.spec_decode.cdb_av_kv_progress import progress_after_growth

        original = queue.target_allocation_fits_kv
        phases = {}
        active = {}
        turn = {}

        def begin(phase):
            if active and phase != turn.get("phase"):
                raise RuntimeError("KV episodes survived a completed benchmark phase")
            turn.update(phase=phase, denied={}, began_at=time.monotonic())
            phases.setdefault(phase, dict(counts=Counter(), episodes=[], alternatives=Counter()))

        def extra_pages(request, cost, lookahead, held):
            end = min(queue.s.max_model_len, request.num_computed_tokens + cost + lookahead)
            return max(0, (end + queue.block_size - 1) // queue.block_size - held)

        @wraps(original)
        def fits(request, cost, *, computed=None, lookahead=None):
            allowed = original(request, cost, computed=computed, lookahead=lookahead)
            rid = request.request_id
            if computed is not None or rid not in queue.ready:
                return allowed
            phase = phases[turn["phase"]]
            phase["counts"]["attempted_ready_rows"] += 1
            if allowed:
                return allowed
            claims = tuple(queue._safe_kv_claims())
            target = queue.s.kv_cache_manager.block_pool.get_num_free_blocks()
            draft = queue.draft_pool.get_num_free_blocks()
            pin = queue._live_progress_id(claims)
            margin = 2 * queue.s.max_num_running_reqs
            held = next(c.target for c in claims if c.request_id == rid)
            actual_lookahead = queue.s.num_lookahead_tokens if lookahead is None else lookahead
            pages = extra_pages(request, cost, actual_lookahead, held)
            minimal = extra_pages(request, cost, 0, held)
            ordinary = progress_after_growth(target, draft, claims, rid, target=pages, margin=margin)
            no_lookahead = progress_after_growth(
                target, draft, claims, rid, target=minimal, margin=margin, progress=pin)
            if pages > target:
                reason = "physical"
            elif ordinary is None:
                reason = "no_safe_order"
            else:
                reason = "fixed_finisher"
            denied = turn["denied"]
            denied.setdefault(rid, Counter())[reason] += 1
            phase["counts"]["denied_rows"] += 1
            phase["counts"][reason] += 1
            phase["alternatives"]["without_lookahead_safe_with_pin"] += int(no_lookahead is not None)
            phase["alternatives"]["extra_pages"] += pages
            phase["alternatives"]["minimal_extra_pages"] += minimal
            return allowed

        def finish(output):
            phase = phases[turn["phase"]]
            counts = phase["counts"]
            counts["schedules"] += 1
            capacity = queue.s.max_num_running_reqs
            rows = len(output.num_scheduled_tokens)
            verified = set(output.scheduled_spec_decode_tokens)
            counts["verify_calls"] += bool(verified)
            counts["verify_rows"] += len(verified)
            if turn["denied"]:
                counts["schedules_with_denial"] += 1
                counts["schedules_with_denial_and_zero_forward"] += rows == 0
                if rows < capacity:
                    counts["schedules_with_denial_and_spare_rows"] += 1
                    counts["spare_rows_on_denied_turns"] += capacity - rows
            for rid, reasons in turn["denied"].items():
                item = active.setdefault(rid, dict(started_at=turn["began_at"], checks=0,
                                                  reasons=Counter(), empty_turns=0,
                                                  underfilled_turns=0))
                item["checks"] += sum(reasons.values())
                item["reasons"].update(reasons)
                item["empty_turns"] += rows == 0
                item["underfilled_turns"] += rows < capacity
            for rid in list(active):
                if rid in verified:
                    outcome = "verified"
                elif rid not in queue.s.requests:
                    outcome = "left_scheduler"
                else:
                    continue
                item = active.pop(rid)
                elapsed_ms = (time.monotonic() - item.pop("started_at")) * 1000
                phase["episodes"].append(dict(item, duration_ms=elapsed_ms, outcome=outcome))
        def flush():
            if queue.s.get_num_unfinished_requests() or not turn:
                return
            phase = phases[turn["phase"]]
            for item in active.values():
                elapsed_ms = (time.monotonic() - item.pop("started_at")) * 1000
                phase["episodes"].append(dict(item, duration_ms=elapsed_ms, outcome="left_scheduler"))
            active.clear()
            dst = root / f"VERIFY_KV_EPISODES_{turn['phase']}.json"
            if dst.exists():
                return
            stage = dst.with_suffix(".tmp")
            stage.write_text(json.dumps(phase, indent=2) + "\n")
            stage.replace(dst)

        queue.target_allocation_fits_kv = fits
        return begin, finish, flush

    def patch_engine(module):
        if prior_engine:
            prior_engine(module)
        old = module.EngineCore.post_step

        @wraps(old)
        def post_step(self, *args, **kwargs):
            result = old(self, *args, **kwargs)
            queue = getattr(self.scheduler, "_cdb_p2", None)
            if queue is not None and hasattr(queue, "_cdb_kv_episode_probe"):
                queue._cdb_kv_episode_probe[2]()
            return result

        module.EngineCore.post_step = post_step

    observer.PATCHES[key] = patch
    observer.PATCHES[engine_key] = patch_engine
