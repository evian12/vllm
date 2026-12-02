"""Record live request admission gates and first Draft Forward for a bounded run."""

from collections import Counter
from functools import wraps
import json
import os
from pathlib import Path
import time


def install(observer, bundle_loader=None):
    root = Path(os.environ["BASELINE_OBSERVE_DIRECTORY"]).parent
    scheduler_key = "vllm.v1.core.sched.scheduler"
    engine_key = "vllm.v1.engine.core"
    worker_key = "vllm.v1.spec_decode.cdb_av_kv_reuse"
    prior = {name: observer.PATCHES.get(name) for name in (scheduler_key, engine_key, worker_key)}
    phase_file = root / "PHASE"

    def write_file(name, data):
        path = root / name
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(path)

    def bind(queue):
        admission = queue.target_allocation_fits_kv
        cohort = queue._prefill_cohort_fits
        demand = queue.target_refill_demand_allows
        phases = {}
        turn = {}

        def begin(phase):
            state = phases.setdefault(phase, dict(checks=Counter(), requests={}))
            turn.clear()
            turn.update(phase=phase, state=state, reasons={}, waiting=set(),
                        denied_cohort=set(), allowed=set(), start_ns=time.monotonic_ns())
            for request in queue.s.waiting:
                if not request.num_output_tokens:
                    rid = request.request_id
                    turn["waiting"].add(rid)
                    state["requests"].setdefault(rid, dict(
                        first_seen_ns=turn["start_ns"], checks={}, prompt_tokens=request.num_prompt_tokens))

        def record(request, reason):
            rid = request.request_id
            if request.num_output_tokens:
                return
            turn["state"]["checks"][reason] += 1
            turn["reasons"].setdefault(rid, []).append(reason)

        @wraps(demand)
        def refill_demand():
            allowed = demand()
            if not allowed and turn.get("start_ns") is not None and queue.s.waiting:
                record(queue.s.waiting.peek_request(), "draft_demand")
            return allowed

        @wraps(cohort)
        def prefill_cohort(candidate, claims, target_free, draft_free):
            allowed = cohort(candidate, claims, target_free, draft_free)
            if not allowed and turn.get("start_ns") is not None:
                turn["denied_cohort"].add(candidate.request_id)
            return allowed

        @wraps(admission)
        def target_allocation(request, num_new_tokens, *, computed=None, lookahead=None):
            allowed = admission(request, num_new_tokens, computed=computed, lookahead=lookahead)
            if turn.get("start_ns") is None or computed is None or request.num_output_tokens:
                return allowed
            rid = request.request_id
            if allowed:
                turn["allowed"].add(rid)
                return allowed
            reason = "cohort_headroom" if rid in turn["denied_cohort"] else "target_growth_proof"
            record(request, reason)
            return allowed

        def finish(output):
            state = turn["state"]
            stats = state["checks"]
            stats["scheduler_turns"] += 1
            stats["turns_with_fresh_waiting"] += bool(turn["waiting"])
            active_rows = len(output.num_scheduled_tokens)
            stats["turns_with_fresh_waiting_and_empty_target"] += bool(turn["waiting"] and not active_rows)
            admitted = {request.req_id for request in output.scheduled_new_reqs}
            stats["prefill_gate_pass_without_new_admission"] += len(turn["allowed"] - admitted)
            for rid, reasons in turn["reasons"].items():
                if rid not in state["requests"]:
                    continue
                item = state["requests"][rid]
                item.setdefault("first_denial_ns", turn["start_ns"])
                item["last_denial_ns"] = turn["start_ns"]
                for reason in reasons:
                    item["checks"][reason] = item["checks"].get(reason, 0) + 1
                item["empty_target_turns"] = item.get("empty_target_turns", 0) + int(not active_rows)
            for rid in admitted & state["requests"].keys():
                state["requests"][rid].setdefault("target_admitted_ns", turn["start_ns"])
            turn["start_ns"] = None

        def flush():
            if not turn or queue.s.get_num_unfinished_requests():
                return
            phase = turn["phase"]
            name = f"PREFILL_ADMISSION_{phase}.json"
            if not (root / name).exists():
                write_file(name, phases[phase])

        queue.target_refill_demand_allows = refill_demand
        queue._prefill_cohort_fits = prefill_cohort
        queue.target_allocation_fits_kv = target_allocation
        return begin, finish, flush

    def patch_scheduler(module):
        if prior[scheduler_key]:
            prior[scheduler_key](module)
        original = module.Scheduler.schedule

        @wraps(original)
        def schedule(self, *args, **kwargs):
            queue = getattr(self, "_cdb_p2", None)
            if queue is None or not queue.progress_kv_enabled or not phase_file.is_file():
                return original(self, *args, **kwargs)
            if not hasattr(queue, "_admission_episode_probe"):
                queue._admission_episode_probe = bind(queue)
            begin, finish, _ = queue._admission_episode_probe
            begin(phase_file.read_text().strip())
            output = original(self, *args, **kwargs)
            finish(output)
            return output

        module.Scheduler.schedule = schedule

    def patch_engine(module):
        if prior[engine_key]:
            prior[engine_key](module)
        original = module.EngineCore.post_step

        @wraps(original)
        def post_step(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            queue = getattr(self.scheduler, "_cdb_p2", None)
            probe = getattr(queue, "_admission_episode_probe", None)
            if probe:
                probe[2]()
            return result

        module.EngineCore.post_step = post_step

    def patch_worker(module):
        if prior[worker_key]:
            prior[worker_key](module)
        original = module.ReuseDraftSession._forward
        first_forward = set()
        first_proposal = set()

        @wraps(original)
        def forward(self, ids, positions, cad, last_indices, req_ids, phase):
            result = original(self, ids, positions, cad, last_indices, req_ids, phase)
            if phase_file.is_file():
                observed_ns = time.monotonic_ns()
                forwards = set(req_ids) - first_forward
                proposals = set(req_ids) - first_proposal if last_indices is not None else set()
                if forwards or proposals:
                    first_forward.update(forwards)
                    first_proposal.update(proposals)
                    benchmark_phase = phase_file.read_text().strip()
                    with (root / f"FIRST_DRAFT_FORWARD_{os.getpid()}.jsonl").open("a") as stream:
                        records = (("forward", forwards), ("proposal", proposals))
                        for event, request_ids in records:
                            for rid in sorted(request_ids):
                                stream.write(json.dumps(dict(request_id=rid, observed_ns=observed_ns,
                                                             phase=benchmark_phase, draft_phase=phase,
                                                             event=event)) + "\n")
            return result

        module.ReuseDraftSession._forward = forward

    observer.PATCHES[scheduler_key] = patch_scheduler
    observer.PATCHES[engine_key] = patch_engine
    if bundle_loader is None:
        observer.PATCHES[worker_key] = patch_worker
    else:
        # This bundle's higher-priority finder loads ReuseDraftSession directly.
        previous_reuse_patch = bundle_loader.patch_reuse

        @wraps(previous_reuse_patch)
        def patch_bundle_reuse(module):
            previous_reuse_patch(module)
            patch_worker(module)

        bundle_loader.patch_reuse = patch_bundle_reuse
