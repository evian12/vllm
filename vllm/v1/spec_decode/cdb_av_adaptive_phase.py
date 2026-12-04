# SPDX-License-Identifier: Apache-2.0
"""Learn the measured cost and yield of one more Draft forward."""

from math import prod
from time import monotonic, monotonic_ns, time

from vllm.v1.spec_decode.cdb_av_target_preflight import preview_target


class Samples:
    def __init__(self):
        self.values = {}

    def add(self, key, observation):
        total, count = self.values.get(key, (0.0, 0))
        self.values[key] = (total + observation, count + 1)

    def mean(self, key):
        total, count = self.values.get(key, (0.0, 0))
        return total / count if count else None

    def shape_time(self, rows, has_prefill):
        if not self.values:
            return None
        key = min(self.values, key=lambda k: (k[1] != has_prefill, abs(k[0] - rows)))
        return self.mean(key)


def prefer_target(now_work, now_time, next_work, next_time, draft_time):
    """Compare usable work per service time over the two possible continuations."""
    return now_work * (draft_time + next_time) >= next_work * now_time


class AdaptivePhase:
    def __init__(self, mode):
        self.mode = mode
        self.ready_next = Samples()
        self.committed = Samples()
        self.draft_time = Samples()
        self.target_time = Samples()
        self.wait_time = Samples()
        self._previous = {}
        self._stage_pending = False
        self._target_start = None

    def observe_draft(self, status, admitted, elapsed_ns):
        previous = self._previous
        progress = status["progress"]
        ready = set(status["ready_req_ids"])
        advanced = [rid for rid, k in previous.items() if progress.get(rid) == k + 1]
        for rid in advanced:
            self.ready_next.add(previous[rid], rid in ready)
        # After a boundary, the next forward can also prepare a new row. Time
        # only steps whose complete input batch was visible on the prior step.
        worked = set(status["active_req_ids"]) | set(advanced)
        if previous and worked == previous.keys() and not status.get("prefill_pending"):
            self.draft_time.add((len(worked), self._stage_pending), elapsed_ns / 1e9)
        self._previous = {
            rid: progress.get(rid, 0) for rid in (*status["active_req_ids"], *admitted)
        }
        self._stage_pending = bool(admitted) or bool(status.get("prefill_pending"))

    def start_target(self, output, requests):
        rows = output.num_scheduled_tokens
        if rows:
            verify = output.scheduled_spec_decode_tokens
            prefills = tuple(requests[rid] for rid in rows
                             if rid not in verify and not requests[rid].num_output_tokens)
            self._target_start = (monotonic_ns(), len(rows), bool(prefills), prefills)

    def finish_target(self):
        if self._target_start is not None:
            started, rows, mixed, prefills = self._target_start
            self._target_start = None
            self.target_time.add((rows, mixed), (monotonic_ns() - started) / 1e9)
            now = time()
            for request in prefills:
                if request.num_output_tokens:
                    self.wait_time.add("prefill", max(0.0, now - request.arrival_time))

    def observe_commit(self, proposed, committed, ready_at):
        self.committed.add(proposed, committed)
        self.wait_time.add("verify", max(0.0, monotonic() - ready_at))

    def choose(self, queue, status, admitted):
        active = (*status["active_req_ids"], *admitted)
        if (
            not active or status.get("prefill_pending")
            or not self.committed.values or not self.target_time.values
        ):
            return None
        draft_time = self.draft_time.shape_time(len(active), bool(admitted) or self._stage_pending)
        if draft_time is None:
            return None

        now = preview_target(queue, status)
        if now is None:
            return None
        if not now:
            return False
        if len(now) == queue.s.max_num_running_reqs and all(row[0] == "verify" for row in now):
            return True

        progress = status["progress"]
        candidates = {}
        for rid in active:
            k = progress.get(rid, 0)
            chance = 1.0 if k + 1 == queue.max_k else self.ready_next.mean(k)
            if chance:
                candidates[rid] = (k + 1, chance)
        if not candidates:
            return True

        next_status = dict(
            status,
            ready_req_ids=(*status["ready_req_ids"], *candidates),
            progress={**progress, **{rid: k for rid, (k, _) in candidates.items()}},
        )
        later = preview_target(queue, next_status)
        if later is None:
            return None
        extra = {rid: candidates[rid][1] for kind, rid, _ in later
                 if kind == "verify" and rid in candidates}
        if not extra:
            return True

        now_time = self.target_time.shape_time(len(now), any(kind != "verify" for kind, *_ in now))
        later_time = self.target_time.shape_time(len(later), any(kind != "verify" for kind, *_ in later))
        ready_clock = monotonic()
        prefill_clock = time()

        def work(row):
            kind, rid, tokens = row
            request = queue.s.requests[rid]
            if kind != "verify":
                left = request.num_prompt_tokens - request.num_computed_tokens
                age = max(0.0, prefill_clock - request.arrival_time)
                expected_wait = self.wait_time.mean("prefill") or now_time
                return min(1.0, tokens / max(left, 1)) * (1.0 + age / expected_wait)
            record = queue.ready.get(rid)
            ready_at = record["ready_at"] if record else queue._online_ready_since.get(rid, ready_clock)
            age = max(0.0, ready_clock - ready_at)
            estimated = self.committed.mean(tokens - 1)
            if estimated is None:
                nearest = min(self.committed.values, key=lambda k: abs(k - tokens + 1))
                estimated = min(tokens, self.committed.mean(nearest))
            expected_wait = self.wait_time.mean("verify") or now_time
            return estimated * (1.0 + age / expected_wait)

        now_work = sum(work(row) for row in now)
        chance_any = 1.0 - prod(1.0 - p for p in extra.values())
        common_work = sum(work(row) for row in later if row[1] not in extra)
        expected_work = (1.0 - chance_any) * now_work + chance_any * common_work
        expected_work += sum(extra[row[1]] * work(row) for row in later if row[1] in extra)
        expected_time = (1.0 - chance_any) * now_time + chance_any * later_time
        return prefer_target(now_work, now_time, expected_work, expected_time, draft_time)
