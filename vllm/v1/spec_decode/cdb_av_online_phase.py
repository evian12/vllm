# SPDX-License-Identifier: Apache-2.0
"""Phase decisions based on the work left after a committed model step."""

import math
import os


def online_wait_seconds(name, default_ms):
    value = float(os.getenv(name, str(default_ms)))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value / 1_000


def target_reason(
    *, draft_rows, ready_rows, capacity, ready_wait, ready_wait_limit,
    prefill_due,
):
    if not draft_rows:
        return "draft_drained"
    if ready_rows >= capacity:
        return "ready_batch"
    if ready_rows and ready_wait >= ready_wait_limit:
        return "ready_wait"
    if prefill_due and draft_rows < capacity:
        return "prefill_wait"
    return None


class CarryVerifyTimings:
    """Compare the same Verify work in two orders using observed service times."""

    def __init__(self):
        self.draft = {}
        self.verify = {}

    @staticmethod
    def _observe(samples, width, elapsed):
        total, count = samples.get(width, (0, 0))
        samples[width] = total + elapsed, count + 1

    def observe_draft(self, status, elapsed):
        worked = (*status["active_req_ids"], *status["newly_completed_req_ids"])
        if worked and all(status["progress"][rid] > 1 for rid in worked):
            self._observe(self.draft, len(worked), elapsed)

    def observe_verify(self, width, elapsed):
        self._observe(self.verify, width, elapsed)

    def should_widen(self, existing, extra, draft_width):
        together = existing + extra
        estimate = (
            self.draft.get(draft_width), self.verify.get(existing),
            self.verify.get(extra), self.verify.get(together),
        )
        if any(sample is None for sample in estimate):
            return False
        draft, now, later, wide = (total / count for total, count in estimate)
        # Serve the same requests in both alternatives. The first inequality
        # bounds serialized GPU service. The second bounds total commit time
        # from the decision point for the two groups of requests.
        return wide < now + later and together * (draft + wide) < (
            existing * now + extra * (now + draft + later)
        )
