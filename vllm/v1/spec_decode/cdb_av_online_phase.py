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
