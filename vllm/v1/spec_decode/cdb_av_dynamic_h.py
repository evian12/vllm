# SPDX-License-Identifier: Apache-2.0
"""Bounded early boundaries for completed Draft cohorts, after normal refill."""


def can_seal_completed_window(*, steps, horizon, active_ids, ready_ids,
                              leased_ids, prefill_pending, admitted_ids):
    if (type(steps) is not int or type(horizon) is not int
            or not 0 < steps < horizon or prefill_pending or admitted_ids
            or active_ids):
        return False
    ready, leased = list(ready_ids), list(leased_ids)
    return (bool(ready) and len(set(ready)) == len(ready)
            and len(set(leased)) == len(leased) and set(ready) == set(leased))
