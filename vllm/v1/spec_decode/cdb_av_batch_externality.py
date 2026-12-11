# SPDX-License-Identifier: Apache-2.0
"""Price the request and GPU effects of a choice between proved Target batches."""

from dataclasses import dataclass
from math import fsum


@dataclass(frozen=True)
class Deadline:
    """Latest useful completion relative to the current decision, in seconds."""

    slack_s: float
    budget_s: float

    def lateness(self, completed_s: float) -> float:
        return max(0.0, completed_s - self.slack_s) / self.budget_s


@dataclass(frozen=True)
class BatchExchange:
    """Same work served by two orders with independently priced handoffs."""

    verify_now_s: float
    prefill_now_s: float
    verify_later_s: float
    prefill_later_s: float
    verify_first_gap_s: float
    mixed_first_gap_s: float

    def evaluate(self, *, shared_verify, deferred_verify, fresh, waiting=()):
        """Measure mixed minus Verify-first effects over both dispatches.

        The caller supplies only immediate alternatives proved on one snapshot.
        Either gap can be zero when another Target executes directly. Later
        dispatches and waiting deadlines can be forecasts. A positive
        lateness delta is service harm. Waiting requests are charged the change
        in the end of the shared work, using their own expected deadlines.
        """
        full_end = self.verify_now_s + self.verify_first_gap_s + self.prefill_later_s
        mix_end = self.prefill_now_s + self.mixed_first_gap_s + self.verify_later_s

        shared = fsum(deadline.lateness(self.prefill_now_s)
                      - deadline.lateness(self.verify_now_s)
                      for deadline in shared_verify)
        displaced = deferred_verify.lateness(mix_end) - deferred_verify.lateness(self.verify_now_s)
        admitted = fresh.lateness(self.prefill_now_s) - fresh.lateness(full_end)
        queued = fsum(deadline.lateness(mix_end) - deadline.lateness(full_end)
                      for deadline in waiting)

        return ExchangeEffect(
            self.prefill_now_s - self.verify_now_s, mix_end - full_end,
            shared, displaced, admitted, queued)


@dataclass(frozen=True)
class ExchangeEffect:
    shared_verify_delay_s: float
    elapsed_delta_s: float
    shared_verify_lateness: float
    displaced_verify_lateness: float
    fresh_prefill_lateness: float
    waiting_lateness: float

    @property
    def service_lateness_delta(self) -> float:
        return fsum((self.shared_verify_lateness, self.displaced_verify_lateness,
                     self.fresh_prefill_lateness, self.waiting_lateness))

    @property
    def mixed_dominates(self) -> bool:
        elapsed = self.elapsed_delta_s
        lateness = self.service_lateness_delta
        return elapsed <= 0 and lateness <= 0 and (elapsed < 0 or lateness < 0)
