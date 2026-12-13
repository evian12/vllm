# SPDX-License-Identifier: Apache-2.0
"""Focused correctness tests for CDB-AV accepted-prefix KV reuse."""

import pytest

from vllm.v1.spec_decode.cdb_av_fingerprint import token_fingerprint
from vllm.v1.spec_decode.cdb_av_kv_reuse import (
    reuse_span,
    reuse_span_diagnostic,
)


def make_certificate(old_prefix, drafts, generated):
    return {
        "source_fp": token_fingerprint(old_prefix),
        "drafts": list(drafts),
        "generated": list(generated),
    }


def test_reuse_exact_verified_prefix():
    old_prefix = [1, 2, 3]
    drafts = [10, 11, 12]
    generated = [10, 11, 99]  # Two accepted candidates plus replacement/bonus.
    cached_inputs = old_prefix + drafts[:-1]
    prefix = old_prefix + generated

    assert reuse_span(
        cached_inputs, prefix, old_prefix, drafts,
        make_certificate(old_prefix, drafts, generated),
    ) == (len(old_prefix) + 2, None)


def test_reuse_survives_append_only_target_ar_growth():
    old_prefix = [1, 2, 3]
    drafts = [10, 11, 12]
    generated = [10, 11, 99]
    cached_inputs = old_prefix + drafts[:-1]
    # Target produced two additional ordinary AR tokens after verification.
    prefix = old_prefix + generated + [100, 101]

    assert reuse_span(
        cached_inputs, prefix, old_prefix, drafts,
        make_certificate(old_prefix, drafts, generated),
    ) == (len(old_prefix) + 2, None)


def test_reuse_survives_single_ar_token_growth():
    old_prefix = [1, 2]
    drafts = [7, 8]
    generated = [7, 8, 9]
    cached_inputs = old_prefix + drafts[:-1]
    prefix = old_prefix + generated + [10]

    # With K=2, Draft forwarded only old_prefix + drafts[:-1].
    # The second cached Draft input does not exist, so reuse is bounded
    # by the three materialized input tokens, not old_prefix length + K.
    assert reuse_span(
        cached_inputs, prefix, old_prefix, drafts,
        make_certificate(old_prefix, drafts, generated),
    ) == (len(cached_inputs), None)


def test_reuse_zero_accepted_candidates_keeps_only_old_prefix():
    old_prefix = [1, 2, 3]
    drafts = [10, 11, 12]
    generated = [99]
    cached_inputs = old_prefix + drafts[:-1]
    prefix = old_prefix + generated + [100]

    assert reuse_span(
        cached_inputs, prefix, old_prefix, drafts,
        make_certificate(old_prefix, drafts, generated),
    ) == (len(old_prefix), None)


def test_reuse_full_acceptance_is_bounded_by_materialized_inputs():
    old_prefix = [1, 2, 3]
    drafts = [10, 11, 12]
    generated = drafts + [99]
    cached_inputs = old_prefix + drafts[:-1]
    prefix = old_prefix + generated

    # Draft has materialized K-1 candidate inputs; the last candidate and
    # Target bonus token are not part of this cached input lineage.
    assert reuse_span(
        cached_inputs, prefix, old_prefix, drafts,
        make_certificate(old_prefix, drafts, generated),
    ) == (len(old_prefix) + len(drafts) - 1, None)


def test_divergence_inside_certified_commit_falls_back():
    old_prefix = [1, 2, 3]
    drafts = [10, 11, 12]
    generated = [10, 11, 99]
    cached_inputs = old_prefix + drafts[:-1]
    prefix = old_prefix + [10, 77, 99, 100]

    assert reuse_span(
        cached_inputs, prefix, old_prefix, drafts,
        make_certificate(old_prefix, drafts, generated),
    ) == (0, "commit_prefix")


def test_cached_input_lineage_mismatch_falls_back():
    old_prefix = [1, 2, 3]
    drafts = [10, 11, 12]
    generated = [10, 11, 99]
    cached_inputs = old_prefix + [10, 77]
    prefix = old_prefix + generated

    assert reuse_span(
        cached_inputs, prefix, old_prefix, drafts,
        make_certificate(old_prefix, drafts, generated),
    ) == (0, "cached_input_lineage")


def test_stale_source_fingerprint_falls_back():
    old_prefix = [1, 2, 3]
    drafts = [10, 11, 12]
    generated = [10, 11, 99]
    certificate = make_certificate([1, 2, 4], drafts, generated)

    assert reuse_span(
        old_prefix + drafts[:-1], old_prefix + generated,
        old_prefix, drafts, certificate,
    ) == (0, "provenance")


def test_empty_generated_sequence_falls_back():
    old_prefix = [1, 2, 3]
    drafts = [10, 11, 12]
    certificate = make_certificate(old_prefix, drafts, [])

    assert reuse_span(
        old_prefix + drafts[:-1], old_prefix,
        old_prefix, drafts, certificate,
    ) == (0, "commit_prefix")



@pytest.mark.parametrize(
    ("generated", "prefix", "detail"),
    [
        ([], [1, 7], "generated_missing_or_empty"),
        ([6, 9], [1, 6, 9], "accepted_tokens_differ_from_drafts"),
        ([7, 8, 9, 10], [1, 7, 8, 9, 10],
         "accepted_count_out_of_range"),
        ([7, 9], [1, 7], "target_prefix_shorter_than_certificate"),
        ([7, 9], [1, 7, 8], "target_prefix_diverged_at_2"),
    ],
)
def test_reuse_diagnostic_identifies_commit_prefix_failure(
    generated, prefix, detail
):
    old_prefix = [1]
    drafts = [7, 8]
    cached_inputs = old_prefix + drafts[:-1]
    certificate = make_certificate(old_prefix, drafts, generated)

    result = reuse_span_diagnostic(
        cached_inputs, prefix, old_prefix, drafts, certificate
    )

    assert result == (0, "commit_prefix", detail)
    # Preserve the established public helper contract.
    assert reuse_span(
        cached_inputs, prefix, old_prefix, drafts, certificate
    ) == (0, "commit_prefix")


@pytest.mark.parametrize("length", [0, 1, 15, 16, 17, 255, 256, 2048, 4096])
def test_certified_reuse_matches_materialized_input_scan(length):
    old = list(range(257, 257 + length))
    for k in range(9):
        drafts = list(range(5001, 5001 + k))
        cached = old + drafts[:-1]
        for accepted in range(k + 1):
            # The correction can itself equal the next prediction. It must
            # never extend the accepted input count.
            generated = drafts[:accepted] + [5001 + accepted]
            certificate = make_certificate(old, drafts, generated)
            for suffix in ([], [55, 66]):
                prefix = old + generated + suffix
                common = 0
                for left, right in zip(cached, prefix[:-1]):
                    if left != right:
                        break
                    common += 1
                expected = min(common, len(old) + accepted)
                assert reuse_span_diagnostic(
                    cached, prefix, old, drafts, certificate
                ) == (expected, None, None)


@pytest.mark.parametrize("where", ["cached", "now", "draft", "old"])
def test_certified_reuse_rejects_same_length_mutation(where):
    old = list(range(4096))
    drafts = list(range(4500, 4508))
    cached = old + drafts[:-1]
    generated = drafts[:3] + [5500]
    prefix = old + generated
    certificate = make_certificate(old, drafts, generated)
    target = {"cached": cached, "now": prefix, "draft": drafts, "old": old}[where]
    target[len(target) // 2] += 1
    count, reason, _ = reuse_span_diagnostic(cached, prefix, old, drafts, certificate)
    assert count == 0
    assert reason == {"cached": "cached_input_lineage", "now": "commit_prefix",
                      "draft": "provenance", "old": "provenance"}[where]


@pytest.mark.parametrize("length", [0, 1, 16, 2048, 4096])
def test_scheduler_projection_leaves_worker_lineage_checks_intact(length):
    from vllm.v1.spec_decode.cdb_av_kv_reuse import _PROJECTED_INPUTS

    old = list(range(length))
    for k in range(9):
        drafts = list(range(5001, 5001 + k))
        actual = old + drafts[:-1]
        for accepted in range(k + 1):
            generated = drafts[:accepted] + [6000]
            cert = make_certificate(old, drafts, generated)
            for current in [old + generated, old + generated + [6001], old + [99], []]:
                assert reuse_span_diagnostic(_PROJECTED_INPUTS, current, old, drafts, cert) == (
                    reuse_span_diagnostic(actual, current, old, drafts, cert))
            if actual:
                wrong = list(actual)
                wrong[-1] += 1
                assert reuse_span(wrong, old + generated, old, drafts, cert) == (
                    0, "cached_input_lineage")
            cert["source_fp"] = "wrong"
            assert reuse_span_diagnostic(_PROJECTED_INPUTS, old + generated, old, drafts,
                                         cert)[1] == "provenance"


def test_cycle_service_partitions_nonempty_settlements(monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock
    from vllm.v1.spec_decode import cdb_av_kv_reuse as reuse

    fake = SimpleNamespace(monotonic_ns=lambda: now, time=lambda: now / 1e9)
    log = Mock()
    monkeypatch.setattr(reuse, "time", fake)
    monkeypatch.setattr(reuse, "logger", log)
    meter = reuse._CycleService()
    verify = SimpleNamespace(total_num_scheduled_tokens=4, scheduled_spec_decode_tokens={"r": [1, 2, 3]},
                             num_scheduled_tokens={"r": 4})
    empty = SimpleNamespace(total_num_scheduled_tokens=0)
    mixed = SimpleNamespace(total_num_scheduled_tokens=6, scheduled_spec_decode_tokens={"r": [1, 2, 3]},
                            num_scheduled_tokens={"r": 4, "p": 2})
    meter.scheduled = 0
    now = 1
    meter.dispatch(verify)
    now = 10
    meter.settle(now)
    for i in range(128):
        start = now
        now += 4
        meter.charge("step", start)
        meter.scheduled = now
        now += 1
        meter.dispatch(empty)
        meter.scheduled = now
        now += 2
        meter.dispatch(verify if i else mixed)
        now += 8
        meter.settle(now)
    log.info.assert_called_once()
    record = json.loads(log.info.call_args.args[1])
    assert record["counts"] == {"target": 128, "target_plan": 256, "step": 128}
    assert record["spans_ns"] == {"target": 1024, "target_plan": 384, "step": 512}
    assert record["remaining_ns"] == 0 and record["elapsed_ns"] == 1920
    assert record["shapes"]["prefill_ns"] == 8 and record["shapes"]["verify_1"] == 127
    assert not meter.totals and not meter.counts and not meter.groups
