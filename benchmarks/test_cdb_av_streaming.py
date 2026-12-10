# SPDX-License-Identifier: Apache-2.0
import asyncio
import importlib.util
from pathlib import Path

import pytest


file = Path(__file__).resolve().parent / "cdb_av_streaming.py"
if not file.exists():
    file = next(parent / "benchmarks/cdb_av_streaming.py" for parent in Path(__file__).resolve().parents
                if (parent / "benchmarks/cdb_av_streaming.py").is_file())
spec = importlib.util.spec_from_file_location("cdb_av_streaming_test_module", file)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def tokens(at, count):
    return {"t": at, "n": count, "tokens": list(range(count))}


def test_recompute_uses_first_event_size_and_real_chunk_times():
    result = benchmark.calculate_request_latency(
        [tokens(0.064, 8), tokens(0.128, 8)], 16, 0.15
    )
    assert result["ttft"] == 0.064
    assert result["e2e"] == 0.15
    assert result["tpot"] == pytest.approx(0.008)
    assert result["icl"] == [pytest.approx(0.064)]
    assert result["icl_s"] == {f"p{x}": pytest.approx(0.064) for x in (50, 95, 99)}


def test_one_content_event_has_ttft_but_no_tpot_or_icl():
    result = benchmark.calculate_request_latency([tokens(0.1, 8)], 8, 0.3)
    assert result["ttft"] == 0.1
    assert result["tpot"] is None and result["icl"] == []
    assert all(value is None for value in result["icl_s"].values())


@pytest.mark.parametrize("events", [
    [{"t": 0.1, "n": None, "tokens": None}],
    [{"t": 0.1, "n": 1, "tokens": []}],
    [tokens(0.1, 1)],
    [tokens(0.2, 1), tokens(0.1, 1)],
])
def test_unverifiable_counts_and_out_of_order_events_fail(events):
    with pytest.raises(ValueError):
        benchmark.calculate_request_latency(events, 2, 0.3)


def test_one_timestamp_per_sse_frame_and_no_dispatch_at_partial_eof():
    async def lines():
        for line in (
            b"\xef\xbb\xbf: heartbeat\r\n", b"\r\n", b"event: message\n",
            b'data: {"choices":\r\n', b"data: []}\r\n", b"\r\n",
            b"data: [DONE]\n", b"\n", b"data: unterminated\n",
        ):
            yield line

    async def collect():
        clock = iter([1.0, 2.0]).__next__
        return [row async for row in benchmark.sse_events(lines(), clock)]

    assert asyncio.run(collect()) == [
        (1.0, b'{"choices":\n[]}'), (2.0, b"[DONE]")
    ]


def test_generated_ids_and_text_missing_ids_have_distinct_accounting():
    assert benchmark.content_event([{"text": "", "finish_reason": "length"}], 1.0) is None
    assert benchmark.content_event([{"text": "", "token_ids": [123]}], 1.0)["n"] == 1
    assert benchmark.content_event([{"text": "a", "token_ids": [1]}, {"text": "b", "token_ids": [2]}], 1.0)["tokens"] == [1, 2]
    assert benchmark.content_event([{"text": "a"}], 1.0)["n"] is None


def test_summary_preserves_legacy_slo_but_reports_request_icl_separately():
    raw = dict(
        ok=True, dispatch=2.0, completed_at=2.15, e2e=0.15, output_tokens=16,
        token_events=[tokens(0.064, 8), tokens(0.128, 8)],
        scheduled_ttft=None, scheduled_e2e=None,
    )
    row = benchmark.with_latency(raw)
    summary = benchmark.summarize_latency([row], {"ttft": 0.1, "delivery_itl": 0.04})
    assert summary["tokens_per_sse_event"] == {"events": 2, "mean": 8.0, "p50": 8.0, "p95": 8.0}
    assert summary["icl_s"]["p99"] == pytest.approx(0.064)
    assert summary["slo_compliance"]["legacy_delivery_itl_interval_share"] == pytest.approx(14 / 15)
    assert summary["request_icl"]["threshold_s"] == 0.04
    assert summary["request_icl"]["request_p95_pass_share"] == 0.0
    assert summary["request_icl"]["request_interval_share_pass_rate"] == 0.0
    assert len(row["delivery_itl"]) == 15 and row["icl"] == [pytest.approx(0.064)]


def test_recorded_equal_timestamps_are_observed_icl_not_added_token_zeros():
    row = benchmark.calculate_request_latency([tokens(0.1, 3), tokens(0.1, 2)], 5, 0.2)
    assert row["icl"] == [0]
    assert row["tpot"] == 0


def test_icl_summary_gives_long_short_requests_equal_weight():
    def request(times):
        return benchmark.with_latency(dict(
            ok=True, dispatch=0, completed_at=3, e2e=3, output_tokens=len(times),
            token_events=[tokens(at, 1) for at in times],
            scheduled_ttft=None, scheduled_e2e=None,
        ))

    long = request([i / 100 for i in range(101)])
    short = request([0, 1])
    single_packet = request([0])
    summary = benchmark.summarize_latency([long, short, single_packet])
    assert summary["icl_s"]["p50"] == pytest.approx(.505)
    assert summary["icl_s"]["p95"] == pytest.approx(.9505)
    assert summary["pooled_icl_s"]["p95"] == pytest.approx(.01)
    assert summary["latency_coverage"]["icl_requests"] == 2
    assert summary["latency_coverage"]["tpot_requests"] == 2
    assert summary["request_icl"]["not_applicable_requests"] == 1
