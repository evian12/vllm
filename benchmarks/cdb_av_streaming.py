# SPDX-License-Identifier: Apache-2.0
"""Shared client and latency calculations for CDB-AV streaming comparisons."""

import asyncio
import hashlib
import json
from math import ceil
from collections.abc import AsyncIterable, AsyncIterator, Callable
from pathlib import Path
import random
import time


LATENCY_SCHEMA = "cdb_sse_request_weighted_v3"
LEGACY_LATENCY_SCHEMA = "cdb_token_bearing_sse_v1"
REQUEST_ICL_REQUIRED_SHARE = 0.95


def percentiles(values, *points):
    ordered = sorted(values)
    result = {}
    for point in points:
        if not ordered:
            result[f"p{point}"] = None
            continue
        position = (len(ordered) - 1) * point / 100
        lo = int(position)
        hi = min(lo + 1, len(ordered) - 1)
        result[f"p{point}"] = ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)
    return result


async def sse_events(
    lines: AsyncIterable[bytes],
    clock: Callable[[], float] = time.perf_counter,
) -> AsyncIterator[tuple[float, bytes]]:
    """Timestamp each complete SSE data event once, at its terminating line."""
    data = []
    first_line = True
    async for raw in lines:
        line = raw.rstrip(b"\r\n")
        if first_line:
            line = line.removeprefix(b"\xef\xbb\xbf")
            first_line = False
        if not line:
            if data:
                yield clock(), b"\n".join(data)
                data.clear()
            continue
        field, separator, value = line.partition(b":")
        if field == b"data":
            data.append(value.removeprefix(b" ") if separator else b"")


def content_event(choices, at):
    """Keep one output record per SSE frame. Count generated IDs, including textless tokens."""
    ids, missing = [], False
    has_content = False
    for choice in choices:
        text = choice.get("text")
        tokens = choice.get("token_ids")
        if not text and not tokens:
            continue
        has_content = True
        if not isinstance(tokens, list) or not tokens or any(
            type(token) is not int or token < 0 for token in tokens
        ):
            missing = True
        else:
            ids.extend(tokens)
    if has_content:
        return {"t": at, "n": None if missing else len(ids), "tokens": None if missing else ids}
    return None


def calculate_request_latency(events, output_tokens, elapsed):
    """Use request-relative event times and the recorded completion clock."""
    if elapsed < 0 or output_tokens < 0:
        raise ValueError("Invalid request clocks or output count")
    if any(type(e["n"]) is not int or e["n"] <= 0 for e in events):
        raise ValueError("Missing exact token count in a nonempty SSE event")
    if sum(e["n"] for e in events) != output_tokens:
        raise ValueError("SSE token counts do not match completion usage")
    if any("tokens" in e and (
        not isinstance(e["tokens"], list) or len(e["tokens"]) != e["n"]
        or any(type(token) is not int or token < 0 for token in e["tokens"])
    ) for e in events):
        raise ValueError("Invalid or mismatched server token IDs")
    times = [e["t"] for e in events]
    if (times and not 0 <= times[0] <= times[-1] <= elapsed) or any(
        before > after for before, after in zip(times, times[1:])
    ):
        raise ValueError("SSE event timestamps are out of order")
    first_count = events[0]["n"] if events else 0
    denominator = output_tokens - first_count
    gaps = [after - before for before, after in zip(times, times[1:])]
    return {
        "ttft": times[0] if times else None,
        "tpot": (times[-1] - times[0]) / denominator if denominator else None,
        "icl": gaps,
        "icl_s": percentiles(gaps, 50, 95, 99),
        "e2e": elapsed,
    }


def legacy_delivery_gaps(events, gaps):
    """Reproduce the historical token-weighted delivery SLO metric only."""
    if not events:
        return []
    result = [0.0] * (events[0]["n"] - 1)
    for event, gap in zip(events[1:], gaps, strict=True):
        result.append(gap)
        result.extend([0.0] * (event["n"] - 1))
    return result


def summarize_latency(requests, slo=None):
    """Give each eligible request one observation in the primary metrics."""
    good = [row for row in requests if row["ok"]]
    sizes = [event["n"] for row in good for event in row["token_events"]]
    gaps = [gap for row in good for gap in row["icl"]]
    icl_requests = [row for row in good if row["icl"]]
    per_request = [row["icl_s"]["p95"] for row in icl_requests]
    configured = dict(slo or {})
    item = {
        "latency_s": {
            key: percentiles([row[key] for row in good if row[key] is not None], 50, 95)
            for key in ("ttft", "tpot", "e2e", "scheduled_ttft", "scheduled_e2e")
        },
        "icl_s": percentiles(per_request, 50, 95, 99),
        "pooled_icl_s": percentiles(gaps, 50, 95, 99),
        "icl_aggregation": "Across requests, using each request's ICL P95 as one observation.",
        "latency_coverage": {
            "ttft_requests": sum(row["ttft"] is not None for row in good),
            "tpot_requests": sum(row["tpot"] is not None for row in good),
            "icl_requests": len(icl_requests),
            "icl_intervals": len(gaps),
            "e2e_requests": len(good),
        },
        "tokens_per_sse_event": {
            "events": len(sizes),
            "mean": sum(sizes) / len(sizes) if sizes else None,
            **percentiles(sizes, 50, 95),
        },
        "request_icl": {
            "eligible_requests": len(icl_requests),
            "not_applicable_requests": len(good) - len(icl_requests),
            "per_request_p95_s": percentiles(per_request, 50, 95, 99),
            "threshold_s": None,
            "threshold_source": None,
            "requests_p95_at_or_below_threshold": None,
            "requests_with_required_interval_share_at_or_below_threshold": None,
            "required_interval_share": REQUEST_ICL_REQUIRED_SHARE,
        },
        # Historical consumers keep their metric name and threshold.
        "delivery_itl_s": percentiles(
            [gap for row in good for gap in row["delivery_itl"]], 50, 95
        ),
        "itl_s": percentiles([gap for row in good for gap in (row["itl"] or [])], 50, 95),
        "itl_coverage_requests": sum(row["itl_exact"] for row in good),
        "slo_thresholds_s": configured,
        "slo_compliance": None,
    }
    item["latency_s"]["icl"] = item["icl_s"]
    if "ttft" in configured or "delivery_itl" in configured:
        ttft_line = configured.get("ttft")
        delivery_line = configured.get("delivery_itl")
        legacy_gaps = [gap for row in good for gap in row["delivery_itl"]]
        ttft_pass = sum(row["ttft"] is not None and row["ttft"] <= ttft_line for row in good) if ttft_line is not None else None
        legacy_joint = None
        if ttft_line is not None and delivery_line is not None:
            legacy_delivery_pass = [
                sum(gap <= delivery_line for gap in row["delivery_itl"])
                >= ceil(REQUEST_ICL_REQUIRED_SHARE * len(row["delivery_itl"]))
                for row in good
            ]
            joint_requests = [
                row for row, passed in zip(good, legacy_delivery_pass, strict=True)
                if passed and row["ttft"] is not None and row["ttft"] <= ttft_line
            ]
            legacy_joint = len(joint_requests)
        else:
            legacy_delivery_pass = joint_requests = None
        item["slo_compliance"] = {
            "ttft_request_share": ttft_pass / len(good) if ttft_pass is not None and good else None,
            "legacy_delivery_itl_interval_share": (
                sum(gap <= delivery_line for gap in legacy_gaps) / len(legacy_gaps)
                if delivery_line is not None and legacy_gaps else None
            ),
            "legacy_joint_request_share": legacy_joint / len(good) if legacy_joint is not None and good else None,
            "legacy_delivery_itl_request_share": (
                sum(legacy_delivery_pass) / len(good) if legacy_delivery_pass is not None and good else None
            ),
            "legacy_joint_requests": legacy_joint,
            "legacy_joint_output_tokens": (
                sum(row["output_tokens"] for row in joint_requests) if joint_requests is not None else None
            ),
        }
    # Use a supplied ICL threshold or show the same existing delivery threshold
    # as a diagnostic comparison line without changing legacy SLO arithmetic.
    threshold_key = "icl" if "icl" in configured else "delivery_itl"
    if threshold_key in configured:
        threshold = configured[threshold_key]
        icl = item["request_icl"]
        icl["threshold_s"] = threshold
        icl["threshold_source"] = (
            "configured_icl" if threshold_key == "icl" else "existing_delivery_itl_comparison_line"
        )
        icl["requests_p95_at_or_below_threshold"] = sum(value <= threshold for value in per_request)
        icl["requests_with_required_interval_share_at_or_below_threshold"] = sum(
            sum(gap <= threshold for gap in row["icl"]) >= ceil(REQUEST_ICL_REQUIRED_SHARE * len(row["icl"]))
            for row in icl_requests
        )
        icl["request_p95_pass_share"] = (
            icl["requests_p95_at_or_below_threshold"] / len(icl_requests) if icl_requests else None
        )
        icl["request_interval_share_pass_rate"] = (
            icl["requests_with_required_interval_share_at_or_below_threshold"] / len(icl_requests)
            if icl_requests else None
        )
    return item


def with_latency(row):
    """Recompute a saved request without replacing any logged event clocks."""
    if not row["ok"]:
        return row
    if "token_events" not in row:
        raise ValueError("Archive has no per-event token records")
    elapsed = row["completed_at"] - row["dispatch"]
    if abs(elapsed - row["e2e"]) > 1e-7:
        raise ValueError("Archived completion clocks do not reproduce E2E")
    events = row["token_events"]
    latency = calculate_request_latency(events, row["output_tokens"], elapsed)
    gaps = latency["icl"]
    exact = bool(events) and all(event["n"] == 1 for event in events)
    legacy = legacy_delivery_gaps(events, gaps)
    return dict(
        row, **latency, chunk_gaps=gaps, itl_exact=exact, itl=gaps if exact else None,
        delivery_itl=legacy, delivery_itl_p95=percentiles(legacy, 95)["p95"],
    )


def make_plan(rows, kind, level, count, seed, arrival_window, open_requests):
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    if kind == "closed":
        return [dict(index=i, source=indices[i % len(indices)], at=None) for i in range(count)]
    plan, at = [], 0.0
    while True:
        at += rng.expovariate(level)
        if open_requests is None and at >= arrival_window:
            break
        i = len(plan)
        plan.append(dict(index=i, source=indices[i % len(indices)], at=at))
        if open_requests is not None and len(plan) >= open_requests:
            break
    return plan


async def run(
    base, rows, family, kind, level, n, seed, dest, smoke=False, slo=None,
    arrival_window=60, open_requests=None,
):
    """Run the unchanged workload/submission protocol against any of the arms."""
    import aiohttp

    dest = Path(dest)
    dest.mkdir(exist_ok=False)
    plan = make_plan(rows, kind, level, n, seed, arrival_window, open_requests)
    plan_path = dest / "plan.json"
    plan_path.write_text(json.dumps(plan))
    results = []
    wall_start, start = time.time(), time.perf_counter()
    cursor = 0
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30)
    async with aiohttp.ClientSession(
        timeout=timeout, connector=aiohttp.TCPConnector(limit=0)
    ) as session:
        async def request(entry):
            source = rows[entry["source"]]
            cap = min(source["max_tokens"], 32) if smoke else source["max_tokens"]
            body = dict(
                model="target", prompt=source["prompt_ids"][family], max_tokens=cap,
                temperature=0, seed=seed, ignore_eos=True, stream=True,
                stream_options={"include_usage": True}, return_token_ids=True,
                top_p=1, top_k=-1,
                request_id=f"baseline-{hashlib.sha256(str(dest).encode()).hexdigest()[:12]}-{entry['index']}",
            )
            events, texts = [], []
            usage = response_id = finish = error = None
            done = False
            dispatch = time.perf_counter()
            try:
                async with session.post(base + "/v1/completions", json=body) as response:
                    if response.status != 200:
                        raise RuntimeError(f"HTTP {response.status}: " + (await response.text())[:500])
                    async for now, value in sse_events(response.content, time.perf_counter):
                        if value == b"[DONE]":
                            done = True
                            break
                        if not value:
                            continue
                        obj = json.loads(value)
                        response_id = obj.get("id", response_id)
                        if obj.get("usage"):
                            usage = obj["usage"]
                        choices = obj.get("choices", [])
                        event = content_event(choices, now - dispatch)
                        if event is not None:
                            events.append(event)
                        for choice in choices:
                            finish = choice.get("finish_reason") or finish
                            texts.append(choice.get("text") or "")
                if not done or usage is None or usage["completion_tokens"] != cap or not events:
                    raise RuntimeError("Incomplete stream, missing usage, or token budget mismatch")
            except Exception as exc:
                error = str(exc)
            end = time.perf_counter()
            first = events[0]["t"] if events else None
            scheduled = entry["at"]
            row = dict(
                latency_schema=LATENCY_SCHEMA, response_id=response_id, index=entry["index"],
                source_id=source["id"], ok=error is None, error=error, scheduled=scheduled,
                dispatch=dispatch - start, completed_at=end - start, e2e=end - dispatch,
                dispatch_lag=None if scheduled is None else dispatch - start - scheduled,
                scheduled_e2e=None if scheduled is None else end - start - scheduled,
                scheduled_ttft=None if scheduled is None or first is None else dispatch - start + first - scheduled,
                output_tokens=usage["completion_tokens"] if usage else 0, requested_tokens=cap,
                finish_reason=finish, token_events=events, text="".join(texts),
            )
            try:
                row = with_latency(row)
            except ValueError as exc:
                row.update(ok=False, error=str(exc))
            results.append(row)
            with (dest / "requests.jsonl").open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

        async def worker():
            nonlocal cursor
            while cursor < len(plan):
                entry = plan[cursor]
                cursor += 1
                await request(entry)

        if kind == "closed":
            await asyncio.gather(*(worker() for _ in range(level)))
        else:
            pending = []
            for entry in plan:
                await asyncio.sleep(max(0, start + entry["at"] - time.perf_counter()))
                pending.append(asyncio.create_task(request(entry)))
            await asyncio.gather(*pending)

    finished = time.perf_counter() - start
    first_dispatch = min((row["dispatch"] for row in results), default=0.0)
    last_completion = max((row["completed_at"] for row in results), default=finished)
    elapsed = last_completion - first_dispatch
    good = [row for row in results if row["ok"]]
    produced = sum(row["output_tokens"] for row in good)
    arrival = plan[-1]["at"] if open_requests is not None and plan else arrival_window
    lag = percentiles([row["dispatch_lag"] for row in results if row["dispatch_lag"] is not None], 50, 95)
    summary = dict(
        latency_schema=LATENCY_SCHEMA, requests=len(plan), completed=len(good),
        failed=len(results) - len(good), elapsed_s=elapsed, measurement_start_wall=wall_start,
        first_dispatch_wall=wall_start + first_dispatch, last_completion_wall=wall_start + last_completion,
        first_dispatch_s=first_dispatch, last_completion_s=last_completion,
        drain_s=max(0.0, last_completion - arrival) if kind == "open" else None,
        output_tokens=produced, throughput_tok_s=produced / elapsed if elapsed > 0 else None,
        open_requests=open_requests if kind == "open" else None,
        arrival_window_s=arrival if kind == "open" else None,
        open_workload=("finite_request_poisson" if open_requests is not None else "fixed_window_poisson")
        if kind == "open" else None,
        dispatch_lag_s=lag, arrival_timing_qualified=kind == "closed" or (
            lag["p95"] is not None and lag["p95"] <= .01
        ),
        event_clock="Monotonic seconds from request submission, at completed SSE data frame.",
        request_clock="dispatch and completed_at are monotonic seconds from measurement start.",
        itl_definition="Legacy SLO only. Token IDs in one SSE event carry the same receive time.",
        plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(), smoke=smoke,
    )
    summary.update(summarize_latency(results, slo))
    compliance = summary["slo_compliance"]
    if elapsed > 0 and compliance and compliance["legacy_joint_requests"] is not None:
        compliance["legacy_joint_goodput_req_s"] = compliance["legacy_joint_requests"] / elapsed
        compliance["legacy_joint_goodput_tok_s"] = compliance["legacy_joint_output_tokens"] / elapsed
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
