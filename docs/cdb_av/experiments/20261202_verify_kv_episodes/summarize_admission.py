"""Join the prefill admission and Draft execution observations from a finite case."""

from collections import Counter
import json
from pathlib import Path
import statistics
import sys


def summarize(root, phase):
    admission = json.loads((root / f"PREFILL_ADMISSION_{phase}.json").read_text())
    draft = {}
    for path in root.glob("FIRST_DRAFT_FORWARD_*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["phase"] == phase:
                key = row["request_id"], row["event"]
                draft[key] = min(draft.get(key, row["observed_ns"]), row["observed_ns"])
    records = []
    for rid, request in admission["requests"].items():
        admitted = request.get("target_admitted_ns")
        first_forward = draft.get((rid, "forward"))
        first_proposal = draft.get((rid, "proposal"))
        assert admitted is not None and first_forward is not None and first_proposal is not None, rid
        assert request["first_seen_ns"] <= admitted <= first_forward <= first_proposal, rid
        reason = Counter(request["checks"])
        records.append(dict(
            request_id=rid, prompt_tokens=request["prompt_tokens"], checks=dict(reason),
            first_seen_to_admission_ms=(admitted - request["first_seen_ns"]) / 1e6,
            first_denial_to_admission_ms=((admitted - request["first_denial_ns"]) / 1e6
                                          if "first_denial_ns" in request else None),
            target_admission_to_first_draft_ms=(first_forward-admitted) / 1e6,
            target_admission_to_first_proposal_ms=(first_proposal-admitted) / 1e6,
            empty_target_turns_during_denials=request.get("empty_target_turns", 0)))
    assert len(draft) == 2*len(records)
    counts = admission["checks"]
    blocked = [row for row in records if row["checks"]]
    for k in ("draft_demand","cohort_headroom","target_growth_proof"):
        assert sum(row["checks"].get(k,0) for row in records) == counts.get(k,0), k
    return dict(
        requests_traced=len(records), requests_rejected_at_least_once=len(blocked),
        cohort_affected_requests=sum("cohort_headroom" in row["checks"] for row in blocked),
        demand_affected_requests=sum("draft_demand" in row["checks"] for row in blocked),
        proof_affected_requests=sum("target_growth_proof" in row["checks"] for row in blocked),
        checks=counts, first_denial_to_admission_median_ms=(statistics.median(
            row["first_denial_to_admission_ms"] for row in blocked) if blocked else None),
        target_admission_to_first_proposal_median_ms=statistics.median(
            row["target_admission_to_first_proposal_ms"] for row in records),
        records=records)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = {phase: summarize(root, phase) for phase in ("warmup", "measurement")}
    assert result["warmup"]["requests_traced"] == 16 and result["measurement"]["requests_traced"] == 8
    (root / "PREFILL_ADMISSION_AUDIT.json").write_text(json.dumps(result, indent=2) + "\n")
