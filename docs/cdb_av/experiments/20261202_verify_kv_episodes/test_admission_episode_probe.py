import json
from types import SimpleNamespace as S

from admission_episode_probe import install
from summarize_admission import summarize


class Waiting(list):
    def peek_request(self):
        return self[0]


def test_fresh_request_waits_then_reaches_draft(tmp_path, monkeypatch):
    monkeypatch.setenv("BASELINE_OBSERVE_DIRECTORY", str(tmp_path / "observer"))
    (tmp_path / "PHASE").write_text("measurement")

    class Scheduler:
        def __init__(self):
            self.waiting = Waiting([S(request_id="r", num_output_tokens=0, num_prompt_tokens=1200)])
            self.done = False
            self.gate = "demand"
            self._cdb_p2 = S(
                s=self, progress_kv_enabled=True,
                target_refill_demand_allows=lambda: self.gate != "demand",
                _prefill_cohort_fits=lambda *args: self.gate != "cohort",
                target_allocation_fits_kv=self.try_allocate,
            )

        def try_allocate(self, request, cost, *, computed, lookahead):
            assert cost == 180 and computed == 0 and lookahead == 0
            return self._cdb_p2._prefill_cohort_fits(request, (), 10, 10) and self.gate != "proof"

        def schedule(self):
            request = self.waiting.peek_request()
            if (self._cdb_p2.target_refill_demand_allows()
                    and self._cdb_p2.target_allocation_fits_kv(request, 180, computed=0, lookahead=0)):
                self.waiting.pop()
                return S(num_scheduled_tokens={"r": 180}, scheduled_new_reqs=[S(req_id="r")])
            return S(num_scheduled_tokens={}, scheduled_new_reqs=[])

        def get_num_unfinished_requests(self):
            return int(not self.done)

    class Engine:
        def __init__(self, scheduler):
            self.scheduler = scheduler

        def post_step(self):
            return "normal result"

    class Worker:
        def _forward(self, *args):
            return "normal forward"

    observer = S(PATCHES={})
    loaded = []
    bundle = S(patch_reuse=lambda module: loaded.append(module))
    install(observer, bundle)
    observer.PATCHES["vllm.v1.core.sched.scheduler"](S(Scheduler=Scheduler))
    observer.PATCHES["vllm.v1.engine.core"](S(EngineCore=Engine))
    worker_module = S(ReuseDraftSession=Worker)
    bundle.patch_reuse(worker_module)
    assert loaded == [worker_module]
    scheduler = Scheduler()
    for gate in ("demand", "cohort", "proof"):
        scheduler.gate = gate
        assert not scheduler.schedule().num_scheduled_tokens
    scheduler.gate = "allow"
    assert scheduler.schedule().num_scheduled_tokens == {"r": 180}
    worker = Worker()
    assert worker._forward(None, None, None, None, ["r"], "chunk") == "normal forward"
    worker._forward(None, None, None, [0], ["r"], "decode")
    worker._forward(None, None, None, [0], ["r"], "decode")
    scheduler.done = True
    assert Engine(scheduler).post_step() == "normal result"
    rows = [json.loads(line) for path in tmp_path.glob("FIRST_DRAFT_FORWARD_*.jsonl")
            for line in path.read_text().splitlines()]
    assert [row["event"] for row in rows] == ["forward", "proposal"]
    result = summarize(tmp_path, "measurement")
    row, = result["records"]
    assert row["checks"] == {"draft_demand": 1, "cohort_headroom": 1, "target_growth_proof": 1}
    assert row["empty_target_turns_during_denials"] == 3
