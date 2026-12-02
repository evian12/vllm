from pathlib import Path
import json
from types import SimpleNamespace as S

from vllm.v1.spec_decode.cdb_av_kv_safety import KVClaim
from kv_episode_probe import install


def test_repeated_denials_are_one_episode(tmp_path: Path, monkeypatch):
    destination = tmp_path / "observer"
    monkeypatch.setenv("BASELINE_OBSERVE_DIRECTORY", str(destination))
    (tmp_path / "PHASE").write_text("measurement")

    class Scheduler:
        max_num_running_reqs = 2
        max_model_len = 128
        num_lookahead_tokens = 8

        def __init__(self):
            self.requests = {"ready": S(request_id="ready", num_computed_tokens=13)}
            q = S(s=self, ready=self.requests.copy(), block_size=16, accepted=False)
            q.target_allocation_fits_kv = lambda *args, **kwargs: q.accepted
            q._safe_kv_claims = lambda: [KVClaim("ready", 1, 0, 2, 0)]
            q._live_progress_id = lambda claims: "ready"
            self.kv_cache_manager = S(block_pool=S(get_num_free_blocks=lambda: 5))
            q.draft_pool = S(get_num_free_blocks=lambda: 5)
            self._cdb_p2 = q

        def get_num_unfinished_requests(self):
            return len(self.requests)

        def schedule(self):
            if self._cdb_p2.target_allocation_fits_kv(self.requests["ready"], 3):
                return S(num_scheduled_tokens={"ready": 3}, scheduled_spec_decode_tokens={"ready": [1, 2]})
            return S(num_scheduled_tokens={}, scheduled_spec_decode_tokens={})

    class Core:
        def __init__(self, scheduler):
            self.scheduler = scheduler

        def post_step(self):
            self.scheduler.requests.clear()

    hooks = S(PATCHES={})
    install(hooks)
    hooks.PATCHES["vllm.v1.core.sched.scheduler"](S(Scheduler=Scheduler))
    hooks.PATCHES["vllm.v1.engine.core"](S(EngineCore=Core))
    s = Scheduler()
    assert not s.schedule().num_scheduled_tokens
    assert not s.schedule().num_scheduled_tokens
    s._cdb_p2.accepted = True
    assert s.schedule().num_scheduled_tokens == {"ready": 3}
    Core(s).post_step()
    data = json.loads((tmp_path / "VERIFY_KV_EPISODES_measurement.json").read_text())
    assert data["counts"]["denied_rows"] == data["counts"]["schedules_with_denial_and_zero_forward"] == 2
    assert data["counts"]["verify_calls"] == 1
    assert len(data["episodes"]) == 1
    assert data["episodes"][0]["checks"] == data["episodes"][0]["empty_turns"] == 2
    assert data["episodes"][0]["outcome"] == "verified"
