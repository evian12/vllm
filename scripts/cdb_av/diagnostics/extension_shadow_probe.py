"""Read-only Ready coalescing opportunity census; never changes return value."""
from collections import Counter
from functools import wraps
from pathlib import Path
import json, os, time


def install(observer):
    root = Path(os.environ['BASELINE_OBSERVE_DIRECTORY']).parent
    prior = observer.PATCHES.get('vllm.v1.engine.core')
    def patch(module):
        if prior: prior(module)
        original_step = module.EngineCore.step
        @wraps(original_step)
        def step(self, *args, **kw):
            q = getattr(self, '_cdb_persistent', None)
            if q is not None and not getattr(q, '_extension_census_installed', False):
                q._extension_census_installed = True
                original = q.can_defer_ready_target
                phases = {}
                last_write = [0.0]
                def census():
                    actual = original()
                    from vllm.v1.spec_decode.cdb_av_coalesce import can_defer_ready
                    from vllm.v1.request import RequestStatus
                    c = phases.setdefault((root/'PHASE').read_text().strip(), Counter())
                    c['checks'] += 1
                    c['actual_defer'] += bool(actual)
                    c['waiting_checks'] += bool(q.s.waiting)
                    rows=[]
                    for req in q.s.running:
                        record=q.ready.get(req.request_id)
                        expected=record['tokens'] if record is not None else []
                        healthy=(req.status == RequestStatus.RUNNING and not req.is_finished()
                                 and bool(req.num_output_tokens)
                                 and req.num_computed_tokens == req.num_tokens-1
                                 and list(req.spec_token_ids)==list(expected))
                        rows.append((req.request_id,healthy))
                    shadow=can_defer_ready(window_open=getattr(q,'_p3_window_open',False),
                        steps=getattr(q,'_p3_steps',0),horizon=q.horizon,capacity=q.s.max_num_running_reqs,
                        ready_ids=q.ready,worker_ready_ids=getattr(q,'_worker_step_ready_ids',()),
                        leased_ids=q.leases,draft_wait_ids=q.draft_wait,inflight_ids=q.inflight,
                        waiting_count=0,running_rows=rows)
                    if shadow and not actual:
                        c['blocked_only_by_waiting'] += 1
                        c['published_rows_at_opportunity'] += len(q.ready)
                        c['worker_ready_rows_at_opportunity'] += len(q._worker_step_ready_ids)
                        c['remaining_H_ticks_at_opportunity'] += q.horizon-q._p3_steps
                        c['opportunity_at_step_'+str(q._p3_steps)] += 1
                        c['pin_published_at_opportunity'] += getattr(q,'_kv_progress_request_id',None) in q.ready
                        c['refill_demand_denied_at_opportunity'] += not q.target_refill_demand_allows()
                    if time.monotonic()-last_write[0]>1 or not q.s.requests:
                        path=root/'READY_SHADOW.json';tmp=path.with_suffix('.tmp')
                        tmp.write_text(json.dumps(dict(read_only=True,phases=phases),indent=2)+'\n');tmp.replace(path)
                        last_write[0]=time.monotonic()
                    return actual
                q.can_defer_ready_target = census
            return original_step(self,*args,**kw)
        module.EngineCore.step=step
    observer.PATCHES['vllm.v1.engine.core']=patch
