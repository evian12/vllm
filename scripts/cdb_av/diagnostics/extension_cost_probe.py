"""Inclusive wall-time census; nested spans must not be added together."""
from functools import wraps
from pathlib import Path
import json,os,time


def install(observer):
    root=Path(os.environ['BASELINE_OBSERVE_DIRECTORY']).parent
    prior=observer.PATCHES.get('vllm.v1.engine.core')
    def patch(module):
        if prior:prior(module)
        phases={};last=[0.0]
        def phase():
            p=root/'PHASE'
            return p.read_text().strip() if p.exists() else 'startup'
        def add(name,elapsed):
            d=phases.setdefault(phase(),{}).setdefault(name,dict(calls=0,total_ms=0.0,max_ms=0.0))
            d['calls']+=1;d['total_ms']+=elapsed;d['max_ms']=max(d['max_ms'],elapsed)
        def flush(force=False):
            if force or time.monotonic()-last[0]>1:
                p=root/'COST_CENSUS.json';tmp=p.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(read_only=True,interpretation='Inclusive wall times; RPC includes Worker GPU/wait; nested spans overlap; profiler perturbs timing',phases=phases),indent=2)+'\n');tmp.replace(p);last[0]=time.monotonic()
        original_step=module.EngineCore.step
        @wraps(original_step)
        def step(self,*args,**kw):
            q=getattr(self,'_cdb_persistent',None)
            if q is not None and not getattr(q,'_cost_census_installed',False):
                q._cost_census_installed=True
                rpc=q.rpc
                @wraps(rpc)
                def timed_rpc(operation,payload=None):
                    start=time.perf_counter()
                    try:return rpc(operation,payload)
                    finally:add('rpc_'+operation,(time.perf_counter()-start)*1000)
                q.rpc=timed_rpc
                for method in ['plans','reconcile','target_allocation_fits_kv','draft_allocation_fits_kv','_safe_kv_order','_complete_domain_reservations_fit']:
                    original=getattr(q,method)
                    def timed(*a,_fn=original,_name=method,**k):
                        start=time.perf_counter()
                        try:return _fn(*a,**k)
                        finally:add(_name,(time.perf_counter()-start)*1000)
                    setattr(q,method,timed)
            start=time.perf_counter()
            result=original_step(self,*args,**kw)
            add('engine_step_target',(time.perf_counter()-start)*1000)
            flush()
            return result
        module.EngineCore.step=step
        original_post=module.EngineCore.post_step
        @wraps(original_post)
        def post(self,*args,**kw):
            start=time.perf_counter();result=original_post(self,*args,**kw)
            add('engine_post_step_draft',(time.perf_counter()-start)*1000)
            q=getattr(self,'_cdb_persistent',None)
            flush(q is not None and not q.s.requests)
            return result
        module.EngineCore.post_step=post
    observer.PATCHES['vllm.v1.engine.core']=patch
