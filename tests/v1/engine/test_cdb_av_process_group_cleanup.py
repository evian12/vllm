# SPDX-License-Identifier: Apache-2.0
"""Only an owned singleton EngineCore process may destroy global groups."""
from types import SimpleNamespace
from unittest.mock import Mock
import subprocess
import sys

import pytest
import torch.distributed as dist

import vllm.v1.engine.core as core
from vllm.v1.executor.uniproc_executor import (
    ExecutorWithExternalLauncher,
    UniProcExecutor,
)

RUN = core.EngineCoreProc.run_engine_core


def setup_run(monkeypatch, *, failure=None, preexisting=False, world=1, dp=1,
              executor=UniProcExecutor, async_scheduling=False):
    events = []

    def operation(name):
        def call(*args, **kwargs):
            events.append(name)
            if name in (failure or ()):
                raise RuntimeError(name+' failed')
        return call

    engine = SimpleNamespace(run_busy_loop=operation('loop'),
                             shutdown=operation('shutdown'),
                             _send_engine_dead=operation('dead'))

    def construct(*args, **kwargs):
        operation('construct')()
        return engine

    monkeypatch.setattr(core, 'EngineCoreProc', construct)
    monkeypatch.setattr(core, 'DPEngineCoreProc', construct)
    for name in ['maybe_register_config_serialize_by_value', 'set_process_title',
                 'decorate_logs']:
        monkeypatch.setattr(core, name, Mock())
    monkeypatch.setattr(core.signal, 'signal', Mock())
    monkeypatch.setattr(dist, 'is_initialized', lambda: preexisting)
    # raising=False permits the regression to run against the pre-fix source.
    monkeypatch.setattr(core, 'destroy_model_parallel', operation('model'), raising=False)
    monkeypatch.setattr(core, 'destroy_distributed_environment', operation('world'), raising=False)
    config = SimpleNamespace(parallel_config=SimpleNamespace(
        data_parallel_size=dp, world_size=world),kv_transfer_config=None,
        model_config=SimpleNamespace(is_moe=False),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling))
    return events,dict(vllm_config=config,executor_class=executor)


@pytest.mark.parametrize('failure', [(),('loop',),('shutdown',),('construct',),
                                    ('model',),('world',),('shutdown','model','world')])
def test_owned_process_cleanup_attempts_after_each_failure(monkeypatch,failure):
    events,kwargs=setup_run(monkeypatch,failure=failure)
    if failure:
        with pytest.raises(RuntimeError):RUN(**kwargs)
    else:RUN(**kwargs)
    assert events[-2:]==['model','world']
    if 'construct' in failure:
        assert 'shutdown' not in events
    else:
        assert events.index('shutdown')<events.index('model')


@pytest.mark.parametrize('change', [dict(preexisting=True),dict(world=2),dict(dp=2),dict(async_scheduling=True),
    dict(executor=ExecutorWithExternalLauncher),dict(executor=type('OtherUni',(UniProcExecutor,),{}))])
def test_unowned_or_other_executors_are_not_destroyed(monkeypatch,change):
    events,kwargs=setup_run(monkeypatch,**change)
    RUN(**kwargs)
    assert events==['construct','loop','shutdown']


def test_nonzero_original_DP_rank_excludes_global_cleanup(monkeypatch):
    events,kwargs=setup_run(monkeypatch)
    RUN(dp_rank=1,**kwargs)
    assert events==['construct','loop','shutdown']


def test_all_cleanup_failures_preserve_exception_context(monkeypatch):
    events,kwargs=setup_run(monkeypatch,failure=('shutdown','model','world'))
    with pytest.raises(RuntimeError) as info:RUN(**kwargs)
    errors=[];error=info.value
    while error is not None:
        errors.append(str(error));error=error.__context__
    assert errors==['world failed','model failed','shutdown failed']


@pytest.mark.parametrize('preexisting',[False,True])
def test_actual_singleton_Gloo_group_ownership_in_subprocess(tmp_path,preexisting):
    # Real torch resources, isolated from pytest's own global process state.
    code='''
from types import SimpleNamespace
from pathlib import Path
import sys
import torch.distributed as dist
import vllm.v1.engine.core as core
from vllm.v1.executor.uniproc_executor import UniProcExecutor
run=core.EngineCoreProc.run_engine_core
preexisting=sys.argv[1]=='True'
def initialize():
 dist.init_process_group('gloo',rank=0,world_size=1,init_method=Path(sys.argv[2]).as_uri())
if preexisting:initialize()
def construct(*a,**kw):
 if not preexisting:initialize()
 return SimpleNamespace(run_busy_loop=lambda:None,shutdown=lambda:None)
core.EngineCoreProc=construct
core.maybe_register_config_serialize_by_value=lambda:None
core.set_process_title=lambda *a:None
core.decorate_logs=lambda:None
config=SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=1,world_size=1),kv_transfer_config=None,model_config=SimpleNamespace(is_moe=False),scheduler_config=SimpleNamespace(async_scheduling=False))
try:
 run(vllm_config=config,executor_class=UniProcExecutor)
 assert dist.is_initialized()==preexisting,'Wrong singleton Gloo ownership cleanup'
finally:
 if dist.is_initialized():dist.destroy_process_group()
'''
    p=subprocess.run([sys.executable,'-c',code,str(preexisting),str(tmp_path/'rendezvous')],
                     capture_output=True,text=True,timeout=60)
    assert p.returncode==0,p.stdout+p.stderr
