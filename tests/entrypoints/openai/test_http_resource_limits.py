# SPDX-License-Identifier: Apache-2.0
"""Admission/body limits must cover actual ASGI streaming ownership."""
import asyncio
from argparse import Namespace
from dataclasses import asdict
import json
from functools import wraps
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import Request
from starlette.responses import Response, StreamingResponse
import pytest

from vllm.entrypoints.openai.api_server import build_app
from vllm.entrypoints.openai.cli_args import FrontendArgs


def as_sync(function):
    @wraps(function)
    def run(*args,**kwargs):return asyncio.run(function(*args,**kwargs))
    return run


def make_app(requests=1,body=8,timeout=.05):
    args=Namespace(**asdict(FrontendArgs()))
    args.max_http_requests=requests
    args.max_http_request_body_bytes=body
    args.http_request_body_timeout=timeout
    app=build_app(args);state=dict(calls=0,closed=0)
    release=asyncio.Event()
    @app.post('/resource_probe')
    async def probe(request:Request):
        value=await request.body();state['calls']+=1
        if request.query_params.get('mode')=='raise':raise RuntimeError('probe failure')
        if request.query_params.get('mode')=='stream':
            async def events():
                try:
                    yield b'data: first\n\n'
                    await release.wait()
                    yield b'data: [DONE]\n\n'
                finally:state['closed']+=1
            return StreamingResponse(events(),media_type='text/event-stream')
        return Response(value)
    return app,state,release


class Call:
    def __init__(self,app,chunks=(),headers=(),query=b'',path='/resource_probe',method='POST',block_final=False):
        self.app=app;self.queue=asyncio.Queue();self.messages=[];self.reads=0
        self.started=asyncio.Event();self.final=asyncio.Event();self.unblock=asyncio.Event()
        self.block_final=block_final
        self.scope=dict(type='http',asgi={'version':'3.0','spec_version':'2.3'},http_version='1.1',
            method=method,scheme='http',path=path,raw_path=path.encode(),query_string=query,
            headers=list(headers),server=('localhost',80),client=('127.0.0.1',1),root_path='')
        for i,chunk in enumerate(chunks):
            self.queue.put_nowait(dict(type='http.request',body=chunk,more_body=i+1<len(chunks)))
    async def receive(self):
        self.reads+=1
        return await self.queue.get()
    async def send(self,message):
        self.messages.append(message)
        if message['type']=='http.response.body':
            self.started.set()
            if not message.get('more_body',False):
                self.final.set()
                if self.block_final:await self.unblock.wait()
    async def run(self):
        await self.app(self.scope,self.receive,self.send)
    @property
    def status(self):return next(m['status'] for m in self.messages if m['type']=='http.response.start')
    @property
    def body(self):return b''.join(m.get('body',b'') for m in self.messages)


@as_sync
async def test_declared_oversized_body_rejected_before_read_or_handler():
    app,state,_=make_app();c=Call(app,[b'123456789'],[(b'content-length',b'9')])
    await c.run()
    assert c.status==413 and state['calls']==0 and c.reads==0
    assert json.loads(c.body)['error']['code']==413


@as_sync
@pytest.mark.parametrize('headers',[[],[(b'content-length',b'1')]])
async def test_actual_chunk_bytes_enforced_before_handler(headers):
    app,state,_=make_app();c=Call(app,[b'1234',b'56789'],headers)
    await c.run()
    assert c.status==413 and state['calls']==0


@as_sync
async def test_exact_limit_accepted_and_request_credit_reusable():
    app,state,_=make_app()
    for _ in range(3):
        c=Call(app,[b'1234',b'5678']);await c.run()
        assert c.status==200 and c.body==b'12345678'
    assert state['calls']==3


@as_sync
async def test_total_body_deadline_is_not_reset_per_chunk():
    app,state,_=make_app(timeout=.08);c=Call(app)
    c.queue.put_nowait(dict(type='http.request',body=b'a',more_body=True))
    async def deliver():
        await asyncio.sleep(.05)
        c.queue.put_nowait(dict(type='http.request',body=b'b',more_body=True))
        await asyncio.sleep(.05)
        c.queue.put_nowait(dict(type='http.request',body=b'c',more_body=False))
    task=asyncio.create_task(deliver())
    await c.run();await task
    assert c.status==408 and state['calls']==0


@as_sync
async def test_slow_body_times_out_and_returns_credit():
    app,state,_=make_app();c=Call(app)
    await asyncio.wait_for(c.run(),.5)
    assert c.status==408 and state['calls']==0
    next_call=Call(app,[b'ok']);await next_call.run();assert next_call.status==200


@as_sync
async def test_stream_keeps_credit_and_releases_after_completion():
    app,state,release=make_app();stream=Call(app,[b'ok'],query=b'mode=stream')
    task=asyncio.create_task(stream.run())
    try:
        await asyncio.wait_for(stream.started.wait(),1)
        second=Call(app,[b'no']);await second.run()
        assert second.status==503 and second.reads==0 and state['calls']==1
        headers=dict(next(m['headers'] for m in second.messages if m['type']=='http.response.start'))
        assert headers[b'retry-after']==b'1'
        app.state.engine_client=SimpleNamespace(check_health=AsyncMock())
        health=Call(app,[b''],path='/health',method='GET');await health.run()
        assert health.status==200
        metrics=Call(app,[b''],path='/metrics',method='GET');await metrics.run()
        assert metrics.status!=503
        health=Call(app,[b''],path='/version',method='GET');await health.run()
        # /version is charged too;it is not an explicit health bypass.
        assert health.status==503
    finally:
        release.set();await asyncio.wait_for(task,1)
    next_call=Call(app,[b'ok']);await next_call.run()
    assert next_call.status==200 and state['closed']==1


@as_sync
async def test_final_send_must_return_before_credit_release():
    app,state,_=make_app();c=Call(app,[b'ok'],block_final=True)
    task=asyncio.create_task(c.run())
    try:
        await asyncio.wait_for(c.final.wait(),1)
        next_call=Call(app,[b'no']);await next_call.run();assert next_call.status==503
    finally:c.unblock.set();await asyncio.wait_for(task,1)
    next_call=Call(app,[b'ok']);await next_call.run();assert next_call.status==200


@as_sync
async def test_stream_cancellation_releases_credit():
    app,state,_=make_app();c=Call(app,[b'ok'],query=b'mode=stream')
    task=asyncio.create_task(c.run());await asyncio.wait_for(c.started.wait(),1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):await task
    next_call=Call(app,[b'ok']);await next_call.run()
    assert next_call.status==200 and state['closed']==1


@as_sync
async def test_handler_exception_releases_credit():
    app,state,_=make_app();c=Call(app,[b'ok'],query=b'mode=raise')
    with pytest.raises(RuntimeError,match='probe failure'):await c.run()
    next_call=Call(app,[b'ok']);await next_call.run();assert next_call.status==200


@as_sync
async def test_body_disconnect_does_not_invoke_handler_or_leak_credit():
    app,state,_=make_app();c=Call(app);c.queue.put_nowait(dict(type='http.disconnect'))
    await c.run();assert state['calls']==0 and not c.messages
    next_call=Call(app,[b'ok']);await next_call.run();assert next_call.status==200


@pytest.mark.parametrize('key,value',[('max_http_requests',-1),('max_http_request_body_bytes',-1),
    ('http_request_body_timeout',-1),('http_request_body_timeout',float('nan'))])
def test_invalid_limits_fail_at_build(key,value):
    args=Namespace(**asdict(FrontendArgs()));args.max_http_requests=0;args.max_http_request_body_bytes=0;args.http_request_body_timeout=0
    setattr(args,key,value)
    with pytest.raises(ValueError):build_app(args)


@as_sync
async def test_disabled_limits_keep_legacy_body_behavior():
    app,state,_=make_app(0,0,0);c=Call(app,[b'x'*33]);await c.run()
    assert c.status==200 and c.body==b'x'*33


@as_sync
@pytest.mark.parametrize('length',[b'-1',b'invalid'])
async def test_bad_content_length_rejected_before_handler(length):
    app,state,_=make_app();c=Call(app,[b'x'],[(b'content-length',length)])
    await c.run();assert c.status==400 and state['calls']==0


def test_resource_limit_flags_are_available_in_actual_CLI_parser():
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    parser=FrontendArgs.add_cli_args(FlexibleArgumentParser())
    args=parser.parse_args(['--max-http-requests','128',
        '--max-http-request-body-bytes','4194304','--http-request-body-timeout','30'])
    assert (args.max_http_requests,args.max_http_request_body_bytes,args.http_request_body_timeout)==(128,4194304,30)
