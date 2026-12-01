# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional per-ASGI-worker admission and wire-body resource controls.

An admitted HTTP request owns its credit until the downstream ASGI call exits,
including SSE drain and exception/cancellation cleanup. This is not a bound on
model tokens, engine batch multiplicity, Python RSS or multiple API workers.
"""
import asyncio
from http import HTTPStatus
import json
import math
import threading
import time

from starlette.types import ASGIApp, Receive, Scope, Send


def validate_http_resource_limits(requests: int, body_bytes: int,
                                  body_timeout: float) -> None:
    if requests < 0 or body_bytes < 0 or not math.isfinite(body_timeout) or body_timeout < 0:
        raise ValueError("HTTP resource limits must be finite and nonnegative")


class HTTPResourceLimitsMiddleware:
    def __init__(self, app: ASGIApp, max_requests: int = 0,
                 max_body_bytes: int = 0, body_timeout: float = 0):
        validate_http_resource_limits(max_requests, max_body_bytes, body_timeout)
        self.app = app
        self.max_requests = max_requests
        self.max_body_bytes = max_body_bytes
        self.body_timeout = body_timeout
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0

    async def _reject(self, scope: Scope, send: Send, code: int, message: str):
        body = json.dumps({"error": {"message": message,
            "type": HTTPStatus(code).phrase, "param": None, "code": code}}).encode()
        headers = [(b"content-type", b"application/json"),
                   (b"content-length", str(len(body)).encode())]
        if code == 503:
            headers.append((b"retry-after", b"1"))
        # Rejected bodies are intentionally not drained into application memory.
        if scope.get("http_version", "1.1").startswith("1."):
            headers.append((b"connection", b"close"))
        await send({"type": "http.response.start", "status": code, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        # These two bodyless liveness/telemetry routes remain available at cap.
        if scope["type"] != "http" or (scope["method"] in ("GET", "HEAD")
                and scope["path"] in ("/health", "/metrics")):
            await self.app(scope, receive, send)
            return
        with self._lock:
            admitted = not self.max_requests or self.active < self.max_requests
            if admitted:
                self.active += 1
                self.peak = max(self.peak, self.active)
        if not admitted:
            await self._reject(scope, send, 503, "HTTP request capacity reached")
            return
        try:
            if self.max_body_bytes or self.body_timeout:
                for name, value in scope.get("headers", ()):
                    if name.lower() == b"content-length":
                        try:
                            length = int(value)
                        except ValueError:
                            await self._reject(scope, send, 400, "Invalid Content-Length")
                            return
                        if length < 0:
                            await self._reject(scope, send, 400, "Invalid Content-Length")
                            return
                        if self.max_body_bytes and length > self.max_body_bytes:
                            await self._reject(scope, send, 413, "HTTP request body too large")
                            return
                # Read before routing/JSON parsing/tokenization. This gives chunked
                # bodies the same error contract as Content-Length rejection.
                body = bytearray()
                deadline = time.monotonic() + self.body_timeout if self.body_timeout else None
                while True:
                    try:
                        if deadline is None:
                            message = await receive()
                        else:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise asyncio.TimeoutError
                            message = await asyncio.wait_for(receive(), remaining)
                    except asyncio.TimeoutError:
                        await self._reject(scope, send, 408, "HTTP request body read timed out")
                        return
                    if message["type"] == "http.disconnect":
                        return
                    if message["type"] != "http.request":
                        raise RuntimeError("Unexpected ASGI receive message")
                    chunk = message.get("body", b"")
                    if self.max_body_bytes and len(body) + len(chunk) > self.max_body_bytes:
                        await self._reject(scope, send, 413, "HTTP request body too large")
                        return
                    body.extend(chunk)
                    if not message.get("more_body", False):
                        break
                payload = bytes(body)
                del body
                pending = True
                upstream_receive = receive

                async def replay_body():
                    nonlocal pending, payload
                    if pending:
                        pending = False
                        value = payload
                        payload = b""
                        return {"type": "http.request", "body": value, "more_body": False}
                    return await upstream_receive()

                receive = replay_body
            await self.app(scope, receive, send)
        finally:
            with self._lock:
                self.active -= 1
