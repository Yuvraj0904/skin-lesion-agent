"""Pure-ASGI security, payload-size, timeout, and bounded rate-limiting middleware."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections import OrderedDict, deque

from fastapi import status
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.schemas.common import ErrorDetail, ErrorResponse
from app.utils.redaction import sanitize_request_path

logger = logging.getLogger("agent_service.http")
_REQUEST_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")

SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "strict-origin-when-cross-origin"),
    ("Cache-Control", "no-store"),
)


class _BodyTooLargeError(Exception):
    """Internal signal raised when streamed request bytes exceed max_request_bytes."""


def apply_security_headers(headers: MutableHeaders, request_id: str | None) -> None:
    """Attach baseline security headers and correlation ID consistently to every response."""
    if request_id:
        headers["X-Request-Id"] = request_id
    for header_name, header_value in SECURITY_HEADERS:
        headers.setdefault(header_name, header_value)


def _build_error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str | None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorDetail(code=code, message=message, request_id=request_id)
    )
    response = JSONResponse(status_code=status_code, content=body.model_dump())
    apply_security_headers(response.headers, request_id)
    return response


class RequestGuardMiddleware:
    """Pure ASGI middleware enforcing request IDs, streamed body limits, timeouts, and headers.

    Timeout limitation: ``asyncio.wait_for`` cancels the coroutine at ``await`` suspension points.
    Synchronous CPU-bound work on the event loop or uncooperative threads cannot be preempted by
    asyncio cancellation alone; Phase 3+ image/CV operations must use bounded worker pools and
    cooperative cancellation alongside reverse-proxy timeouts.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_request_bytes: int,
        request_timeout_seconds: int,
        agent_request_timeout_seconds: int | None = None,
    ) -> None:
        self.app = app
        self.max_request_bytes = max_request_bytes
        self.request_timeout_seconds = request_timeout_seconds
        self.agent_request_timeout_seconds = (
            agent_request_timeout_seconds
            if agent_request_timeout_seconds is not None
            else request_timeout_seconds
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        incoming_id = headers.get("x-request-id", "")
        request_id = incoming_id if _REQUEST_ID_PATTERN.match(incoming_id) else str(uuid.uuid4())
        scope.setdefault("state", {})["request_id"] = request_id

        raw_path = scope.get("path", "")
        effective_max_bytes = (
            self.max_request_bytes * 2
            if raw_path in ("/api/v1/comparisons/compare", "/agent/analyze")
            else self.max_request_bytes
        )
        if raw_path == "/api/v1/reports/pdf":
            # Two bounded photographs as base64 plus the signed-map PNG and metadata.
            effective_max_bytes = self.max_request_bytes * 3
        effective_timeout_seconds = (
            self.agent_request_timeout_seconds
            if raw_path == "/agent/analyze"
            else self.request_timeout_seconds
        )

        content_length = headers.get("content-length")
        if content_length is not None:
            try:
                declared_bytes = int(content_length)
            except ValueError:
                response = _build_error_response(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    code="INVALID_CONTENT_LENGTH",
                    message="Invalid Content-Length header.",
                    request_id=request_id,
                )
                await response(scope, receive, send)
                return

            if declared_bytes < 0:
                response = _build_error_response(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    code="INVALID_CONTENT_LENGTH",
                    message="Content-Length header must not be negative.",
                    request_id=request_id,
                )
                await response(scope, receive, send)
                return

            if declared_bytes > effective_max_bytes:
                response = _build_error_response(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    code="PAYLOAD_TOO_LARGE",
                    message="Request payload exceeds the maximum permitted size.",
                    request_id=request_id,
                )
                await response(scope, receive, send)
                return

        bytes_received = 0
        response_started = False
        status_code_seen = 500
        start = time.monotonic()

        async def bounded_receive() -> Message:
            nonlocal bytes_received
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                bytes_received += len(chunk)
                if bytes_received > effective_max_bytes:
                    raise _BodyTooLargeError()
            return message

        async def send_with_security_headers(message: Message) -> None:
            nonlocal response_started, status_code_seen
            if message["type"] == "http.response.start":
                response_started = True
                status_code_seen = int(message["status"])
                mutable_headers = MutableHeaders(scope=message)
                apply_security_headers(mutable_headers, request_id)
            await send(message)

        safe_path = sanitize_request_path(scope.get("path", "/"))
        method = scope.get("method", "UNKNOWN")

        try:
            await asyncio.wait_for(
                self.app(scope, bounded_receive, send_with_security_headers),
                timeout=effective_timeout_seconds,
            )
        except _BodyTooLargeError:
            logger.warning(
                "Streamed request exceeded body limit",
                extra={"context": {"request_id": request_id, "method": method, "path": safe_path}},
            )
            if not response_started:
                response = _build_error_response(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    code="PAYLOAD_TOO_LARGE",
                    message="Request payload exceeds the maximum permitted size.",
                    request_id=request_id,
                )
                await response(scope, receive, send)
            return
        except TimeoutError:
            logger.error(
                "Request timed out",
                extra={"context": {"request_id": request_id, "method": method, "path": safe_path}},
            )
            if not response_started:
                response = _build_error_response(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    code="REQUEST_TIMEOUT",
                    message="The request exceeded the server execution timeout.",
                    request_id=request_id,
                )
                await response(scope, receive, send)
            return

        duration_ms = round((time.monotonic() - start) * 1000, 2)
        logger.info(
            "HTTP request processed",
            extra={
                "context": {
                    "request_id": request_id,
                    "method": method,
                    "path": safe_path,
                    "status_code": status_code_seen,
                    "duration_ms": duration_ms,
                }
            },
        )


class InMemoryRateLimitMiddleware:
    """Bounded per-instance sliding-window ASGI rate limiter for exposed endpoints."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_requests_per_minute: int,
        max_tracked_clients: int = 10000,
    ) -> None:
        self.app = app
        self.max_requests = max_requests_per_minute
        self.max_tracked_clients = max_tracked_clients
        self.window_seconds = 60.0
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = asyncio.Lock()

    def _evict_stale_entries(self, cutoff: float) -> None:
        stale_keys = [
            key
            for key, timestamps in self._hits.items()
            if not timestamps or timestamps[-1] < cutoff
        ]
        for key in stale_keys:
            del self._hits[key]

        while len(self._hits) >= self.max_tracked_clients:
            self._hits.popitem(last=False)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        client_host = client[0] if client else "unknown"
        now = time.monotonic()
        cutoff = now - self.window_seconds

        async with self._lock:
            bucket = self._hits.get(client_host)
            if bucket is None:
                if len(self._hits) >= self.max_tracked_clients:
                    self._evict_stale_entries(cutoff)
                bucket = deque()
                self._hits[client_host] = bucket
            else:
                self._hits.move_to_end(client_host)

            while bucket and bucket[0] < cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                request_id = scope.get("state", {}).get("request_id")
                response = _build_error_response(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    code="RATE_LIMIT_EXCEEDED",
                    message="Rate limit exceeded for agent service.",
                    request_id=request_id,
                )
                await response(scope, receive, send)
                return

            bucket.append(now)

        await self.app(scope, receive, send)
