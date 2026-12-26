"""Integration tests for FastAPI health check, middleware ordering, body caps, and rate limiting."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api.middleware import InMemoryRateLimitMiddleware, RequestGuardMiddleware
from app.config.settings import load_settings
from app.factory import create_app


def _create_test_client(rate_limit: int = 60, max_upload_mb: int = 10) -> TestClient:
    settings = load_settings(
        {
            "ENVIRONMENT": "test",
            "GEMINI_API_KEY": "test-non-placeholder-key",
            "GEMINI_MODEL": "gemini-2.5-flash",
            "ALLOWED_ORIGINS": "http://localhost:5000",
            "STORAGE_TYPE": "local",
            "STORAGE_LOCAL_DIR": "./storage",
            "RATE_LIMIT_REQUESTS_PER_MINUTE": str(rate_limit),
            "MAX_UPLOAD_SIZE_MB": str(max_upload_mb),
            "LOG_LEVEL": "WARNING",
        }
    )
    app = create_app(settings)
    return TestClient(app)


def _assert_security_headers(response) -> None:
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert response.headers["cache-control"] == "no-store"
    assert "x-request-id" in response.headers


def test_health_endpoint_returns_expected_payload_and_headers() -> None:
    client = _create_test_client()
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["status"] == "ok"
    assert body["data"]["service"] == "agent-service"
    assert body["data"]["gemini_configured"] is True
    _assert_security_headers(response)


def test_health_rejects_unexpected_query_params_with_request_id() -> None:
    client = _create_test_client()
    response = client.get("/health?unexpected=true", headers={"X-Request-Id": "req-12345678"})

    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["request_id"] == "req-12345678"
    assert response.headers["x-request-id"] == "req-12345678"
    _assert_security_headers(response)


def test_unknown_route_and_invalid_method_return_structured_errors() -> None:
    client = _create_test_client()

    not_found = client.get("/unknown-route")
    assert not_found.status_code == 404
    assert not_found.json()["error"]["code"] == "RESOURCE_NOT_FOUND"
    assert not_found.json()["error"]["request_id"] == not_found.headers["x-request-id"]
    _assert_security_headers(not_found)

    method_not_allowed = client.post("/health")
    assert method_not_allowed.status_code == 405
    assert method_not_allowed.json()["error"]["code"] == "METHOD_NOT_ALLOWED"
    _assert_security_headers(method_not_allowed)


def test_rate_limit_enforced_with_consistent_request_id_and_security_headers() -> None:
    client = _create_test_client(rate_limit=2)

    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 200

    limited = client.get("/health", headers={"X-Request-Id": "limit-check-01"})
    assert limited.status_code == 429
    body = limited.json()
    assert body["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    assert body["error"]["request_id"] == "limit-check-01"
    assert limited.headers["x-request-id"] == "limit-check-01"
    _assert_security_headers(limited)


def test_invalid_and_oversized_content_length_rejected() -> None:
    client = _create_test_client(max_upload_mb=1)

    invalid_cl = client.post("/health", headers={"Content-Length": "-5"})
    assert invalid_cl.status_code == 400
    assert invalid_cl.json()["error"]["code"] == "INVALID_CONTENT_LENGTH"
    _assert_security_headers(invalid_cl)

    too_large_cl = client.post("/health", headers={"Content-Length": str(2 * 1024 * 1024)})
    assert too_large_cl.status_code == 413
    assert too_large_cl.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
    _assert_security_headers(too_large_cl)


@pytest.mark.anyio
async def test_streamed_body_without_content_length_enforces_size_limit() -> None:
    async def echo_app(scope, receive, send):
        request = Request(scope, receive)
        await request.body()
        response = JSONResponse({"ok": True})
        await response(scope, receive, send)

    guarded = RequestGuardMiddleware(
        echo_app,
        max_request_bytes=64,
        request_timeout_seconds=5,
    )

    chunks = [
        {"type": "http.request", "body": b"a" * 40, "more_body": True},
        {"type": "http.request", "body": b"b" * 40, "more_body": False},
    ]

    async def chunked_receive():
        return chunks.pop(0) if chunks else {"type": "http.disconnect"}

    sent_messages = []

    async def capture_send(message):
        sent_messages.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/stream-test",
        "headers": [],  # Intentionally omit Content-Length
        "client": ("127.0.0.1", 12345),
    }

    await guarded(scope, chunked_receive, capture_send)

    start_msg = next(msg for msg in sent_messages if msg["type"] == "http.response.start")
    body_msg = next(msg for msg in sent_messages if msg["type"] == "http.response.body")
    payload = json.loads(body_msg["body"].decode("utf-8"))

    assert start_msg["status"] == 413
    assert payload["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert payload["error"]["request_id"] is not None


@pytest.mark.anyio
async def test_rate_limiter_bounds_tracked_clients() -> None:
    async def ok_app(scope, receive, send):
        response = JSONResponse({"ok": True})
        await response(scope, receive, send)

    limiter = InMemoryRateLimitMiddleware(
        ok_app,
        max_requests_per_minute=10,
        max_tracked_clients=5,
    )

    async def noop_receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def noop_send(_msg):
        return None

    for idx in range(12):
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/health",
            "headers": [],
            "client": (f"10.0.0.{idx}", 1000 + idx),
        }
        await limiter(scope, noop_receive, noop_send)

    assert len(limiter._hits) <= 5


@pytest.mark.anyio
async def test_request_timeout_returns_504_with_request_id_and_headers() -> None:
    async def slow_app(scope, receive, send):
        await asyncio.sleep(0.5)
        response = JSONResponse({"ok": True})
        await response(scope, receive, send)

    guarded = RequestGuardMiddleware(
        slow_app,
        max_request_bytes=1024,
        request_timeout_seconds=0.05,
    )

    sent_messages = []

    async def noop_receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def capture_send(message):
        sent_messages.append(message)

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/slow",
        "headers": [(b"x-request-id", b"timeout-check-01")],
        "client": ("127.0.0.1", 12345),
    }

    await guarded(scope, noop_receive, capture_send)

    start_msg = next(msg for msg in sent_messages if msg["type"] == "http.response.start")
    body_msg = next(msg for msg in sent_messages if msg["type"] == "http.response.body")
    payload = json.loads(body_msg["body"].decode("utf-8"))

    assert start_msg["status"] == 504
    assert payload["error"]["code"] == "REQUEST_TIMEOUT"
    assert payload["error"]["request_id"] == "timeout-check-01"


@pytest.mark.anyio
async def test_request_guard_applies_longer_timeout_only_to_agent_analyze() -> None:
    async def medium_slow_app(scope, receive, send):
        _ = (scope, receive)
        await asyncio.sleep(0.12)
        response = JSONResponse({"ok": True})
        await response(scope, receive, send)

    guarded = RequestGuardMiddleware(
        medium_slow_app,
        max_request_bytes=1024,
        request_timeout_seconds=0.05,
        agent_request_timeout_seconds=0.5,
    )

    async def run_path(target_path: str, req_id: str):
        sent = []

        async def noop_receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def capture_send(message):
            sent.append(message)

        scope = {
            "type": "http",
            "method": "POST",
            "path": target_path,
            "headers": [(b"x-request-id", req_id.encode("ascii"))],
            "client": ("127.0.0.1", 12345),
        }
        await guarded(scope, noop_receive, capture_send)
        return next(msg for msg in sent if msg["type"] == "http.response.start")["status"]

    # Non-agent paths stay bound by request_timeout_seconds (0.05s)
    assert await run_path("/api/v1/images/quality", "timeout-img-01") == 504
    assert await run_path("/health", "timeout-hlt-01") == 504
    # /agent/analyze receives agent_request_timeout_seconds (0.5s)
    assert await run_path("/agent/analyze", "timeout-agt-01") == 200
