"""Shared FastAPI dependencies for configuration and request validation."""

from __future__ import annotations

import hmac
import re
from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from app.config.settings import Settings
from app.schemas.health import HealthQueryParams
from app.services.history_repository import HistoryRepository
from app.services.image_processing_service import BoundedImageExecutor
from app.services.reference_comparison import ReferenceComparisonProvider
from app.tools.image_exceptions import ImageProcessingError

_AUTHENTICATED_USER_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")


def get_app_settings(request: Request) -> Settings:
    """Retrieve validated Settings instance attached to the FastAPI app state."""
    return request.app.state.settings


def get_image_executor(request: Request) -> BoundedImageExecutor:
    """Retrieve the bounded image-processing executor attached to the FastAPI app state."""
    return request.app.state.image_executor


def get_history_repository(request: Request) -> HistoryRepository:
    """Retrieve the dependency-injected history repository attached to app state."""
    return request.app.state.history_repository


def get_reference_provider(request: Request) -> ReferenceComparisonProvider:
    """Retrieve the dependency-injected reference-image provider attached to app state."""
    return request.app.state.reference_provider


def get_agent_graph(request: Request) -> Any | None:
    """Retrieve optional pre-built/mocked LangGraph workflow attached to app state."""
    return getattr(request.app.state, "agent_graph", None)


def require_internal_service_auth(request: Request) -> None:
    """Verify the trusted backend-to-agent service token using constant-time comparison.

    Fails closed (503) when ``INTERNAL_SERVICE_TOKEN`` is not configured so internal
    orchestration endpoints are never exposed as an unrestricted public Gemini proxy.
    """
    settings: Settings = request.app.state.settings
    if not settings.is_internal_auth_configured or settings.internal_service_token is None:
        raise ImageProcessingError(
            code="SERVICE_AUTH_NOT_CONFIGURED",
            message="Internal service authentication is not configured for this endpoint.",
            status_code=503,
        )

    provided = request.headers.get("x-internal-service-token", "")
    expected = settings.internal_service_token.get_secret_value()
    if not provided or not hmac.compare_digest(
        provided.encode("utf-8"),
        expected.encode("utf-8"),
    ):
        raise ImageProcessingError(
            code="UNAUTHORIZED",
            message="Valid internal service authentication is required.",
            status_code=401,
        )


def extract_verified_user_id(request: Request) -> str | None:
    """Read optional authenticated user ID propagated by a verified backend caller."""
    raw_user_id = request.headers.get("x-authenticated-user-id", "").strip()
    if not raw_user_id:
        return None
    if not _AUTHENTICATED_USER_ID_PATTERN.match(raw_user_id):
        raise ImageProcessingError(
            code="INVALID_AUTHENTICATED_USER_ID",
            message="Authenticated user identifier header has an invalid format.",
            status_code=400,
        )
    return raw_user_id


def validate_no_query_params(request: Request) -> None:
    """Reject unexpected query parameters using strict Pydantic validation."""
    if not request.query_params:
        return
    try:
        HealthQueryParams.model_validate(dict(request.query_params))
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc
