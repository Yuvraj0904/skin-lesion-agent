"""Shared FastAPI dependencies for configuration and request validation."""

from __future__ import annotations

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from app.config.settings import Settings
from app.schemas.health import HealthQueryParams


def get_app_settings(request: Request) -> Settings:
    """Retrieve validated Settings instance attached to the FastAPI app state."""
    return request.app.state.settings


def validate_no_query_params(request: Request) -> None:
    """Reject unexpected query parameters using strict Pydantic validation."""
    if not request.query_params:
        return
    try:
        HealthQueryParams.model_validate(dict(request.query_params))
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc
