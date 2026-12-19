"""Centralized exception handlers returning uniform, non-leaking JSON errors."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.middleware import apply_security_headers
from app.schemas.common import ErrorDetail, ErrorResponse
from app.tools.image_exceptions import ImageProcessingError
from app.utils.redaction import sanitize_request_path

logger = logging.getLogger("agent_service.exceptions")


def _get_request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    request_id = _get_request_id(request)
    safe_path = sanitize_request_path(request.url.path)
    details = [
        {
            "location": ".".join(str(part) for part in err.get("loc", ())),
            "message": str(err.get("msg", "Invalid input.")),
            "type": str(err.get("type", "validation_error")),
        }
        for err in exc.errors()
    ]

    logger.warning(
        "Request validation failed",
        extra={"context": {"request_id": request_id, "path": safe_path, "errors": details}},
    )

    body = ErrorResponse(
        error=ErrorDetail(
            code="VALIDATION_ERROR",
            message="Request validation failed.",
            request_id=request_id,
            details=details,
        )
    )
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content=body.model_dump())


async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    request_id = _get_request_id(request)
    safe_path = sanitize_request_path(request.url.path)
    code_map = {
        status.HTTP_404_NOT_FOUND: "RESOURCE_NOT_FOUND",
        status.HTTP_405_METHOD_NOT_ALLOWED: "METHOD_NOT_ALLOWED",
        status.HTTP_413_CONTENT_TOO_LARGE: "PAYLOAD_TOO_LARGE",
        status.HTTP_429_TOO_MANY_REQUESTS: "RATE_LIMIT_EXCEEDED",
    }
    error_code = code_map.get(exc.status_code, f"HTTP_{exc.status_code}")

    logger.warning(
        "HTTP exception handled",
        extra={
            "context": {
                "request_id": request_id,
                "path": safe_path,
                "status_code": exc.status_code,
            }
        },
    )

    body = ErrorResponse(
        error=ErrorDetail(
            code=error_code,
            message=str(exc.detail),
            request_id=request_id,
        )
    )
    return JSONResponse(status_code=exc.status_code, content=body.model_dump())


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = _get_request_id(request)
    safe_path = sanitize_request_path(request.url.path)
    logger.exception(
        "Unhandled server exception",
        extra={"context": {"request_id": request_id, "path": safe_path}},
    )

    body = ErrorResponse(
        error=ErrorDetail(
            code="INTERNAL_ERROR",
            message="An unexpected internal error occurred.",
            request_id=request_id,
        )
    )
    response = JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=body.model_dump(),
    )
    # Starlette's ServerErrorMiddleware executes outside RequestGuardMiddleware, so attach
    # baseline security headers and correlation ID directly on unhandled 500 responses.
    apply_security_headers(response.headers, request_id)
    return response


async def image_processing_exception_handler(
    request: Request,
    exc: ImageProcessingError,
) -> JSONResponse:
    request_id = _get_request_id(request)
    safe_path = sanitize_request_path(request.url.path)
    logger.warning(
        "Image processing rejected request",
        extra={
            "context": {
                "request_id": request_id,
                "path": safe_path,
                "status_code": exc.status_code,
                "error_code": exc.code,
            }
        },
    )

    body = ErrorResponse(
        error=ErrorDetail(
            code=exc.code,
            message=exc.message,
            request_id=request_id,
            details=exc.details,
        )
    )
    return JSONResponse(status_code=exc.status_code, content=body.model_dump())


def register_exception_handlers(app: FastAPI) -> None:
    """Attach centralized exception handlers to the FastAPI application."""
    app.add_exception_handler(ImageProcessingError, image_processing_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
