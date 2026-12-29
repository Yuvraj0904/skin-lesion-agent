"""FastAPI application factory for the Agentic AI Service."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.exceptions import register_exception_handlers
from app.api.middleware import InMemoryRateLimitMiddleware, RequestGuardMiddleware
from app.api.routes.agent import router as agent_router
from app.api.routes.comparisons import router as comparisons_router
from app.api.routes.health import router as health_router
from app.api.routes.images import router as images_router
from app.api.routes.ml import load_predictor, router as ml_router
from app.api.routes.reports import router as reports_router
from app.config.logging import configure_logging
from app.config.settings import Settings, get_settings
from app.services.history_repository import UnavailableHistoryRepository
from app.services.image_processing_service import BoundedImageExecutor
from app.services.reference_comparison import UnavailableReferenceComparisonProvider


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI instance with security middleware and routes."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    logger = logging.getLogger("agent_service")
    image_executor = BoundedImageExecutor(
        max_workers=resolved_settings.image_processing_max_workers,
        max_queue=resolved_settings.image_processing_max_queue,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            image_executor.shutdown()

    docs_url = None if resolved_settings.is_production else "/docs"
    redoc_url = None if resolved_settings.is_production else "/redoc"
    openapi_url = None if resolved_settings.is_production else "/openapi.json"

    app = FastAPI(
        title="Skin Lesion Agentic AI Service",
        version="0.1.0",
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.image_executor = image_executor
    app.state.predictor = load_predictor(resolved_settings)
    app.state.history_repository = UnavailableHistoryRepository()
    app.state.reference_provider = UnavailableReferenceComparisonProvider()
    app.state.agent_graph = None

    # Middleware execution order (last registered = outermost):
    # CORSMiddleware -> RequestGuardMiddleware (sets request_id, size/timeout, security headers) -> InMemoryRateLimitMiddleware
    app.add_middleware(
        InMemoryRateLimitMiddleware,
        max_requests_per_minute=resolved_settings.rate_limit_requests_per_minute,
        max_tracked_clients=resolved_settings.rate_limit_max_clients,
    )
    app.add_middleware(
        RequestGuardMiddleware,
        max_request_bytes=resolved_settings.max_request_bytes,
        request_timeout_seconds=resolved_settings.request_timeout_seconds,
        agent_request_timeout_seconds=resolved_settings.agent_request_timeout_seconds,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Request-Id"],
    )

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(images_router)
    app.include_router(ml_router)
    app.include_router(comparisons_router)
    app.include_router(agent_router)
    app.include_router(reports_router)

    logger.info(
        "Agent service initialized",
        extra={
            "context": {
                "environment": resolved_settings.environment,
                "gemini_model": resolved_settings.gemini_model,
                "gemini_configured": resolved_settings.is_gemini_configured,
                "storage_type": resolved_settings.storage_type,
            }
        },
    )

    return app
