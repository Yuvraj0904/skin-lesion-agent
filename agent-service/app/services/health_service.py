"""Health status service for the FastAPI agent service."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from app.config.settings import Settings
from app.schemas.health import HealthData

_SERVICE_START_MONOTONIC = time.monotonic()


def build_health_status(settings: Settings) -> HealthData:
    """Return structured runtime health information without exposing secrets."""
    uptime = round(time.monotonic() - _SERVICE_START_MONOTONIC, 2)
    return HealthData(
        status="ok",
        service="agent-service",
        environment=settings.environment,
        gemini_model=settings.gemini_model,
        gemini_configured=settings.is_gemini_configured,
        storage_type=settings.storage_type,
        uptime_seconds=uptime,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
