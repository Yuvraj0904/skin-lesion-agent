"""Health endpoint Pydantic schemas."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class HealthQueryParams(BaseModel):
    """Strict query parameter schema for GET /health (forbids unexpected params)."""

    model_config = ConfigDict(extra="forbid")


class HealthData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    service: str
    environment: str
    gemini_model: str
    gemini_configured: bool
    storage_type: str
    uptime_seconds: float
    timestamp: str
