"""Health-check endpoint for the FastAPI agent service."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.dependencies import get_app_settings, validate_no_query_params
from app.config.settings import Settings
from app.schemas.common import ApiSuccessResponse
from app.schemas.health import HealthData
from app.services.health_service import build_health_status

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=ApiSuccessResponse[HealthData],
    dependencies=[Depends(validate_no_query_params)],
    summary="Agent service health check",
)
async def get_health(
    settings: Settings = Depends(get_app_settings),
) -> ApiSuccessResponse[HealthData]:
    health_data = build_health_status(settings)
    return ApiSuccessResponse(
        message="Agent service is healthy.",
        data=health_data,
    )
