"""Internal FastAPI endpoint for Phase 5 longitudinal same-lesion image comparison."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from pydantic import ValidationError

from app.api.dependencies import (
    extract_verified_user_id,
    get_app_settings,
    get_image_executor,
    require_internal_service_auth,
    validate_no_query_params,
)
from app.config.settings import Settings
from app.schemas.common import ApiSuccessResponse, ErrorResponse
from app.schemas.comparison import (
    ComparisonRequestMetadata,
    LongitudinalComparisonResponseData,
)
from app.services.image_comparison_service import run_longitudinal_comparison_pipeline
from app.services.image_processing_service import BoundedImageExecutor
from app.tools.image_exceptions import ImageProcessingError

router = APIRouter(prefix="/api/v1/comparisons", tags=["comparisons"])

_COMPARISON_ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Invalid metadata, missing confirmation, or corrupted image."},
    401: {"model": ErrorResponse, "description": "Missing or invalid internal service token."},
    403: {"model": ErrorResponse, "description": "Cross-user lesion record access denied."},
    413: {"model": ErrorResponse, "description": "Upload size or image pixel count exceeded limit."},
    415: {"model": ErrorResponse, "description": "Unsupported image format or misleading MIME/extension."},
    422: {"model": ErrorResponse, "description": "Missing file upload or unexpected query params."},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded."},
    503: {"model": ErrorResponse, "description": "Service auth missing or worker capacity exhausted."},
    504: {"model": ErrorResponse, "description": "Request execution timeout exceeded."},
}


def _parse_comparison_metadata(raw_metadata: str) -> ComparisonRequestMetadata:
    if not raw_metadata or not raw_metadata.strip():
        raise ImageProcessingError(
            code="INVALID_COMPARISON_METADATA",
            message="Comparison metadata JSON is required.",
            status_code=400,
        )
    if len(raw_metadata) > 8192:
        raise ImageProcessingError(
            code="INVALID_COMPARISON_METADATA",
            message="Comparison metadata JSON exceeds maximum permitted length.",
            status_code=400,
        )
    try:
        parsed = json.loads(raw_metadata)
    except json.JSONDecodeError as exc:
        raise ImageProcessingError(
            code="INVALID_COMPARISON_METADATA",
            message="Comparison metadata must be valid JSON.",
            status_code=400,
        ) from exc

    if not isinstance(parsed, dict):
        raise ImageProcessingError(
            code="INVALID_COMPARISON_METADATA",
            message="Comparison metadata must be a JSON object.",
            status_code=400,
        )

    try:
        return ComparisonRequestMetadata.model_validate(parsed)
    except ValidationError as exc:
        details = [
            {
                "location": ".".join(str(part) for part in err.get("loc", ())),
                "message": str(err.get("msg", "Invalid metadata field.")),
                "type": str(err.get("type", "validation_error")),
            }
            for err in exc.errors()
        ]
        raise ImageProcessingError(
            code="INVALID_COMPARISON_METADATA",
            message="Comparison metadata validation failed.",
            status_code=400,
            details=details,
        ) from exc


@router.post(
    "/compare",
    response_model=ApiSuccessResponse[LongitudinalComparisonResponseData],
    responses=_COMPARISON_ERROR_RESPONSES,
    dependencies=[
        Depends(validate_no_query_params),
        Depends(require_internal_service_auth),
    ],
    summary="Compare previous and current photographs of the same confirmed lesion",
    description=(
        "Internal service-to-service endpoint requiring ``X-Internal-Service-Token`` and "
        "``X-Authenticated-User-Id``. Independently verifies user ownership, matching lesion "
        "identifiers, distinct record identifiers, and explicit ``user_confirmed_same_lesion=true`` "
        "before running cautious OpenCV alignment and photographic comparison. Never modifies "
        "original images and never claims biological progression or malignancy."
    ),
)
async def compare_lesion_images(
    request: Request,
    previous_file: UploadFile = File(..., description="Previous lesion image (JPEG, PNG, or WebP)."),
    current_file: UploadFile = File(..., description="Current lesion image (JPEG, PNG, or WebP)."),
    metadata: str = Form(..., description="JSON string matching ComparisonRequestMetadata."),
    include_artifacts: bool = Form(
        default=True,
        description="Whether to return base64-encoded labeled visualization PNGs.",
    ),
    settings: Settings = Depends(get_app_settings),
    executor: BoundedImageExecutor = Depends(get_image_executor),
) -> ApiSuccessResponse[LongitudinalComparisonResponseData]:
    parsed_metadata = _parse_comparison_metadata(metadata)
    authenticated_user_id = extract_verified_user_id(request)
    if not authenticated_user_id:
        raise ImageProcessingError(
            code="UNAUTHENTICATED_USER",
            message="X-Authenticated-User-Id header is required for lesion comparison.",
            status_code=401,
        )

    data = await run_longitudinal_comparison_pipeline(
        previous_upload=previous_file,
        current_upload=current_file,
        metadata=parsed_metadata,
        authenticated_user_id=authenticated_user_id,
        settings=settings,
        executor=executor,
        include_artifacts=include_artifacts,
    )
    return ApiSuccessResponse(
        message="Photographic lesion image comparison completed.",
        data=data,
    )
