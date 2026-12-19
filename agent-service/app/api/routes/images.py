"""FastAPI routes for image quality checking, preprocessing, and visual feature analysis."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.dependencies import (
    get_app_settings,
    get_image_executor,
    validate_no_query_params,
)
from app.config.settings import Settings
from app.schemas.common import ApiSuccessResponse, ErrorResponse
from app.schemas.images import (
    ImageFeaturesData,
    ImagePreprocessData,
    ImageQualityData,
)
from app.services.image_processing_service import (
    BoundedImageExecutor,
    run_image_feature_analysis_pipeline,
    run_image_preprocessing_pipeline,
    run_image_quality_pipeline,
)

router = APIRouter(prefix="/api/v1/images", tags=["images"])

_COMMON_ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Empty, corrupted, or invalid-dimension image."},
    413: {"model": ErrorResponse, "description": "Upload size or image pixel count exceeded limit."},
    415: {"model": ErrorResponse, "description": "Unsupported format or misleading extension/MIME."},
    422: {"model": ErrorResponse, "description": "Missing file upload or unexpected query params."},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded."},
    503: {"model": ErrorResponse, "description": "Image processing capacity exhausted or shutting down."},
    504: {"model": ErrorResponse, "description": "Request execution timeout exceeded."},
}


@router.post(
    "/quality",
    response_model=ApiSuccessResponse[ImageQualityData],
    responses=_COMMON_ERROR_RESPONSES,
    dependencies=[Depends(validate_no_query_params)],
    summary="Assess computational image quality heuristics",
    description=(
        "Validates and decodes an uploaded JPEG, PNG, or WebP image in memory, then computes "
        "configurable blur (Laplacian variance), brightness/exposure, and 3x3 illumination "
        "uniformity heuristics. Passing these checks does not imply medical suitability."
    ),
)
async def check_image_quality(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, or WebP)."),
    settings: Settings = Depends(get_app_settings),
    executor: BoundedImageExecutor = Depends(get_image_executor),
) -> ApiSuccessResponse[ImageQualityData]:
    data = await run_image_quality_pipeline(file, settings=settings, executor=executor)
    return ApiSuccessResponse(
        message="Image quality assessment completed.",
        data=data,
    )


@router.post(
    "/preprocess",
    response_model=ApiSuccessResponse[ImagePreprocessData],
    responses=_COMMON_ERROR_RESPONSES,
    dependencies=[Depends(validate_no_query_params)],
    summary="Preprocess an image and return metadata",
    description=(
        "Validates and decodes an uploaded image without modifying the original bytes, applies "
        "aspect-ratio-preserving downscaling when needed and explicit BGR-to-RGB conversion, "
        "and returns structured preprocessing metadata without raw pixel arrays."
    ),
)
async def preprocess_image_endpoint(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, or WebP)."),
    settings: Settings = Depends(get_app_settings),
    executor: BoundedImageExecutor = Depends(get_image_executor),
) -> ApiSuccessResponse[ImagePreprocessData]:
    data = await run_image_preprocessing_pipeline(file, settings=settings, executor=executor)
    return ApiSuccessResponse(
        message="Image preprocessing completed.",
        data=data,
    )


@router.post(
    "/features",
    response_model=ApiSuccessResponse[ImageFeaturesData],
    responses=_COMMON_ERROR_RESPONSES,
    dependencies=[Depends(validate_no_query_params)],
    summary="Extract experimental image-space visual features",
    description=(
        "Validates and decodes an uploaded image, applies aspect-preserving downscaling and "
        "classical Lab border-referenced Otsu segmentation, and extracts experimental visual "
        "measurements (asymmetry, border geometry, Lab/HSV color statistics, shape, and pixel "
        "area). Does NOT diagnose, classify, produce ABCD scores, or estimate physical size "
        "without calibration."
    ),
)
async def analyze_image_features(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, or WebP)."),
    settings: Settings = Depends(get_app_settings),
    executor: BoundedImageExecutor = Depends(get_image_executor),
) -> ApiSuccessResponse[ImageFeaturesData]:
    data = await run_image_feature_analysis_pipeline(file, settings=settings, executor=executor)
    return ApiSuccessResponse(
        message="Experimental visual feature analysis completed.",
        data=data,
    )
