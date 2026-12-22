"""Orchestration service for Phase 5 longitudinal lesion image comparison."""

from __future__ import annotations

from fastapi import UploadFile

from app.config.settings import Settings
from app.schemas.comparison import (
    ComparisonRequestMetadata,
    LongitudinalComparisonResponseData,
)
from app.services.image_processing_service import (
    BoundedImageExecutor,
    _quality_thresholds_from_settings,
    _validation_limits_from_settings,
    read_upload_bounded,
)
from app.tools.image_comparison import compare_lesion_images_sync


async def run_longitudinal_comparison_pipeline(
    *,
    previous_upload: UploadFile,
    current_upload: UploadFile,
    metadata: ComparisonRequestMetadata,
    authenticated_user_id: str | None,
    settings: Settings,
    executor: BoundedImageExecutor,
    include_artifacts: bool = True,
) -> LongitudinalComparisonResponseData:
    """Read both uploaded images safely and execute comparison on the bounded worker pool."""
    previous_bytes = await read_upload_bounded(previous_upload, settings.max_upload_bytes)
    previous_filename = previous_upload.filename
    previous_content_type = previous_upload.content_type

    current_bytes = await read_upload_bounded(current_upload, settings.max_upload_bytes)
    current_filename = current_upload.filename
    current_content_type = current_upload.content_type

    return await executor.run(
        lambda: compare_lesion_images_sync(
            previous_bytes=previous_bytes,
            previous_filename=previous_filename,
            previous_content_type=previous_content_type,
            current_bytes=current_bytes,
            current_filename=current_filename,
            current_content_type=current_content_type,
            metadata=metadata,
            authenticated_user_id=authenticated_user_id,
            validation_limits=_validation_limits_from_settings(settings),
            quality_thresholds=_quality_thresholds_from_settings(settings),
            preprocess_max_dimension=settings.image_preprocess_max_dimension,
            include_artifacts=include_artifacts,
        )
    )
