"""Orchestration service for image validation, quality checks, preprocessing, and features."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

from fastapi import UploadFile

from app.config.settings import Settings
from app.schemas.images import (
    AreaFeaturesSchema,
    AsymmetryFeaturesSchema,
    BlurAssessmentSchema,
    BorderFeaturesSchema,
    BrightnessAssessmentSchema,
    ChannelStatsSchema,
    ColorVariationFeaturesSchema,
    IlluminationAssessmentSchema,
    ImageFeaturesData,
    ImagePreprocessData,
    ImageQualityData,
    ImageValidationSchema,
    SegmentationSummarySchema,
    ShapeFeaturesSchema,
)
from app.tools.image_exceptions import ImageProcessingError
from app.tools.image_features import ChannelStats, analyze_visual_features
from app.tools.image_preprocessing import preprocess_image
from app.tools.image_quality import QualityThresholds, assess_image_quality
from app.tools.image_validation import (
    ImageValidationLimits,
    ImageValidationMetadata,
    validate_and_decode_image,
)

T = TypeVar("T")

_UPLOAD_READ_CHUNK_BYTES = 64 * 1024


class BoundedImageExecutor:
    """Bounded worker pool with strict slot accounting and cooperative cancellation.

    A capacity slot covers both executing workers and a finite number of queued jobs
    (``max_workers + max_queue``). A slot is only released after the underlying worker
    future actually finishes or is cancelled prior to execution—never prematurely when
    the awaiting coroutine times out.
    """

    def __init__(self, max_workers: int = 2, max_queue: int = 4) -> None:
        self._max_workers = max(1, int(max_workers))
        self._max_queue = max(0, int(max_queue))
        self._max_total = self._max_workers + self._max_queue
        self._pool = ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="image-worker",
        )
        self._lock = threading.Lock()
        self._in_flight = 0
        self._closed = False

    @property
    def max_capacity(self) -> int:
        return self._max_total

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def _release_slot_locked(self, state: dict[str, bool]) -> None:
        if state["released"]:
            return
        state["released"] = True
        if self._in_flight > 0:
            self._in_flight -= 1

    def _release_slot(self, state: dict[str, bool]) -> None:
        with self._lock:
            self._release_slot_locked(state)

    async def run(self, fn: Callable[[], T]) -> T:
        cancel_event = threading.Event()
        slot_state = {"released": False}

        with self._lock:
            if self._closed:
                raise ImageProcessingError(
                    code="SERVICE_UNAVAILABLE",
                    message="Image processing worker pool is shutting down.",
                    status_code=503,
                )
            if self._in_flight >= self._max_total:
                raise ImageProcessingError(
                    code="SERVICE_BUSY",
                    message="Image processing capacity is temporarily full. Please retry shortly.",
                    status_code=503,
                )
            self._in_flight += 1

            def _guarded_task() -> T:
                try:
                    if cancel_event.is_set():
                        raise ImageProcessingError(
                            code="PROCESSING_CANCELLED",
                            message="Image processing request was cancelled before execution.",
                            status_code=504,
                        )
                    return fn()
                finally:
                    self._release_slot(slot_state)

            try:
                cf_future = self._pool.submit(_guarded_task)
            except RuntimeError as exc:
                self._release_slot_locked(slot_state)
                raise ImageProcessingError(
                    code="SERVICE_UNAVAILABLE",
                    message="Image processing worker pool is unavailable.",
                    status_code=503,
                ) from exc
            except Exception:
                self._release_slot_locked(slot_state)
                raise

        # Ensures slot release even if the queued future is cancelled before running.
        cf_future.add_done_callback(lambda _fut: self._release_slot(slot_state))

        loop = asyncio.get_running_loop()
        aio_future = asyncio.wrap_future(cf_future, loop=loop)
        try:
            return await aio_future
        except asyncio.CancelledError:
            cancel_event.set()
            cf_future.cancel()
            raise

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._pool.shutdown(wait=False, cancel_futures=True)


async def read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file in fixed-size chunks while enforcing a hard byte cap."""
    chunks: list[bytes] = []
    total_bytes = 0

    try:
        while True:
            chunk = await upload.read(_UPLOAD_READ_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise ImageProcessingError(
                    code="FILE_TOO_LARGE",
                    message=(
                        f"Uploaded image exceeds the maximum permitted size of "
                        f"{max_bytes} bytes."
                    ),
                    status_code=413,
                )
            chunks.append(chunk)
    finally:
        await upload.close()

    if total_bytes == 0:
        raise ImageProcessingError(
            code="EMPTY_FILE",
            message="Uploaded image file is empty.",
            status_code=400,
        )

    return b"".join(chunks)


def _validation_limits_from_settings(settings: Settings) -> ImageValidationLimits:
    return ImageValidationLimits(
        max_file_bytes=settings.max_upload_bytes,
        min_dimension=settings.image_min_dimension,
        max_dimension=settings.image_max_dimension,
        max_pixels=settings.image_max_pixels,
    )


def _quality_thresholds_from_settings(settings: Settings) -> QualityThresholds:
    return QualityThresholds(
        blur_poor_threshold=settings.image_blur_threshold,
        blur_warning_threshold=settings.image_blur_warning_threshold,
        brightness_dark_threshold=settings.image_brightness_dark_threshold,
        brightness_bright_threshold=settings.image_brightness_bright_threshold,
        underexposed_ratio_threshold=settings.image_underexposed_ratio_threshold,
        overexposed_ratio_threshold=settings.image_overexposed_ratio_threshold,
        illumination_std_threshold=settings.image_illumination_std_threshold,
        illumination_range_threshold=settings.image_illumination_range_threshold,
        analysis_max_dimension=settings.image_preprocess_max_dimension,
    )


def _to_validation_schema(meta: ImageValidationMetadata) -> ImageValidationSchema:
    return ImageValidationSchema(
        detected_format=meta.detected_format,
        declared_filename_extension=meta.declared_filename_extension,
        declared_content_type=meta.declared_content_type,
        file_size_bytes=meta.file_size_bytes,
        sha256=meta.sha256,
        width=meta.width,
        height=meta.height,
        pixel_count=meta.pixel_count,
        original_channels=meta.original_channels,
        original_bit_depth=meta.original_bit_depth,
        had_alpha_channel=meta.had_alpha_channel,
        color_space=meta.color_space,
        warnings=list(meta.warnings),
    )


def _to_channel_stats_schema(stats: ChannelStats | None) -> ChannelStatsSchema | None:
    if stats is None:
        return None
    return ChannelStatsSchema(
        mean=stats.mean,
        std=stats.std,
        min_value=stats.min_value,
        max_value=stats.max_value,
    )


def _run_quality_sync(
    data: bytes,
    *,
    filename: str | None,
    content_type: str | None,
    settings: Settings,
) -> ImageQualityData:
    validated = validate_and_decode_image(
        data,
        limits=_validation_limits_from_settings(settings),
        filename=filename,
        content_type=content_type,
    )
    quality = assess_image_quality(
        validated.image_bgr,
        thresholds=_quality_thresholds_from_settings(settings),
    )
    combined_warnings = list(validated.metadata.warnings) + list(quality.warnings)
    return ImageQualityData(
        validation=_to_validation_schema(validated.metadata),
        overall_status=quality.overall_status,
        blur=BlurAssessmentSchema(
            status=quality.blur.status,
            laplacian_variance=quality.blur.laplacian_variance,
            finding=quality.blur.finding,
        ),
        brightness=BrightnessAssessmentSchema(
            status=quality.brightness.status,
            mean=quality.brightness.mean,
            median=quality.brightness.median,
            std=quality.brightness.std,
            min_value=quality.brightness.min_value,
            max_value=quality.brightness.max_value,
            underexposed_ratio=quality.brightness.underexposed_ratio,
            overexposed_ratio=quality.brightness.overexposed_ratio,
            finding=quality.brightness.finding,
        ),
        illumination=IlluminationAssessmentSchema(
            status=quality.illumination.status,
            grid_rows=quality.illumination.grid_rows,
            grid_cols=quality.illumination.grid_cols,
            regional_means=list(quality.illumination.regional_means),
            regional_mean_std=quality.illumination.regional_mean_std,
            regional_mean_range=quality.illumination.regional_mean_range,
            coefficient_of_variation=quality.illumination.coefficient_of_variation,
            finding=quality.illumination.finding,
        ),
        warnings=combined_warnings,
        analyzed_width=quality.analyzed_width,
        analyzed_height=quality.analyzed_height,
        downscaled_for_analysis=quality.downscaled_for_analysis,
        thresholds_used=quality.thresholds_used,
        processing_time_ms=quality.processing_time_ms,
        disclaimer=quality.disclaimer,
    )


def _run_preprocess_sync(
    data: bytes,
    *,
    filename: str | None,
    content_type: str | None,
    settings: Settings,
) -> ImagePreprocessData:
    validated = validate_and_decode_image(
        data,
        limits=_validation_limits_from_settings(settings),
        filename=filename,
        content_type=content_type,
    )
    preprocessed = preprocess_image(
        validated.image_bgr,
        max_dimension=settings.image_preprocess_max_dimension,
        convert_to_rgb=True,
    )
    meta = preprocessed.metadata
    return ImagePreprocessData(
        validation=_to_validation_schema(validated.metadata),
        original_width=meta.original_width,
        original_height=meta.original_height,
        original_channels=meta.original_channels,
        original_aspect_ratio=meta.original_aspect_ratio,
        original_color_space=meta.original_color_space,
        output_width=meta.output_width,
        output_height=meta.output_height,
        output_channels=meta.output_channels,
        output_aspect_ratio=meta.output_aspect_ratio,
        aspect_ratio_delta=meta.aspect_ratio_delta,
        output_color_space=meta.output_color_space,
        was_resized=meta.was_resized,
        scale_factor=meta.scale_factor,
        resize_strategy=meta.resize_strategy,
        interpolation=meta.interpolation,
        channel_order_converted=meta.channel_order_converted,
        original_preserved=meta.original_preserved,
        output_dtype=meta.output_dtype,
        normalization_range=meta.normalization_range,
        rgb_channel_means_normalized=meta.rgb_channel_means_normalized,
        rgb_channel_stds_normalized=meta.rgb_channel_stds_normalized,
        processing_time_ms=meta.processing_time_ms,
    )


def _run_features_sync(
    data: bytes,
    *,
    filename: str | None,
    content_type: str | None,
    settings: Settings,
) -> ImageFeaturesData:
    validated = validate_and_decode_image(
        data,
        limits=_validation_limits_from_settings(settings),
        filename=filename,
        content_type=content_type,
    )
    # Keep BGR order for OpenCV Lab/HSV conversions and avoid unnecessary RGB copy
    preprocessed = preprocess_image(
        validated.image_bgr,
        max_dimension=settings.image_preprocess_max_dimension,
        convert_to_rgb=False,
    )
    features = analyze_visual_features(preprocessed.image_bgr)
    combined_warnings = list(validated.metadata.warnings) + list(features.warnings)
    if preprocessed.metadata.was_resized:
        combined_warnings.append(
            f"Feature measurements were computed in pixel units of an aspect-preserving "
            f"resized image ({preprocessed.metadata.output_width}x"
            f"{preprocessed.metadata.output_height} pixels, original "
            f"{preprocessed.metadata.original_width}x{preprocessed.metadata.original_height})."
        )

    return ImageFeaturesData(
        validation=_to_validation_schema(validated.metadata),
        overall_reliability=features.overall_reliability,
        segmentation=SegmentationSummarySchema(
            status=features.segmentation_status,
            method=features.segmentation_method,
            is_reliable=features.segmentation_is_reliable,
            mask_pixel_count=features.segmentation_mask_pixels,
            image_area_fraction=features.segmentation_area_fraction,
            border_touch_fraction=features.segmentation_border_touch_fraction,
            foreground_background_delta_e=features.segmentation_delta_e_separation,
            competing_regions_detected=features.segmentation_competing_regions,
            failure_reason=features.segmentation_failure_reason,
        ),
        asymmetry=AsymmetryFeaturesSchema(
            status=features.asymmetry.status,
            method=features.asymmetry.method,
            horizontal_flip_asymmetry=features.asymmetry.horizontal_flip_asymmetry,
            vertical_flip_asymmetry=features.asymmetry.vertical_flip_asymmetry,
            combined_asymmetry_index=features.asymmetry.combined_asymmetry_index,
            principal_axis_angle_deg=features.asymmetry.principal_axis_angle_deg,
            reason=features.asymmetry.reason,
        ),
        border=BorderFeaturesSchema(
            status=features.border.status,
            contour_area_px2=features.border.contour_area_px2,
            perimeter_px=features.border.perimeter_px,
            convex_hull_area_px2=features.border.convex_hull_area_px2,
            convex_hull_perimeter_px=features.border.convex_hull_perimeter_px,
            circularity=features.border.circularity,
            solidity=features.border.solidity,
            convexity=features.border.convexity,
            reason=features.border.reason,
        ),
        color_variation=ColorVariationFeaturesSchema(
            status=features.color_variation.status,
            lab_l=_to_channel_stats_schema(features.color_variation.lab_l),
            lab_a=_to_channel_stats_schema(features.color_variation.lab_a),
            lab_b=_to_channel_stats_schema(features.color_variation.lab_b),
            hsv_hue_circular_mean_deg=features.color_variation.hsv_hue_circular_mean_deg,
            hsv_hue_circular_variance=features.color_variation.hsv_hue_circular_variance,
            hsv_saturation=_to_channel_stats_schema(features.color_variation.hsv_saturation),
            hsv_value=_to_channel_stats_schema(features.color_variation.hsv_value),
            lab_color_spread_std=features.color_variation.lab_color_spread_std,
            distinct_quantized_color_bins=features.color_variation.distinct_quantized_color_bins,
            reason=features.color_variation.reason,
        ),
        shape=ShapeFeaturesSchema(
            status=features.shape.status,
            bbox_x_px=features.shape.bbox_x_px,
            bbox_y_px=features.shape.bbox_y_px,
            bbox_width_px=features.shape.bbox_width_px,
            bbox_height_px=features.shape.bbox_height_px,
            bbox_aspect_ratio=features.shape.bbox_aspect_ratio,
            extent=features.shape.extent,
            equivalent_diameter_px=features.shape.equivalent_diameter_px,
            major_axis_px=features.shape.major_axis_px,
            minor_axis_px=features.shape.minor_axis_px,
            elongation_ratio=features.shape.elongation_ratio,
            unit=features.shape.unit,
            reason=features.shape.reason,
        ),
        area=AreaFeaturesSchema(
            status=features.area.status,
            pixel_area=features.area.pixel_area,
            contour_area_px2=features.area.contour_area_px2,
            image_total_pixels=features.area.image_total_pixels,
            image_area_fraction=features.area.image_area_fraction,
            area_unit=features.area.area_unit,
            physical_scale_calibrated=features.area.physical_scale_calibrated,
            physical_area_mm2=features.area.physical_area_mm2,
            physical_diameter_mm=features.area.physical_diameter_mm,
            calibration_note=features.area.calibration_note,
            reason=features.area.reason,
        ),
        warnings=combined_warnings,
        analyzed_width=features.analyzed_width,
        analyzed_height=features.analyzed_height,
        was_downscaled_for_analysis=preprocessed.metadata.was_resized,
        processing_time_ms=features.processing_time_ms,
        disclaimer=features.disclaimer,
    )


async def run_image_quality_pipeline(
    upload: UploadFile,
    *,
    settings: Settings,
    executor: BoundedImageExecutor,
) -> ImageQualityData:
    raw_bytes = await read_upload_bounded(upload, settings.max_upload_bytes)
    filename = upload.filename
    content_type = upload.content_type
    return await executor.run(
        lambda: _run_quality_sync(
            raw_bytes,
            filename=filename,
            content_type=content_type,
            settings=settings,
        )
    )


async def run_image_preprocessing_pipeline(
    upload: UploadFile,
    *,
    settings: Settings,
    executor: BoundedImageExecutor,
) -> ImagePreprocessData:
    raw_bytes = await read_upload_bounded(upload, settings.max_upload_bytes)
    filename = upload.filename
    content_type = upload.content_type
    return await executor.run(
        lambda: _run_preprocess_sync(
            raw_bytes,
            filename=filename,
            content_type=content_type,
            settings=settings,
        )
    )


async def run_image_feature_analysis_pipeline(
    upload: UploadFile,
    *,
    settings: Settings,
    executor: BoundedImageExecutor,
) -> ImageFeaturesData:
    raw_bytes = await read_upload_bounded(upload, settings.max_upload_bytes)
    filename = upload.filename
    content_type = upload.content_type
    return await executor.run(
        lambda: _run_features_sync(
            raw_bytes,
            filename=filename,
            content_type=content_type,
            settings=settings,
        )
    )
