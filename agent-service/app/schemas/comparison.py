"""Strict Pydantic v2 schemas for Phase 5 longitudinal lesion image comparison."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ComparisonReliability = Literal["reliable", "limited", "unreliable"]
AlignmentStatus = Literal["succeeded", "unreliable", "failed", "skipped"]
MeasurementAvailability = Literal["measured", "limited", "not_assessable", "unavailable"]


class ComparisonRequestMetadata(BaseModel):
    """Metadata supplied by the authenticated Node.js backend for longitudinal comparison."""

    model_config = ConfigDict(extra="forbid")

    lesion_id: str = Field(..., min_length=1, max_length=128)
    previous_record_id: str = Field(..., min_length=1, max_length=128)
    current_record_id: str = Field(..., min_length=1, max_length=128)
    user_confirmed_same_lesion: bool = Field(
        ...,
        description="Explicit user confirmation that both images show the same physical lesion.",
    )
    previous_lesion_id: str | None = Field(default=None, max_length=128)
    current_lesion_id: str | None = Field(default=None, max_length=128)
    previous_user_id: str | None = Field(default=None, max_length=128)
    current_user_id: str | None = Field(default=None, max_length=128)
    previous_timestamp: str | None = Field(default=None, max_length=64)
    current_timestamp: str | None = Field(default=None, max_length=64)
    comparison_id: str | None = Field(default=None, max_length=128)


class ComparisonImageQualitySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_id: str
    overall_status: Literal["acceptable", "fair", "poor"]
    blur_status: str
    blur_variance: float
    brightness_status: str
    brightness_mean: float
    illumination_status: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    detected_format: str
    sha256: str
    warnings: list[str] = Field(default_factory=list)


class AlignmentReportSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: AlignmentStatus
    method: str = "orb_ransac_homography_v1"
    is_reliable: bool
    keypoints_previous: int = Field(default=0, ge=0)
    keypoints_current: int = Field(default=0, ge=0)
    good_matches: int = Field(default=0, ge=0)
    inlier_matches: int = Field(default=0, ge=0)
    inlier_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    estimated_scale_ratio: float | None = None
    estimated_rotation_deg: float | None = None
    estimated_translation_px: tuple[float, float] | None = None
    aspect_ratio_distortion: float | None = None
    corner_area_ratio: float | None = None
    reason: str | None = None
    warnings: list[str] = Field(default_factory=list)
    note: str = (
        "Mathematical alignment indicates geometric feature correspondence only and does "
        "not prove that two photographs show the same physical lesion."
    )


class ColorDifferenceSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: MeasurementAvailability
    global_luminance_delta_l: float | None = None
    global_color_shift_delta_e: float | None = None
    region_mean_delta_l: float | None = None
    region_mean_delta_a: float | None = None
    region_mean_delta_b: float | None = None
    region_mean_delta_e: float | None = None
    normalized_difference_mean_delta_e: float | None = None
    normalized_difference_p95_delta_e: float | None = None
    high_difference_pixel_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    lighting_compensation_applied: bool = False
    background_reference_used: bool = False
    reason: str | None = None
    note: str = (
        "Photographic color differences are strongly affected by lighting, white balance, "
        "and camera sensors. Lighting-normalized comparisons are not medically equivalent."
    )


class ShapeBoundaryDifferenceSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: MeasurementAvailability
    previous_segmentation_status: str | None = None
    current_segmentation_status: str | None = None
    previous_area_px2: float | None = None
    current_area_px2: float | None = None
    aligned_area_ratio: float | None = None
    previous_circularity: float | None = None
    current_circularity: float | None = None
    circularity_delta: float | None = None
    previous_solidity: float | None = None
    current_solidity: float | None = None
    solidity_delta: float | None = None
    previous_aspect_ratio: float | None = None
    current_aspect_ratio: float | None = None
    aspect_ratio_delta: float | None = None
    mask_iou_after_alignment: float | None = Field(default=None, ge=0.0, le=1.0)
    mask_clipped_after_alignment: bool = False
    previous_preprocess_scale: float | None = None
    current_preprocess_scale: float | None = None
    unit: str = "processed_image_space_pixels_uncalibrated"
    reason: str | None = None
    note: str = (
        "Image-space geometric differences are uncalibrated pixel comparisons and do NOT "
        "establish biological lesion growth, shrinkage, or clinical change."
    )


class PhotographicDifferencesSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scale_difference_detected: bool = False
    resolution_difference_detected: bool = False
    lighting_difference_detected: bool = False
    color_difference: ColorDifferenceSchema
    shape_boundary_difference: ShapeBoundaryDifferenceSchema
    summary_observations: list[str] = Field(default_factory=list)


class ComparisonArtifactsSchema(BaseModel):
    """Base64-encoded PNG comparison artifacts returned strictly on internal service boundary.

    Must NEVER be injected into LLM messages or stored inside MongoDB documents.
    """

    model_config = ConfigDict(extra="forbid")

    previous_png_b64: str | None = None
    current_png_b64: str | None = None
    aligned_png_b64: str | None = None
    overlay_png_b64: str | None = None
    difference_png_b64: str | None = None
    composite_png_b64: str | None = None
    invalid_overlap_masked: bool = False
    label: str = "PHOTOGRAPHIC DIFFERENCE ONLY — NOT CONFIRMED BIOLOGICAL CHANGE"


class LongitudinalComparisonResponseData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comparison_id: str
    lesion_id: str
    previous_record_id: str
    current_record_id: str
    comparison_timestamp: str
    user_confirmed_same_lesion: bool
    reliability: ComparisonReliability
    reliability_reasons: list[str] = Field(default_factory=list)
    previous_image_quality: ComparisonImageQualitySummary
    current_image_quality: ComparisonImageQualitySummary
    alignment: AlignmentReportSchema
    detected_differences: PhotographicDifferencesSchema
    unavailable_measurements: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    artifacts: ComparisonArtifactsSchema | None = None
    disclaimer: str
