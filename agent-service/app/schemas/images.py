"""Strict Pydantic v2 schemas for image-processing API responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ImageValidationSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detected_format: str
    declared_filename_extension: str | None = None
    declared_content_type: str | None = None
    file_size_bytes: int = Field(ge=1)
    sha256: str
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    pixel_count: int = Field(ge=1)
    original_channels: int = Field(ge=1)
    original_bit_depth: int = Field(ge=8)
    had_alpha_channel: bool
    color_space: str
    warnings: list[str] = Field(default_factory=list)


class BlurAssessmentSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["good", "warning", "poor"]
    laplacian_variance: float
    finding: str


class BrightnessAssessmentSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["good", "warning", "poor"]
    mean: float
    median: float
    std: float
    min_value: int
    max_value: int
    underexposed_ratio: float
    overexposed_ratio: float
    finding: str


class IlluminationAssessmentSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["good", "warning", "poor"]
    grid_rows: int
    grid_cols: int
    regional_means: list[float]
    regional_mean_std: float
    regional_mean_range: float
    coefficient_of_variation: float
    finding: str


class ImageQualityData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    validation: ImageValidationSchema
    overall_status: Literal["acceptable", "fair", "poor"]
    blur: BlurAssessmentSchema
    brightness: BrightnessAssessmentSchema
    illumination: IlluminationAssessmentSchema
    warnings: list[str] = Field(default_factory=list)
    analyzed_width: int
    analyzed_height: int
    downscaled_for_analysis: bool
    thresholds_used: dict[str, float | int]
    processing_time_ms: float
    disclaimer: str


class ImagePreprocessData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    validation: ImageValidationSchema
    original_width: int
    original_height: int
    original_channels: int
    original_aspect_ratio: float
    original_color_space: str
    output_width: int
    output_height: int
    output_channels: int
    output_aspect_ratio: float
    aspect_ratio_delta: float
    output_color_space: str
    was_resized: bool
    scale_factor: float
    resize_strategy: str
    interpolation: str
    channel_order_converted: bool
    original_preserved: bool
    output_dtype: str
    normalization_range: tuple[float, float]
    rgb_channel_means_normalized: tuple[float, float, float]
    rgb_channel_stds_normalized: tuple[float, float, float]
    processing_time_ms: float


class SegmentationSummarySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["succeeded", "unreliable", "failed"]
    method: str
    is_reliable: bool
    mask_pixel_count: int
    image_area_fraction: float
    border_touch_fraction: float
    foreground_background_delta_e: float | None = None
    competing_regions_detected: int
    failure_reason: str | None = None


class AsymmetryFeaturesSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["computed", "low_confidence", "unavailable"]
    method: str | None = None
    horizontal_flip_asymmetry: float | None = None
    vertical_flip_asymmetry: float | None = None
    combined_asymmetry_index: float | None = None
    principal_axis_angle_deg: float | None = None
    reason: str | None = None


class BorderFeaturesSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["computed", "low_confidence", "unavailable"]
    contour_area_px2: float | None = None
    perimeter_px: float | None = None
    convex_hull_area_px2: float | None = None
    convex_hull_perimeter_px: float | None = None
    circularity: float | None = None
    solidity: float | None = None
    convexity: float | None = None
    reason: str | None = None


class ChannelStatsSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean: float
    std: float
    min_value: float
    max_value: float


class ColorVariationFeaturesSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["computed", "low_confidence", "unavailable"]
    lab_l: ChannelStatsSchema | None = None
    lab_a: ChannelStatsSchema | None = None
    lab_b: ChannelStatsSchema | None = None
    hsv_hue_circular_mean_deg: float | None = None
    hsv_hue_circular_variance: float | None = None
    hsv_saturation: ChannelStatsSchema | None = None
    hsv_value: ChannelStatsSchema | None = None
    lab_color_spread_std: float | None = None
    distinct_quantized_color_bins: int | None = None
    reason: str | None = None


class ShapeFeaturesSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["computed", "low_confidence", "unavailable"]
    bbox_x_px: int | None = None
    bbox_y_px: int | None = None
    bbox_width_px: int | None = None
    bbox_height_px: int | None = None
    bbox_aspect_ratio: float | None = None
    extent: float | None = None
    equivalent_diameter_px: float | None = None
    major_axis_px: float | None = None
    minor_axis_px: float | None = None
    elongation_ratio: float | None = None
    unit: str = "px"
    reason: str | None = None


class AreaFeaturesSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["computed", "low_confidence", "unavailable"]
    pixel_area: int | None = None
    contour_area_px2: float | None = None
    image_total_pixels: int
    image_area_fraction: float | None = None
    area_unit: str = "px^2"
    physical_scale_calibrated: bool = False
    physical_area_mm2: None = None
    physical_diameter_mm: None = None
    calibration_note: str
    reason: str | None = None


class ImageFeaturesData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    validation: ImageValidationSchema
    overall_reliability: Literal["experimental_computed", "unreliable_segmentation", "unavailable"]
    segmentation: SegmentationSummarySchema
    asymmetry: AsymmetryFeaturesSchema
    border: BorderFeaturesSchema
    color_variation: ColorVariationFeaturesSchema
    shape: ShapeFeaturesSchema
    area: AreaFeaturesSchema
    warnings: list[str] = Field(default_factory=list)
    analyzed_width: int
    analyzed_height: int
    was_downscaled_for_analysis: bool
    processing_time_ms: float
    disclaimer: str
