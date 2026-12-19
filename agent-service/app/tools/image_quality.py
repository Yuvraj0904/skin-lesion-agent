"""Computational image-quality assessment using OpenCV and NumPy heuristics."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

QualityLevel = Literal["good", "warning", "poor"]
OverallQualityStatus = Literal["acceptable", "fair", "poor"]

QUALITY_DISCLAIMER = (
    "Image quality checks use configurable computational heuristics and do not establish "
    "medical or diagnostic suitability. Lighting, camera sensor noise, skin tone, focus, "
    "and acquisition angle all affect downstream measurements."
)

_SHADOW_CLIP_INTENSITY = 15
_HIGHLIGHT_CLIP_INTENSITY = 245
_DEFAULT_ANALYSIS_MAX_DIM = 1024
_ILLUMINATION_GRID_SIZE = 3


@dataclass(frozen=True)
class QualityThresholds:
    """Configurable computational thresholds for blur, brightness, and illumination."""

    blur_poor_threshold: float = 100.0
    blur_warning_threshold: float = 200.0
    brightness_dark_threshold: float = 55.0
    brightness_bright_threshold: float = 205.0
    underexposed_ratio_threshold: float = 0.15
    overexposed_ratio_threshold: float = 0.15
    illumination_std_threshold: float = 35.0
    illumination_range_threshold: float = 85.0
    analysis_max_dimension: int = _DEFAULT_ANALYSIS_MAX_DIM


@dataclass(frozen=True)
class BlurAssessment:
    status: QualityLevel
    laplacian_variance: float
    finding: str


@dataclass(frozen=True)
class BrightnessAssessment:
    status: QualityLevel
    mean: float
    median: float
    std: float
    min_value: int
    max_value: int
    underexposed_ratio: float
    overexposed_ratio: float
    finding: str


@dataclass(frozen=True)
class IlluminationAssessment:
    status: QualityLevel
    grid_rows: int
    grid_cols: int
    regional_means: tuple[float, ...]
    regional_mean_std: float
    regional_mean_range: float
    coefficient_of_variation: float
    finding: str


@dataclass(frozen=True)
class ImageQualityResult:
    overall_status: OverallQualityStatus
    blur: BlurAssessment
    brightness: BrightnessAssessment
    illumination: IlluminationAssessment
    warnings: tuple[str, ...]
    analyzed_width: int
    analyzed_height: int
    downscaled_for_analysis: bool
    thresholds_used: dict[str, float | int]
    processing_time_ms: float
    disclaimer: str = QUALITY_DISCLAIMER


def _prepare_grayscale(image_bgr: np.ndarray, max_dimension: int) -> tuple[np.ndarray, bool]:
    height, width = image_bgr.shape[:2]
    longest_side = max(height, width)
    downscaled = False
    working = image_bgr
    if longest_side > max_dimension:
        scale = max_dimension / float(longest_side)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        working = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        downscaled = True
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    return gray, downscaled


def _assess_blur(gray: np.ndarray, thresholds: QualityThresholds) -> tuple[BlurAssessment, str | None]:
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    rounded_var = round(laplacian_var, 4)
    if laplacian_var < thresholds.blur_poor_threshold:
        msg = (
            f"Image appears severely blurred (Laplacian variance {rounded_var} < "
            f"{thresholds.blur_poor_threshold})."
        )
        return BlurAssessment(status="poor", laplacian_variance=rounded_var, finding="severely_blurred"), msg
    if laplacian_var < thresholds.blur_warning_threshold:
        msg = (
            f"Image sharpness is borderline (Laplacian variance {rounded_var} < "
            f"{thresholds.blur_warning_threshold})."
        )
        return BlurAssessment(status="warning", laplacian_variance=rounded_var, finding="soft_focus"), msg
    return BlurAssessment(status="good", laplacian_variance=rounded_var, finding="sharp"), None


def _assess_brightness(
    gray: np.ndarray,
    thresholds: QualityThresholds,
) -> tuple[BrightnessAssessment, list[str]]:
    mean_val = float(np.mean(gray))
    median_val = float(np.median(gray))
    std_val = float(np.std(gray))
    min_val = int(np.min(gray))
    max_val = int(np.max(gray))
    total_pixels = float(gray.size)

    underexposed_ratio = float(np.count_nonzero(gray <= _SHADOW_CLIP_INTENSITY)) / total_pixels
    overexposed_ratio = float(np.count_nonzero(gray >= _HIGHLIGHT_CLIP_INTENSITY)) / total_pixels

    warnings: list[str] = []
    too_dark = mean_val < thresholds.brightness_dark_threshold or (
        underexposed_ratio > thresholds.underexposed_ratio_threshold
    )
    too_bright = mean_val > thresholds.brightness_bright_threshold or (
        overexposed_ratio > thresholds.overexposed_ratio_threshold
    )

    if too_dark and too_bright:
        status: QualityLevel = "poor"
        finding = "high_dynamic_clipping"
        warnings.append(
            "Image contains both excessive dark shadow clipping and bright overexposed regions."
        )
    elif too_dark:
        status = "poor"
        finding = "too_dark"
        warnings.append(
            f"Image appears underexposed (mean brightness {mean_val:.2f}, "
            f"clipped shadow ratio {underexposed_ratio:.3f})."
        )
    elif too_bright:
        status = "poor"
        finding = "too_bright"
        warnings.append(
            f"Image appears overexposed (mean brightness {mean_val:.2f}, "
            f"clipped highlight ratio {overexposed_ratio:.3f})."
        )
    else:
        status = "good"
        finding = "balanced"

    assessment = BrightnessAssessment(
        status=status,
        mean=round(mean_val, 4),
        median=round(median_val, 4),
        std=round(std_val, 4),
        min_value=min_val,
        max_value=max_val,
        underexposed_ratio=round(underexposed_ratio, 4),
        overexposed_ratio=round(overexposed_ratio, 4),
        finding=finding,
    )
    return assessment, warnings


def _assess_illumination(
    gray: np.ndarray,
    thresholds: QualityThresholds,
) -> tuple[IlluminationAssessment, str | None]:
    grid = _ILLUMINATION_GRID_SIZE
    row_slices = np.array_split(gray, grid, axis=0)
    region_means: list[float] = []
    for row_strip in row_slices:
        col_blocks = np.array_split(row_strip, grid, axis=1)
        for block in col_blocks:
            region_means.append(float(np.mean(block)))

    means_arr = np.asarray(region_means, dtype=np.float64)
    regional_std = float(np.std(means_arr))
    regional_range = float(np.max(means_arr) - np.min(means_arr))
    overall_mean = max(float(np.mean(gray)), 1.0)
    cov = regional_std / overall_mean

    warning: str | None = None
    if (
        regional_std > thresholds.illumination_std_threshold
        or regional_range > thresholds.illumination_range_threshold
    ):
        status: QualityLevel = "warning"
        finding = "uneven"
        warning = (
            f"Potentially uneven illumination detected across {grid}x{grid} regions "
            f"(regional mean std {regional_std:.2f}, range {regional_range:.2f})."
        )
    else:
        status = "good"
        finding = "even"

    assessment = IlluminationAssessment(
        status=status,
        grid_rows=grid,
        grid_cols=grid,
        regional_means=tuple(round(val, 4) for val in region_means),
        regional_mean_std=round(regional_std, 4),
        regional_mean_range=round(regional_range, 4),
        coefficient_of_variation=round(cov, 4),
        finding=finding,
    )
    return assessment, warning


def _validate_quality_inputs(image_bgr: np.ndarray, thresholds: QualityThresholds) -> None:
    if not isinstance(image_bgr, np.ndarray):
        raise TypeError("image_bgr must be a numpy.ndarray.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(
            f"image_bgr must be a 3-channel BGR array (got shape {image_bgr.shape})."
        )
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"image_bgr must have dtype uint8 (got {image_bgr.dtype}).")
    height, width = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    if height < _ILLUMINATION_GRID_SIZE or width < _ILLUMINATION_GRID_SIZE:
        raise ValueError(
            f"Image dimensions ({width}x{height}) must be at least "
            f"{_ILLUMINATION_GRID_SIZE}x{_ILLUMINATION_GRID_SIZE} for "
            f"{_ILLUMINATION_GRID_SIZE}x{_ILLUMINATION_GRID_SIZE} illumination analysis."
        )
    if thresholds.analysis_max_dimension < _ILLUMINATION_GRID_SIZE:
        raise ValueError(
            f"analysis_max_dimension must be at least {_ILLUMINATION_GRID_SIZE} "
            f"(got {thresholds.analysis_max_dimension})."
        )
    numeric_checks = (
        ("blur_poor_threshold", thresholds.blur_poor_threshold),
        ("blur_warning_threshold", thresholds.blur_warning_threshold),
        ("brightness_dark_threshold", thresholds.brightness_dark_threshold),
        ("brightness_bright_threshold", thresholds.brightness_bright_threshold),
        ("underexposed_ratio_threshold", thresholds.underexposed_ratio_threshold),
        ("overexposed_ratio_threshold", thresholds.overexposed_ratio_threshold),
        ("illumination_std_threshold", thresholds.illumination_std_threshold),
        ("illumination_range_threshold", thresholds.illumination_range_threshold),
    )
    for name, value in numeric_checks:
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite (got {value}).")
    if thresholds.blur_poor_threshold <= 0 or thresholds.blur_warning_threshold < thresholds.blur_poor_threshold:
        raise ValueError("Blur thresholds must be positive with warning >= poor.")
    if not (0.0 <= thresholds.brightness_dark_threshold < thresholds.brightness_bright_threshold <= 255.0):
        raise ValueError("Brightness thresholds must satisfy 0 <= dark < bright <= 255.")
    if not (0.0 < thresholds.underexposed_ratio_threshold <= 1.0):
        raise ValueError("underexposed_ratio_threshold must be in (0, 1].")
    if not (0.0 < thresholds.overexposed_ratio_threshold <= 1.0):
        raise ValueError("overexposed_ratio_threshold must be in (0, 1].")
    if thresholds.illumination_std_threshold <= 0 or thresholds.illumination_range_threshold <= 0:
        raise ValueError("Illumination thresholds must be positive.")


def assess_image_quality(
    image_bgr: np.ndarray,
    *,
    thresholds: QualityThresholds | None = None,
) -> ImageQualityResult:
    """Assess blur, brightness, and illumination uniformity on a BGR image without mutating it."""
    start = time.perf_counter()
    active_thresholds = thresholds or QualityThresholds()
    _validate_quality_inputs(image_bgr, active_thresholds)

    gray, downscaled = _prepare_grayscale(image_bgr, active_thresholds.analysis_max_dimension)
    analyzed_height, analyzed_width = int(gray.shape[0]), int(gray.shape[1])
    if analyzed_height < _ILLUMINATION_GRID_SIZE or analyzed_width < _ILLUMINATION_GRID_SIZE:
        raise ValueError(
            f"Analyzed image dimensions ({analyzed_width}x{analyzed_height}) are too small for "
            f"{_ILLUMINATION_GRID_SIZE}x{_ILLUMINATION_GRID_SIZE} illumination analysis."
        )

    blur, blur_warning = _assess_blur(gray, active_thresholds)
    brightness, brightness_warnings = _assess_brightness(gray, active_thresholds)
    illumination, illumination_warning = _assess_illumination(gray, active_thresholds)

    warnings: list[str] = []
    if blur_warning:
        warnings.append(blur_warning)
    warnings.extend(brightness_warnings)
    if illumination_warning:
        warnings.append(illumination_warning)
    if downscaled:
        warnings.append(
            f"Quality heuristics were evaluated on an aspect-preserving copy resized to "
            f"{analyzed_width}x{analyzed_height} pixels to bound transient memory usage."
        )

    statuses = (blur.status, brightness.status, illumination.status)
    if "poor" in statuses:
        overall: OverallQualityStatus = "poor"
    elif "warning" in statuses:
        overall = "fair"
    else:
        overall = "acceptable"

    thresholds_used: dict[str, float | int] = {
        "blur_poor_threshold": active_thresholds.blur_poor_threshold,
        "blur_warning_threshold": active_thresholds.blur_warning_threshold,
        "brightness_dark_threshold": active_thresholds.brightness_dark_threshold,
        "brightness_bright_threshold": active_thresholds.brightness_bright_threshold,
        "underexposed_ratio_threshold": active_thresholds.underexposed_ratio_threshold,
        "overexposed_ratio_threshold": active_thresholds.overexposed_ratio_threshold,
        "illumination_std_threshold": active_thresholds.illumination_std_threshold,
        "illumination_range_threshold": active_thresholds.illumination_range_threshold,
        "shadow_clip_intensity": _SHADOW_CLIP_INTENSITY,
        "highlight_clip_intensity": _HIGHLIGHT_CLIP_INTENSITY,
        "illumination_grid_size": _ILLUMINATION_GRID_SIZE,
    }

    duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return ImageQualityResult(
        overall_status=overall,
        blur=blur,
        brightness=brightness,
        illumination=illumination,
        warnings=tuple(warnings),
        analyzed_width=analyzed_width,
        analyzed_height=analyzed_height,
        downscaled_for_analysis=downscaled,
        thresholds_used=thresholds_used,
        processing_time_ms=duration_ms,
    )
