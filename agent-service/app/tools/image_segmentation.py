"""Modular OpenCV/NumPy lesion-region segmentation for experimental visual measurements."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

SegmentationStatus = Literal["succeeded", "unreliable", "failed"]

SEGMENTATION_METHOD = "lab_border_delta_e_otsu_v1"

_MIN_AREA_FRACTION = 0.005
_MAX_AREA_FRACTION = 0.85
_MIN_MAX_DELTA_E = 6.0
_MIN_CLASS_SEPARATION_DELTA_E = 5.0
_MAX_BORDER_TOUCH_FRACTION = 0.25
_COMPETING_CONTOUR_RATIO = 0.40
_COMPETING_AGGREGATE_AREA_RATIO = 0.50
_ROBUST_UPPER_PERCENTILE = 99.0
_MIN_NORMALIZATION_UPPER_DELTA_E = 25.0


@dataclass(frozen=True)
class SegmentationConfig:
    """Configurable thresholds for the classical Lab + Otsu segmentation heuristic."""

    border_margin_fraction: float = 0.05
    min_area_fraction: float = _MIN_AREA_FRACTION
    max_area_fraction: float = _MAX_AREA_FRACTION
    min_max_delta_e: float = _MIN_MAX_DELTA_E
    min_class_separation_delta_e: float = _MIN_CLASS_SEPARATION_DELTA_E
    max_border_touch_fraction: float = _MAX_BORDER_TOUCH_FRACTION
    competing_contour_ratio: float = _COMPETING_CONTOUR_RATIO
    competing_aggregate_area_ratio: float = _COMPETING_AGGREGATE_AREA_RATIO
    robust_upper_percentile: float = _ROBUST_UPPER_PERCENTILE
    min_normalization_upper_delta_e: float = _MIN_NORMALIZATION_UPPER_DELTA_E


@dataclass(frozen=True)
class SegmentationResult:
    """Structured output of the classical segmentation step."""

    status: SegmentationStatus
    method: str
    is_reliable: bool
    mask: np.ndarray | None
    contour: np.ndarray | None
    mask_pixel_count: int
    image_area_fraction: float
    border_touch_fraction: float
    foreground_background_delta_e: float | None
    competing_regions_detected: int
    warnings: tuple[str, ...] = field(default_factory=tuple)
    failure_reason: str | None = None


def _compute_lab_delta_e(image_bgr: np.ndarray, border_margin_fraction: float) -> np.ndarray:
    """Compute CIE76 color distance from the median outer-border Lab reference color."""
    lab_u8 = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    lab = lab_u8.astype(np.float32)
    # Convert OpenCV scaled Lab channels to standard CIE Lab ranges
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0

    height, width = lab.shape[:2]
    margin_y = max(1, int(round(height * border_margin_fraction)))
    margin_x = max(1, int(round(width * border_margin_fraction)))

    border_mask = np.zeros((height, width), dtype=bool)
    border_mask[:margin_y, :] = True
    border_mask[-margin_y:, :] = True
    border_mask[:, :margin_x] = True
    border_mask[:, -margin_x:] = True

    border_pixels = lab[border_mask]
    ref_color = np.median(border_pixels, axis=0)
    diff = lab - ref_color
    delta_e = np.sqrt(np.sum(diff * diff, axis=2))
    return delta_e


def _build_morphology_kernel(height: int, width: int) -> np.ndarray:
    size = max(3, min(9, int(round(min(height, width) * 0.015))))
    if size % 2 == 0:
        size += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _compute_border_touch_fraction(contour: np.ndarray, height: int, width: int) -> float:
    pts = contour.reshape(-1, 2)
    if len(pts) == 0:
        return 0.0
    touching = (
        (pts[:, 0] <= 1)
        | (pts[:, 0] >= width - 2)
        | (pts[:, 1] <= 1)
        | (pts[:, 1] >= height - 2)
    )
    return float(np.count_nonzero(touching)) / float(len(pts))


def segment_lesion_region(
    image_bgr: np.ndarray,
    *,
    config: SegmentationConfig | None = None,
) -> SegmentationResult:
    """Attempt classical foreground segmentation using border-referenced Lab ΔE and Otsu.

    This non-ML heuristic assumes the outer image frame approximates surrounding skin or
    background and that the region of interest exhibits measurable Lab color contrast.
    It intentionally returns ``failed`` or ``unreliable`` instead of forcing a misleading
    boundary when contrast is weak, regions are clipped, or illumination dominates.
    """
    cfg = config or SegmentationConfig()
    height, width = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    total_pixels = float(height * width)

    if height < 16 or width < 16:
        return SegmentationResult(
            status="failed",
            method=SEGMENTATION_METHOD,
            is_reliable=False,
            mask=None,
            contour=None,
            mask_pixel_count=0,
            image_area_fraction=0.0,
            border_touch_fraction=0.0,
            foreground_background_delta_e=None,
            competing_regions_detected=0,
            warnings=("Image dimensions are too small for reliable classical segmentation.",),
            failure_reason="insufficient_dimensions",
        )

    delta_e = _compute_lab_delta_e(image_bgr, cfg.border_margin_fraction)
    max_delta_e = float(np.max(delta_e))
    if max_delta_e < cfg.min_max_delta_e:
        return SegmentationResult(
            status="failed",
            method=SEGMENTATION_METHOD,
            is_reliable=False,
            mask=None,
            contour=None,
            mask_pixel_count=0,
            image_area_fraction=0.0,
            border_touch_fraction=0.0,
            foreground_background_delta_e=round(max_delta_e, 4),
            competing_regions_detected=0,
            warnings=(
                "Insufficient color contrast between foreground and image border "
                "to isolate a candidate region.",
            ),
            failure_reason="insufficient_contrast",
        )

    smoothed = cv2.GaussianBlur(delta_e.astype(np.float32), (5, 5), 0)
    max_smoothed = float(np.max(smoothed))
    if max_smoothed <= 1e-6:
        return SegmentationResult(
            status="failed",
            method=SEGMENTATION_METHOD,
            is_reliable=False,
            mask=None,
            contour=None,
            mask_pixel_count=0,
            image_area_fraction=0.0,
            border_touch_fraction=0.0,
            foreground_background_delta_e=None,
            competing_regions_detected=0,
            warnings=("Color-contrast map is degenerate after smoothing.",),
            failure_reason="degenerate_contrast_map",
        )

    # Clip the upper normalization bound robustly so small high-contrast artifacts
    # (glare, ink marks) do not suppress lower-contrast regions during Otsu thresholding.
    p_upper = float(np.percentile(smoothed, cfg.robust_upper_percentile))
    upper_bound = min(max_smoothed, max(p_upper, cfg.min_normalization_upper_delta_e))
    norm_u8 = np.clip((smoothed / upper_bound) * 255.0, 0, 255).astype(np.uint8)
    _, binary = cv2.threshold(norm_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = _build_morphology_kernel(height, width)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    min_contour_area = total_pixels * cfg.min_area_fraction
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_contour_area]

    if not valid_contours:
        return SegmentationResult(
            status="failed",
            method=SEGMENTATION_METHOD,
            is_reliable=False,
            mask=None,
            contour=None,
            mask_pixel_count=0,
            image_area_fraction=0.0,
            border_touch_fraction=0.0,
            foreground_background_delta_e=None,
            competing_regions_detected=0,
            warnings=("No coherent candidate region met the minimum area threshold.",),
            failure_reason="no_valid_contour",
        )

    valid_contours.sort(key=cv2.contourArea, reverse=True)
    primary = valid_contours[0]
    primary_area = float(cv2.contourArea(primary))

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(mask, [primary], contourIdx=-1, color=255, thickness=cv2.FILLED)

    mask_pixels = int(np.count_nonzero(mask))
    area_fraction = mask_pixels / total_pixels

    if mask_pixels == 0 or area_fraction < cfg.min_area_fraction:
        return SegmentationResult(
            status="failed",
            method=SEGMENTATION_METHOD,
            is_reliable=False,
            mask=None,
            contour=None,
            mask_pixel_count=0,
            image_area_fraction=round(area_fraction, 6),
            border_touch_fraction=0.0,
            foreground_background_delta_e=None,
            competing_regions_detected=0,
            warnings=("Segmented mask is empty or below minimum area fraction.",),
            failure_reason="empty_or_tiny_mask",
        )

    fg_median = float(np.median(delta_e[mask == 255]))
    bg_pixels = delta_e[mask == 0]
    bg_median = float(np.median(bg_pixels)) if bg_pixels.size > 0 else 0.0
    class_separation = max(0.0, fg_median - bg_median)

    if area_fraction > cfg.max_area_fraction:
        return SegmentationResult(
            status="failed",
            method=SEGMENTATION_METHOD,
            is_reliable=False,
            mask=None,
            contour=None,
            mask_pixel_count=mask_pixels,
            image_area_fraction=round(area_fraction, 6),
            border_touch_fraction=round(
                _compute_border_touch_fraction(primary, height, width), 4
            ),
            foreground_background_delta_e=round(class_separation, 4),
            competing_regions_detected=max(0, len(valid_contours) - 1),
            warnings=(
                "Candidate region spans nearly the entire frame, indicating background "
                "variation or illumination gradients rather than an isolated region.",
            ),
            failure_reason="mask_covers_frame",
        )

    if class_separation < cfg.min_class_separation_delta_e:
        return SegmentationResult(
            status="failed",
            method=SEGMENTATION_METHOD,
            is_reliable=False,
            mask=None,
            contour=None,
            mask_pixel_count=0,
            image_area_fraction=0.0,
            border_touch_fraction=0.0,
            foreground_background_delta_e=round(class_separation, 4),
            competing_regions_detected=max(0, len(valid_contours) - 1),
            warnings=(
                "Foreground-to-background Lab color separation is too weak for reliable "
                "threshold-based segmentation.",
            ),
            failure_reason="weak_class_separation",
        )

    warnings: list[str] = []
    border_touch_fraction = _compute_border_touch_fraction(primary, height, width)
    secondary_contours = valid_contours[1:]
    competing_count = sum(
        1 for c in secondary_contours if float(cv2.contourArea(c)) >= primary_area * cfg.competing_contour_ratio
    )
    secondary_area_total = sum(float(cv2.contourArea(c)) for c in secondary_contours)
    aggregate_competing_ratio = secondary_area_total / primary_area if primary_area > 0 else 0.0

    is_reliable = True
    if border_touch_fraction > cfg.max_border_touch_fraction:
        is_reliable = False
        warnings.append(
            f"Candidate contour touches {border_touch_fraction * 100:.1f}% of the image "
            "border; region may be clipped or influenced by uneven lighting/shadows."
        )
    if competing_count > 0:
        is_reliable = False
        warnings.append(
            f"Detected {competing_count} competing large region(s) alongside the primary "
            "contour; segmentation may include shadows, hair, or background clutter."
        )
    elif aggregate_competing_ratio >= cfg.competing_aggregate_area_ratio:
        is_reliable = False
        warnings.append(
            f"Secondary candidate regions collectively total {aggregate_competing_ratio * 100:.1f}% "
            "of the primary contour area; segmentation may include clutter, hair, or multiple spots."
        )

    status: SegmentationStatus = "succeeded" if is_reliable else "unreliable"
    return SegmentationResult(
        status=status,
        method=SEGMENTATION_METHOD,
        is_reliable=is_reliable,
        mask=mask,
        contour=primary,
        mask_pixel_count=mask_pixels,
        image_area_fraction=round(area_fraction, 6),
        border_touch_fraction=round(border_touch_fraction, 4),
        foreground_background_delta_e=round(class_separation, 4),
        competing_regions_detected=competing_count,
        warnings=tuple(warnings),
        failure_reason=None,
    )
