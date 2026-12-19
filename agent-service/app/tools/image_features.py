"""Experimental visual feature measurements from OpenCV/NumPy segmentation masks.

All measurements are computational observations in image-space pixels only. This module
does NOT diagnose conditions, classify lesions, predict cancer, fabricate ABCD scores,
or report physical dimensions without a validated scale calibration.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from app.tools.image_segmentation import SegmentationResult, segment_lesion_region

MeasurementStatus = Literal["computed", "low_confidence", "unavailable"]

# OpenCV encodes Saturation in [0, 255]; exclude achromatic / near-achromatic pixels
# whose Hue value is undefined (OpenCV maps S=0 pixels to H=0 / red).
MIN_CHROMATIC_SATURATION = 25
_MIN_HUE_RESULTANT_LENGTH = 1e-3
_ISOTROPIC_COVARIANCE_RATIO_THRESHOLD = 0.05
_ISOTROPIC_SCAN_STEP_DEG = 5
_MIN_ASYMMETRY_MASK_PIXELS = 9

FEATURE_DISCLAIMER = (
    "These values are experimental computational observations derived from an automated "
    "OpenCV/NumPy segmentation heuristic. They are NOT medical diagnoses, risk predictions, "
    "or clinical ABCD scores. Image quality, lighting, skin tone, hair, shadows, and "
    "segmentation reliability strongly influence every measurement. Pixel measurements are "
    "not equivalent to physical size without validated camera/scale calibration."
)


@dataclass(frozen=True)
class AsymmetryFeatures:
    status: MeasurementStatus
    method: str | None
    horizontal_flip_asymmetry: float | None
    vertical_flip_asymmetry: float | None
    combined_asymmetry_index: float | None
    principal_axis_angle_deg: float | None
    reason: str | None = None


@dataclass(frozen=True)
class BorderFeatures:
    status: MeasurementStatus
    contour_area_px2: float | None
    perimeter_px: float | None
    convex_hull_area_px2: float | None
    convex_hull_perimeter_px: float | None
    circularity: float | None
    solidity: float | None
    convexity: float | None
    reason: str | None = None


@dataclass(frozen=True)
class ChannelStats:
    mean: float
    std: float
    min_value: float
    max_value: float


@dataclass(frozen=True)
class ColorVariationFeatures:
    status: MeasurementStatus
    lab_l: ChannelStats | None
    lab_a: ChannelStats | None
    lab_b: ChannelStats | None
    hsv_hue_circular_mean_deg: float | None
    hsv_hue_circular_variance: float | None
    hsv_saturation: ChannelStats | None
    hsv_value: ChannelStats | None
    lab_color_spread_std: float | None
    distinct_quantized_color_bins: int | None
    reason: str | None = None


@dataclass(frozen=True)
class ShapeFeatures:
    status: MeasurementStatus
    bbox_x_px: int | None
    bbox_y_px: int | None
    bbox_width_px: int | None
    bbox_height_px: int | None
    bbox_aspect_ratio: float | None
    extent: float | None
    equivalent_diameter_px: float | None
    major_axis_px: float | None
    minor_axis_px: float | None
    elongation_ratio: float | None
    unit: str = "px"
    reason: str | None = None


@dataclass(frozen=True)
class AreaFeatures:
    status: MeasurementStatus
    pixel_area: int | None
    contour_area_px2: float | None
    image_total_pixels: int
    image_area_fraction: float | None
    area_unit: str = "px^2"
    physical_scale_calibrated: bool = False
    physical_area_mm2: None = None
    physical_diameter_mm: None = None
    calibration_note: str = (
        "Physical area and diameter cannot be estimated without a validated scale reference "
        "or camera calibration."
    )
    reason: str | None = None


@dataclass(frozen=True)
class VisualFeatureAnalysisResult:
    overall_reliability: Literal["experimental_computed", "unreliable_segmentation", "unavailable"]
    segmentation_status: Literal["succeeded", "unreliable", "failed"]
    segmentation_method: str
    segmentation_is_reliable: bool
    segmentation_mask_pixels: int
    segmentation_area_fraction: float
    segmentation_border_touch_fraction: float
    segmentation_delta_e_separation: float | None
    segmentation_competing_regions: int
    segmentation_failure_reason: str | None
    asymmetry: AsymmetryFeatures
    border: BorderFeatures
    color_variation: ColorVariationFeatures
    shape: ShapeFeatures
    area: AreaFeatures
    warnings: tuple[str, ...]
    analyzed_width: int
    analyzed_height: int
    processing_time_ms: float
    disclaimer: str = FEATURE_DISCLAIMER


def _mask_moments_and_orientation(
    mask: np.ndarray,
) -> tuple[float, float, float | None, bool]:
    """Return ``(centroid_x, centroid_y, principal_angle_deg_or_None, is_isotropic)``.

    When second-order central moments are nearly isotropic (e.g., circles, squares, or
    regular n-fold symmetric shapes), no unique principal axis exists and
    ``principal_angle_deg`` is returned as ``None`` rather than arbitrarily using ``0.0``.
    """
    moments = cv2.moments(mask, binaryImage=True)
    m00 = float(moments["m00"])
    if m00 <= 0.0:
        return 0.0, 0.0, None, True
    cx = float(moments["m10"]) / m00
    cy = float(moments["m01"]) / m00
    mu20 = float(moments["mu20"]) / m00
    mu02 = float(moments["mu02"]) / m00
    mu11 = float(moments["mu11"]) / m00
    trace = max(mu20 + mu02, 1e-9)
    anisotropy = math.hypot(mu20 - mu02, 2.0 * mu11) / trace
    if anisotropy < _ISOTROPIC_COVARIANCE_RATIO_THRESHOLD:
        return cx, cy, None, True
    angle_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    return cx, cy, math.degrees(angle_rad), False


def _evaluate_flip_asymmetry_at_angle(
    canvas: np.ndarray,
    center: tuple[float, float],
    angle_deg: float,
) -> tuple[float, float, float]:
    """Rotate ``canvas`` around its centroid ``center`` and measure flip XOR/UNION asymmetry."""
    canvas_size = canvas.shape[0]
    rot_matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(
        canvas,
        rot_matrix,
        (canvas_size, canvas_size),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )

    rys, rxs = np.nonzero(rotated)
    if len(rxs) == 0:
        return 1.0, 1.0, 1.0

    # Re-center symmetrically around the rotated mask's actual centroid (not bbox midpoint).
    rot_moments = cv2.moments(rotated, binaryImage=True)
    if rot_moments["m00"] > 0.0:
        rcx = float(rot_moments["m10"]) / float(rot_moments["m00"])
        rcy = float(rot_moments["m01"]) / float(rot_moments["m00"])
    else:
        rcx, rcy = center

    half_w = int(math.ceil(max(rcx - int(rxs.min()), int(rxs.max()) - rcx))) + 1
    half_h = int(math.ceil(max(rcy - int(rys.min()), int(rys.max()) - rcy))) + 1
    cx_i = int(round(rcx))
    cy_i = int(round(rcy))

    sym_w = 2 * half_w + 1
    sym_h = 2 * half_h + 1
    aligned = np.zeros((sym_h, sym_w), dtype=bool)

    src_x0 = max(0, cx_i - half_w)
    src_x1 = min(canvas_size, cx_i + half_w + 1)
    src_y0 = max(0, cy_i - half_h)
    src_y1 = min(canvas_size, cy_i + half_h + 1)
    dst_x0 = src_x0 - (cx_i - half_w)
    dst_y0 = src_y0 - (cy_i - half_h)
    aligned[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = (
        rotated[src_y0:src_y1, src_x0:src_x1] > 0
    )

    flip_h = np.fliplr(aligned)
    flip_v = np.flipud(aligned)
    union_h = float(np.count_nonzero(aligned | flip_h))
    union_v = float(np.count_nonzero(aligned | flip_v))
    asym_h = float(np.count_nonzero(aligned ^ flip_h)) / union_h if union_h > 0 else 0.0
    asym_v = float(np.count_nonzero(aligned ^ flip_v)) / union_v if union_v > 0 else 0.0
    return asym_h, asym_v, 0.5 * (asym_h + asym_v)


def _compute_asymmetry(mask: np.ndarray, status: MeasurementStatus) -> AsymmetryFeatures:
    ys, xs = np.nonzero(mask)
    if len(xs) < _MIN_ASYMMETRY_MASK_PIXELS:
        return AsymmetryFeatures(
            status="unavailable",
            method=None,
            horizontal_flip_asymmetry=None,
            vertical_flip_asymmetry=None,
            combined_asymmetry_index=None,
            principal_axis_angle_deg=None,
            reason=(
                "Segmentation mask is empty."
                if len(xs) == 0
                else f"Segmentation mask has fewer than {_MIN_ASYMMETRY_MASK_PIXELS} pixels."
            ),
        )

    cx, cy, angle_deg, is_isotropic = _mask_moments_and_orientation(mask)

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    max_radius = math.hypot(
        max(cx - x_min, x_max - cx),
        max(cy - y_min, y_max - cy),
    )
    canvas_size = int(math.ceil(2.0 * max_radius)) + 9
    if canvas_size % 2 == 0:
        canvas_size += 1
    canvas_center_idx = canvas_size // 2
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    # Place the mask so its actual centroid lands at canvas_center_idx.
    mask_h, mask_w = mask.shape[:2]
    src_cx = int(round(cx))
    src_cy = int(round(cy))
    shift_x = canvas_center_idx - src_cx
    shift_y = canvas_center_idx - src_cy

    dst_x0 = max(0, x_min + shift_x)
    dst_y0 = max(0, y_min + shift_y)
    dst_x1 = min(canvas_size, x_max + 1 + shift_x)
    dst_y1 = min(canvas_size, y_max + 1 + shift_y)
    crop_x0 = max(0, dst_x0 - shift_x)
    crop_y0 = max(0, dst_y0 - shift_y)
    crop_x1 = min(mask_w, dst_x1 - shift_x)
    crop_y1 = min(mask_h, dst_y1 - shift_y)
    canvas[dst_y0:dst_y1, dst_x0:dst_x1] = mask[crop_y0:crop_y1, crop_x0:crop_x1]

    center = (float(canvas_center_idx), float(canvas_center_idx))

    if is_isotropic or angle_deg is None:
        # Covariance is isotropic: no unique principal axis exists.
        # Scan candidate axes around the centroid and report the minimum flip asymmetry.
        best = min(
            (
                _evaluate_flip_asymmetry_at_angle(canvas, center, float(deg))
                for deg in range(0, 90, _ISOTROPIC_SCAN_STEP_DEG)
            ),
            key=lambda item: item[2],
        )
        asym_h, asym_v, combined = best
        method_name = "isotropic_centroid_axis_scan_flip_xor_union"
        reported_angle: float | None = None
    else:
        asym_h, asym_v, combined = _evaluate_flip_asymmetry_at_angle(canvas, center, angle_deg)
        method_name = "principal_axis_centroid_flip_xor_union"
        reported_angle = round(angle_deg, 2)

    return AsymmetryFeatures(
        status=status,
        method=method_name,
        horizontal_flip_asymmetry=round(asym_h, 4),
        vertical_flip_asymmetry=round(asym_v, 4),
        combined_asymmetry_index=round(combined, 4),
        principal_axis_angle_deg=reported_angle,
        reason=None if status == "computed" else "Segmentation was flagged as unreliable.",
    )


def _compute_border(contour: np.ndarray, status: MeasurementStatus) -> BorderFeatures:
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    if area <= 0.0 or perimeter <= 0.0:
        return BorderFeatures(
            status="unavailable",
            contour_area_px2=None,
            perimeter_px=None,
            convex_hull_area_px2=None,
            convex_hull_perimeter_px=None,
            circularity=None,
            solidity=None,
            convexity=None,
            reason="Contour has degenerate area or perimeter.",
        )

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    hull_perimeter = float(cv2.arcLength(hull, True))

    circularity = (4.0 * math.pi * area) / (perimeter * perimeter)
    solidity = area / hull_area if hull_area > 0.0 else None
    convexity = hull_perimeter / perimeter if perimeter > 0.0 else None

    return BorderFeatures(
        status=status,
        contour_area_px2=round(area, 2),
        perimeter_px=round(perimeter, 2),
        convex_hull_area_px2=round(hull_area, 2),
        convex_hull_perimeter_px=round(hull_perimeter, 2),
        circularity=round(min(circularity, 1.0), 4),
        solidity=round(min(solidity, 1.0), 4) if solidity is not None else None,
        convexity=round(min(convexity, 1.0), 4) if convexity is not None else None,
        reason=None if status == "computed" else "Segmentation was flagged as unreliable.",
    )


def _channel_stats(values: np.ndarray) -> ChannelStats:
    return ChannelStats(
        mean=round(float(np.mean(values)), 4),
        std=round(float(np.std(values)), 4),
        min_value=round(float(np.min(values)), 4),
        max_value=round(float(np.max(values)), 4),
    )


def _compute_color_variation(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    status: MeasurementStatus,
) -> ColorVariationFeatures:
    mask_bool = mask == 255
    pixel_count = int(np.count_nonzero(mask_bool))
    if pixel_count == 0:
        return ColorVariationFeatures(
            status="unavailable",
            lab_l=None,
            lab_a=None,
            lab_b=None,
            hsv_hue_circular_mean_deg=None,
            hsv_hue_circular_variance=None,
            hsv_saturation=None,
            hsv_value=None,
            lab_color_spread_std=None,
            distinct_quantized_color_bins=None,
            reason="Segmentation mask is empty.",
        )

    lab_u8 = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    lab_pixels = lab_u8[mask_bool].astype(np.float32)
    l_vals = lab_pixels[:, 0] * (100.0 / 255.0)
    a_vals = lab_pixels[:, 1] - 128.0
    b_vals = lab_pixels[:, 2] - 128.0

    hsv_u8 = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hsv_pixels = hsv_u8[mask_bool].astype(np.float32)

    # Exclude achromatic / near-achromatic pixels (S < MIN_CHROMATIC_SATURATION)
    # because OpenCV maps undefined hue to 0 (red).
    chromatic_hues = hsv_pixels[hsv_pixels[:, 1] >= MIN_CHROMATIC_SATURATION, 0]
    hue_mean_deg: float | None = None
    hue_circular_var: float | None = None
    reason_parts: list[str] = []
    if status != "computed":
        reason_parts.append("Segmentation was flagged as unreliable.")

    if chromatic_hues.size > 0:
        # OpenCV encodes Hue in [0, 180) representing [0, 360) degrees
        hue_rad = chromatic_hues * (2.0 * math.pi / 180.0)
        mean_cos = float(np.mean(np.cos(hue_rad)))
        mean_sin = float(np.mean(np.sin(hue_rad)))
        mean_vec_len = math.hypot(mean_cos, mean_sin)
        hue_circular_var = round(max(0.0, min(1.0, 1.0 - mean_vec_len)), 4)
        if mean_vec_len >= _MIN_HUE_RESULTANT_LENGTH:
            hue_mean_deg = round((math.degrees(math.atan2(mean_sin, mean_cos)) + 360.0) % 360.0, 2)
        else:
            hue_mean_deg = None
            reason_parts.append(
                "Circular hue mean is undefined because chromatic hues cancel out evenly."
            )
    else:
        reason_parts.append(
            f"HSV hue statistics unavailable: no pixels met minimum saturation "
            f"({MIN_CHROMATIC_SATURATION}/255)."
        )

    s_vals = hsv_pixels[:, 1]
    v_vals = hsv_pixels[:, 2]

    l_stats = _channel_stats(l_vals)
    a_stats = _channel_stats(a_vals)
    b_stats = _channel_stats(b_vals)
    lab_spread = math.sqrt((l_stats.std**2 + a_stats.std**2 + b_stats.std**2) / 3.0)

    # Quantize CIE Lab values into coarse bins and count bins holding >= 2% of mask pixels
    l_bin = np.clip((l_vals // 12.5).astype(np.int32), 0, 7)
    a_bin = np.clip(((a_vals + 128.0) // 32.0).astype(np.int32), 0, 7)
    b_bin = np.clip(((b_vals + 128.0) // 32.0).astype(np.int32), 0, 7)
    combined_bins = (l_bin << 6) | (a_bin << 3) | b_bin
    _, counts = np.unique(combined_bins, return_counts=True)
    min_bin_count = max(1, int(math.ceil(pixel_count * 0.02)))
    distinct_bins = int(np.count_nonzero(counts >= min_bin_count))

    return ColorVariationFeatures(
        status=status,
        lab_l=l_stats,
        lab_a=a_stats,
        lab_b=b_stats,
        hsv_hue_circular_mean_deg=hue_mean_deg,
        hsv_hue_circular_variance=hue_circular_var,
        hsv_saturation=_channel_stats(s_vals),
        hsv_value=_channel_stats(v_vals),
        lab_color_spread_std=round(lab_spread, 4),
        distinct_quantized_color_bins=distinct_bins,
        reason=" ".join(reason_parts) if reason_parts else None,
    )


def _compute_shape(contour: np.ndarray, status: MeasurementStatus) -> ShapeFeatures:
    area = float(cv2.contourArea(contour))
    if area <= 0.0:
        return ShapeFeatures(
            status="unavailable",
            bbox_x_px=None,
            bbox_y_px=None,
            bbox_width_px=None,
            bbox_height_px=None,
            bbox_aspect_ratio=None,
            extent=None,
            equivalent_diameter_px=None,
            major_axis_px=None,
            minor_axis_px=None,
            elongation_ratio=None,
            reason="Contour area is zero.",
        )

    bx, by, bw, bh = cv2.boundingRect(contour)
    bbox_area = float(bw * bh)
    aspect_ratio = bw / float(bh) if bh > 0 else None
    extent = area / bbox_area if bbox_area > 0 else None
    eq_diameter = math.sqrt(4.0 * area / math.pi)

    major_axis: float | None = None
    minor_axis: float | None = None
    elongation: float | None = None
    if len(contour) >= 5:
        try:
            (_, _), (axis1, axis2), _ = cv2.fitEllipse(contour)
            if math.isfinite(axis1) and math.isfinite(axis2) and axis1 > 0 and axis2 > 0:
                major_axis = max(float(axis1), float(axis2))
                minor_axis = min(float(axis1), float(axis2))
                elongation = major_axis / minor_axis if minor_axis > 0 else None
        except cv2.error:
            major_axis = None
            minor_axis = None
            elongation = None

    return ShapeFeatures(
        status=status,
        bbox_x_px=int(bx),
        bbox_y_px=int(by),
        bbox_width_px=int(bw),
        bbox_height_px=int(bh),
        bbox_aspect_ratio=round(aspect_ratio, 4) if aspect_ratio is not None else None,
        extent=round(min(extent, 1.0), 4) if extent is not None else None,
        equivalent_diameter_px=round(eq_diameter, 2),
        major_axis_px=round(major_axis, 2) if major_axis is not None else None,
        minor_axis_px=round(minor_axis, 2) if minor_axis is not None else None,
        elongation_ratio=round(elongation, 4) if elongation is not None else None,
        unit="px",
        reason=None if status == "computed" else "Segmentation was flagged as unreliable.",
    )


def _compute_area(
    mask: np.ndarray,
    contour: np.ndarray,
    total_pixels: int,
    status: MeasurementStatus,
) -> AreaFeatures:
    pixel_area = int(np.count_nonzero(mask))
    contour_area = float(cv2.contourArea(contour))
    if pixel_area == 0:
        return AreaFeatures(
            status="unavailable",
            pixel_area=None,
            contour_area_px2=None,
            image_total_pixels=total_pixels,
            image_area_fraction=None,
            reason="Segmentation mask is empty.",
        )

    return AreaFeatures(
        status=status,
        pixel_area=pixel_area,
        contour_area_px2=round(contour_area, 2),
        image_total_pixels=total_pixels,
        image_area_fraction=round(pixel_area / float(total_pixels), 6),
        reason=None if status == "computed" else "Segmentation was flagged as unreliable.",
    )


def _unavailable_result(
    seg: SegmentationResult,
    width: int,
    height: int,
    duration_ms: float,
    extra_warning: str | None = None,
) -> VisualFeatureAnalysisResult:
    reason = seg.failure_reason or "Segmentation did not produce a usable mask."
    warnings = list(seg.warnings)
    if extra_warning:
        warnings.append(extra_warning)
    unavailable_msg = f"Measurement unavailable because segmentation failed ({reason})."
    total_pixels = width * height

    return VisualFeatureAnalysisResult(
        overall_reliability="unavailable",
        segmentation_status=seg.status,
        segmentation_method=seg.method,
        segmentation_is_reliable=False,
        segmentation_mask_pixels=seg.mask_pixel_count,
        segmentation_area_fraction=seg.image_area_fraction,
        segmentation_border_touch_fraction=seg.border_touch_fraction,
        segmentation_delta_e_separation=seg.foreground_background_delta_e,
        segmentation_competing_regions=seg.competing_regions_detected,
        segmentation_failure_reason=seg.failure_reason,
        asymmetry=AsymmetryFeatures(
            status="unavailable",
            method=None,
            horizontal_flip_asymmetry=None,
            vertical_flip_asymmetry=None,
            combined_asymmetry_index=None,
            principal_axis_angle_deg=None,
            reason=unavailable_msg,
        ),
        border=BorderFeatures(
            status="unavailable",
            contour_area_px2=None,
            perimeter_px=None,
            convex_hull_area_px2=None,
            convex_hull_perimeter_px=None,
            circularity=None,
            solidity=None,
            convexity=None,
            reason=unavailable_msg,
        ),
        color_variation=ColorVariationFeatures(
            status="unavailable",
            lab_l=None,
            lab_a=None,
            lab_b=None,
            hsv_hue_circular_mean_deg=None,
            hsv_hue_circular_variance=None,
            hsv_saturation=None,
            hsv_value=None,
            lab_color_spread_std=None,
            distinct_quantized_color_bins=None,
            reason=unavailable_msg,
        ),
        shape=ShapeFeatures(
            status="unavailable",
            bbox_x_px=None,
            bbox_y_px=None,
            bbox_width_px=None,
            bbox_height_px=None,
            bbox_aspect_ratio=None,
            extent=None,
            equivalent_diameter_px=None,
            major_axis_px=None,
            minor_axis_px=None,
            elongation_ratio=None,
            reason=unavailable_msg,
        ),
        area=AreaFeatures(
            status="unavailable",
            pixel_area=None,
            contour_area_px2=None,
            image_total_pixels=total_pixels,
            image_area_fraction=None,
            reason=unavailable_msg,
        ),
        warnings=tuple(warnings),
        analyzed_width=width,
        analyzed_height=height,
        processing_time_ms=duration_ms,
    )


def _is_valid_contour_array(contour: np.ndarray | None) -> bool:
    if contour is None or not isinstance(contour, np.ndarray):
        return False
    if contour.ndim == 3 and contour.shape[1] == 1 and contour.shape[2] == 2:
        pts = contour.reshape(-1, 2)
    elif contour.ndim == 2 and contour.shape[1] == 2:
        pts = contour
    else:
        return False
    if len(pts) < 3 or not np.all(np.isfinite(pts)):
        return False
    try:
        return float(cv2.contourArea(contour)) > 0.0
    except cv2.error:
        return False


def analyze_visual_features(
    image_bgr: np.ndarray,
    *,
    segmentation: SegmentationResult | None = None,
) -> VisualFeatureAnalysisResult:
    """Compute experimental image-space visual features from a BGR image and segmentation mask.

    Always establishes a single canonical region (mask + contour derived from that mask)
    so asymmetry, border, color variation, shape, and area never disagree.
    """
    start = time.perf_counter()
    height, width = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    total_pixels = width * height

    seg = segmentation if segmentation is not None else segment_lesion_region(image_bgr)

    if seg.status == "failed" or seg.mask is None:
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return _unavailable_result(seg, width, height, duration_ms)

    if (
        not isinstance(seg.mask, np.ndarray)
        or seg.mask.ndim != 2
        or seg.mask.dtype not in (np.uint8, np.bool_)
        or seg.mask.shape != (height, width)
    ):
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return _unavailable_result(
            seg,
            width,
            height,
            duration_ms,
            extra_warning="Segmentation mask has invalid shape or data type.",
        )

    binary_mask = (seg.mask > 0).astype(np.uint8) * 255
    raw_mask_pixels = int(np.count_nonzero(binary_mask))
    if raw_mask_pixels == 0:
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return _unavailable_result(
            seg,
            width,
            height,
            duration_ms,
            extra_warning="Provided segmentation mask is empty.",
        )

    # Derive the single authoritative external contour from the validated mask.
    derived_contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    valid_derived = [c for c in derived_contours if float(cv2.contourArea(c)) > 0.0]
    if not valid_derived:
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return _unavailable_result(
            seg,
            width,
            height,
            duration_ms,
            extra_warning="Segmentation mask does not form a valid contour with positive area.",
        )

    valid_derived.sort(key=cv2.contourArea, reverse=True)
    canonical_contour = valid_derived[0]
    canonical_contour_area = float(cv2.contourArea(canonical_contour))
    canonical_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(canonical_mask, [canonical_contour], contourIdx=-1, color=255, thickness=cv2.FILLED)
    canonical_mask_pixels = int(np.count_nonzero(canonical_mask))
    canonical_area_fraction = round(canonical_mask_pixels / float(total_pixels), 6)

    warnings = list(seg.warnings)
    effective_reliable = seg.is_reliable
    if len(valid_derived) > 1:
        warnings.append(
            f"Input mask contained {len(valid_derived)} disconnected region(s); "
            "all features were computed consistently from the largest region."
        )

    # Detect invalid or mismatched caller-supplied contour relative to the canonical mask contour.
    if not _is_valid_contour_array(seg.contour):
        effective_reliable = False
        warnings.append(
            "Provided contour was invalid or degenerate; features were recomputed from "
            "the validated mask contour and marked 'low_confidence'."
        )
    else:
        supplied_area = float(cv2.contourArea(seg.contour))
        if abs(supplied_area - canonical_contour_area) / max(canonical_contour_area, 1.0) > 0.20:
            effective_reliable = False
            warnings.append(
                "Provided contour area disagreed with the segmentation mask; all features "
                "were derived from the validated mask contour and marked 'low_confidence'."
            )

    measurement_status: MeasurementStatus = "computed" if effective_reliable else "low_confidence"
    asymmetry = _compute_asymmetry(canonical_mask, measurement_status)
    border = _compute_border(canonical_contour, measurement_status)
    color_variation = _compute_color_variation(image_bgr, canonical_mask, measurement_status)
    shape = _compute_shape(canonical_contour, measurement_status)
    area = _compute_area(canonical_mask, canonical_contour, total_pixels, measurement_status)

    feature_statuses = (
        asymmetry.status,
        border.status,
        color_variation.status,
        shape.status,
        area.status,
    )
    if "unavailable" in feature_statuses:
        overall_reliability: Literal[
            "experimental_computed", "unreliable_segmentation", "unavailable"
        ] = "unavailable"
    elif not effective_reliable or "low_confidence" in feature_statuses:
        overall_reliability = "unreliable_segmentation"
        warnings.append(
            "Feature measurements are marked 'low_confidence' because segmentation was "
            "unreliable or inconsistent; do not treat these values as dependable geometric observations."
        )
    else:
        overall_reliability = "experimental_computed"

    effective_seg_status: Literal["succeeded", "unreliable", "failed"] = (
        "succeeded" if overall_reliability == "experimental_computed" else "unreliable"
    )
    duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return VisualFeatureAnalysisResult(
        overall_reliability=overall_reliability,
        segmentation_status=effective_seg_status,
        segmentation_method=seg.method,
        segmentation_is_reliable=effective_reliable,
        segmentation_mask_pixels=canonical_mask_pixels,
        segmentation_area_fraction=canonical_area_fraction,
        segmentation_border_touch_fraction=seg.border_touch_fraction,
        segmentation_delta_e_separation=seg.foreground_background_delta_e,
        segmentation_competing_regions=seg.competing_regions_detected,
        segmentation_failure_reason=seg.failure_reason,
        asymmetry=asymmetry,
        border=border,
        color_variation=color_variation,
        shape=shape,
        area=area,
        warnings=tuple(warnings),
        analyzed_width=width,
        analyzed_height=height,
        processing_time_ms=duration_ms,
    )
