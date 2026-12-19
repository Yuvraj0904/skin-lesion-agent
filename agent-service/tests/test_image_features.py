"""Unit tests for classical segmentation and experimental visual feature extraction."""

from __future__ import annotations

import math

import cv2
import numpy as np

from app.tools.image_features import (
    MIN_CHROMATIC_SATURATION,
    _compute_asymmetry,
    _compute_color_variation,
    analyze_visual_features,
)
from app.tools.image_segmentation import SegmentationResult, segment_lesion_region
from tests.image_fixtures import (
    make_asymmetric_lesion,
    make_clipped_border_lesion,
    make_competing_regions_image,
    make_irregular_star_lesion,
    make_symmetric_circle_lesion,
    make_uniform_image,
    make_variegated_color_lesion,
)


def test_symmetric_vs_asymmetric_shape_measurements() -> None:
    circle_res = analyze_visual_features(make_symmetric_circle_lesion(radius=55))
    asym_res = analyze_visual_features(make_asymmetric_lesion())

    assert circle_res.segmentation_status == "succeeded"
    assert circle_res.segmentation_is_reliable is True
    assert circle_res.asymmetry.status == "computed"
    assert circle_res.asymmetry.combined_asymmetry_index is not None
    assert asym_res.asymmetry.combined_asymmetry_index is not None

    assert circle_res.asymmetry.combined_asymmetry_index < 0.1
    assert asym_res.asymmetry.combined_asymmetry_index > circle_res.asymmetry.combined_asymmetry_index + 0.15


def test_regular_circle_vs_irregular_star_border_metrics() -> None:
    circle_res = analyze_visual_features(make_symmetric_circle_lesion(radius=55))
    star_res = analyze_visual_features(make_irregular_star_lesion())

    assert circle_res.border.status == "computed"
    assert star_res.border.status == "computed"
    assert circle_res.border.circularity is not None and star_res.border.circularity is not None
    assert circle_res.border.solidity is not None and star_res.border.solidity is not None

    assert circle_res.border.circularity > 0.78
    assert circle_res.border.solidity > 0.94
    assert star_res.border.circularity < circle_res.border.circularity - 0.25
    assert star_res.border.solidity < circle_res.border.solidity - 0.20


def test_uniform_vs_variegated_color_variation() -> None:
    uniform_res = analyze_visual_features(make_symmetric_circle_lesion(radius=55))
    variegated_res = analyze_visual_features(make_variegated_color_lesion())

    assert uniform_res.color_variation.status == "computed"
    assert variegated_res.color_variation.status == "computed"
    assert uniform_res.color_variation.lab_color_spread_std is not None
    assert variegated_res.color_variation.lab_color_spread_std is not None

    assert uniform_res.color_variation.lab_color_spread_std < 3.0
    assert variegated_res.color_variation.lab_color_spread_std > 15.0
    assert (variegated_res.color_variation.distinct_quantized_color_bins or 0) > (
        uniform_res.color_variation.distinct_quantized_color_bins or 0
    )


def test_pixel_area_accuracy_and_no_fabricated_physical_measurements() -> None:
    radius = 50
    expected_area = math.pi * (radius**2)
    res = analyze_visual_features(make_symmetric_circle_lesion(256, 256, radius=radius))

    assert res.area.status == "computed"
    assert res.area.pixel_area is not None
    assert res.area.area_unit == "px^2"
    assert res.area.image_total_pixels == 256 * 256
    assert abs(res.area.pixel_area - expected_area) / expected_area < 0.10

    assert res.shape.unit == "px"
    assert res.shape.equivalent_diameter_px is not None
    assert abs(res.shape.equivalent_diameter_px - (2 * radius)) < 10.0

    # Strictly no fabricated physical measurements without calibration
    assert res.area.physical_scale_calibrated is False
    assert res.area.physical_area_mm2 is None
    assert res.area.physical_diameter_mm is None
    assert "calibration" in res.area.calibration_note.lower()
    assert "abcd" in res.disclaimer.lower()


def test_segmentation_failure_returns_unavailable_without_fabricating_values() -> None:
    res = analyze_visual_features(make_uniform_image())

    assert res.segmentation_status == "failed"
    assert res.segmentation_is_reliable is False
    assert res.overall_reliability == "unavailable"
    assert res.asymmetry.status == "unavailable"
    assert res.asymmetry.combined_asymmetry_index is None
    assert res.border.status == "unavailable"
    assert res.border.circularity is None
    assert res.color_variation.status == "unavailable"
    assert res.color_variation.lab_color_spread_std is None
    assert res.shape.status == "unavailable"
    assert res.shape.equivalent_diameter_px is None
    assert res.area.status == "unavailable"
    assert res.area.pixel_area is None


def test_degenerate_empty_mask_handled_safely() -> None:
    img = make_symmetric_circle_lesion()
    empty_seg = SegmentationResult(
        status="succeeded",
        method="synthetic_empty_mask",
        is_reliable=True,
        mask=np.zeros((256, 256), dtype=np.uint8),
        contour=np.array([[[10, 10]]], dtype=np.int32),
        mask_pixel_count=0,
        image_area_fraction=0.0,
        border_touch_fraction=0.0,
        foreground_background_delta_e=0.0,
        competing_regions_detected=0,
    )
    res = analyze_visual_features(img, segmentation=empty_seg)
    assert res.overall_reliability == "unavailable"
    assert res.area.status == "unavailable"
    assert res.asymmetry.status == "unavailable"


def test_unreliable_segmentation_flags_low_confidence_features() -> None:
    clipped_seg = segment_lesion_region(make_clipped_border_lesion())
    assert clipped_seg.status == "unreliable"
    assert clipped_seg.is_reliable is False

    clipped_res = analyze_visual_features(make_clipped_border_lesion(), segmentation=clipped_seg)
    assert clipped_res.overall_reliability == "unreliable_segmentation"
    assert clipped_res.asymmetry.status == "low_confidence"
    assert clipped_res.border.status == "low_confidence"
    assert any("low_confidence" in w for w in clipped_res.warnings)

    competing_seg = segment_lesion_region(make_competing_regions_image())
    assert competing_seg.status == "unreliable"
    assert competing_seg.competing_regions_detected >= 1


def test_mismatched_mask_and_one_point_contour_remain_consistent() -> None:
    img = make_symmetric_circle_lesion(200, 200, radius=40)
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 40, 255, thickness=-1)
    bad_seg = SegmentationResult(
        status="succeeded",
        method="synthetic_mismatch",
        is_reliable=True,
        mask=mask,
        contour=np.array([[[10, 10]]], dtype=np.int32),
        mask_pixel_count=int(np.count_nonzero(mask)),
        image_area_fraction=0.125,
        border_touch_fraction=0.0,
        foreground_background_delta_e=40.0,
        competing_regions_detected=0,
    )

    res = analyze_visual_features(img, segmentation=bad_seg)
    assert res.overall_reliability == "unreliable_segmentation"
    assert res.segmentation_status == "unreliable"
    assert res.asymmetry.status == "low_confidence"
    assert res.border.status == "low_confidence"
    assert res.color_variation.status == "low_confidence"
    assert res.shape.status == "low_confidence"
    assert res.area.status == "low_confidence"
    assert res.area.pixel_area == res.segmentation_mask_pixels
    assert res.area.contour_area_px2 is not None and res.area.contour_area_px2 > 4000.0
    assert res.border.contour_area_px2 == res.area.contour_area_px2


def test_segmentation_outlier_artifact_light_on_dark_and_aggregate_competing_regions() -> None:
    # Low-contrast lesion + small high-contrast marker must still isolate the lesion.
    img_outlier = make_symmetric_circle_lesion(
        256, 256, radius=55, bg_bgr=(180, 195, 210), fg_bgr=(150, 165, 180)
    )
    cv2.rectangle(img_outlier, (18, 18), (34, 34), (0, 0, 255), thickness=-1)
    seg_outlier = segment_lesion_region(img_outlier)
    assert seg_outlier.status == "succeeded"
    assert seg_outlier.mask is not None
    assert bool(seg_outlier.mask[128, 128] > 0)

    # Light-on-dark synthetic circle succeeds.
    img_light = make_symmetric_circle_lesion(
        256, 256, radius=55, bg_bgr=(45, 55, 90), fg_bgr=(235, 240, 248)
    )
    seg_light = segment_lesion_region(img_light)
    assert seg_light.status == "succeeded"
    assert seg_light.is_reliable is True
    assert seg_light.foreground_background_delta_e is not None
    assert seg_light.foreground_background_delta_e > 40.0

    # Three secondary spots each ~35% of primary area (aggregate > 100%) downgrade reliability.
    img_multi = np.full((256, 256, 3), (190, 205, 225), dtype=np.uint8)
    cv2.circle(img_multi, (128, 128), 32, (45, 55, 90), thickness=-1)
    cv2.circle(img_multi, (55, 55), 19, (45, 55, 90), thickness=-1)
    cv2.circle(img_multi, (200, 55), 19, (45, 55, 90), thickness=-1)
    cv2.circle(img_multi, (55, 200), 19, (45, 55, 90), thickness=-1)
    seg_multi = segment_lesion_region(img_multi)
    assert seg_multi.status == "unreliable"
    assert seg_multi.is_reliable is False
    assert any("collectively" in w.lower() for w in seg_multi.warnings)

    # Failure path with unmeasured separation reports None rather than fabricated 0.0.
    seg_tiny = segment_lesion_region(np.zeros((10, 10, 3), dtype=np.uint8))
    assert seg_tiny.status == "failed"
    assert seg_tiny.foreground_background_delta_e is None


def test_circular_hue_excludes_achromatic_pixels_and_handles_wraparound_and_opposition() -> None:
    mask = np.full((80, 80), 255, dtype=np.uint8)

    # 50% pure blue (240°) + 50% neutral gray (S=0, OpenCV H=0) -> mean must stay 240°.
    blue_gray = np.zeros((80, 80, 3), dtype=np.uint8)
    blue_gray[:, :40] = cv2.cvtColor(np.full((80, 40, 3), (120, 255, 200), dtype=np.uint8), cv2.COLOR_HSV2BGR)
    blue_gray[:, 40:] = (40, 40, 40)
    res_bg = _compute_color_variation(blue_gray, mask, "computed")
    assert res_bg.hsv_hue_circular_mean_deg is not None
    assert abs(res_bg.hsv_hue_circular_mean_deg - 240.0) < 2.0
    assert res_bg.hsv_hue_circular_variance is not None
    assert res_bg.hsv_hue_circular_variance < 0.02

    # 50% pure red (0°) + 50% white (S=0) -> mean stays near 0° / 360°.
    red_white = np.zeros((80, 80, 3), dtype=np.uint8)
    red_white[:, :40] = (0, 0, 255)
    red_white[:, 40:] = (255, 255, 255)
    res_rw = _compute_color_variation(red_white, mask, "computed")
    assert res_rw.hsv_hue_circular_mean_deg is not None
    assert res_rw.hsv_hue_circular_mean_deg < 2.0 or res_rw.hsv_hue_circular_mean_deg > 358.0

    # Entirely achromatic / low-saturation image -> hue mean/var unavailable, Lab still computed.
    low_sat = cv2.cvtColor(
        np.full((80, 80, 3), (60, max(0, MIN_CHROMATIC_SATURATION - 10), 180), dtype=np.uint8),
        cv2.COLOR_HSV2BGR,
    )
    res_ls = _compute_color_variation(low_sat, mask, "computed")
    assert res_ls.status == "computed"
    assert res_ls.hsv_hue_circular_mean_deg is None
    assert res_ls.hsv_hue_circular_variance is None
    assert res_ls.lab_l is not None

    # Hue wraparound [0°, 358°] -> mean near 359°, low variance.
    wrap = np.zeros((80, 80, 3), dtype=np.uint8)
    wrap[:, :40] = cv2.cvtColor(np.full((80, 40, 3), (0, 255, 255), dtype=np.uint8), cv2.COLOR_HSV2BGR)
    wrap[:, 40:] = cv2.cvtColor(np.full((80, 40, 3), (179, 255, 255), dtype=np.uint8), cv2.COLOR_HSV2BGR)
    res_wrap = _compute_color_variation(wrap, mask, "computed")
    assert res_wrap.hsv_hue_circular_mean_deg is not None
    assert abs(res_wrap.hsv_hue_circular_mean_deg - 359.0) < 1.5
    assert res_wrap.hsv_hue_circular_variance is not None
    assert res_wrap.hsv_hue_circular_variance < 0.01

    # Opposite hues [0°, 180°] -> undefined circular mean (None), variance == 1.0.
    opp = np.zeros((80, 80, 3), dtype=np.uint8)
    opp[:, :40] = cv2.cvtColor(np.full((80, 40, 3), (0, 255, 255), dtype=np.uint8), cv2.COLOR_HSV2BGR)
    opp[:, 40:] = cv2.cvtColor(np.full((80, 40, 3), (90, 255, 255), dtype=np.uint8), cv2.COLOR_HSV2BGR)
    res_opp = _compute_color_variation(opp, mask, "computed")
    assert res_opp.hsv_hue_circular_mean_deg is None
    assert res_opp.hsv_hue_circular_variance is not None
    assert res_opp.hsv_hue_circular_variance > 0.99


def test_asymmetry_handles_rotated_symmetric_shapes_and_degenerate_masks() -> None:
    # Symmetric cross at 0° and rotated 30° both stay low asymmetry (isotropic scan).
    for angle in (0, 30):
        cross = np.zeros((300, 300), dtype=np.uint8)
        b1 = cv2.boxPoints(((150, 150), (140, 30), angle)).astype(np.int32)
        b2 = cv2.boxPoints(((150, 150), (30, 140), angle)).astype(np.int32)
        cv2.fillPoly(cross, [b1], 255)
        cv2.fillPoly(cross, [b2], 255)
        res = _compute_asymmetry(cross, "computed")
        assert res.status == "computed"
        assert res.principal_axis_angle_deg is None
        assert res.combined_asymmetry_index is not None
        assert res.combined_asymmetry_index < 0.08

    # Rotated symmetric ellipse stays low asymmetry.
    ellipse = np.zeros((300, 300), dtype=np.uint8)
    cv2.ellipse(ellipse, (150, 150), (80, 35), 37, 0, 360, 255, -1)
    res_ell = _compute_asymmetry(ellipse, "computed")
    assert res_ell.combined_asymmetry_index is not None
    assert res_ell.combined_asymmetry_index < 0.08

    # Degenerate tiny mask (< 9 pixels) returns unavailable.
    tiny_mask = np.zeros((40, 40), dtype=np.uint8)
    tiny_mask[10:12, 10:12] = 255  # 4 pixels
    res_tiny = _compute_asymmetry(tiny_mask, "computed")
    assert res_tiny.status == "unavailable"
    assert res_tiny.combined_asymmetry_index is None
