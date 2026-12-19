"""Unit tests for computational blur, brightness, and illumination quality heuristics."""

from __future__ import annotations

import numpy as np
import pytest

from app.tools.image_quality import QualityThresholds, assess_image_quality
from tests.image_fixtures import (
    make_blurred_image,
    make_dark_image,
    make_overexposed_image,
    make_sharp_textured_image,
    make_uneven_illumination_image,
    make_uniform_image,
)


def test_sharp_image_scores_higher_laplacian_variance_than_blurred_image() -> None:
    sharp = make_sharp_textured_image()
    blurred = make_blurred_image()
    sharp_copy = sharp.copy()

    sharp_res = assess_image_quality(sharp)
    blurred_res = assess_image_quality(blurred)

    assert np.array_equal(sharp, sharp_copy), "Quality check must not mutate input image."
    assert sharp_res.blur.laplacian_variance > blurred_res.blur.laplacian_variance
    assert sharp_res.blur.status == "good"
    assert sharp_res.blur.finding == "sharp"
    assert blurred_res.blur.status == "poor"
    assert blurred_res.blur.finding == "severely_blurred"
    assert blurred_res.overall_status == "poor"
    assert any("blurred" in w.lower() for w in blurred_res.warnings)


def test_dark_and_overexposed_images_are_flagged() -> None:
    dark_res = assess_image_quality(make_dark_image())
    bright_res = assess_image_quality(make_overexposed_image())

    assert dark_res.brightness.status == "poor"
    assert dark_res.brightness.finding == "too_dark"
    assert dark_res.brightness.underexposed_ratio > 0.9
    assert dark_res.overall_status == "poor"

    assert bright_res.brightness.status == "poor"
    assert bright_res.brightness.finding == "too_bright"
    assert bright_res.brightness.overexposed_ratio > 0.9
    assert bright_res.overall_status == "poor"


def test_even_vs_uneven_illumination_detection() -> None:
    even_res = assess_image_quality(make_uniform_image(240, 240, (128, 128, 128)))
    uneven_res = assess_image_quality(make_uneven_illumination_image())

    assert even_res.illumination.status == "good"
    assert even_res.illumination.finding == "even"
    assert even_res.illumination.regional_mean_range < 1.0
    assert len(even_res.illumination.regional_means) == 9

    assert uneven_res.illumination.status == "warning"
    assert uneven_res.illumination.finding == "uneven"
    assert uneven_res.illumination.regional_mean_std > even_res.illumination.regional_mean_std
    assert uneven_res.illumination.regional_mean_range > even_res.illumination.regional_mean_range
    assert any("uneven illumination" in w.lower() for w in uneven_res.warnings)
    assert "not establish medical" in uneven_res.disclaimer.lower()


def test_quality_result_downscales_large_images_for_analysis_without_mutating() -> None:
    large = make_sharp_textured_image(1280, 640)
    res = assess_image_quality(large)

    assert res.downscaled_for_analysis is True
    assert res.analyzed_width == 1024
    assert res.analyzed_height == 512
    assert large.shape == (640, 1280, 3)


def test_quality_direct_call_validation_rejects_invalid_inputs_and_thresholds() -> None:
    valid = make_sharp_textured_image(64, 64)
    with pytest.raises(ValueError):
        assess_image_quality(valid, thresholds=QualityThresholds(analysis_max_dimension=0))
    with pytest.raises(ValueError):
        assess_image_quality(valid, thresholds=QualityThresholds(analysis_max_dimension=2))
    with pytest.raises(ValueError):
        assess_image_quality(valid, thresholds=QualityThresholds(blur_poor_threshold=float("nan")))
    with pytest.raises(ValueError):
        assess_image_quality(valid, thresholds=QualityThresholds(brightness_dark_threshold=220.0, brightness_bright_threshold=100.0))
    with pytest.raises(ValueError):
        assess_image_quality(np.zeros((2, 2, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        assess_image_quality(np.zeros((64, 64), dtype=np.uint8))
    with pytest.raises(ValueError):
        assess_image_quality(np.zeros((64, 64, 3), dtype=np.float32))
