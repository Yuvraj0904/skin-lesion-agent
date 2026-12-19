"""Unit tests for aspect-ratio-preserving preprocessing and BGR/RGB conversion."""

from __future__ import annotations

import numpy as np
import pytest

from app.tools.image_preprocessing import compute_resized_dimensions, preprocess_image


def test_downscale_preserves_aspect_ratio_and_does_not_mutate_original() -> None:
    # Solid distinct BGR color: B=10, G=120, R=230
    original = np.empty((1000, 2000, 3), dtype=np.uint8)
    original[:, :] = (10, 120, 230)
    snapshot = original.copy()
    original.setflags(write=False)

    result = preprocess_image(original, max_dimension=1000, convert_to_rgb=True)

    assert result.metadata.was_resized is True
    assert result.metadata.original_width == 2000
    assert result.metadata.original_height == 1000
    assert result.metadata.output_width == 1000
    assert result.metadata.output_height == 500
    assert result.metadata.aspect_ratio_delta < 0.001
    assert result.metadata.interpolation == "INTER_AREA"
    assert result.metadata.original_color_space == "BGR"
    assert result.metadata.output_color_space == "RGB"
    assert result.metadata.channel_order_converted is True
    assert result.metadata.original_preserved is True

    # Verify BGR -> RGB channel order swap occurred properly
    assert result.image_rgb is not None
    assert tuple(result.image_rgb[0, 0].tolist()) == (230, 120, 10)
    assert np.isclose(result.metadata.rgb_channel_means_normalized[0], 230 / 255.0, atol=0.01)
    assert np.isclose(result.metadata.rgb_channel_means_normalized[1], 120 / 255.0, atol=0.01)
    assert np.isclose(result.metadata.rgb_channel_means_normalized[2], 10 / 255.0, atol=0.01)
    assert np.array_equal(original, snapshot)


def test_smaller_image_is_not_upscaled() -> None:
    small = np.full((180, 320, 3), (50, 100, 150), dtype=np.uint8)
    result = preprocess_image(small, max_dimension=1024, convert_to_rgb=False)

    assert result.metadata.was_resized is False
    assert result.metadata.scale_factor == 1.0
    assert result.metadata.interpolation == "none"
    assert result.metadata.output_width == 320
    assert result.metadata.output_height == 180
    assert result.metadata.output_color_space == "BGR"
    assert result.metadata.channel_order_converted is False
    assert result.image_rgb is None


def test_portrait_and_non_divisible_dimensions_preserve_aspect_ratio() -> None:
    new_w, new_h, scale, resized = compute_resized_dimensions(750, 1500, 500)
    assert resized is True
    assert (new_w, new_h) == (250, 500)
    assert np.isclose(scale, 1.0 / 3.0, atol=1e-4)
    assert abs((750 / 1500) - (new_w / new_h)) < 0.001


def test_direct_call_validation_and_readonly_isolation_and_rgb_stats_equivalence() -> None:
    # Empty, wrong channel count, wrong dtype, invalid max_dimension
    with pytest.raises(ValueError):
        preprocess_image(np.zeros((0, 100, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        preprocess_image(np.zeros((64, 64), dtype=np.uint8))
    with pytest.raises(ValueError):
        preprocess_image(np.zeros((64, 64, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        preprocess_image(np.zeros((64, 64, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        preprocess_image(np.zeros((64, 64, 3), dtype=np.uint8), max_dimension=0)

    # Distinct BGR values verify RGB stats match between convert_to_rgb=True and False
    # without mutating or leaking a writable alias when not resized.
    sample = np.full((64, 64, 3), (20, 100, 220), dtype=np.uint8)
    sample[:32, :] = (240, 40, 10)
    res_rgb = preprocess_image(sample, max_dimension=1024, convert_to_rgb=True)
    res_bgr = preprocess_image(sample, max_dimension=1024, convert_to_rgb=False)

    assert res_bgr.image_bgr.flags.writeable is False
    assert res_rgb.metadata.rgb_channel_means_normalized == res_bgr.metadata.rgb_channel_means_normalized
    assert res_rgb.metadata.rgb_channel_stds_normalized == res_bgr.metadata.rgb_channel_stds_normalized
    assert res_bgr.metadata.output_channels == 3
