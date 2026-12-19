"""Aspect-ratio-preserving preprocessing and color-space handling for OpenCV BGR images."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessingMetadata:
    """JSON-safe metadata describing preprocessing transformations (no raw pixel arrays)."""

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


@dataclass(frozen=True)
class PreprocessedImage:
    """In-memory preprocessed images paired with structured metadata."""

    image_bgr: np.ndarray
    image_rgb: np.ndarray | None
    metadata: PreprocessingMetadata


def compute_resized_dimensions(
    width: int,
    height: int,
    max_dimension: int,
) -> tuple[int, int, float, bool]:
    """Compute aspect-ratio-preserving target dimensions without upscaling smaller images."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive (got {width}x{height}).")
    if max_dimension <= 0:
        raise ValueError(f"max_dimension must be positive (got {max_dimension}).")

    longest_side = max(width, height)
    if longest_side <= max_dimension:
        return width, height, 1.0, False

    scale = max_dimension / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    effective_scale = new_width / float(width) if width >= height else new_height / float(height)
    return new_width, new_height, effective_scale, True


def _validate_bgr_input(image_bgr: np.ndarray) -> tuple[int, int, int]:
    if not isinstance(image_bgr, np.ndarray):
        raise TypeError("image_bgr must be a numpy.ndarray.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(
            f"image_bgr must be a 3-channel BGR array (got shape {image_bgr.shape})."
        )
    height, width, channels = (int(image_bgr.shape[0]), int(image_bgr.shape[1]), int(image_bgr.shape[2]))
    if height <= 0 or width <= 0:
        raise ValueError(f"image_bgr must have positive height and width (got {width}x{height}).")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"image_bgr must have dtype uint8 (got {image_bgr.dtype}).")
    return height, width, channels


def preprocess_image(
    image_bgr: np.ndarray,
    *,
    max_dimension: int = 1024,
    convert_to_rgb: bool = True,
) -> PreprocessedImage:
    """Prepare a BGR image for downstream computational analysis without mutating input.

    Strategy:
    - Images with ``max(width, height) > max_dimension`` are downscaled using ``cv2.INTER_AREA``
      while preserving the original aspect ratio.
    - Smaller images are never upscaled and are returned as a read-only view (zero copy) so
      the original image cannot be mutated through the returned object.
    - OpenCV decodes images as BGR; conversion to RGB is performed explicitly only when
      ``convert_to_rgb=True``.
    """
    start = time.perf_counter()

    orig_h, orig_w, orig_channels = _validate_bgr_input(image_bgr)
    if max_dimension <= 0:
        raise ValueError(f"max_dimension must be positive (got {max_dimension}).")
    orig_aspect = orig_w / float(orig_h)

    target_w, target_h, scale_factor, was_resized = compute_resized_dimensions(
        orig_w,
        orig_h,
        max_dimension,
    )

    if was_resized:
        resized_bgr = cv2.resize(image_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        interpolation = "INTER_AREA"
    else:
        resized_bgr = image_bgr.view()
        resized_bgr.setflags(write=False)
        interpolation = "none"

    if convert_to_rgb:
        image_rgb: np.ndarray | None = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        output_color_space = "RGB"
        channel_order_converted = True
        means_u8, stds_u8 = cv2.meanStdDev(image_rgb)
        means_norm = tuple(round(float(means_u8[idx, 0]) / 255.0, 4) for idx in (0, 1, 2))
        stds_norm = tuple(round(float(stds_u8[idx, 0]) / 255.0, 4) for idx in (0, 1, 2))
    else:
        image_rgb = None
        output_color_space = "BGR"
        channel_order_converted = False
        # Compute RGB-ordered normalized stats directly from BGR without allocating an RGB copy.
        means_u8, stds_u8 = cv2.meanStdDev(resized_bgr)
        means_norm = tuple(round(float(means_u8[idx, 0]) / 255.0, 4) for idx in (2, 1, 0))
        stds_norm = tuple(round(float(stds_u8[idx, 0]) / 255.0, 4) for idx in (2, 1, 0))

    out_channels = int(resized_bgr.shape[2])
    out_aspect = target_w / float(target_h)
    aspect_delta = abs(orig_aspect - out_aspect)

    duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
    metadata = PreprocessingMetadata(
        original_width=orig_w,
        original_height=orig_h,
        original_channels=orig_channels,
        original_aspect_ratio=round(orig_aspect, 6),
        original_color_space="BGR",
        output_width=target_w,
        output_height=target_h,
        output_channels=out_channels,
        output_aspect_ratio=round(out_aspect, 6),
        aspect_ratio_delta=round(aspect_delta, 6),
        output_color_space=output_color_space,
        was_resized=was_resized,
        scale_factor=round(scale_factor, 6),
        resize_strategy="downscale_only_preserve_aspect_ratio",
        interpolation=interpolation,
        channel_order_converted=channel_order_converted,
        original_preserved=True,
        output_dtype=str(resized_bgr.dtype),
        normalization_range=(0.0, 1.0),
        rgb_channel_means_normalized=(means_norm[0], means_norm[1], means_norm[2]),
        rgb_channel_stds_normalized=(stds_norm[0], stds_norm[1], stds_norm[2]),
        processing_time_ms=duration_ms,
    )
    return PreprocessedImage(image_bgr=resized_bgr, image_rgb=image_rgb, metadata=metadata)
