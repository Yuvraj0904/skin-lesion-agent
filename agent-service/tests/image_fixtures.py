"""Deterministic synthetic image generators for unit and API tests (no external downloads)."""

from __future__ import annotations

import math
import struct
import zlib

import cv2
import numpy as np


def encode_bgr(image_bgr: np.ndarray, ext: str = ".png", params: list[int] | None = None) -> bytes:
    ok, buf = cv2.imencode(ext, image_bgr, params or [])
    assert ok, f"Failed to encode synthetic image with extension {ext}"
    return buf.tobytes()


def make_uniform_image(
    width: int = 240,
    height: int = 240,
    color_bgr: tuple[int, int, int] = (180, 195, 215),
) -> np.ndarray:
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:, :] = color_bgr
    return img


def make_sharp_textured_image(width: int = 256, height: int = 256) -> np.ndarray:
    """High-frequency checkerboard + crisp geometric edges on a balanced mid-tone background."""
    img = make_uniform_image(width, height, (135, 135, 135))
    cell = 8
    for y in range(0, height, cell):
        for x in range(0, width, cell):
            if ((x // cell) + (y // cell)) % 2 == 0:
                img[y : y + cell, x : x + cell] = (95, 95, 95)
            else:
                img[y : y + cell, x : x + cell] = (175, 175, 175)
    cv2.rectangle(img, (48, 48), (208, 208), (150, 150, 150), thickness=2)
    cv2.circle(img, (width // 2, height // 2), 40, (60, 60, 60), thickness=2)
    return img


def make_blurred_image(width: int = 256, height: int = 256) -> np.ndarray:
    sharp = make_sharp_textured_image(width, height)
    return cv2.GaussianBlur(sharp, (31, 31), sigmaX=12.0)


def make_dark_image(width: int = 200, height: int = 200) -> np.ndarray:
    return make_uniform_image(width, height, (12, 12, 12))


def make_overexposed_image(width: int = 200, height: int = 200) -> np.ndarray:
    return make_uniform_image(width, height, (250, 250, 250))


def make_uneven_illumination_image(width: int = 240, height: int = 240) -> np.ndarray:
    """Strong left-to-right lighting gradient from dark shadow to bright highlight."""
    gradient = np.linspace(15, 245, width, dtype=np.uint8)
    row = np.repeat(gradient[np.newaxis, :], height, axis=0)
    return cv2.merge([row, row, row])


def make_symmetric_circle_lesion(
    width: int = 256,
    height: int = 256,
    radius: int = 55,
    bg_bgr: tuple[int, int, int] = (190, 205, 225),
    fg_bgr: tuple[int, int, int] = (45, 55, 90),
) -> np.ndarray:
    img = make_uniform_image(width, height, bg_bgr)
    cv2.circle(img, (width // 2, height // 2), radius, fg_bgr, thickness=-1)
    return img


def make_asymmetric_lesion(
    width: int = 256,
    height: int = 256,
    bg_bgr: tuple[int, int, int] = (190, 205, 225),
    fg_bgr: tuple[int, int, int] = (40, 50, 85),
) -> np.ndarray:
    """Clearly asymmetric L-shaped synthetic region centered away from frame borders."""
    img = make_uniform_image(width, height, bg_bgr)
    cv2.rectangle(img, (65, 65), (125, 195), fg_bgr, thickness=-1)
    cv2.rectangle(img, (125, 145), (195, 195), fg_bgr, thickness=-1)
    cv2.circle(img, (175, 105), 18, fg_bgr, thickness=-1)
    return img


def make_irregular_star_lesion(
    width: int = 256,
    height: int = 256,
    points: int = 10,
    outer_radius: int = 80,
    inner_radius: int = 30,
    bg_bgr: tuple[int, int, int] = (190, 205, 225),
    fg_bgr: tuple[int, int, int] = (40, 45, 80),
) -> np.ndarray:
    """Spiky star polygon with low circularity and low solidity."""
    img = make_uniform_image(width, height, bg_bgr)
    cx, cy = width // 2, height // 2
    vertices = []
    for i in range(points * 2):
        angle = (math.pi * i) / points
        r = outer_radius if i % 2 == 0 else inner_radius
        vertices.append([int(round(cx + r * math.cos(angle))), int(round(cy + r * math.sin(angle)))])
    poly = np.asarray(vertices, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(img, [poly], fg_bgr)
    return img


def make_variegated_color_lesion(width: int = 256, height: int = 256) -> np.ndarray:
    """Centered circle containing multiple distinct colors on a light uniform background."""
    img = make_uniform_image(width, height, (205, 215, 230))
    cx, cy = width // 2, height // 2
    radius = 60
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), radius, 255, thickness=-1)

    # Four quadrants with distinct hues/luminances inside the circle
    img[(mask == 255) & (np.arange(height)[:, None] < cy) & (np.arange(width)[None, :] < cx)] = (
        25, 35, 140
    )
    img[(mask == 255) & (np.arange(height)[:, None] < cy) & (np.arange(width)[None, :] >= cx)] = (
        30, 90, 50
    )
    img[(mask == 255) & (np.arange(height)[:, None] >= cy) & (np.arange(width)[None, :] < cx)] = (
        120, 40, 40
    )
    img[(mask == 255) & (np.arange(height)[:, None] >= cy) & (np.arange(width)[None, :] >= cx)] = (
        20, 20, 35
    )
    return img


def make_clipped_border_lesion(width: int = 256, height: int = 256) -> np.ndarray:
    """Dark region heavily touching the left and top edges of the frame."""
    img = make_uniform_image(width, height, (200, 210, 225))
    cv2.rectangle(img, (0, 0), (140, 140), (35, 45, 75), thickness=-1)
    return img


def make_competing_regions_image(width: int = 256, height: int = 256) -> np.ndarray:
    """Two equally sized high-contrast blobs to trigger competing-region reliability warnings."""
    img = make_uniform_image(width, height, (200, 210, 225))
    cv2.circle(img, (75, height // 2), 36, (35, 45, 80), thickness=-1)
    cv2.circle(img, (181, height // 2), 36, (35, 45, 80), thickness=-1)
    return img


def make_synthetic_png_with_header_dimensions(width: int, height: int) -> bytes:
    """Build a minimal PNG header claiming arbitrary dimensions (decompression-bomb test)."""
    signature = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF
    ihdr_chunk = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + struct.pack(">I", ihdr_crc)
    iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF
    iend_chunk = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)
    return signature + ihdr_chunk + iend_chunk
