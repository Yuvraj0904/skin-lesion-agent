"""Unit tests for image validation, magic-byte inspection, header limits, and safe decoding."""

from __future__ import annotations

import hashlib
import struct
import zlib

import cv2
import numpy as np
import pytest

from app.tools.image_exceptions import ImageProcessingError
from app.tools.image_validation import (
    ImageValidationLimits,
    detect_format_from_magic,
    parse_header_dimensions,
    validate_and_decode_image,
)
from tests.image_fixtures import (
    encode_bgr,
    make_symmetric_circle_lesion,
    make_synthetic_png_with_header_dimensions,
)

DEFAULT_LIMITS = ImageValidationLimits(
    max_file_bytes=2 * 1024 * 1024,
    min_dimension=16,
    max_dimension=2048,
    max_pixels=2_000_000,
)


@pytest.mark.parametrize(
    ("ext", "mime", "expected_fmt"),
    [
        (".jpg", "image/jpeg", "jpeg"),
        (".jpeg", "image/jpeg", "jpeg"),
        (".png", "image/png", "png"),
        (".webp", "image/webp", "webp"),
    ],
)
def test_valid_supported_formats_decode_cleanly(ext: str, mime: str, expected_fmt: str) -> None:
    src = make_symmetric_circle_lesion(128, 96)
    raw = encode_bgr(src, ext)

    result = validate_and_decode_image(
        raw,
        limits=DEFAULT_LIMITS,
        filename=f"sample{ext}",
        content_type=mime,
    )

    assert result.metadata.detected_format == expected_fmt
    assert result.metadata.width == 128
    assert result.metadata.height == 96
    assert result.metadata.pixel_count == 128 * 96
    assert result.metadata.color_space == "BGR"
    assert result.metadata.sha256 == hashlib.sha256(raw).hexdigest()
    assert result.image_bgr.shape == (96, 128, 3)
    assert result.image_bgr.flags.writeable is False


def test_alpha_png_and_grayscale_png_are_handled_with_warnings() -> None:
    rgba = np.full((64, 64, 4), (100, 120, 140, 200), dtype=np.uint8)
    raw_rgba = encode_bgr(rgba, ".png")
    res_rgba = validate_and_decode_image(
        raw_rgba, limits=DEFAULT_LIMITS, filename="alpha.png", content_type="image/png"
    )
    assert res_rgba.metadata.original_channels == 4
    assert res_rgba.metadata.had_alpha_channel is True
    assert res_rgba.image_bgr.shape == (64, 64, 3)
    assert any("Alpha channel" in w for w in res_rgba.metadata.warnings)

    gray = np.full((64, 64), 128, dtype=np.uint8)
    raw_gray = encode_bgr(gray, ".png")
    res_gray = validate_and_decode_image(
        raw_gray, limits=DEFAULT_LIMITS, filename="gray.png", content_type="image/png"
    )
    assert res_gray.metadata.original_channels == 1
    assert res_gray.image_bgr.shape == (64, 64, 3)
    assert any("Grayscale" in w for w in res_gray.metadata.warnings)


def test_empty_file_rejected() -> None:
    with pytest.raises(ImageProcessingError) as exc_info:
        validate_and_decode_image(b"", limits=DEFAULT_LIMITS, filename="empty.png", content_type="image/png")
    assert exc_info.value.code == "EMPTY_FILE"
    assert exc_info.value.status_code == 400


def test_oversized_file_rejected() -> None:
    raw = encode_bgr(make_symmetric_circle_lesion(128, 128), ".png")
    tight_limits = ImageValidationLimits(max_file_bytes=len(raw) - 1)

    with pytest.raises(ImageProcessingError) as exc_info:
        validate_and_decode_image(raw, limits=tight_limits, filename="big.png", content_type="image/png")
    assert exc_info.value.code == "FILE_TOO_LARGE"
    assert exc_info.value.status_code == 413


def test_unsupported_format_bmp_and_plain_text_rejected() -> None:
    bmp_bytes = encode_bgr(make_symmetric_circle_lesion(64, 64), ".bmp")
    with pytest.raises(ImageProcessingError) as exc_bmp:
        validate_and_decode_image(bmp_bytes, limits=DEFAULT_LIMITS, filename="a.bmp", content_type="image/bmp")
    assert exc_bmp.value.code == "UNSUPPORTED_FORMAT"
    assert exc_bmp.value.status_code == 415

    with pytest.raises(ImageProcessingError) as exc_txt:
        validate_and_decode_image(b"not an image", limits=DEFAULT_LIMITS, filename="a.txt", content_type="text/plain")
    assert exc_txt.value.code == "UNSUPPORTED_FORMAT"
    assert exc_txt.value.status_code == 415


def test_misleading_extension_and_mime_type_rejected() -> None:
    png_bytes = encode_bgr(make_symmetric_circle_lesion(64, 64), ".png")

    with pytest.raises(ImageProcessingError) as exc_ext:
        validate_and_decode_image(
            png_bytes,
            limits=DEFAULT_LIMITS,
            filename="disguised.jpg",
            content_type="image/png",
        )
    assert exc_ext.value.code == "FORMAT_MISMATCH"
    assert exc_ext.value.status_code == 415

    with pytest.raises(ImageProcessingError) as exc_mime:
        validate_and_decode_image(
            png_bytes,
            limits=DEFAULT_LIMITS,
            filename="real.png",
            content_type="image/jpeg",
        )
    assert exc_mime.value.code == "FORMAT_MISMATCH"
    assert exc_mime.value.status_code == 415

    with pytest.raises(ImageProcessingError) as exc_bad_mime:
        validate_and_decode_image(
            png_bytes,
            limits=DEFAULT_LIMITS,
            filename="real.png",
            content_type="text/plain",
        )
    assert exc_bad_mime.value.code == "FORMAT_MISMATCH"


def test_corrupted_truncated_image_rejected() -> None:
    valid_png = encode_bgr(make_symmetric_circle_lesion(128, 128), ".png")
    truncated_png = valid_png[:40]
    with pytest.raises(ImageProcessingError) as exc_info:
        validate_and_decode_image(
            truncated_png,
            limits=DEFAULT_LIMITS,
            filename="broken.png",
            content_type="image/png",
        )
    assert exc_info.value.code == "CORRUPTED_IMAGE"
    assert exc_info.value.status_code == 400

    valid_jpg = encode_bgr(make_symmetric_circle_lesion(128, 128), ".jpg")
    truncated_jpg = valid_jpg[:30]
    with pytest.raises(ImageProcessingError) as exc_jpg:
        validate_and_decode_image(
            truncated_jpg,
            limits=DEFAULT_LIMITS,
            filename="broken.jpg",
            content_type="image/jpeg",
        )
    assert exc_jpg.value.code == "CORRUPTED_IMAGE"
    assert exc_jpg.value.status_code == 400


def test_header_dimension_and_pixel_bomb_guards_reject_before_decode() -> None:
    # Header declares 10000x10000 in only ~45 bytes (exceeds max_dimension)
    bomb_png = make_synthetic_png_with_header_dimensions(10000, 10000)
    assert detect_format_from_magic(bomb_png) == "png"
    assert parse_header_dimensions(bomb_png, "png") == (10000, 10000)

    with pytest.raises(ImageProcessingError) as exc_dim:
        validate_and_decode_image(
            bomb_png, limits=DEFAULT_LIMITS, filename="bomb.png", content_type="image/png"
        )
    assert exc_dim.value.code == "INVALID_IMAGE_DIMENSIONS"

    # Within max_dimension (1800 <= 2048) but exceeds max_pixels (3,240,000 > 2,000,000)
    pixel_bomb = make_synthetic_png_with_header_dimensions(1800, 1800)
    with pytest.raises(ImageProcessingError) as exc_px:
        validate_and_decode_image(
            pixel_bomb, limits=DEFAULT_LIMITS, filename="pxbomb.png", content_type="image/png"
        )
    assert exc_px.value.code == "IMAGE_PIXELS_EXCEEDED"
    assert exc_px.value.status_code == 413

    # Too small
    tiny = encode_bgr(np.zeros((8, 8, 3), dtype=np.uint8), ".png")
    with pytest.raises(ImageProcessingError) as exc_tiny:
        validate_and_decode_image(
            tiny, limits=DEFAULT_LIMITS, filename="tiny.png", content_type="image/png"
        )
    assert exc_tiny.value.code == "INVALID_IMAGE_DIMENSIONS"


def test_png_crc_missing_idat_trailing_bytes_and_jpeg_eoi_and_webp_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = make_symmetric_circle_lesion(128, 128)
    valid_png = encode_bgr(sample, ".png")
    valid_jpg = encode_bgr(sample, ".jpg")
    valid_webp = encode_bgr(sample, ".webp")

    # PNG with corrupted IEND CRC
    bad_crc = valid_png[:-1] + bytes([valid_png[-1] ^ 0xFF])
    with pytest.raises(ImageProcessingError) as exc_crc:
        validate_and_decode_image(bad_crc, limits=DEFAULT_LIMITS, filename="c.png", content_type="image/png")
    assert exc_crc.value.code == "CORRUPTED_IMAGE"

    # PNG without IDAT chunk
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0)
    ihdr = struct.pack(">I", 13) + b"IHDR" + ihdr_data + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF)
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND") & 0xFFFFFFFF)
    with pytest.raises(ImageProcessingError) as exc_no_idat:
        validate_and_decode_image(sig + ihdr + iend, limits=DEFAULT_LIMITS, filename="n.png", content_type="image/png")
    assert exc_no_idat.value.code == "CORRUPTED_IMAGE"

    # PNG with trailing bytes after IEND
    with pytest.raises(ImageProcessingError) as exc_trail:
        validate_and_decode_image(valid_png + b"TRAILING", limits=DEFAULT_LIMITS, filename="t.png", content_type="image/png")
    assert exc_trail.value.code == "CORRUPTED_IMAGE"

    # JPEG missing EOI marker
    assert valid_jpg.endswith(b"\xff\xd9")
    with pytest.raises(ImageProcessingError) as exc_eoi:
        validate_and_decode_image(valid_jpg[:-2], limits=DEFAULT_LIMITS, filename="j.jpg", content_type="image/jpeg")
    assert exc_eoi.value.code == "CORRUPTED_IMAGE"

    # WebP truncated
    with pytest.raises(ImageProcessingError) as exc_webp:
        validate_and_decode_image(
            valid_webp[: len(valid_webp) // 2],
            limits=DEFAULT_LIMITS,
            filename="w.webp",
            content_type="image/webp",
        )
    assert exc_webp.value.code == "CORRUPTED_IMAGE"

    # Header dimensions != decoded dimensions
    monkeypatch.setattr(cv2, "imdecode", lambda *_a, **_kw: np.zeros((64, 64, 3), dtype=np.uint8))
    with pytest.raises(ImageProcessingError) as exc_mismatch:
        validate_and_decode_image(valid_png, limits=DEFAULT_LIMITS, filename="m.png", content_type="image/png")
    assert exc_mismatch.value.code == "CORRUPTED_IMAGE"
