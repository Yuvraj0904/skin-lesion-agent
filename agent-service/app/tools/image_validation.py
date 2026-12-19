"""Reusable image upload validation and safe OpenCV decoding (no disk writes)."""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from app.tools.image_exceptions import ImageProcessingError

SUPPORTED_FORMATS: tuple[str, ...] = ("jpeg", "png", "webp")

_EXTENSION_TO_FORMAT: dict[str, str] = {
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".png": "png",
    ".webp": "webp",
}

_MIME_TO_FORMAT: dict[str, str] = {
    "image/jpeg": "jpeg",
    "image/jpg": "jpeg",
    "image/png": "png",
    "image/x-png": "png",
    "image/webp": "webp",
}

_JPEG_SOF_MARKERS = frozenset(
    {
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
)
_JPEG_STANDALONE_MARKERS = frozenset({0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8})


@dataclass(frozen=True)
class ImageValidationLimits:
    """Centralized validation limits enforced before and after OpenCV decoding."""

    max_file_bytes: int
    min_dimension: int = 16
    max_dimension: int = 4096
    max_pixels: int = 16_000_000
    allowed_formats: tuple[str, ...] = SUPPORTED_FORMATS


@dataclass(frozen=True)
class ImageValidationMetadata:
    """Structured metadata returned after validating and decoding an image."""

    detected_format: str
    declared_filename_extension: str | None
    declared_content_type: str | None
    file_size_bytes: int
    sha256: str
    width: int
    height: int
    pixel_count: int
    original_channels: int
    original_bit_depth: int
    had_alpha_channel: bool
    color_space: str = "BGR"
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ValidatedImage:
    """Read-only decoded BGR image paired with its validation metadata."""

    image_bgr: np.ndarray
    metadata: ImageValidationMetadata


def detect_format_from_magic(data: bytes) -> str | None:
    """Identify image format solely from file magic bytes."""
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def _parse_png_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < 24 or data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack_from(">II", data, 16)
    return int(width), int(height)


def _has_complete_png_chunks(data: bytes) -> bool:
    """Validate PNG chunk framing, CRCs, IHDR/IDAT/IEND presence, and absence of trailing bytes."""
    length = len(data)
    pos = 8
    saw_ihdr = False
    saw_idat = False
    while pos + 12 <= length:
        chunk_len = struct.unpack_from(">I", data, pos)[0]
        chunk_type = data[pos + 4 : pos + 8]
        chunk_data_start = pos + 8
        chunk_data_end = chunk_data_start + chunk_len
        chunk_end = chunk_data_end + 4
        if chunk_end > length:
            return False

        expected_crc = struct.unpack_from(">I", data, chunk_data_end)[0]
        actual_crc = zlib.crc32(data[pos + 4 : chunk_data_end]) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            return False

        if not saw_ihdr:
            if chunk_type != b"IHDR" or chunk_len != 13:
                return False
            saw_ihdr = True
        elif chunk_type == b"IHDR":
            # Duplicate IHDR is invalid.
            return False
        elif chunk_type == b"IDAT":
            saw_idat = True
        elif chunk_type == b"IEND":
            # Valid IEND has zero length, must follow at least one IDAT, and no trailing bytes.
            return chunk_len == 0 and saw_idat and chunk_end == length

        pos = chunk_end
    return False


def _parse_jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    length = len(data)
    pos = 2  # Skip initial SOI (0xFF 0xD8)
    while pos < length:
        if data[pos] != 0xFF:
            return None
        while pos < length and data[pos] == 0xFF:
            pos += 1
        if pos >= length:
            return None
        marker = data[pos]
        pos += 1
        if marker in (0xD9, 0xDA):  # EOI or SOS (image data begins)
            return None
        if marker in _JPEG_STANDALONE_MARKERS:
            continue
        if pos + 2 > length:
            return None
        segment_len = struct.unpack_from(">H", data, pos)[0]
        if segment_len < 2 or pos + segment_len > length:
            return None
        if marker in _JPEG_SOF_MARKERS:
            if segment_len < 7:
                return None
            height, width = struct.unpack_from(">HH", data, pos + 3)
            return int(width), int(height)
        pos += segment_len
    return None


def _parse_webp_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < 30:
        return None
    chunk_type = data[12:16]
    if chunk_type == b"VP8X":
        width = 1 + int.from_bytes(data[24:27], "little")
        height = 1 + int.from_bytes(data[27:30], "little")
        return width, height
    if chunk_type == b"VP8L":
        if data[20] != 0x2F:
            return None
        packed = struct.unpack_from("<I", data, 21)[0]
        width = (packed & 0x3FFF) + 1
        height = ((packed >> 14) & 0x3FFF) + 1
        return int(width), int(height)
    if chunk_type == b"VP8 ":
        # Keyframe has bit 0 == 0 and start code 0x9D 0x01 0x2A at bytes 23..26
        if (data[20] & 0x01) != 0 or data[23:26] != b"\x9d\x01\x2a":
            return None
        width = struct.unpack_from("<H", data, 26)[0] & 0x3FFF
        height = struct.unpack_from("<H", data, 28)[0] & 0x3FFF
        return int(width), int(height)
    return None


def parse_header_dimensions(data: bytes, fmt: str) -> tuple[int, int] | None:
    """Extract (width, height) from image headers before allocating decode buffers."""
    if fmt == "png":
        return _parse_png_dimensions(data)
    if fmt == "jpeg":
        return _parse_jpeg_dimensions(data)
    if fmt == "webp":
        return _parse_webp_dimensions(data)
    return None


def _validate_dimensions(width: int, height: int, limits: ImageValidationLimits) -> None:
    if width <= 0 or height <= 0:
        raise ImageProcessingError(
            code="CORRUPTED_IMAGE",
            message="Image header contains invalid non-positive dimensions.",
            status_code=400,
        )
    if width < limits.min_dimension or height < limits.min_dimension:
        raise ImageProcessingError(
            code="INVALID_IMAGE_DIMENSIONS",
            message=(
                f"Image dimensions ({width}x{height}) are smaller than the minimum "
                f"supported size of {limits.min_dimension}x{limits.min_dimension} pixels."
            ),
            status_code=400,
        )
    if width > limits.max_dimension or height > limits.max_dimension:
        raise ImageProcessingError(
            code="INVALID_IMAGE_DIMENSIONS",
            message=(
                f"Image dimensions ({width}x{height}) exceed the maximum permitted "
                f"dimension of {limits.max_dimension} pixels."
            ),
            status_code=400,
        )
    pixel_count = width * height
    if pixel_count > limits.max_pixels:
        raise ImageProcessingError(
            code="IMAGE_PIXELS_EXCEEDED",
            message=(
                f"Image pixel count ({pixel_count}) exceeds the maximum permitted "
                f"limit of {limits.max_pixels} pixels."
            ),
            status_code=413,
        )


def _normalize_content_type(raw_content_type: str | None) -> str | None:
    if not raw_content_type:
        return None
    normalized = raw_content_type.split(";", 1)[0].strip().lower()
    return normalized or None


def _extract_extension(filename: str | None) -> str | None:
    if not filename:
        return None
    ext = Path(filename).suffix.lower()
    return ext or None


def _validate_declared_format_consistency(
    *,
    detected_format: str,
    extension: str | None,
    content_type: str | None,
    allowed_formats: tuple[str, ...],
) -> None:
    if extension is not None:
        mapped_ext_format = _EXTENSION_TO_FORMAT.get(extension)
        if mapped_ext_format is None or mapped_ext_format not in allowed_formats:
            raise ImageProcessingError(
                code="FORMAT_MISMATCH",
                message=(
                    f"Filename extension '{extension}' does not match the detected "
                    f"image format '{detected_format}'."
                ),
                status_code=415,
            )
        if mapped_ext_format != detected_format:
            raise ImageProcessingError(
                code="FORMAT_MISMATCH",
                message=(
                    f"Filename extension '{extension}' implies '{mapped_ext_format}', "
                    f"but actual image content is '{detected_format}'."
                ),
                status_code=415,
            )

    if content_type is not None:
        mapped_mime_format = _MIME_TO_FORMAT.get(content_type)
        if mapped_mime_format is None or mapped_mime_format not in allowed_formats:
            raise ImageProcessingError(
                code="FORMAT_MISMATCH",
                message=(
                    f"Declared Content-Type '{content_type}' does not match the "
                    f"detected image format '{detected_format}'."
                ),
                status_code=415,
            )
        if mapped_mime_format != detected_format:
            raise ImageProcessingError(
                code="FORMAT_MISMATCH",
                message=(
                    f"Declared Content-Type '{content_type}' implies '{mapped_mime_format}', "
                    f"but actual image content is '{detected_format}'."
                ),
                status_code=415,
            )


def _to_uint8_bgr(decoded: np.ndarray) -> tuple[np.ndarray, int, int, bool, list[str]]:
    """Convert a decoded OpenCV image into a 3-channel uint8 BGR array without mutating input."""
    warnings: list[str] = []

    if decoded.dtype == np.uint8:
        bit_depth = 8
        working = decoded
    elif decoded.dtype == np.uint16:
        bit_depth = 16
        working = cv2.convertScaleAbs(decoded, alpha=1.0 / 256.0)
        warnings.append("16-bit image depth was scaled to 8-bit for computational analysis.")
    else:
        raise ImageProcessingError(
            code="UNSUPPORTED_IMAGE_DEPTH",
            message=f"Unsupported image bit depth/dtype '{decoded.dtype}'.",
            status_code=415,
        )

    if working.ndim == 2:
        original_channels = 1
        had_alpha = False
        bgr = cv2.cvtColor(working, cv2.COLOR_GRAY2BGR)
        warnings.append("Grayscale image was expanded to 3-channel BGR representation.")
    elif working.ndim == 3 and working.shape[2] == 3:
        original_channels = 3
        had_alpha = False
        bgr = working
    elif working.ndim == 3 and working.shape[2] == 4:
        original_channels = 4
        had_alpha = True
        bgr = cv2.cvtColor(working, cv2.COLOR_BGRA2BGR)
        warnings.append("Alpha channel was dropped to construct a 3-channel BGR image.")
    else:
        raise ImageProcessingError(
            code="CORRUPTED_IMAGE",
            message="Decoded image has an unsupported channel layout.",
            status_code=400,
        )

    if not bgr.flags.writeable:
        bgr = bgr.copy()
    bgr.setflags(write=False)
    return bgr, original_channels, bit_depth, had_alpha, warnings


def validate_and_decode_image(
    data: bytes,
    *,
    limits: ImageValidationLimits,
    filename: str | None = None,
    content_type: str | None = None,
) -> ValidatedImage:
    """Validate raw image bytes against format, size, and dimension guards, then decode safely."""
    if not data:
        raise ImageProcessingError(
            code="EMPTY_FILE",
            message="Uploaded image file is empty.",
            status_code=400,
        )

    file_size = len(data)
    if file_size > limits.max_file_bytes:
        raise ImageProcessingError(
            code="FILE_TOO_LARGE",
            message=(
                f"Uploaded image size ({file_size} bytes) exceeds the maximum permitted "
                f"limit of {limits.max_file_bytes} bytes."
            ),
            status_code=413,
        )

    detected_format = detect_format_from_magic(data)
    if detected_format is None or detected_format not in limits.allowed_formats:
        allowed_label = ", ".join(fmt.upper() for fmt in limits.allowed_formats)
        raise ImageProcessingError(
            code="UNSUPPORTED_FORMAT",
            message=f"Unsupported or unrecognized image format. Supported formats: {allowed_label}.",
            status_code=415,
        )

    normalized_ext = _extract_extension(filename)
    normalized_mime = _normalize_content_type(content_type)
    _validate_declared_format_consistency(
        detected_format=detected_format,
        extension=normalized_ext,
        content_type=normalized_mime,
        allowed_formats=limits.allowed_formats,
    )

    header_dims = parse_header_dimensions(data, detected_format)
    if header_dims is None:
        raise ImageProcessingError(
            code="CORRUPTED_IMAGE",
            message="Unable to read valid image dimensions from the file header.",
            status_code=400,
        )
    header_width, header_height = header_dims
    _validate_dimensions(header_width, header_height, limits)

    if detected_format == "png" and not _has_complete_png_chunks(data):
        raise ImageProcessingError(
            code="CORRUPTED_IMAGE",
            message="PNG file structure is incomplete, corrupted, or contains invalid trailing data.",
            status_code=400,
        )

    if detected_format == "jpeg" and not data.endswith(b"\xff\xd9"):
        # Note: EOI presence catches truncation/trailing corruption, though OpenCV/libjpeg
        # may still recover from certain mid-stream bit errors without returning None.
        raise ImageProcessingError(
            code="CORRUPTED_IMAGE",
            message="JPEG file is missing a valid end-of-image (EOI) marker.",
            status_code=400,
        )

    buffer = np.frombuffer(data, dtype=np.uint8)
    try:
        decoded = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ImageProcessingError(
            code="CORRUPTED_IMAGE",
            message="Image content could not be decoded by OpenCV.",
            status_code=400,
        ) from exc

    if decoded is None or decoded.size == 0 or decoded.ndim not in (2, 3):
        raise ImageProcessingError(
            code="CORRUPTED_IMAGE",
            message="Image content appears corrupted or truncated and could not be decoded.",
            status_code=400,
        )

    decoded_height, decoded_width = int(decoded.shape[0]), int(decoded.shape[1])
    _validate_dimensions(decoded_width, decoded_height, limits)
    if (decoded_width, decoded_height) != (header_width, header_height):
        raise ImageProcessingError(
            code="CORRUPTED_IMAGE",
            message=(
                f"Decoded image dimensions ({decoded_width}x{decoded_height}) do not match "
                f"header dimensions ({header_width}x{header_height})."
            ),
            status_code=400,
        )

    image_bgr, original_channels, bit_depth, had_alpha, warnings = _to_uint8_bgr(decoded)
    digest = hashlib.sha256(data).hexdigest()

    metadata = ImageValidationMetadata(
        detected_format=detected_format,
        declared_filename_extension=normalized_ext,
        declared_content_type=normalized_mime,
        file_size_bytes=file_size,
        sha256=digest,
        width=decoded_width,
        height=decoded_height,
        pixel_count=decoded_width * decoded_height,
        original_channels=original_channels,
        original_bit_depth=bit_depth,
        had_alpha_channel=had_alpha,
        color_space="BGR",
        warnings=tuple(warnings),
    )
    return ValidatedImage(image_bgr=image_bgr, metadata=metadata)
