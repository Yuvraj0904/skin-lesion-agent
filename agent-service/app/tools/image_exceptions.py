"""Domain exceptions for image validation, quality, preprocessing, and feature analysis."""

from __future__ import annotations

from typing import Any


class ImageProcessingError(Exception):
    """Structured error raised by image-processing tools and services."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        status_code: int = 400,
        details: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details
