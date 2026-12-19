"""Dependency-injected reference-image comparison provider boundary.

No curated reference-image dataset exists in the repository at Phase 4. The default
provider explicitly reports ``unavailable`` rather than fabricating reference matches,
downloading external images, or producing benign/malignant labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

ComparisonStatus = Literal["available", "unavailable", "error"]


@dataclass(frozen=True)
class ReferenceMatch:
    reference_id: str
    similarity_score: float
    similarity_metric: str
    notes: str = ""


@dataclass(frozen=True)
class ReferenceComparisonResult:
    status: ComparisonStatus
    method: str | None = None
    reference_source: str | None = None
    matches: tuple[ReferenceMatch, ...] = field(default_factory=tuple)
    limitations: tuple[str, ...] = field(default_factory=tuple)
    message: str = ""


class ReferenceComparisonProvider(Protocol):
    """Protocol for comparing an image against an explicitly configured reference source."""

    async def compare_image(
        self,
        image_bgr: np.ndarray,
        *,
        max_matches: int = 3,
    ) -> ReferenceComparisonResult: ...


class UnavailableReferenceComparisonProvider:
    """Default provider when no curated reference-image dataset is configured."""

    async def compare_image(
        self,
        image_bgr: np.ndarray,
        *,
        max_matches: int = 3,
    ) -> ReferenceComparisonResult:
        _ = (image_bgr, max_matches)
        return ReferenceComparisonResult(
            status="unavailable",
            method=None,
            reference_source=None,
            matches=(),
            limitations=(
                "No curated, validated reference-image dataset is configured in this deployment.",
                "Similarity scores, even when available, are never diagnostic probabilities.",
            ),
            message=(
                "Lesion image comparison is unavailable because no trusted reference source "
                "is configured."
            ),
        )
