"""Dependency-injected historical record repository boundary.

MongoDB belongs strictly to the Node.js backend. The Python agent service MUST NOT
connect directly to MongoDB. Implementations may call an authenticated internal
backend endpoint once persistence exists in the backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

HistoryStatus = Literal["available", "empty", "unauthenticated", "unavailable", "error"]


@dataclass(frozen=True)
class HistoryRecord:
    record_id: str
    recorded_at: str
    summary: str
    image_sha256: str | None = None
    quality_status: str | None = None


@dataclass(frozen=True)
class HistoryRetrievalResult:
    status: HistoryStatus
    records: tuple[HistoryRecord, ...] = field(default_factory=tuple)
    message: str = ""
    source: str = "none"


class HistoryRepository(Protocol):
    """Protocol for retrieving historical analysis records for a verified user."""

    async def get_user_history(
        self,
        user_id: str | None,
        *,
        limit: int = 5,
    ) -> HistoryRetrievalResult: ...


class UnavailableHistoryRepository:
    """Default repository when backend analysis-history persistence is not yet wired."""

    async def get_user_history(
        self,
        user_id: str | None,
        *,
        limit: int = 5,
    ) -> HistoryRetrievalResult:
        _ = limit
        if not user_id:
            return HistoryRetrievalResult(
                status="unauthenticated",
                records=(),
                message=(
                    "No verified authenticated user identity was supplied; "
                    "historical records cannot be queried."
                ),
                source="unavailable",
            )
        return HistoryRetrievalResult(
            status="unavailable",
            records=(),
            message=(
                "Historical analysis record storage is not yet available in the Node.js backend. "
                "The agent service does not access MongoDB directly."
            ),
            source="unavailable",
        )
