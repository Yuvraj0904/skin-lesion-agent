"""Dependency-injected historical record repository boundary.

MongoDB belongs strictly to the Node.js backend. The Python agent service MUST NOT
connect directly to MongoDB. Historical records are supplied either through an
authenticated internal backend request boundary or dependency-injected repositories.
"""

from __future__ import annotations

from collections.abc import Sequence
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
    lesion_id: str | None = None
    image_available: bool = True


@dataclass(frozen=True)
class AuthorizedHistoryRecord:
    """Historical record scoped to a verified user and lesion, supplied by the backend."""

    user_id: str
    lesion_id: str
    record_id: str
    recorded_at: str
    summary: str
    image_sha256: str | None = None
    quality_status: str | None = None
    image_available: bool = True


@dataclass(frozen=True)
class HistoryRetrievalResult:
    status: HistoryStatus
    records: tuple[HistoryRecord, ...] = field(default_factory=tuple)
    message: str = ""
    source: str = "none"
    lesion_id: str | None = None
    rejected_count: int = 0


class HistoryRepository(Protocol):
    """Protocol for retrieving historical analysis records for a verified user."""

    async def get_user_history(
        self,
        user_id: str | None,
        *,
        limit: int = 5,
    ) -> HistoryRetrievalResult: ...


class UnavailableHistoryRepository:
    """Default repository when backend analysis-history persistence is not supplied."""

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
                "Historical lesion record data was not provided by the authenticated "
                "Node.js backend. The agent service does not access MongoDB directly."
            ),
            source="unavailable",
        )


class BackendProvidedHistoryRepository:
    """In-request history repository backed strictly by backend-authorized records.

    Enforces user ownership and stable lesion-identifier scoping independently of Gemini.
    Never silently mixes records belonging to different users or different lesions.
    """

    def __init__(
        self,
        records: Sequence[AuthorizedHistoryRecord],
        *,
        expected_user_id: str | None,
        expected_lesion_id: str | None = None,
        source: str = "backend_authorized_payload",
    ) -> None:
        self._records = tuple(records)
        self._expected_user_id = (expected_user_id or "").strip() or None
        self._expected_lesion_id = (expected_lesion_id or "").strip() or None
        self._source = source

    async def get_user_history(
        self,
        user_id: str | None,
        *,
        limit: int = 5,
        lesion_id: str | None = None,
    ) -> HistoryRetrievalResult:
        normalized_user = (user_id or "").strip()
        if not normalized_user:
            return HistoryRetrievalResult(
                status="unauthenticated",
                records=(),
                message=(
                    "No verified authenticated user identity was supplied; "
                    "historical records cannot be retrieved."
                ),
                source=self._source,
            )

        if self._expected_user_id and normalized_user != self._expected_user_id:
            return HistoryRetrievalResult(
                status="error",
                records=(),
                message=(
                    "Authenticated user mismatch detected during historical record retrieval. "
                    "Cross-user access is strictly forbidden."
                ),
                source=self._source,
            )

        target_lesion_id = (lesion_id or self._expected_lesion_id or "").strip() or None
        safe_limit = max(1, min(int(limit), 50))

        matched: list[HistoryRecord] = []
        rejected_count = 0
        seen_record_ids: set[str] = set()

        for rec in self._records:
            rec_user = (rec.user_id or "").strip()
            rec_lesion = (rec.lesion_id or "").strip()
            rec_id = (rec.record_id or "").strip()

            if not rec_user or not rec_lesion or not rec_id:
                rejected_count += 1
                continue

            # Never expose another user's records.
            if rec_user != normalized_user:
                rejected_count += 1
                continue

            # When lesion-scoped, never silently select records from another lesion.
            if target_lesion_id is not None and rec_lesion != target_lesion_id:
                rejected_count += 1
                continue

            if rec_id in seen_record_ids:
                continue
            seen_record_ids.add(rec_id)

            # Strip user_id/PII before returning structured records to workflow/LLM.
            summary_text = (rec.summary or "").strip()[:300]
            if not rec.image_available:
                summary_text = (
                    f"{summary_text} [Image reference unavailable]".strip()
                    if summary_text
                    else "Image reference unavailable."
                )

            matched.append(
                HistoryRecord(
                    record_id=rec_id,
                    recorded_at=rec.recorded_at,
                    summary=summary_text,
                    image_sha256=rec.image_sha256,
                    quality_status=rec.quality_status,
                    lesion_id=rec_lesion,
                    image_available=bool(rec.image_available),
                )
            )

        if not matched:
            if rejected_count > 0 and target_lesion_id is not None:
                return HistoryRetrievalResult(
                    status="error",
                    records=(),
                    message=(
                        "Supplied historical records failed user or lesion-ID verification "
                        "and were rejected."
                    ),
                    source=self._source,
                    lesion_id=target_lesion_id,
                    rejected_count=rejected_count,
                )
            return HistoryRetrievalResult(
                status="empty",
                records=(),
                message="No historical records are available for this lesion.",
                source=self._source,
                lesion_id=target_lesion_id,
                rejected_count=rejected_count,
            )

        # Sort newest first for retrieval display
        matched.sort(key=lambda r: r.recorded_at or "", reverse=True)
        selected = tuple(matched[:safe_limit])
        note = (
            f"Retrieved {len(selected)} authorized historical record(s)"
            + (f" for lesion '{target_lesion_id}'." if target_lesion_id else ".")
        )
        if rejected_count > 0:
            note += f" {rejected_count} record(s) failed ownership/lesion validation and were excluded."

        return HistoryRetrievalResult(
            status="available",
            records=selected,
            message=note,
            source=self._source,
            lesion_id=target_lesion_id,
            rejected_count=rejected_count,
        )
