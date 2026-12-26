"""Request-scoped runtime context injected into LangGraph tools via RunnableConfig.

Avoids global mutable state and prevents large image bytes or private user records
from entering ordinary LLM conversation messages or logs.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from app.config.settings import Settings
from app.services.history_repository import HistoryRepository
from app.services.image_processing_service import BoundedImageExecutor
from app.services.reference_comparison import ReferenceComparisonProvider
from app.tools.image_validation import (
    ImageValidationLimits,
    ValidatedImage,
    validate_and_decode_image,
)

AGENT_EDUCATIONAL_DISCLAIMER = (
    "DermaGuard AI is strictly an educational skin-lesion risk-awareness system and is NOT "
    "a medical device. It does not diagnose skin cancer, classify lesions as benign or "
    "malignant, generate clinical ABCD scores, or estimate physical dimensions without "
    "validated scale calibration. Consult a qualified healthcare professional or "
    "dermatologist for any concerning skin lesion."
)


@dataclass
class AgentRuntimeContext:
    """Isolated per-request execution container passed via LangGraph configurable context."""

    request_id: str
    raw_image_bytes: bytes
    filename: str | None
    content_type: str | None
    authenticated_user_id: str | None
    analysis_request: str
    analysis_context: dict[str, Any]
    settings: Settings
    image_executor: BoundedImageExecutor
    history_repository: HistoryRepository
    reference_provider: ReferenceComparisonProvider

    # Optional Phase 5 longitudinal same-lesion comparison context (never passed raw to LLM)
    lesion_id: str | None = None
    current_record_id: str | None = None
    previous_record_id: str | None = None
    previous_lesion_id: str | None = None
    current_lesion_id: str | None = None
    previous_user_id: str | None = None
    current_user_id: str | None = None
    user_confirmed_same_lesion: bool = False
    previous_image_bytes: bytes | None = None
    previous_filename: str | None = None
    previous_content_type: str | None = None

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    validated_image: ValidatedImage | None = None
    image_quality: dict[str, Any] | None = None
    image_quality_status: str | None = None
    quality_blocked: bool = False
    image_preprocessing: dict[str, Any] | None = None
    visual_features: dict[str, Any] | None = None
    historical_records: dict[str, Any] | None = None
    lesion_comparison: dict[str, Any] | None = None
    safety_validation: dict[str, Any] | None = None
    final_report: dict[str, Any] | None = None

    tools_selected: list[str] = field(default_factory=list)
    tools_executed: list[str] = field(default_factory=list)
    tool_execution_history: list[dict[str, Any]] = field(default_factory=list)
    tool_results: dict[str, Any] = field(default_factory=dict)
    tool_errors: list[dict[str, str]] = field(default_factory=list)
    latest_tool_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    missing_information: list[str] = field(default_factory=list)
    _general_missing_information: list[str] = field(default_factory=list, repr=False)
    _tool_missing_information: dict[str, list[str]] = field(default_factory=dict, repr=False)
    warnings: list[str] = field(default_factory=list)

    def _rebuild_missing_information_locked(self) -> None:
        """Rebuild deduplicated missing_information from general + active per-tool entries."""
        combined: list[str] = []
        for item in self._general_missing_information:
            if item and item not in combined:
                combined.append(item)
        for items in self._tool_missing_information.values():
            for item in items:
                if item and item not in combined:
                    combined.append(item)
        self.missing_information = combined

    def record_selected_tools(self, tool_names: list[str]) -> None:
        with self._lock:
            self.tools_selected.extend(tool_names)

    def record_tool_execution(
        self,
        *,
        tool_name: str,
        status: str,
        duration_ms: float,
        result: dict[str, Any] | None = None,
        error_code: str | None = None,
        message: str | None = None,
    ) -> None:
        with self._lock:
            if tool_name not in self.tools_executed:
                self.tools_executed.append(tool_name)
            self.tool_execution_history.append(
                {
                    "tool_name": tool_name,
                    "status": status,
                    "duration_ms": round(max(0.0, duration_ms), 2),
                    "error_code": error_code,
                    "message": message,
                }
            )
            self.latest_tool_status[tool_name] = {
                "status": status,
                "error_code": error_code,
                "message": message,
            }
            if result is not None:
                self.tool_results[tool_name] = result
            if status == "succeeded":
                self.tool_errors = [
                    err for err in self.tool_errors if err.get("tool_name") != tool_name
                ]
                if self._tool_missing_information.pop(tool_name, None) is not None:
                    self._rebuild_missing_information_locked()
            elif error_code is not None:
                self.tool_errors = [
                    err for err in self.tool_errors if err.get("tool_name") != tool_name
                ]
                self.tool_errors.append(
                    {
                        "tool_name": tool_name,
                        "error_code": error_code,
                        "message": message or "Tool execution failed.",
                    }
                )
            elif status in ("blocked", "unavailable", "failed"):
                # Replace any superseded prior error_code entry when a later attempt has none.
                self.tool_errors = [
                    err for err in self.tool_errors if err.get("tool_name") != tool_name
                ]

    def add_missing_information(self, item: str, *, tool_name: str | None = None) -> None:
        with self._lock:
            if not item:
                return
            if tool_name is None:
                if item not in self._general_missing_information:
                    self._general_missing_information.append(item)
            else:
                bucket = self._tool_missing_information.setdefault(tool_name, [])
                if item not in bucket:
                    bucket.append(item)
            self._rebuild_missing_information_locked()

    def clear_tool_missing_information(self, tool_name: str) -> None:
        with self._lock:
            if self._tool_missing_information.pop(tool_name, None) is not None:
                self._rebuild_missing_information_locked()

    def add_warning(self, warning: str) -> None:
        with self._lock:
            if warning and warning not in self.warnings:
                self.warnings.append(warning)

    async def get_or_validate_image(self) -> ValidatedImage:
        """Validate and decode the request image at most once across all Phase 3 tools."""
        with self._lock:
            if self.validated_image is not None:
                return self.validated_image

        limits = ImageValidationLimits(
            max_file_bytes=self.settings.max_upload_bytes,
            min_dimension=self.settings.image_min_dimension,
            max_dimension=self.settings.image_max_dimension,
            max_pixels=self.settings.image_max_pixels,
        )
        validated = await self.image_executor.run(
            lambda: validate_and_decode_image(
                self.raw_image_bytes,
                limits=limits,
                filename=self.filename,
                content_type=self.content_type,
            )
        )
        with self._lock:
            if self.validated_image is None:
                self.validated_image = validated
            return self.validated_image
