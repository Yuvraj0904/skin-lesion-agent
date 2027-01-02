"""Strict Pydantic v2 schemas for Phase 6 structured PDF report generation."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from app.schemas.ml import Scores

_SAFE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")
_SHA256_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")


class PdfReportRequest(BaseModel):
    """Validated payload submitted internally by the authenticated Node.js backend."""

    model_config = ConfigDict(extra="forbid")

    user_reference: str = Field(..., min_length=1, max_length=128)
    lesion_id: str = Field(..., min_length=1, max_length=128)
    lesion_name: str = Field(default="Unnamed lesion", min_length=1, max_length=120)
    current_record_id: str = Field(..., min_length=1, max_length=128)
    previous_record_id: str | None = Field(default=None, max_length=128)
    image_upload_date: str = Field(..., min_length=1, max_length=64)
    previous_image_upload_date: str | None = Field(default=None, max_length=64)
    image_sha256: str | None = Field(default=None, max_length=64)
    analysis_timestamp: str | None = Field(default=None, max_length=64)
    completion_status: str | None = Field(default=None, max_length=64)

    patient_name: str | None = Field(default=None, max_length=120)
    notes: str = Field(default="", max_length=500)
    previous_notes: str = Field(default="", max_length=500)
    photo_base64: str | None = Field(default=None, max_length=13981016)
    previous_photo_base64: str | None = Field(default=None, max_length=13981016)
    previous_image_sha256: str | None = Field(default=None, max_length=64)
    attention_base64: str | None = Field(default=None, max_length=300000)
    abstained: bool = False

    # Measured / observed computational data (clearly distinguished from AI explanation)
    image_quality: dict[str, Any] | None = None
    visual_features: dict[str, Any] | None = None
    ml_prediction: Scores | None = None

    @model_validator(mode="after")
    def match_source_image(self):
        if self.ml_prediction and self.ml_prediction.image_sha256 != self.image_sha256:
            raise ValueError("Prediction image mismatch")
        return self
    historical_comparison: dict[str, Any] | None = None

    # AI-generated or deterministic educational text (ALWAYS re-validated before PDF rendering)
    educational_explanation: str = Field(default="", max_length=20000)
    recommended_next_step: str = Field(
        default=(
            "If you have any concern about a changing, symptomatic, or unusual skin spot, "
            "schedule an evaluation with a qualified healthcare professional or dermatologist."
        ),
        max_length=2000,
    )
    limitations: list[str] = Field(default_factory=list, max_length=50)
    warnings: list[str] = Field(default_factory=list, max_length=50)
    missing_information: list[str] = Field(default_factory=list, max_length=50)
    disclaimer: str | None = Field(default=None, max_length=2000)

    @field_validator("lesion_id", "current_record_id")
    @classmethod
    def validate_required_safe_id(cls, value: str) -> str:
        trimmed = value.strip()
        if not _SAFE_ID_PATTERN.match(trimmed):
            raise ValueError("Identifier must contain only letters, digits, underscores, or hyphens.")
        return trimmed

    @field_validator("previous_record_id")
    @classmethod
    def validate_optional_safe_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            return None
        if not _SAFE_ID_PATTERN.match(trimmed):
            raise ValueError("Identifier must contain only letters, digits, underscores, or hyphens.")
        return trimmed

    @field_validator("image_sha256")
    @classmethod
    def validate_optional_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip().lower()
        if not trimmed:
            return None
        if not _SHA256_PATTERN.match(trimmed):
            raise ValueError("image_sha256 must be a valid 64-character hex digest.")
        return trimmed
