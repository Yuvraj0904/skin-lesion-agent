"""Strict Pydantic v2 schemas for Phase 4 Agentic AI orchestration."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CompletionStatus = Literal[
    "completed",
    "completed_with_warnings",
    "quality_insufficient",
    "incomplete_max_iterations",
    "failed",
]


class AnalysisContextInput(BaseModel):
    """Optional structured context supplied alongside the uploaded image."""

    model_config = ConfigDict(extra="forbid")

    body_location: str | None = Field(default=None, max_length=100)
    user_concern: str | None = Field(default=None, max_length=500)
    reported_duration: str | None = Field(default=None, max_length=100)
    compare_with_history: bool = False
    compare_with_reference: bool = False
    notes: str | None = Field(default=None, max_length=500)
    # Phase 5 longitudinal lesion tracking & verification fields
    lesion_id: str | None = Field(default=None, max_length=128)
    current_record_id: str | None = Field(default=None, max_length=128)
    previous_record_id: str | None = Field(default=None, max_length=128)
    previous_lesion_id: str | None = Field(default=None, max_length=128)
    current_lesion_id: str | None = Field(default=None, max_length=128)
    user_confirmed_same_lesion: bool = False


class AuthorizedHistoryRecordInput(BaseModel):
    """Backend-supplied authorized historical record metadata for per-request LangGraph context."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(..., min_length=1, max_length=128)
    lesion_id: str = Field(..., min_length=1, max_length=128)
    record_id: str = Field(..., min_length=1, max_length=128)
    recorded_at: str = Field(..., min_length=1, max_length=64)
    summary: str = Field(default="", max_length=500)
    image_sha256: str | None = Field(default=None, max_length=64)
    quality_status: str | None = Field(default=None, max_length=32)
    image_available: bool = True


class ToolExecutionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    status: Literal["succeeded", "unavailable", "blocked", "failed"]
    duration_ms: float = Field(ge=0.0)
    error_code: str | None = None
    message: str | None = None


class HistoryRecordSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_id: str
    recorded_at: str
    summary: str
    image_sha256: str | None = None
    quality_status: str | None = None
    lesion_id: str | None = None
    image_available: bool = True


class HistoryResultSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["available", "empty", "unauthenticated", "unavailable", "error"]
    records: list[HistoryRecordSchema] = Field(default_factory=list)
    message: str
    source: str
    lesion_id: str | None = None
    rejected_count: int = 0


class ReferenceMatchSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference_id: str
    similarity_score: float
    similarity_metric: str
    notes: str = ""


class ComparisonResultSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["available", "unavailable", "blocked", "error"]
    method: str | None = None
    reference_source: str | None = None
    matches: list[ReferenceMatchSchema] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    message: str
    reliability: Literal["reliable", "limited", "unreliable"] | None = None
    comparison_id: str | None = None
    lesion_id: str | None = None
    previous_record_id: str | None = None
    current_record_id: str | None = None
    longitudinal_details: dict[str, Any] | None = None


class SafetyValidationSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    warnings: list[str] = Field(default_factory=list)
    rejected_claims: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    validation_details: dict[str, Any] = Field(default_factory=dict)


class FinalReportSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_version: str = "1.0.0"
    generated_deterministically: bool = True
    educational_summary: str
    image_quality_status: str | None = None
    preprocessing_performed: bool = False
    feature_analysis_status: str | None = None
    computational_findings: dict[str, Any] = Field(default_factory=dict)
    historical_comparison: HistoryResultSchema | None = None
    reference_comparison: ComparisonResultSchema | None = None
    unavailable_or_failed_items: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    recommended_next_step: str
    disclaimer: str


class AgentAnalyzeResponseData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    completion_status: CompletionStatus
    agent_summary: str
    prompt_version: str
    tools_selected: list[str] = Field(default_factory=list)
    tools_executed: list[str] = Field(default_factory=list)
    tool_execution_history: list[ToolExecutionRecord] = Field(default_factory=list)
    image_quality: dict[str, Any] | None = None
    image_preprocessing: dict[str, Any] | None = None
    visual_features: dict[str, Any] | None = None
    historical_records: HistoryResultSchema | None = None
    lesion_comparison: ComparisonResultSchema | None = None
    safety_validation: SafetyValidationSchema
    final_report: FinalReportSchema | None = None
    missing_information: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    iterations: int = Field(ge=0)
    disclaimer: str
