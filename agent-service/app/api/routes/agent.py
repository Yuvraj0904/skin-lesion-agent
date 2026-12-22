"""Internal FastAPI endpoint for Phase 4 LangGraph + Gemini agentic orchestration."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from pydantic import ValidationError

from app.api.dependencies import (
    extract_verified_user_id,
    get_agent_graph,
    get_app_settings,
    get_history_repository,
    get_image_executor,
    get_reference_provider,
    require_internal_service_auth,
    validate_no_query_params,
)
from app.config.settings import Settings
from app.schemas.agent import (
    AgentAnalyzeResponseData,
    AnalysisContextInput,
    AuthorizedHistoryRecordInput,
)
from app.schemas.common import ApiSuccessResponse, ErrorResponse
from app.services.agent_service import run_agent_analysis_pipeline
from app.services.history_repository import HistoryRepository
from app.services.image_processing_service import BoundedImageExecutor
from app.services.reference_comparison import ReferenceComparisonProvider
from app.tools.image_exceptions import ImageProcessingError

router = APIRouter(prefix="/agent", tags=["agent"])

_AGENT_ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "Invalid image, context JSON, or user header."},
    401: {"model": ErrorResponse, "description": "Missing or invalid internal service token."},
    413: {"model": ErrorResponse, "description": "Upload size or image pixel count exceeded limit."},
    415: {"model": ErrorResponse, "description": "Unsupported format or misleading extension/MIME."},
    422: {"model": ErrorResponse, "description": "Missing file upload or unexpected query params."},
    429: {"model": ErrorResponse, "description": "Service or AI model rate limit exceeded."},
    502: {"model": ErrorResponse, "description": "Upstream AI model execution error."},
    503: {"model": ErrorResponse, "description": "Service auth missing, capacity full, or model unavailable."},
    504: {"model": ErrorResponse, "description": "Request, model, or recursion timeout exceeded."},
}


def _parse_analysis_context(raw_context: str | None) -> AnalysisContextInput | None:
    if raw_context is None or not raw_context.strip():
        return None
    if len(raw_context) > 4096:
        raise ImageProcessingError(
            code="INVALID_ANALYSIS_CONTEXT",
            message="Analysis context JSON exceeds maximum permitted length.",
            status_code=400,
        )
    try:
        parsed = json.loads(raw_context)
    except json.JSONDecodeError as exc:
        raise ImageProcessingError(
            code="INVALID_ANALYSIS_CONTEXT",
            message="Analysis context must be valid JSON.",
            status_code=400,
        ) from exc

    if not isinstance(parsed, dict):
        raise ImageProcessingError(
            code="INVALID_ANALYSIS_CONTEXT",
            message="Analysis context must be a JSON object.",
            status_code=400,
        )

    try:
        return AnalysisContextInput.model_validate(parsed)
    except ValidationError as exc:
        details = [
            {
                "location": ".".join(str(part) for part in err.get("loc", ())),
                "message": str(err.get("msg", "Invalid context field.")),
                "type": str(err.get("type", "validation_error")),
            }
            for err in exc.errors()
        ]
        raise ImageProcessingError(
            code="INVALID_ANALYSIS_CONTEXT",
            message="Analysis context validation failed.",
            status_code=400,
            details=details,
        ) from exc


def _parse_history_records(raw_history: str | None) -> list[AuthorizedHistoryRecordInput] | None:
    if raw_history is None or not raw_history.strip():
        return None
    if len(raw_history) > 65536:
        raise ImageProcessingError(
            code="INVALID_HISTORY_RECORDS",
            message="Authorized history records JSON exceeds maximum permitted length.",
            status_code=400,
        )
    try:
        parsed = json.loads(raw_history)
    except json.JSONDecodeError as exc:
        raise ImageProcessingError(
            code="INVALID_HISTORY_RECORDS",
            message="Authorized history records must be valid JSON.",
            status_code=400,
        ) from exc

    if not isinstance(parsed, list):
        raise ImageProcessingError(
            code="INVALID_HISTORY_RECORDS",
            message="Authorized history records must be a JSON array.",
            status_code=400,
        )
    if len(parsed) > 50:
        raise ImageProcessingError(
            code="INVALID_HISTORY_RECORDS",
            message="Authorized history records array exceeds maximum permitted count (50).",
            status_code=400,
        )

    validated: list[AuthorizedHistoryRecordInput] = []
    for item in parsed:
        try:
            validated.append(AuthorizedHistoryRecordInput.model_validate(item))
        except ValidationError as exc:
            details = [
                {
                    "location": ".".join(str(part) for part in err.get("loc", ())),
                    "message": str(err.get("msg", "Invalid history record field.")),
                    "type": str(err.get("type", "validation_error")),
                }
                for err in exc.errors()
            ]
            raise ImageProcessingError(
                code="INVALID_HISTORY_RECORDS",
                message="Authorized history record validation failed.",
                status_code=400,
                details=details,
            ) from exc
    return validated


@router.post(
    "/analyze",
    response_model=ApiSuccessResponse[AgentAnalyzeResponseData],
    responses=_AGENT_ERROR_RESPONSES,
    dependencies=[
        Depends(validate_no_query_params),
        Depends(require_internal_service_auth),
    ],
    summary="Run dynamic Gemini + LangGraph educational lesion analysis orchestration",
    description=(
        "Internal service-to-service endpoint requiring a valid ``X-Internal-Service-Token``. "
        "Executes a single central Gemini orchestrator over seven specialized tools using "
        "LangGraph ``StateGraph`` dynamic tool calling. Never accepts arbitrary client-supplied "
        "``user_id`` form fields; verified identity comes solely from ``X-Authenticated-User-Id`` "
        "set by the authenticated backend caller."
    ),
)
async def analyze_with_agent(
    request: Request,
    file: UploadFile = File(..., description="Image file (JPEG, PNG, or WebP)."),
    analysis_request: str | None = Form(
        default=None,
        max_length=1000,
        description="Optional natural-language analysis request.",
    ),
    context: str | None = Form(
        default=None,
        description="Optional JSON string matching AnalysisContextInput.",
    ),
    previous_file: UploadFile | None = File(
        default=None,
        description="Optional authorized previous image file for confirmed longitudinal comparison.",
    ),
    history_records: str | None = Form(
        default=None,
        description="Optional JSON array of AuthorizedHistoryRecordInput supplied by the Node.js backend.",
    ),
    settings: Settings = Depends(get_app_settings),
    executor: BoundedImageExecutor = Depends(get_image_executor),
    history_repository: HistoryRepository = Depends(get_history_repository),
    reference_provider: ReferenceComparisonProvider = Depends(get_reference_provider),
    agent_graph: Any | None = Depends(get_agent_graph),
) -> ApiSuccessResponse[AgentAnalyzeResponseData]:
    parsed_context = _parse_analysis_context(context)
    parsed_history = _parse_history_records(history_records)
    authenticated_user_id = extract_verified_user_id(request)
    request_id = getattr(request.state, "request_id", "unknown")

    data = await run_agent_analysis_pipeline(
        file,
        request_id=request_id,
        analysis_request=analysis_request,
        analysis_context=parsed_context,
        authenticated_user_id=authenticated_user_id,
        settings=settings,
        executor=executor,
        history_repository=history_repository,
        reference_provider=reference_provider,
        injected_graph=agent_graph,
        previous_upload=previous_file,
        authorized_history_records=parsed_history,
    )
    return ApiSuccessResponse(
        message="Agentic educational analysis completed.",
        data=data,
    )
