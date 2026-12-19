"""Service layer coordinating bounded upload reading and LangGraph workflow execution."""

from __future__ import annotations

from typing import Any

from fastapi import UploadFile

from app.agents.orchestrator import create_gemini_chat_model
from app.agents.runtime_context import AgentRuntimeContext
from app.config.settings import Settings
from app.schemas.agent import AgentAnalyzeResponseData, AnalysisContextInput
from app.services.history_repository import HistoryRepository
from app.services.image_processing_service import BoundedImageExecutor, read_upload_bounded
from app.services.reference_comparison import ReferenceComparisonProvider
from app.workflows.lesion_analysis_graph import (
    build_lesion_analysis_graph,
    run_lesion_analysis_workflow,
)

DEFAULT_ANALYSIS_REQUEST = (
    "Assess the uploaded skin lesion image quality and perform educational, non-diagnostic "
    "computational visual feature analysis where appropriate."
)


def resolve_or_build_graph(
    *,
    settings: Settings,
    injected_graph: Any | None = None,
) -> Any:
    """Return an injected/cached compiled graph or build one backed by Gemini."""
    if injected_graph is not None:
        return injected_graph
    model = create_gemini_chat_model(settings)
    return build_lesion_analysis_graph(model)


async def run_agent_analysis_pipeline(
    upload: UploadFile,
    *,
    request_id: str,
    analysis_request: str | None,
    analysis_context: AnalysisContextInput | None,
    authenticated_user_id: str | None,
    settings: Settings,
    executor: BoundedImageExecutor,
    history_repository: HistoryRepository,
    reference_provider: ReferenceComparisonProvider,
    injected_graph: Any | None = None,
) -> AgentAnalyzeResponseData:
    """Run an isolated per-request LangGraph orchestration workflow."""
    raw_bytes = await read_upload_bounded(upload, settings.max_upload_bytes)
    filename = upload.filename
    content_type = upload.content_type

    resolved_request = (analysis_request or "").strip() or DEFAULT_ANALYSIS_REQUEST
    context_dict = (
        analysis_context.model_dump(exclude_none=True) if analysis_context is not None else {}
    )

    runtime_ctx = AgentRuntimeContext(
        request_id=request_id,
        raw_image_bytes=raw_bytes,
        filename=filename,
        content_type=content_type,
        authenticated_user_id=authenticated_user_id,
        analysis_request=resolved_request,
        analysis_context=context_dict,
        settings=settings,
        image_executor=executor,
        history_repository=history_repository,
        reference_provider=reference_provider,
    )

    # Validate the image upfront BEFORE instantiating Gemini or spending tokens.
    await runtime_ctx.get_or_validate_image()

    graph = resolve_or_build_graph(settings=settings, injected_graph=injected_graph)
    return await run_lesion_analysis_workflow(graph=graph, ctx=runtime_ctx)
