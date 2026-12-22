"""Service layer coordinating bounded upload reading and LangGraph workflow execution."""

from __future__ import annotations

from typing import Any

from fastapi import UploadFile

from app.agents.orchestrator import create_gemini_chat_model
from app.agents.runtime_context import AgentRuntimeContext
from app.config.settings import Settings
from app.schemas.agent import (
    AgentAnalyzeResponseData,
    AnalysisContextInput,
    AuthorizedHistoryRecordInput,
)
from app.services.history_repository import (
    AuthorizedHistoryRecord,
    BackendProvidedHistoryRepository,
    HistoryRepository,
)
from app.services.image_processing_service import BoundedImageExecutor, read_upload_bounded
from app.services.reference_comparison import ReferenceComparisonProvider
from app.tools.image_exceptions import ImageProcessingError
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
    previous_upload: UploadFile | None = None,
    authorized_history_records: list[AuthorizedHistoryRecordInput] | None = None,
) -> AgentAnalyzeResponseData:
    """Run an isolated per-request LangGraph orchestration workflow."""
    raw_bytes = await read_upload_bounded(upload, settings.max_upload_bytes)
    filename = upload.filename
    content_type = upload.content_type

    previous_bytes: bytes | None = None
    previous_filename: str | None = None
    previous_content_type: str | None = None
    if previous_upload is not None:
        previous_bytes = await read_upload_bounded(previous_upload, settings.max_upload_bytes)
        previous_filename = previous_upload.filename
        previous_content_type = previous_upload.content_type

    resolved_request = (analysis_request or "").strip() or DEFAULT_ANALYSIS_REQUEST
    context_dict = (
        analysis_context.model_dump(exclude_none=True) if analysis_context is not None else {}
    )

    # Enforce strict longitudinal context whenever ANY longitudinal context or previous
    # image is present — regardless of whether compare_with_history is true, false, or omitted.
    # Preserves Phase 4 non-longitudinal history lookups that supply no lesion_id, record IDs,
    # previous_upload, or authorized_history_records.
    has_longitudinal_context = any(
        (
            previous_upload is not None,
            authorized_history_records is not None,
            bool(
                analysis_context is not None
                and any(
                    (
                        analysis_context.lesion_id,
                        analysis_context.previous_record_id,
                        analysis_context.current_record_id,
                        analysis_context.previous_lesion_id,
                        analysis_context.current_lesion_id,
                    )
                )
            ),
        )
    )
    auth_user_val: str | None = (authenticated_user_id or "").strip() or None
    validated_lesion_id: str | None = None
    validated_prev_record_id: str | None = None
    validated_curr_record_id: str | None = None
    validated_prev_lesion_id: str | None = None
    validated_curr_lesion_id: str | None = None

    if has_longitudinal_context:
        if not auth_user_val:
            raise ImageProcessingError(
                code="UNAUTHENTICATED_USER",
                message="A verified authenticated user identifier is required for longitudinal analysis.",
                status_code=401,
            )

        if analysis_context is None:
            raise ImageProcessingError(
                code="INCOMPLETE_LONGITUDINAL_CONTEXT",
                message="Longitudinal analysis requires structured lesion and record identity context.",
                status_code=400,
            )

        required_fields = (
            ("lesion_id", analysis_context.lesion_id),
            ("previous_record_id", analysis_context.previous_record_id),
            ("current_record_id", analysis_context.current_record_id),
            ("previous_lesion_id", analysis_context.previous_lesion_id),
            ("current_lesion_id", analysis_context.current_lesion_id),
        )
        missing_names = [
            name for name, val in required_fields if not isinstance(val, str) or not val.strip()
        ]
        if missing_names:
            raise ImageProcessingError(
                code="INCOMPLETE_LONGITUDINAL_CONTEXT",
                message=(
                    "Longitudinal analysis requires complete lesion and record identity fields: "
                    f"{', '.join(missing_names)}."
                ),
                status_code=400,
            )

        validated_lesion_id = (analysis_context.lesion_id or "").strip()
        validated_prev_record_id = (analysis_context.previous_record_id or "").strip()
        validated_curr_record_id = (analysis_context.current_record_id or "").strip()
        validated_prev_lesion_id = (analysis_context.previous_lesion_id or "").strip()
        validated_curr_lesion_id = (analysis_context.current_lesion_id or "").strip()

        if validated_prev_record_id == validated_curr_record_id:
            raise ImageProcessingError(
                code="DUPLICATE_RECORD_SELECTION",
                message="Longitudinal analysis requires two distinct historical image records.",
                status_code=400,
            )
        if (
            validated_prev_lesion_id != validated_lesion_id
            or validated_curr_lesion_id != validated_lesion_id
        ):
            raise ImageProcessingError(
                code="LESION_ID_MISMATCH",
                message="Both previous and current lesion IDs must match the requested lesion.",
                status_code=400,
            )
        if analysis_context.user_confirmed_same_lesion is not True:
            raise ImageProcessingError(
                code="SAME_LESION_CONFIRMATION_REQUIRED",
                message=(
                    "Explicit user confirmation that both records represent the same physical "
                    "lesion is required for longitudinal analysis."
                ),
                status_code=400,
            )
        if authorized_history_records is None:
            raise ImageProcessingError(
                code="INCOMPLETE_LONGITUDINAL_CONTEXT",
                message="Authorized historical records must be supplied for longitudinal analysis.",
                status_code=400,
            )

        # Single authoritative membership and ownership check for both selected records.
        for label, target_record_id in (
            ("previous", validated_prev_record_id),
            ("current", validated_curr_record_id),
        ):
            matching_id_records = [
                item
                for item in authorized_history_records
                if item.record_id == target_record_id
            ]
            if not matching_id_records:
                raise ImageProcessingError(
                    code="MISSING_HISTORY_RECORD",
                    message=(
                        f"The selected {label} record was not found in the supplied authorized "
                        "historical context."
                    ),
                    status_code=400,
                )
            if not any(
                item.user_id == auth_user_val and item.lesion_id == validated_lesion_id
                for item in matching_id_records
            ):
                raise ImageProcessingError(
                    code="HISTORY_RECORD_CONTEXT_MISMATCH",
                    message=(
                        f"The supplied historical metadata for the {label} record does not "
                        "match the authenticated user and requested lesion."
                    ),
                    status_code=403,
                )

    # Construct a strictly request-scoped history repository when the authenticated
    # backend supplies authorized records; never mutate app.state.history_repository.
    resolved_history_repo: HistoryRepository = history_repository
    if authorized_history_records is not None:
        repo_records = [
            AuthorizedHistoryRecord(
                user_id=item.user_id,
                lesion_id=item.lesion_id,
                record_id=item.record_id,
                recorded_at=item.recorded_at,
                summary=item.summary,
                image_sha256=item.image_sha256,
                quality_status=item.quality_status,
                image_available=item.image_available,
            )
            for item in authorized_history_records
        ]
        resolved_history_repo = BackendProvidedHistoryRepository(
            repo_records,
            expected_user_id=auth_user_val,
            expected_lesion_id=validated_lesion_id,
            source="backend_http_payload",
        )

    runtime_ctx = AgentRuntimeContext(
        request_id=request_id,
        raw_image_bytes=raw_bytes,
        filename=filename,
        content_type=content_type,
        authenticated_user_id=auth_user_val,
        analysis_request=resolved_request,
        analysis_context=context_dict,
        settings=settings,
        image_executor=executor,
        history_repository=resolved_history_repo,
        reference_provider=reference_provider,
        lesion_id=validated_lesion_id,
        current_record_id=validated_curr_record_id,
        previous_record_id=validated_prev_record_id,
        previous_lesion_id=validated_prev_lesion_id,
        current_lesion_id=validated_curr_lesion_id,
        previous_user_id=auth_user_val if previous_bytes is not None else None,
        current_user_id=auth_user_val if previous_bytes is not None else None,
        user_confirmed_same_lesion=(
            bool(analysis_context.user_confirmed_same_lesion) if analysis_context else False
        ),
        previous_image_bytes=previous_bytes,
        previous_filename=previous_filename,
        previous_content_type=previous_content_type,
    )

    # Validate the image upfront BEFORE instantiating Gemini or spending tokens.
    await runtime_ctx.get_or_validate_image()

    graph = resolve_or_build_graph(settings=settings, injected_graph=injected_graph)
    return await run_lesion_analysis_workflow(graph=graph, ctx=runtime_ctx)
