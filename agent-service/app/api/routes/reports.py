"""Internal FastAPI endpoint for Phase 6 structured PDF report generation."""

from __future__ import annotations

import re

from fastapi import APIRouter, Depends, Response

from app.api.dependencies import (
    require_internal_service_auth,
    validate_no_query_params,
)
from app.schemas.common import ErrorResponse
from app.schemas.report import PdfReportRequest
from app.services.pdf_report_service import generate_pdf_report_bytes

router = APIRouter(prefix="/api/v1/reports", tags=["reports"])

_SAFE_FILENAME_SEGMENT = re.compile(r"[^a-zA-Z0-9_-]+")


def _build_safe_pdf_filename(lesion_id: str, record_id: str) -> str:
    safe_lesion = _SAFE_FILENAME_SEGMENT.sub("_", lesion_id)[:64] or "lesion"
    safe_record = _SAFE_FILENAME_SEGMENT.sub("_", record_id)[:64] or "record"
    return f"dermaguard-report-{safe_lesion}-{safe_record}.pdf"


@router.post(
    "/pdf",
    responses={
        200: {"content": {"application/pdf": {}}, "description": "Generated PDF report bytes."},
        401: {"model": ErrorResponse, "description": "Missing or invalid internal service token."},
        422: {"model": ErrorResponse, "description": "Validation failure or medical safety rejection."},
        503: {"model": ErrorResponse, "description": "Internal service auth not configured."},
    },
    dependencies=[
        Depends(validate_no_query_params),
        Depends(require_internal_service_auth),
    ],
    summary="Generate a safety-validated educational PDF report in memory",
)
async def generate_report_pdf(payload: PdfReportRequest) -> Response:
    pdf_bytes = generate_pdf_report_bytes(payload)
    filename = _build_safe_pdf_filename(payload.lesion_id, payload.current_record_id)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )
