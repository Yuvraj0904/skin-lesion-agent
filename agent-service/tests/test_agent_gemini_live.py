r"""Optional live Gemini integration test (excluded from normal CI/local runs).

Run manually only when you intend to consume live Gemini API quota:
    $env:RUN_LIVE_GEMINI_TESTS="1"
    .\.venv\Scripts\python.exe -m pytest -v tests/test_agent_gemini_live.py
"""

from __future__ import annotations

import os

import pytest

from app.agents.orchestrator import create_gemini_chat_model
from app.agents.runtime_context import AgentRuntimeContext
from app.config.settings import get_settings
from app.services.history_repository import UnavailableHistoryRepository
from app.services.image_processing_service import BoundedImageExecutor
from app.services.reference_comparison import UnavailableReferenceComparisonProvider
from app.workflows.lesion_analysis_graph import (
    build_lesion_analysis_graph,
    run_lesion_analysis_workflow,
)
from tests.image_fixtures import encode_bgr, make_symmetric_circle_lesion


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_GEMINI_TESTS") != "1",
    reason="Live Gemini API integration test disabled by default (set RUN_LIVE_GEMINI_TESTS=1).",
)
@pytest.mark.anyio
async def test_live_gemini_orchestration_smoke() -> None:
    settings = get_settings()
    if not settings.is_gemini_configured:
        pytest.skip("GEMINI_API_KEY is not configured with a real API key.")

    model = create_gemini_chat_model(settings)
    graph = build_lesion_analysis_graph(model)
    executor = BoundedImageExecutor(max_workers=1, max_queue=1)
    try:
        ctx = AgentRuntimeContext(
            request_id="live-gemini-smoke-01",
            raw_image_bytes=encode_bgr(make_symmetric_circle_lesion(256, 256, radius=55), ".png"),
            filename="synthetic.png",
            content_type="image/png",
            authenticated_user_id=None,
            analysis_request="Assess this synthetic image quality and summarize computational observations.",
            analysis_context={},
            settings=settings,
            image_executor=executor,
            history_repository=UnavailableHistoryRepository(),
            reference_provider=UnavailableReferenceComparisonProvider(),
        )
        result = await run_lesion_analysis_workflow(graph=graph, ctx=ctx)
    finally:
        executor.shutdown()

    assert result.request_id == "live-gemini-smoke-01"
    assert len(result.tools_executed) >= 1
    assert result.disclaimer
