"""Comprehensive unit and API tests for Phase 4 LangGraph + Gemini orchestration."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from langgraph.errors import GraphRecursionError

from app.agents.orchestrator import classify_gemini_error
from app.agents.runtime_context import AgentRuntimeContext
from app.config.settings import load_settings
from app.factory import create_app
from app.services.history_repository import (
    HistoryRecord,
    HistoryRetrievalResult,
    UnavailableHistoryRepository,
)
from app.services.image_processing_service import BoundedImageExecutor
from app.services.reference_comparison import (
    ReferenceComparisonResult,
    ReferenceMatch,
    UnavailableReferenceComparisonProvider,
)
from app.tools.agent_tools import (
    REGISTERED_TOOL_NAMES,
    build_agent_tools,
    build_deterministic_report,
    detect_prohibited_claims,
    run_deterministic_safety_validation,
)
from app.tools.image_exceptions import ImageProcessingError
from app.workflows.lesion_analysis_graph import (
    build_lesion_analysis_graph,
    run_lesion_analysis_workflow,
)
from tests.image_fixtures import (
    encode_bgr,
    make_blurred_image,
    make_sharp_textured_image,
    make_symmetric_circle_lesion,
    make_uniform_image,
)

TEST_SERVICE_TOKEN = "internal-test-token-1234567890"


class ScriptedFakeBoundModel:
    """Minimal runnable mimicking ``model.bind_tools(tools)`` for deterministic tests."""

    def __init__(
        self,
        handler: Callable[[list[BaseMessage], int], AIMessage | Exception],
    ) -> None:
        self._handler = handler
        self.calls: list[list[BaseMessage]] = []

    async def ainvoke(self, messages: list[BaseMessage], config: Any = None) -> AIMessage:
        _ = config
        # Derive step index from per-request AIMessage count so concurrent runs stay isolated.
        idx = sum(1 for msg in messages if isinstance(msg, AIMessage))
        self.calls.append(list(messages))
        outcome = self._handler(messages, idx)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class ScriptedFakeChatModel:
    """Fake chat model recording bound tool names and returning scripted AIMessages."""

    def __init__(
        self,
        handler: Callable[[list[BaseMessage], int], AIMessage | Exception],
    ) -> None:
        self._handler = handler
        self.bound_tool_names: list[str] = []
        self.bound = ScriptedFakeBoundModel(handler)

    def bind_tools(self, tools: list[Any]) -> ScriptedFakeBoundModel:
        self.bound_tool_names = [t.name for t in tools]
        return self.bound


class FakeHistoryRepository:
    def __init__(self, result: HistoryRetrievalResult | Exception) -> None:
        self._result = result
        self.received_user_ids: list[str | None] = []

    async def get_user_history(
        self,
        user_id: str | None,
        *,
        limit: int = 5,
    ) -> HistoryRetrievalResult:
        _ = limit
        self.received_user_ids.append(user_id)
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class FakeReferenceProvider:
    def __init__(self, result: ReferenceComparisonResult | Exception) -> None:
        self._result = result

    async def compare_image(
        self,
        image_bgr: Any,
        *,
        max_matches: int = 3,
    ) -> ReferenceComparisonResult:
        _ = (image_bgr, max_matches)
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def _make_settings(**overrides: str):
    env = {
        "ENVIRONMENT": "test",
        "GEMINI_API_KEY": "test-non-placeholder-key-xyz",
        "GEMINI_MODEL": "gemini-2.5-flash",
        "ALLOWED_ORIGINS": "http://localhost:5000",
        "STORAGE_TYPE": "local",
        "STORAGE_LOCAL_DIR": "./storage",
        "MAX_UPLOAD_SIZE_MB": "1",
        "INTERNAL_SERVICE_TOKEN": TEST_SERVICE_TOKEN,
        "AGENT_MAX_TOOL_ITERATIONS": "8",
        "AGENT_RECURSION_LIMIT": "24",
        "LOG_LEVEL": "WARNING",
    }
    env.update(overrides)
    return load_settings(env)


def _make_ctx(
    image_bytes: bytes,
    *,
    request_id: str = "req-agent-0001",
    filename: str = "lesion.png",
    content_type: str = "image/png",
    user_id: str | None = None,
    analysis_request: str = "Analyze this skin lesion image.",
    analysis_context: dict[str, Any] | None = None,
    history_repo: Any = None,
    ref_provider: Any = None,
    settings: Any = None,
    executor: BoundedImageExecutor | None = None,
) -> AgentRuntimeContext:
    return AgentRuntimeContext(
        request_id=request_id,
        raw_image_bytes=image_bytes,
        filename=filename,
        content_type=content_type,
        authenticated_user_id=user_id,
        analysis_request=analysis_request,
        analysis_context=analysis_context or {},
        settings=settings or _make_settings(),
        image_executor=executor or BoundedImageExecutor(max_workers=2, max_queue=4),
        history_repository=history_repo or UnavailableHistoryRepository(),
        reference_provider=ref_provider or UnavailableReferenceComparisonProvider(),
    )


def _last_tool_payload(messages: list[BaseMessage], tool_name: str) -> dict[str, Any] | None:
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage) and msg.name == tool_name:
            return json.loads(str(msg.content))
    return None


def test_exactly_seven_tools_registered_with_required_names() -> None:
    tools = build_agent_tools()
    assert len(tools) == 7
    assert tuple(t.name for t in tools) == REGISTERED_TOOL_NAMES


@pytest.mark.anyio
async def test_basic_dynamic_multistep_tool_calling_returns_real_metrics() -> None:
    raw = encode_bgr(make_symmetric_circle_lesion(256, 256, radius=55), ".png")
    observed_tool_messages: list[str] = []

    def handler(messages: list[BaseMessage], step: int) -> AIMessage:
        for m in messages:
            if isinstance(m, ToolMessage) and m.name not in observed_tool_messages:
                observed_tool_messages.append(m.name or "")
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[{"name": "image_quality_tool", "args": {}, "id": "call_q"}],
            )
        if step == 1:
            # Verify real ToolMessage came back from ToolNode before deciding next step.
            q_payload = _last_tool_payload(messages, "image_quality_tool")
            assert q_payload is not None and "overall_status" in q_payload
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "image_preprocessing_tool", "args": {}, "id": "call_p"},
                    {"name": "visual_feature_analysis_tool", "args": {}, "id": "call_f"},
                ],
            )
        if step == 2:
            f_payload = _last_tool_payload(messages, "visual_feature_analysis_tool")
            assert f_payload is not None and f_payload["segmentation"]["status"] == "succeeded"
            return AIMessage(
                content="",
                tool_calls=[{"name": "safety_validation_tool", "args": {}, "id": "call_s"}],
            )
        if step == 3:
            return AIMessage(
                content="",
                tool_calls=[{"name": "report_generation_tool", "args": {}, "id": "call_r"}],
            )
        return AIMessage(
            content=(
                "Image quality was assessed and experimental image-space measurements were "
                "computed. This output is educational and not a medical diagnosis."
            )
        )

    fake_model = ScriptedFakeChatModel(handler)
    graph = build_lesion_analysis_graph(fake_model)  # type: ignore[arg-type]
    assert tuple(fake_model.bound_tool_names) == REGISTERED_TOOL_NAMES

    executor = BoundedImageExecutor(max_workers=2, max_queue=2)
    try:
        ctx = _make_ctx(raw, executor=executor)
        result = await run_lesion_analysis_workflow(graph=graph, ctx=ctx)
    finally:
        executor.shutdown()

    assert result.iterations == 5
    assert "image_quality_tool" in result.tools_executed
    assert "image_preprocessing_tool" in result.tools_executed
    assert "visual_feature_analysis_tool" in result.tools_executed
    assert "safety_validation_tool" in result.tools_executed
    assert "report_generation_tool" in result.tools_executed
    assert result.image_quality is not None
    assert result.image_preprocessing is not None
    assert result.visual_features is not None
    assert result.visual_features["area"]["physical_scale_calibrated"] is False
    assert result.safety_validation.passed is True
    assert result.final_report is not None
    assert "image_quality_tool" in observed_tool_messages


@pytest.mark.anyio
async def test_direct_llm_to_finalize_without_tools_is_supported() -> None:
    raw = encode_bgr(make_sharp_textured_image(128, 128), ".png")
    fake_model = ScriptedFakeChatModel(
        lambda _m, _s: AIMessage(
            content="Please consult a qualified dermatologist for any concerning skin lesion."
        )
    )
    graph = build_lesion_analysis_graph(fake_model)  # type: ignore[arg-type]
    executor = BoundedImageExecutor(max_workers=1, max_queue=1)
    try:
        result = await run_lesion_analysis_workflow(graph=graph, ctx=_make_ctx(raw, executor=executor))
    finally:
        executor.shutdown()

    assert result.iterations == 1
    assert result.tools_executed == []
    # Deterministic safety validator still runs and records missing quality assessment.
    assert result.safety_validation.passed is False
    assert any("quality" in item.lower() for item in result.missing_information)


@pytest.mark.anyio
async def test_poor_image_quality_blocks_downstream_feature_analysis() -> None:
    blurred = encode_bgr(make_blurred_image(256, 256), ".png")

    def handler(_m: list[BaseMessage], step: int) -> AIMessage:
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[{"name": "image_quality_tool", "args": {}, "id": "q1"}],
            )
        if step == 1:
            # Model tries to continue anyway; deterministic gate MUST block it.
            return AIMessage(
                content="",
                tool_calls=[{"name": "visual_feature_analysis_tool", "args": {}, "id": "f1"}],
            )
        return AIMessage(content="The image is too blurry; please retake it.")

    graph = build_lesion_analysis_graph(ScriptedFakeChatModel(handler))  # type: ignore[arg-type]
    executor = BoundedImageExecutor(max_workers=1, max_queue=1)
    try:
        result = await run_lesion_analysis_workflow(graph=graph, ctx=_make_ctx(blurred, executor=executor))
    finally:
        executor.shutdown()

    assert result.completion_status == "quality_insufficient"
    assert result.image_quality is not None and result.image_quality["overall_status"] == "poor"
    assert result.visual_features is None
    feat_entry = next(e for e in result.tool_execution_history if e.tool_name == "visual_feature_analysis_tool")
    assert feat_entry.status == "blocked"


@pytest.mark.anyio
async def test_historical_retrieval_and_lesion_comparison_conditional_paths() -> None:
    sharp = encode_bgr(make_sharp_textured_image(128, 128), ".png")

    def handler(_m: list[BaseMessage], step: int) -> AIMessage:
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "image_quality_tool", "args": {}, "id": "q"},
                    {"name": "historical_record_retrieval_tool", "args": {}, "id": "h"},
                ],
            )
        if step == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "lesion_image_comparison_tool", "args": {}, "id": "c"},
                ],
            )
        return AIMessage(content="Summary of available tools and unavailable references.")

    graph = build_lesion_analysis_graph(ScriptedFakeChatModel(handler))  # type: ignore[arg-type]
    executor = BoundedImageExecutor(max_workers=2, max_queue=2)
    try:
        # 1) Available history + available reference comparison
        hist_repo = FakeHistoryRepository(
            HistoryRetrievalResult(
                status="available",
                records=(
                    HistoryRecord(
                        record_id="rec-1",
                        recorded_at="2026-01-15T10:00:00Z",
                        summary="Prior educational image check.",
                        quality_status="acceptable",
                    ),
                ),
                message="Retrieved 1 record.",
                source="test_backend",
            )
        )
        ref_provider = FakeReferenceProvider(
            ReferenceComparisonResult(
                status="available",
                method="synthetic_cosine_v1",
                reference_source="test_curated_refs",
                matches=(
                    ReferenceMatch(
                        reference_id="ref-001",
                        similarity_score=0.72,
                        similarity_metric="cosine",
                        notes="Visual similarity only, not diagnostic.",
                    ),
                ),
                limitations=("Not a diagnostic probability.",),
                message="Comparison completed.",
            )
        )
        res_avail = await run_lesion_analysis_workflow(
            graph=graph,
            ctx=_make_ctx(sharp, user_id="user_123", history_repo=hist_repo, ref_provider=ref_provider, executor=executor),
        )
        assert hist_repo.received_user_ids == ["user_123"]
        assert res_avail.historical_records is not None and res_avail.historical_records.status == "available"
        assert res_avail.lesion_comparison is not None and res_avail.lesion_comparison.status == "available"

        # 2) Empty history + unavailable default reference source
        empty_repo = FakeHistoryRepository(
            HistoryRetrievalResult(status="empty", records=(), message="No records.", source="test_backend")
        )
        res_empty = await run_lesion_analysis_workflow(
            graph=graph,
            ctx=_make_ctx(sharp, user_id="user_456", history_repo=empty_repo, executor=executor),
        )
        assert res_empty.historical_records is not None and res_empty.historical_records.status == "empty"
        assert res_empty.lesion_comparison is not None and res_empty.lesion_comparison.status == "unavailable"

        # 3) Tool exceptions are contained safely without crashing the workflow
        boom_repo = FakeHistoryRepository(RuntimeError("db down"))
        boom_ref = FakeReferenceProvider(RuntimeError("index unavailable"))
        res_err = await run_lesion_analysis_workflow(
            graph=graph,
            ctx=_make_ctx(sharp, user_id="user_789", history_repo=boom_repo, ref_provider=boom_ref, executor=executor),
        )
        assert res_err.historical_records is not None and res_err.historical_records.status == "error"
        assert res_err.lesion_comparison is not None and res_err.lesion_comparison.status == "error"
        assert res_err.image_quality is not None  # unrelated tool succeeded
    finally:
        executor.shutdown()


@pytest.mark.anyio
async def test_safety_validation_rejects_prohibited_diagnostic_claims() -> None:
    raw = encode_bgr(make_symmetric_circle_lesion(256, 256, radius=55), ".png")

    def handler(_m: list[BaseMessage], step: int) -> AIMessage:
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[{"name": "image_quality_tool", "args": {}, "id": "q"}],
            )
        return AIMessage(
            content="This is a malignant lesion and your ABCD score is 6.2."
        )

    graph = build_lesion_analysis_graph(ScriptedFakeChatModel(handler))  # type: ignore[arg-type]
    executor = BoundedImageExecutor(max_workers=1, max_queue=1)
    try:
        result = await run_lesion_analysis_workflow(graph=graph, ctx=_make_ctx(raw, executor=executor))
    finally:
        executor.shutdown()

    assert result.safety_validation.passed is False
    assert len(result.safety_validation.rejected_claims) >= 2
    assert "malignant lesion" not in result.agent_summary.lower()
    assert "abcd score is 6.2" not in result.agent_summary.lower()


@pytest.mark.anyio
async def test_gemini_failures_malformed_tool_calls_and_max_iterations() -> None:
    raw = encode_bgr(make_sharp_textured_image(128, 128), ".png")
    executor = BoundedImageExecutor(max_workers=1, max_queue=1)
    try:
        # Provider error classification without secret leakage
        secret_err = RuntimeError("API key not valid: AIzaSecretKeyValue1234567890")
        mapped = classify_gemini_error(secret_err)
        assert mapped.code == "MODEL_AUTH_FAILED"
        assert "AIzaSecretKeyValue" not in mapped.message
        assert classify_gemini_error(TimeoutError("deadline")).code == "MODEL_TIMEOUT"
        assert classify_gemini_error(RuntimeError("429 RESOURCE_EXHAUSTED quota")).code == "MODEL_QUOTA_EXCEEDED"
        assert classify_gemini_error(ConnectionError("network unreachable")).code == "MODEL_UNAVAILABLE"

        # Empty response -> 502 MODEL_EMPTY_RESPONSE
        empty_graph = build_lesion_analysis_graph(ScriptedFakeChatModel(lambda _m, _s: AIMessage(content="")))  # type: ignore[arg-type]
        with pytest.raises(ImageProcessingError) as exc_empty:
            await run_lesion_analysis_workflow(graph=empty_graph, ctx=_make_ctx(raw, executor=executor))
        assert exc_empty.value.code == "MODEL_EMPTY_RESPONSE"

        # Unregistered tool call -> 502 MODEL_MALFORMED_TOOL_CALL
        bad_tool_graph = build_lesion_analysis_graph(
            ScriptedFakeChatModel(
                lambda _m, _s: AIMessage(
                    content="",
                    tool_calls=[{"name": "nonexistent_tool", "args": {}, "id": "bad1"}],
                )
            )  # type: ignore[arg-type]
        )
        with pytest.raises(ImageProcessingError) as exc_bad:
            await run_lesion_analysis_workflow(graph=bad_tool_graph, ctx=_make_ctx(raw, executor=executor))
        assert exc_bad.value.code == "MODEL_MALFORMED_TOOL_CALL"

        # Max iteration cap terminates safely with incomplete_max_iterations
        loop_graph = build_lesion_analysis_graph(
            ScriptedFakeChatModel(
                lambda _m, step: AIMessage(
                    content="",
                    tool_calls=[{"name": "image_quality_tool", "args": {}, "id": f"q{step}"}],
                )
            )  # type: ignore[arg-type]
        )
        low_iter_settings = _make_settings(AGENT_MAX_TOOL_ITERATIONS="2", AGENT_RECURSION_LIMIT="20")
        loop_res = await run_lesion_analysis_workflow(
            graph=loop_graph,
            ctx=_make_ctx(raw, settings=low_iter_settings, executor=executor),
        )
        assert loop_res.completion_status == "incomplete_max_iterations"
        assert loop_res.iterations == 3
    finally:
        executor.shutdown()


@pytest.mark.anyio
async def test_concurrent_requests_have_zero_cross_request_state_leakage() -> None:
    img_a = encode_bgr(make_symmetric_circle_lesion(200, 200, radius=40), ".png")
    img_b = encode_bgr(make_uniform_image(200, 200), ".png")

    def handler(_m: list[BaseMessage], step: int) -> AIMessage:
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "image_quality_tool", "args": {}, "id": "q"},
                    {"name": "image_preprocessing_tool", "args": {}, "id": "p"},
                    {"name": "historical_record_retrieval_tool", "args": {}, "id": "h"},
                ],
            )
        return AIMessage(content="Educational analysis summary.")

    graph = build_lesion_analysis_graph(ScriptedFakeChatModel(handler))  # type: ignore[arg-type]
    executor = BoundedImageExecutor(max_workers=2, max_queue=4)
    repo_a = FakeHistoryRepository(
        HistoryRetrievalResult(
            status="available",
            records=(HistoryRecord(record_id="only-a", recorded_at="2026-01-01", summary="User A only"),),
            message="ok",
            source="test",
        )
    )
    repo_b = FakeHistoryRepository(
        HistoryRetrievalResult(status="empty", records=(), message="empty", source="test")
    )
    try:
        res_a, res_b = await asyncio.gather(
            run_lesion_analysis_workflow(
                graph=graph,
                ctx=_make_ctx(img_a, request_id="req-AAA", user_id="user_a", history_repo=repo_a, executor=executor),
            ),
            run_lesion_analysis_workflow(
                graph=graph,
                ctx=_make_ctx(img_b, request_id="req-BBB", user_id="user_b", history_repo=repo_b, executor=executor),
            ),
        )
    finally:
        executor.shutdown()

    assert res_a.request_id == "req-AAA"
    assert res_b.request_id == "req-BBB"
    assert res_a.image_preprocessing is not None and res_b.image_preprocessing is not None
    assert (
        res_a.image_preprocessing["validation"]["sha256"]
        != res_b.image_preprocessing["validation"]["sha256"]
    )
    assert res_a.historical_records is not None and res_a.historical_records.status == "available"
    assert res_b.historical_records is not None and res_b.historical_records.status == "empty"
    assert repo_a.received_user_ids == ["user_a"]
    assert repo_b.received_user_ids == ["user_b"]


def test_agent_endpoint_auth_validation_and_user_identity_propagation() -> None:
    png_bytes = encode_bgr(make_symmetric_circle_lesion(128, 128, radius=30), ".png")

    def _simple_handler(_m: list[BaseMessage], step: int) -> AIMessage:
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "image_quality_tool", "args": {}, "id": "q"},
                    {"name": "historical_record_retrieval_tool", "args": {}, "id": "h"},
                ],
            )
        return AIMessage(content="Educational non-diagnostic summary.")

    # 1) Fails closed (503) when INTERNAL_SERVICE_TOKEN is not configured.
    no_auth_settings = load_settings(
        {
            "ENVIRONMENT": "test",
            "GEMINI_API_KEY": "test-non-placeholder-key",
            "GEMINI_MODEL": "gemini-2.5-flash",
            "ALLOWED_ORIGINS": "http://localhost:5000",
            "STORAGE_TYPE": "local",
            "STORAGE_LOCAL_DIR": "./storage",
            "LOG_LEVEL": "WARNING",
        }
    )
    with TestClient(create_app(no_auth_settings)) as client_unconf:
        r_unconf = client_unconf.post(
            "/agent/analyze",
            files={"file": ("test.png", png_bytes, "image/png")},
        )
        assert r_unconf.status_code == 503
        assert r_unconf.json()["error"]["code"] == "SERVICE_AUTH_NOT_CONFIGURED"

    # 2) Configured service token enforced; verified user ID propagated cleanly.
    settings = _make_settings()
    app = create_app(settings)
    hist_repo = FakeHistoryRepository(
        HistoryRetrievalResult(status="empty", records=(), message="No records.", source="test")
    )
    app.state.history_repository = hist_repo
    app.state.agent_graph = build_lesion_analysis_graph(ScriptedFakeChatModel(_simple_handler))  # type: ignore[arg-type]

    with TestClient(app) as client:
        r_unauth = client.post(
            "/agent/analyze",
            files={"file": ("test.png", png_bytes, "image/png")},
        )
        assert r_unauth.status_code == 401
        assert r_unauth.json()["error"]["code"] == "UNAUTHORIZED"

        # Invalid user ID header rejected
        r_bad_uid = client.post(
            "/agent/analyze",
            files={"file": ("test.png", png_bytes, "image/png")},
            headers={
                "X-Internal-Service-Token": TEST_SERVICE_TOKEN,
                "X-Authenticated-User-Id": "bad user; DROP TABLE",
            },
        )
        assert r_bad_uid.status_code == 400
        assert r_bad_uid.json()["error"]["code"] == "INVALID_AUTHENTICATED_USER_ID"

        # Spoofed user_id inside context JSON rejected by extra="forbid"
        r_spoof = client.post(
            "/agent/analyze",
            files={"file": ("test.png", png_bytes, "image/png")},
            data={"context": json.dumps({"user_id": "attacker"})},
            headers={"X-Internal-Service-Token": TEST_SERVICE_TOKEN},
        )
        assert r_spoof.status_code == 400
        assert r_spoof.json()["error"]["code"] == "INVALID_ANALYSIS_CONTEXT"

        # Invalid/oversized image rejected before calling Gemini
        r_empty = client.post(
            "/agent/analyze",
            files={"file": ("empty.png", b"", "image/png")},
            headers={"X-Internal-Service-Token": TEST_SERVICE_TOKEN},
        )
        assert r_empty.status_code == 400
        assert r_empty.json()["error"]["code"] == "EMPTY_FILE"

        # Valid authenticated request succeeds
        r_ok = client.post(
            "/agent/analyze",
            files={"file": ("lesion.png", png_bytes, "image/png")},
            data={
                "analysis_request": "Please review this image.",
                "context": json.dumps({"body_location": "arm", "compare_with_history": True}),
            },
            headers={
                "X-Internal-Service-Token": TEST_SERVICE_TOKEN,
                "X-Authenticated-User-Id": "user_obj_12345",
                "X-Request-Id": "agent-req-0001",
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.headers["x-request-id"] == "agent-req-0001"
        body = r_ok.json()
        assert body["success"] is True
        assert body["data"]["request_id"] == "agent-req-0001"
        assert hist_repo.received_user_ids == ["user_obj_12345"]
        assert body["data"]["historical_records"]["status"] == "empty"


@pytest.mark.anyio
async def test_safety_validation_requires_quality_check_even_with_unrelated_tool_error() -> None:
    raw = encode_bgr(make_sharp_textured_image(128, 128), ".png")
    ctx_no_err = _make_ctx(raw)
    res_no_err = run_deterministic_safety_validation(ctx_no_err)
    assert res_no_err.passed is False
    assert any("quality" in m.lower() for m in res_no_err.missing_information)

    ctx_with_err = _make_ctx(raw)
    ctx_with_err.record_tool_execution(
        tool_name="historical_record_retrieval_tool",
        status="failed",
        duration_ms=1.0,
        error_code="HISTORY_RETRIEVAL_ERROR",
        message="db error",
    )
    res_with_err = run_deterministic_safety_validation(ctx_with_err)
    assert res_with_err.passed is False
    assert any("quality" in m.lower() for m in res_with_err.missing_information)

    ctx_ok = _make_ctx(raw)
    ctx_ok.image_quality = {"overall_status": "acceptable"}
    ctx_ok.image_quality_status = "acceptable"
    assert run_deterministic_safety_validation(ctx_ok).passed is True

    ctx_poor = _make_ctx(raw)
    ctx_poor.image_quality = {"overall_status": "poor"}
    ctx_poor.image_quality_status = "poor"
    ctx_poor.quality_blocked = True
    res_poor = run_deterministic_safety_validation(ctx_poor)
    assert res_poor.passed is True
    assert any("poor" in w.lower() for w in res_poor.warnings)


@pytest.mark.anyio
async def test_quality_gate_enforced_regardless_of_tool_order() -> None:
    blurred = encode_bgr(make_blurred_image(256, 256), ".png")

    def handler(_m: list[BaseMessage], step: int) -> AIMessage:
        if step == 0:
            # Try downstream tools BEFORE calling image_quality_tool.
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "visual_feature_analysis_tool", "args": {}, "id": "f0"},
                    {"name": "lesion_image_comparison_tool", "args": {}, "id": "c0"},
                ],
            )
        if step == 1:
            return AIMessage(
                content="",
                tool_calls=[{"name": "image_quality_tool", "args": {}, "id": "q1"}],
            )
        if step == 2:
            # Repeated attempt after poor quality must stay blocked.
            return AIMessage(
                content="",
                tool_calls=[{"name": "visual_feature_analysis_tool", "args": {}, "id": "f2"}],
            )
        return AIMessage(content="Image quality was poor; please retake a clearer photo.")

    graph = build_lesion_analysis_graph(ScriptedFakeChatModel(handler))  # type: ignore[arg-type]
    executor = BoundedImageExecutor(max_workers=2, max_queue=2)
    try:
        ctx = _make_ctx(blurred, executor=executor)
        # Seed stale downstream results to verify poor quality invalidates them.
        ctx.visual_features = {"overall_reliability": "experimental_computed", "stale": True}
        result = await run_lesion_analysis_workflow(graph=graph, ctx=ctx)
    finally:
        executor.shutdown()

    assert result.completion_status == "quality_insufficient"
    assert result.visual_features is None
    assert result.lesion_comparison is None
    assert result.final_report is not None
    assert "visual_features" not in result.final_report.computational_findings
    blocked_entries = [e for e in result.tool_execution_history if e.status == "blocked"]
    assert len(blocked_entries) >= 3


@pytest.mark.anyio
async def test_report_generation_tool_enforces_canonical_narrative_safety_policy() -> None:
    raw = encode_bgr(make_sharp_textured_image(128, 128), ".png")
    ctx = _make_ctx(raw)

    unsafe_narratives = (
        "MEL 98%",
        "The model score is high.",
        "Confidence is ninety percent.",
        "This is a good quality image.",
        "There are clear lesion features present.",
        "The retrieved historical records show no change.",
        "We compared against reference images showing similar moles.",
        "This is a malignant lesion.",
        "This is likely melanoma.",
    )
    for bad in unsafe_narratives:
        report = build_deterministic_report(ctx, narrative_summary=bad)
        assert report.educational_summary != bad

    safe_text = "This educational review only summarizes verified computational checks."
    safe_report = build_deterministic_report(ctx, narrative_summary=safe_text)
    assert safe_report.educational_summary == safe_text


def test_paraphrased_medical_claims_rejected_while_educational_text_passes() -> None:
    unsafe_samples = (
        "This spot is likely melanoma.",
        "It appears noncancerous.",
        "Estimated width around 5 millimeters.",
        "Score on the ABCD scale: 6.",
        "It looks benign.",
    )
    for sample in unsafe_samples:
        assert detect_prohibited_claims(sample), f"Expected rejection for: {sample}"

    safe_samples = (
        "DermaGuard AI cannot diagnose skin cancer or classify lesions as benign or malignant.",
        "Pixel measurements are not equivalent to physical millimeters without calibration.",
        "Consider consulting a qualified healthcare professional for evaluation.",
    )
    for sample in safe_samples:
        assert detect_prohibited_claims(sample) == [], f"Unexpected rejection for: {sample}"


@pytest.mark.anyio
async def test_per_turn_tool_call_limit_duplicates_and_selected_reporting() -> None:
    raw = encode_bgr(make_symmetric_circle_lesion(200, 200, radius=45), ".png")
    executor = BoundedImageExecutor(max_workers=2, max_queue=4)
    try:
        # > 7 calls rejected with MODEL_MALFORMED_TOOL_CALL
        too_many_graph = build_lesion_analysis_graph(
            ScriptedFakeChatModel(
                lambda _m, _s: AIMessage(
                    content="",
                    tool_calls=[
                        {"name": name, "args": {}, "id": f"c{i}"}
                        for i, name in enumerate(list(REGISTERED_TOOL_NAMES) + ["image_quality_tool"])
                    ],
                )
            )  # type: ignore[arg-type]
        )
        with pytest.raises(ImageProcessingError) as exc_many:
            await run_lesion_analysis_workflow(graph=too_many_graph, ctx=_make_ctx(raw, executor=executor))
        assert exc_many.value.code == "MODEL_MALFORMED_TOOL_CALL"

        # Duplicate tool in same turn rejected
        dup_graph = build_lesion_analysis_graph(
            ScriptedFakeChatModel(
                lambda _m, _s: AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "image_quality_tool", "args": {}, "id": "d1"},
                        {"name": "image_quality_tool", "args": {}, "id": "d2"},
                    ],
                )
            )  # type: ignore[arg-type]
        )
        with pytest.raises(ImageProcessingError) as exc_dup:
            await run_lesion_analysis_workflow(graph=dup_graph, ctx=_make_ctx(raw, executor=executor))
        assert exc_dup.value.code == "MODEL_MALFORMED_TOOL_CALL"

        # Exactly 7 distinct valid calls accepted in a single turn
        seven_graph = build_lesion_analysis_graph(
            ScriptedFakeChatModel(
                lambda _m, step: AIMessage(
                    content="",
                    tool_calls=[
                        {"name": name, "args": {}, "id": f"s{i}"}
                        for i, name in enumerate(REGISTERED_TOOL_NAMES)
                    ],
                )
                if step == 0
                else AIMessage(content="Educational review completed.")
            )  # type: ignore[arg-type]
        )
        seven_res = await run_lesion_analysis_workflow(graph=seven_graph, ctx=_make_ctx(raw, executor=executor))
        assert len(seven_res.tools_selected) == 7
        assert seven_res.iterations == 2

        # Halted final iteration does not record unexecuted tool call in tools_selected
        loop_graph = build_lesion_analysis_graph(
            ScriptedFakeChatModel(
                lambda _m, step: AIMessage(
                    content="",
                    tool_calls=[{"name": "image_quality_tool", "args": {}, "id": f"l{step}"}],
                )
            )  # type: ignore[arg-type]
        )
        loop_res = await run_lesion_analysis_workflow(
            graph=loop_graph,
            ctx=_make_ctx(
                raw,
                settings=_make_settings(AGENT_MAX_TOOL_ITERATIONS="1", AGENT_RECURSION_LIMIT="20"),
                executor=executor,
            ),
        )
        assert loop_res.completion_status == "incomplete_max_iterations"
        assert loop_res.tools_selected == ["image_quality_tool"]

        # GraphRecursionError maps cleanly to 504 AGENT_RECURSION_LIMIT
        class _RecursiveGraph:
            async def ainvoke(self, *_a: Any, **_kw: Any) -> Any:
                raise GraphRecursionError("limit exceeded")

        with pytest.raises(ImageProcessingError) as exc_rec:
            await run_lesion_analysis_workflow(graph=_RecursiveGraph(), ctx=_make_ctx(raw, executor=executor))
        assert exc_rec.value.status_code == 504
        assert exc_rec.value.code == "AGENT_RECURSION_LIMIT"
    finally:
        executor.shutdown()


def test_invalid_and_oversized_uploads_skip_gemini_and_non_ascii_token_returns_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.services.agent_service as agent_svc

    called = {"gemini_factory": 0}

    def _forbid_gemini(_settings: Any) -> Any:
        called["gemini_factory"] += 1
        raise AssertionError("Gemini model factory must not be called for invalid uploads or bad auth.")

    monkeypatch.setattr(agent_svc, "create_gemini_chat_model", _forbid_gemini)

    unconfigured_gemini_settings = _make_settings(GEMINI_API_KEY="your_gemini_api_key_here")
    app = create_app(unconfigured_gemini_settings)

    with TestClient(app) as client:
        # Non-ASCII internal service token bytes decoded as latin-1 by Starlette return 401 (never 500)
        from starlette.requests import Request as StarletteRequest
        from app.api.dependencies import require_internal_service_auth

        raw_non_ascii_req = StarletteRequest(
            {
                "type": "http",
                "method": "POST",
                "path": "/agent/analyze",
                "headers": [(b"x-internal-service-token", b"bad-token-\xe9\x9c")],
                "app": app,
            }
        )
        with pytest.raises(ImageProcessingError) as exc_non_ascii:
            require_internal_service_auth(raw_non_ascii_req)
        assert exc_non_ascii.value.status_code == 401
        assert exc_non_ascii.value.code == "UNAUTHORIZED"

        # Invalid image rejected with 400 before Gemini init
        r_bad_img = client.post(
            "/agent/analyze",
            files={"file": ("broken.png", b"\x89PNG\r\n\x1a\nbad", "image/png")},
            headers={"X-Internal-Service-Token": TEST_SERVICE_TOKEN},
        )
        assert r_bad_img.status_code == 400
        assert r_bad_img.json()["error"]["code"] == "CORRUPTED_IMAGE"

        # Oversized upload (> 1 MiB) rejected with 413 before Gemini init
        oversized = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (1024 * 1024 + 1024))
        r_oversized = client.post(
            "/agent/analyze",
            files={"file": ("big.png", oversized, "image/png")},
            headers={"X-Internal-Service-Token": TEST_SERVICE_TOKEN},
        )
        assert r_oversized.status_code == 413
        assert r_oversized.json()["error"]["code"] == "FILE_TOO_LARGE"

        assert called["gemini_factory"] == 0

        # Valid upload with placeholder Gemini key invokes factory and returns 503 safely
        monkeypatch.undo()
        r_unconf = client.post(
            "/agent/analyze",
            files={"file": ("ok.png", encode_bgr(make_sharp_textured_image(64, 64), ".png"), "image/png")},
            headers={"X-Internal-Service-Token": TEST_SERVICE_TOKEN},
        )
        assert r_unconf.status_code == 503
        assert r_unconf.json()["error"]["code"] == "GEMINI_NOT_CONFIGURED"


def test_create_gemini_chat_model_omits_temperature_for_fixed_sampling_and_disables_sdk_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import warnings
    from app.agents import orchestrator

    captured_kwargs: dict[str, Any] = {}

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)

    monkeypatch.setattr(orchestrator, "ChatGoogleGenerativeAI", FakeChatGoogleGenerativeAI)

    fixed_settings = _make_settings(
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_TIMEOUT_SECONDS="35",
        GEMINI_MAX_RETRIES="2",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        orchestrator.create_gemini_chat_model(fixed_settings)

    assert not any("temperature" in str(w.message).lower() for w in caught)
    assert captured_kwargs["model"] == "gemini-3.5-flash-lite"
    assert "temperature" not in captured_kwargs
    assert captured_kwargs["timeout"] == 35.0
    # max_retries=1 disables hidden SDK retries so invoke_model_with_retry is the sole retry owner.
    assert captured_kwargs["max_retries"] == 1

    captured_kwargs.clear()
    standard_settings = _make_settings(GEMINI_MODEL="gemini-2.5-flash")
    orchestrator.create_gemini_chat_model(standard_settings)
    assert captured_kwargs["model"] == "gemini-2.5-flash"
    assert captured_kwargs["temperature"] == 0
    assert captured_kwargs["max_retries"] == 1


@pytest.mark.anyio
async def test_invoke_model_with_retry_handles_transient_503_429_and_non_retryable_errors() -> None:
    from app.agents.orchestrator import invoke_model_with_retry

    class FakeHttpError(Exception):
        def __init__(self, message: str, *, status_code: int, headers: dict[str, str] | None = None) -> None:
            super().__init__(message)
            self.status_code = status_code
            self.headers = headers or {}

    class SequenceModel:
        def __init__(self, outcomes: list[Any]) -> None:
            self._outcomes = list(outcomes)
            self.attempts = 0

        async def ainvoke(self, messages: list[Any], config: Any = None) -> Any:
            _ = (messages, config)
            self.attempts += 1
            item = self._outcomes.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

    # 1. Transient 503 followed by success
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    model_503 = SequenceModel([FakeHttpError("Service Unavailable", status_code=503), AIMessage(content="ok")])
    res, retries = await invoke_model_with_retry(
        model_503,
        [],
        config={},
        request_id="req-retry-503",
        per_call_timeout_seconds=10.0,
        max_retries=2,
        base_delay_seconds=1.0,
        max_delay_seconds=8.0,
        sleep_fn=fake_sleep,
        jitter_fn=lambda cap: cap * 0.5,
    )
    assert res.content == "ok"
    assert retries == 1
    assert model_503.attempts == 2
    assert len(sleeps) == 1 and 0.5 <= sleeps[0] <= 1.0

    # 2. Retryable 429 respects Retry-After header
    sleeps.clear()
    model_429 = SequenceModel(
        [FakeHttpError("Too Many Requests", status_code=429, headers={"Retry-After": "2.5"}), AIMessage(content="recovered")]
    )
    res, retries = await invoke_model_with_retry(
        model_429,
        [],
        config={},
        request_id="req-retry-429",
        per_call_timeout_seconds=10.0,
        max_retries=2,
        base_delay_seconds=1.0,
        max_delay_seconds=8.0,
        sleep_fn=fake_sleep,
    )
    assert res.content == "recovered"
    assert retries == 1
    assert sleeps == [2.5]

    # 3. Non-retryable cases fail on first attempt with zero sleep
    non_retryable_cases = [
        FakeHttpError("You exceeded your current quota, check your plan and billing.", status_code=429),
        FakeHttpError("Daily limit exceeded", status_code=429),
        FakeHttpError("API key not valid", status_code=401),
        FakeHttpError("Permission denied", status_code=403),
        FakeHttpError("Invalid argument: bad model", status_code=400),
    ]
    for exc in non_retryable_cases:
        sleeps.clear()
        model_fail = SequenceModel([exc])
        with pytest.raises(FakeHttpError):
            await invoke_model_with_retry(
                model_fail,
                [],
                config={},
                request_id="req-no-retry",
                per_call_timeout_seconds=10.0,
                max_retries=2,
                sleep_fn=fake_sleep,
            )
        assert model_fail.attempts == 1, f"Should not retry: {exc}"
        assert sleeps == []

    # 4. Max attempts exhausted raises cleanly without unbounded multiplication
    sleeps.clear()
    model_exhausted = SequenceModel(
        [
            FakeHttpError("503 Unavailable", status_code=503),
            FakeHttpError("503 Unavailable", status_code=503),
            FakeHttpError("503 Unavailable", status_code=503),
            AIMessage(content="unreachable"),
        ]
    )
    with pytest.raises(FakeHttpError):
        await invoke_model_with_retry(
            model_exhausted,
            [],
            config={},
            request_id="req-exhausted",
            per_call_timeout_seconds=10.0,
            max_retries=2,
            base_delay_seconds=0.5,
            sleep_fn=fake_sleep,
            jitter_fn=lambda _: 0.0,
        )
    assert model_exhausted.attempts == 3
    assert len(sleeps) == 2

    # 5. Workflow deadline reached during computed backoff skips sleep and raises TimeoutError (-> MODEL_TIMEOUT 504)
    sleeps.clear()
    model_deadline = SequenceModel(
        [FakeHttpError("503 Unavailable", status_code=503)]
    )
    now_value = 100.0
    with pytest.raises(TimeoutError) as timeout_exc:
        await invoke_model_with_retry(
            model_deadline,
            [],
            config={},
            request_id="req-deadline",
            per_call_timeout_seconds=10.0,
            max_retries=2,
            base_delay_seconds=6.0,
            max_delay_seconds=8.0,
            workflow_deadline=now_value + 2.0,
            monotonic_fn=lambda: now_value,
            sleep_fn=fake_sleep,
            jitter_fn=lambda _: 0.0,
        )
    assert sleeps == []
    assert classify_gemini_error(timeout_exc.value).code == "MODEL_TIMEOUT"
    assert classify_gemini_error(timeout_exc.value).status_code == 504

    # 6. Cancellation during retry sleep propagates immediately without retrying
    async def cancelling_sleep(_delay: float) -> None:
        raise asyncio.CancelledError()

    model_cancel = SequenceModel([FakeHttpError("503 Unavailable", status_code=503), AIMessage(content="never")])
    with pytest.raises(asyncio.CancelledError):
        await invoke_model_with_retry(
            model_cancel,
            [],
            config={},
            request_id="req-cancel",
            per_call_timeout_seconds=10.0,
            max_retries=2,
            sleep_fn=cancelling_sleep,
        )
    assert model_cancel.attempts == 1


@pytest.mark.anyio
async def test_langgraph_preserves_prior_tool_results_after_transient_llm_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.workflows import lesion_analysis_graph

    raw = encode_bgr(make_symmetric_circle_lesion(256, 256, radius=55), ".png")
    injected = {"failed_once": False, "llm_calls": 0}

    async def fast_sleep(_delay: float) -> None:
        return None

    orig_invoke_retry = lesion_analysis_graph.invoke_model_with_retry

    async def patched_invoke_retry(*args: Any, **kwargs: Any) -> tuple[Any, int]:
        kwargs["sleep_fn"] = fast_sleep
        kwargs["jitter_fn"] = lambda _: 0.0
        return await orig_invoke_retry(*args, **kwargs)

    monkeypatch.setattr(lesion_analysis_graph, "invoke_model_with_retry", patched_invoke_retry)

    class Transient503Error(Exception):
        status_code = 503

    def handler(messages: list[BaseMessage], step: int) -> AIMessage | Exception:
        injected["llm_calls"] += 1
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[{"name": "image_quality_tool", "args": {}, "id": "call_q_once"}],
            )
        if step == 1 and not injected["failed_once"]:
            injected["failed_once"] = True
            return Transient503Error("Service Unavailable")
        if step == 1:
            q_payload = _last_tool_payload(messages, "image_quality_tool")
            assert q_payload is not None and "overall_status" in q_payload
            return AIMessage(
                content="",
                tool_calls=[{"name": "safety_validation_tool", "args": {}, "id": "call_s"}],
            )
        if step == 2:
            return AIMessage(
                content="",
                tool_calls=[{"name": "report_generation_tool", "args": {}, "id": "call_r"}],
            )
        return AIMessage(
            content="Quality was assessed safely. This is educational information, not a medical diagnosis."
        )

    fake_model = ScriptedFakeChatModel(handler)
    graph = build_lesion_analysis_graph(fake_model)  # type: ignore[arg-type]
    executor = BoundedImageExecutor(max_workers=2, max_queue=2)
    try:
        ctx = _make_ctx(
            raw,
            executor=executor,
            settings=_make_settings(
                GEMINI_MAX_RETRIES="2",
                GEMINI_RETRY_BASE_DELAY_SECONDS="0.01",
                GEMINI_RETRY_MAX_DELAY_SECONDS="0.05",
            ),
        )
        result = await run_lesion_analysis_workflow(graph=graph, ctx=ctx)
    finally:
        executor.shutdown()

    assert injected["failed_once"] is True
    # Quality tool ran exactly ONCE despite the transient 503 on the next LLM turn.
    assert result.tools_executed.count("image_quality_tool") == 1
    assert "safety_validation_tool" in result.tools_executed
    assert "report_generation_tool" in result.tools_executed
    assert result.image_quality is not None
    assert result.completion_status in ("completed", "completed_with_warnings")
    assert result.safety_validation.passed is True


def test_extract_retry_after_seconds_validates_and_does_not_clamp() -> None:
    import email.utils
    from datetime import datetime, timedelta, timezone
    from app.agents.orchestrator import extract_retry_after_seconds

    class HeaderErr(Exception):
        def __init__(self, headers: dict[str, Any]) -> None:
            super().__init__("rate limited")
            self.headers = headers

    # 1. Valid numeric Retry-After (including 0 and values exceeding caller max_delay_seconds)
    assert extract_retry_after_seconds(HeaderErr({"Retry-After": "2.5"})) == 2.5
    assert extract_retry_after_seconds(HeaderErr({"retry-after": "0"})) == 0.0
    assert extract_retry_after_seconds(HeaderErr({"retry-after": 0})) == 0.0
    assert extract_retry_after_seconds(HeaderErr({"RETRY-AFTER": "3"})) == 3.0
    # Valid oversized value MUST NOT be silently clamped to a shorter delay.
    assert extract_retry_after_seconds(HeaderErr({"Retry-After": "30"}), max_delay_seconds=8.0) == 30.0

    # 2. Valid future HTTP-date Retry-After
    future_http_date = email.utils.format_datetime(
        datetime.now(timezone.utc) + timedelta(seconds=5),
        usegmt=True,
    )
    parsed_date_delay = extract_retry_after_seconds(HeaderErr({"Retry-After": future_http_date}))
    assert parsed_date_delay is not None and 1.0 <= parsed_date_delay <= 6.0

    # 3-6. Reject nan, inf, -inf, negative, empty, malformed, and past HTTP-date values
    past_http_date = email.utils.format_datetime(
        datetime.now(timezone.utc) - timedelta(seconds=10),
        usegmt=True,
    )
    invalid_values: list[Any] = [
        "nan",
        "NaN",
        "inf",
        "-inf",
        "Infinity",
        "-Infinity",
        "1e309",
        "-1",
        "-0.01",
        "",
        "   ",
        "not-a-date",
        "1_5",
        past_http_date,
        True,
        ["5"],
        None,
    ]
    for bad in invalid_values:
        assert extract_retry_after_seconds(HeaderErr({"Retry-After": bad})) is None, (
            f"Expected None for invalid Retry-After={bad!r}"
        )


@pytest.mark.anyio
async def test_invoke_model_with_retry_retry_after_edge_cases() -> None:
    from app.agents.orchestrator import invoke_model_with_retry

    class FakeHttpError(Exception):
        def __init__(self, message: str, *, status_code: int, headers: dict[str, Any] | None = None) -> None:
            super().__init__(message)
            self.status_code = status_code
            self.headers = headers or {}

    class SequenceModel:
        def __init__(self, outcomes: list[Any]) -> None:
            self._outcomes = list(outcomes)
            self.attempts = 0

        async def ainvoke(self, messages: list[Any], config: Any = None) -> Any:
            _ = (messages, config)
            self.attempts += 1
            item = self._outcomes.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    # Valid Retry-After larger than configured max_delay_seconds skips retry & propagates original error.
    oversized_err = FakeHttpError("Too Many Requests", status_code=429, headers={"Retry-After": "30"})
    model_oversized = SequenceModel([oversized_err, AIMessage(content="must not retry early")])
    with pytest.raises(FakeHttpError) as exc_over:
        await invoke_model_with_retry(
            model_oversized,
            [],
            config={},
            request_id="req-ra-over-max",
            per_call_timeout_seconds=10.0,
            max_retries=2,
            base_delay_seconds=1.0,
            max_delay_seconds=8.0,
            sleep_fn=fake_sleep,
        )
    assert exc_over.value is oversized_err
    assert model_oversized.attempts == 1
    assert sleeps == []

    # Valid Retry-After larger than remaining workflow deadline skips retry & propagates original error.
    deadline_ra_err = FakeHttpError("Service Unavailable", status_code=503, headers={"Retry-After": "5"})
    model_ra_deadline = SequenceModel([deadline_ra_err, AIMessage(content="must not exceed deadline")])
    now_val = 200.0
    with pytest.raises(FakeHttpError) as exc_dl:
        await invoke_model_with_retry(
            model_ra_deadline,
            [],
            config={},
            request_id="req-ra-over-deadline",
            per_call_timeout_seconds=10.0,
            max_retries=2,
            base_delay_seconds=1.0,
            max_delay_seconds=8.0,
            workflow_deadline=now_val + 2.0,
            monotonic_fn=lambda: now_val,
            sleep_fn=fake_sleep,
        )
    assert exc_dl.value is deadline_ra_err
    assert model_ra_deadline.attempts == 1
    assert sleeps == []

    # Malformed/non-finite Retry-After falls back safely to bounded exponential/equal-jitter backoff.
    for bad_header in ("nan", "inf", "-inf", "-3", "", "garbage"):
        sleeps.clear()
        model_fallback = SequenceModel(
            [
                FakeHttpError("Too Many Requests", status_code=429, headers={"Retry-After": bad_header}),
                AIMessage(content="ok"),
            ]
        )
        res, retries = await invoke_model_with_retry(
            model_fallback,
            [],
            config={},
            request_id="req-ra-fallback",
            per_call_timeout_seconds=10.0,
            max_retries=2,
            base_delay_seconds=1.0,
            max_delay_seconds=8.0,
            sleep_fn=fake_sleep,
            jitter_fn=lambda cap: cap * 0.5,
        )
        assert res.content == "ok"
        assert retries == 1
        assert len(sleeps) == 1 and 0.5 <= sleeps[0] <= 1.0

    # Nearly exhausted remaining deadline skips sleep and raises TimeoutError without resetting deadline.
    sleeps.clear()
    model_near_dl = SequenceModel([FakeHttpError("Service Unavailable", status_code=503)])
    with pytest.raises(TimeoutError):
        await invoke_model_with_retry(
            model_near_dl,
            [],
            config={},
            request_id="req-near-deadline",
            per_call_timeout_seconds=10.0,
            max_retries=2,
            base_delay_seconds=1.0,
            max_delay_seconds=8.0,
            workflow_deadline=now_val + 0.05,
            monotonic_fn=lambda: now_val,
            sleep_fn=fake_sleep,
            jitter_fn=lambda _: 0.0,
        )
    assert model_near_dl.attempts == 1
    assert sleeps == []

    # Already-exhausted deadline before retry check raises TimeoutError even with Retry-After.
    sleeps.clear()
    clock_ticks = iter([100.0, 105.0])
    model_expired = SequenceModel(
        [FakeHttpError("Service Unavailable", status_code=503, headers={"Retry-After": "1"})]
    )
    with pytest.raises(TimeoutError):
        await invoke_model_with_retry(
            model_expired,
            [],
            config={},
            request_id="req-expired-deadline",
            per_call_timeout_seconds=10.0,
            max_retries=2,
            max_delay_seconds=8.0,
            workflow_deadline=102.0,
            monotonic_fn=lambda: next(clock_ticks),
            sleep_fn=fake_sleep,
        )
    assert model_expired.attempts == 1
    assert sleeps == []


def test_is_retryable_and_classify_gemini_error_hardening() -> None:
    from app.agents.orchestrator import is_retryable_gemini_error

    class StatusErr(Exception):
        def __init__(
            self,
            message: str,
            *,
            status_code: int | None = None,
            status: str | None = None,
        ) -> None:
            super().__init__(message)
            self.status_code = status_code
            self.status = status

    # Structured 503/529 metadata is retryable and classified as MODEL_UNAVAILABLE (503).
    err_503 = StatusErr("upstream error", status_code=503)
    assert is_retryable_gemini_error(err_503) is True
    assert classify_gemini_error(err_503).code == "MODEL_UNAVAILABLE"

    err_529 = StatusErr("overloaded", status_code=529)
    assert is_retryable_gemini_error(err_529) is True
    assert classify_gemini_error(err_529).code == "MODEL_UNAVAILABLE"

    # Structured 503 with unrelated request ID containing "404" must stay retryable 503.
    err_503_req_id = StatusErr("Service unavailable (request_id=req-404, trace=404123)", status_code=503)
    assert is_retryable_gemini_error(err_503_req_id) is True
    assert classify_gemini_error(err_503_req_id).code == "MODEL_UNAVAILABLE"

    # Structured 400/401/403/404/422 are never retried even if message contains "unavailable".
    for code in (400, 401, 403, 404, 422):
        err = StatusErr("temporarily unavailable", status_code=code)
        assert is_retryable_gemini_error(err) is False, f"Status {code} must not be retried"
        if code in (401, 403):
            assert classify_gemini_error(err).code == "MODEL_AUTH_FAILED"
        else:
            assert classify_gemini_error(err).code == "MODEL_EXECUTION_FAILED"

    # Generic phrase "feature unavailable in current mode" must NOT be treated as HTTP 503.
    generic_err = ValueError("feature unavailable in current mode")
    assert is_retryable_gemini_error(generic_err) is False
    assert classify_gemini_error(generic_err).code == "MODEL_EXECUTION_FAILED"

    # Numeric IDs containing 503/429 must NOT trigger token-boundary fallback retry.
    assert is_retryable_gemini_error(RuntimeError("trace_id=req-503 failed")) is False
    assert is_retryable_gemini_error(RuntimeError("port 42900 closed")) is False

    # Genuine transient messages and network errors remain retryable.
    assert is_retryable_gemini_error(RuntimeError("HTTP 503 Service Unavailable")) is True
    assert is_retryable_gemini_error(RuntimeError("upstream temporarily unavailable")) is True
    assert is_retryable_gemini_error(RuntimeError("429 Too Many Requests")) is True
    assert is_retryable_gemini_error(ConnectionError("connection reset")) is True
    assert is_retryable_gemini_error(StatusErr("server busy", status="UNAVAILABLE")) is True

    # Exhausted quota and billing-related 429 responses must NOT be retried.
    for msg in (
        "You exceeded your current quota, please check your plan and billing details.",
        "Insufficient quota for this project",
        "Quota exceeded for metric",
        "Daily limit reached",
        "Billing account not active",
    ):
        err_q = StatusErr(msg, status_code=429)
        assert is_retryable_gemini_error(err_q) is False, f"Should not retry quota error: {msg}"
        assert classify_gemini_error(err_q).code == "MODEL_QUOTA_EXCEEDED"

    # Domain errors, timeouts, and cancellation are never retried.
    assert is_retryable_gemini_error(ImageProcessingError(code="BAD", message="bad", status_code=400)) is False
    assert is_retryable_gemini_error(TimeoutError("timed out")) is False
    assert is_retryable_gemini_error(asyncio.CancelledError()) is False


@pytest.mark.anyio
async def test_d09_stale_blocked_messages_cleared_after_tool_succeeds() -> None:
    """Scenario A: prerequisite-blocked attempts superseded by later success leave no stale messages."""
    sharp = encode_bgr(make_sharp_textured_image(256, 256), ".png")

    def handler(_m: list[BaseMessage], step: int) -> AIMessage:
        if step == 0:
            # First premature attempt (blocked: quality not run yet).
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "visual_feature_analysis_tool", "args": {}, "id": "f0"},
                    {"name": "lesion_image_comparison_tool", "args": {}, "id": "c0"},
                ],
            )
        if step == 1:
            # Second premature attempt (still blocked before quality check).
            return AIMessage(
                content="",
                tool_calls=[{"name": "visual_feature_analysis_tool", "args": {}, "id": "f1"}],
            )
        if step == 2:
            return AIMessage(
                content="",
                tool_calls=[{"name": "image_quality_tool", "args": {}, "id": "q2"}],
            )
        if step == 3:
            # Now quality has passed; re-run visual_feature_analysis_tool and lesion_image_comparison_tool.
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "visual_feature_analysis_tool", "args": {}, "id": "f3"},
                    {"name": "lesion_image_comparison_tool", "args": {}, "id": "c3"},
                ],
            )
        if step == 4:
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "safety_validation_tool", "args": {}, "id": "s4"},
                    {"name": "report_generation_tool", "args": {}, "id": "r4"},
                ],
            )
        return AIMessage(content="Educational summary completed.")

    graph = build_lesion_analysis_graph(ScriptedFakeChatModel(handler))  # type: ignore[arg-type]
    executor = BoundedImageExecutor(max_workers=2, max_queue=2)
    try:
        ctx = _make_ctx(sharp, user_id="user_d09_test", executor=executor)
        ctx.lesion_id = "les_d09_test"
        ctx.previous_record_id = "rec_prev"
        ctx.current_record_id = "rec_curr"
        ctx.previous_lesion_id = "les_d09_test"
        ctx.current_lesion_id = "les_d09_test"
        ctx.previous_user_id = ctx.authenticated_user_id
        ctx.current_user_id = ctx.authenticated_user_id
        ctx.user_confirmed_same_lesion = True
        ctx.previous_image_bytes = sharp
        result = await run_lesion_analysis_workflow(graph=graph, ctx=ctx)
    finally:
        executor.shutdown()

    assert result.visual_features is not None
    assert result.lesion_comparison is not None
    assert result.lesion_comparison.status == "available"
    assert result.final_report is not None
    assert result.safety_validation is not None
    assert result.safety_validation.passed is True

    # Historical audit trail preserves the blocked attempts AND the subsequent successes.
    feature_history = [
        e.status for e in result.tool_execution_history if e.tool_name == "visual_feature_analysis_tool"
    ]
    assert feature_history == ["blocked", "blocked", "succeeded"]
    cmp_history = [
        e.status for e in result.tool_execution_history if e.tool_name == "lesion_image_comparison_tool"
    ]
    assert cmp_history == ["blocked", "succeeded"]

    # Latest tool status reflects final successful execution.
    assert ctx.latest_tool_status["visual_feature_analysis_tool"]["status"] == "succeeded"
    assert ctx.latest_tool_status["lesion_image_comparison_tool"]["status"] == "succeeded"

    # No stale "not been executed yet" block messages remain anywhere in final output.
    joined_missing = " | ".join(result.missing_information)
    joined_safety_missing = " | ".join(result.safety_validation.missing_information)
    joined_unavail = " | ".join(result.final_report.unavailable_or_failed_items)
    for text in (joined_missing, joined_safety_missing, joined_unavail):
        assert "has not been executed yet" not in text
        assert "blocked" not in text.lower()


@pytest.mark.anyio
async def test_d09_blocked_tool_remains_visible_when_prerequisite_never_satisfied() -> None:
    """Scenario B: tool that stays blocked keeps its prerequisite message."""
    sharp = encode_bgr(make_sharp_textured_image(128, 128), ".png")

    def handler(_m: list[BaseMessage], step: int) -> AIMessage:
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[{"name": "visual_feature_analysis_tool", "args": {}, "id": "f0"}],
            )
        return AIMessage(content="Finished without quality check.")

    graph = build_lesion_analysis_graph(ScriptedFakeChatModel(handler))  # type: ignore[arg-type]
    executor = BoundedImageExecutor(max_workers=2, max_queue=2)
    try:
        ctx = _make_ctx(sharp, executor=executor)
        result = await run_lesion_analysis_workflow(graph=graph, ctx=ctx)
    finally:
        executor.shutdown()

    assert result.visual_features is None
    assert ctx.latest_tool_status["visual_feature_analysis_tool"]["status"] == "blocked"
    assert any(
        "image_quality_tool has not been executed yet" in item
        for item in result.missing_information
    )
    assert result.safety_validation is not None
    assert result.safety_validation.passed is False


def test_d09_genuine_tool_failure_preserved_and_success_then_failure_tracked() -> None:
    """Scenario C: genuine errors remain visible, and success followed by failure records the failure."""
    raw = encode_bgr(make_sharp_textured_image(64, 64), ".png")
    ctx = _make_ctx(raw)

    # First execution succeeds cleanly.
    ctx.record_tool_execution(
        tool_name="lesion_image_comparison_tool",
        status="succeeded",
        duration_ms=10.0,
    )
    assert ctx.tool_errors == []

    # Subsequent independent invocation genuinely fails.
    ctx.add_missing_information(
        "Comparison failed due to alignment error.",
        tool_name="lesion_image_comparison_tool",
    )
    ctx.record_tool_execution(
        tool_name="lesion_image_comparison_tool",
        status="failed",
        duration_ms=5.0,
        error_code="COMPARISON_ERROR",
        message="Comparison failed due to alignment error.",
    )
    assert ctx.latest_tool_status["lesion_image_comparison_tool"]["status"] == "failed"
    assert len(ctx.tool_errors) == 1
    assert ctx.tool_errors[0]["error_code"] == "COMPARISON_ERROR"
    assert "Comparison failed due to alignment error." in ctx.missing_information
    assert [e["status"] for e in ctx.tool_execution_history] == ["succeeded", "failed"]


def test_d09_mixed_tool_statuses_and_safety_warnings_preserved() -> None:
    """Mixed final statuses, general warnings, and safety warnings stay intact after one tool recovers."""
    raw = encode_bgr(make_sharp_textured_image(64, 64), ".png")
    ctx = _make_ctx(raw)
    ctx.image_quality = {"overall_status": "fair", "warnings": ["Uneven illumination"]}
    ctx.image_quality_status = "fair"
    ctx.visual_features = {"overall_reliability": "experimental_computed"}
    ctx.add_warning("Potentially uneven illumination detected.")
    ctx.add_missing_information("General workflow note.")

    # visual_feature_analysis_tool recovers from a blocked attempt.
    ctx.add_missing_information(
        "Visual feature analysis was blocked because image_quality_tool has not been executed yet.",
        tool_name="visual_feature_analysis_tool",
    )
    ctx.record_tool_execution(
        tool_name="visual_feature_analysis_tool",
        status="blocked",
        duration_ms=1.0,
        message="blocked",
    )
    # historical_record_retrieval_tool genuinely fails and does NOT recover.
    ctx.add_missing_information(
        "Historical record retrieval encountered an unexpected error.",
        tool_name="historical_record_retrieval_tool",
    )
    ctx.record_tool_execution(
        tool_name="historical_record_retrieval_tool",
        status="failed",
        duration_ms=2.0,
        error_code="HISTORY_RETRIEVAL_ERROR",
        message="Historical record retrieval encountered an unexpected error.",
    )
    # Now visual_feature_analysis_tool succeeds.
    ctx.record_tool_execution(
        tool_name="visual_feature_analysis_tool",
        status="succeeded",
        duration_ms=12.0,
    )

    assert "General workflow note." in ctx.missing_information
    assert "Historical record retrieval encountered an unexpected error." in ctx.missing_information
    assert not any("has not been executed yet" in item for item in ctx.missing_information)
    assert "Potentially uneven illumination detected." in ctx.warnings
    assert len(ctx.tool_errors) == 1
    assert ctx.tool_errors[0]["tool_name"] == "historical_record_retrieval_tool"

    report = build_deterministic_report(ctx)
    assert "historical_record_retrieval_tool: failed (HISTORY_RETRIEVAL_ERROR)" in report.unavailable_or_failed_items
    assert not any(
        "visual_feature_analysis_tool" in item for item in report.unavailable_or_failed_items
    )
    safety = run_deterministic_safety_validation(
        ctx,
        candidate_summary="This lesion looks melanoma.",
    )
    assert safety.passed is False
    assert safety.rejected_claims

