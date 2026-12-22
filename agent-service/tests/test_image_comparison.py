"""Comprehensive tests for Phase 5 historical retrieval, comparison, and agent integration."""

from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage

from app.agents.runtime_context import AgentRuntimeContext
from app.config.settings import load_settings
from app.factory import create_app
from app.schemas.comparison import ComparisonRequestMetadata
from app.services.history_repository import (
    AuthorizedHistoryRecord,
    BackendProvidedHistoryRepository,
)
from app.services.image_processing_service import BoundedImageExecutor
from app.services.reference_comparison import UnavailableReferenceComparisonProvider
from app.tools.agent_tools import detect_prohibited_claims, run_deterministic_safety_validation
from app.tools.image_comparison import (
    ComparisonVerificationInput,
    align_lesion_images,
    compare_lesion_images_sync,
    verify_same_lesion_comparison,
)
from app.tools.image_exceptions import ImageProcessingError
from app.tools.image_quality import QualityThresholds
from app.tools.image_validation import ImageValidationLimits
from app.workflows.lesion_analysis_graph import (
    build_lesion_analysis_graph,
    run_lesion_analysis_workflow,
)
from tests.image_fixtures import (
    encode_bgr,
    make_blurred_image,
    make_symmetric_circle_lesion,
    make_uniform_image,
)

TEST_SERVICE_TOKEN = "internal-phase5-test-token-987654"


def _make_settings(**overrides: str):
    base = {
        "ENVIRONMENT": "test",
        "GEMINI_API_KEY": "fake-key-for-unit-tests",
        "GEMINI_MODEL": "gemini-2.5-flash",
        "ALLOWED_ORIGINS": "http://localhost:5000",
        "STORAGE_TYPE": "local",
        "STORAGE_LOCAL_DIR": "./test_storage",
        "INTERNAL_SERVICE_TOKEN": TEST_SERVICE_TOKEN,
    }
    base.update(overrides)
    return load_settings(base)


def _make_textured_lesion(
    width: int = 320,
    height: int = 320,
    *,
    shift_xy: tuple[int, int] = (0, 0),
    brightness_delta: int = 0,
    rotation_deg: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    """Deterministic skin-like textured background with high-contrast spot for ORB matching."""
    rng = np.random.default_rng(42)
    img = make_uniform_image(width, height, (185, 200, 218))

    # Add deterministic landmark blobs/texture across background so ORB finds reliable keypoints
    for _ in range(90):
        x = int(rng.integers(15, width - 15))
        y = int(rng.integers(15, height - 15))
        r = int(rng.integers(2, 6))
        shade = int(rng.integers(130, 175))
        cv2.circle(img, (x, y), r, (shade, shade + 10, shade + 22), thickness=-1)

    # Central dark synthetic lesion
    cv2.circle(img, (width // 2, height // 2), 48, (42, 50, 82), thickness=-1)
    cv2.circle(img, (width // 2 + 10, height // 2 - 6), 14, (62, 72, 108), thickness=-1)

    if rotation_deg != 0.0 or scale != 1.0 or shift_xy != (0, 0):
        mat = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), rotation_deg, scale)
        mat[0, 2] += shift_xy[0]
        mat[1, 2] += shift_xy[1]
        img = cv2.warpAffine(img, mat, (width, height), borderMode=cv2.BORDER_REFLECT_101)

    if brightness_delta != 0:
        img = np.clip(img.astype(np.int16) + brightness_delta, 0, 255).astype(np.uint8)

    return img


def _limits() -> ImageValidationLimits:
    return ImageValidationLimits(
        max_file_bytes=5 * 1024 * 1024,
        min_dimension=16,
        max_dimension=2048,
        max_pixels=4_000_000,
    )


def _thresholds() -> QualityThresholds:
    return QualityThresholds()


@pytest.mark.anyio
async def test_backend_history_repository_enforces_user_and_lesion_scoping() -> None:
    records = [
        AuthorizedHistoryRecord(
            user_id="user_a",
            lesion_id="les_1",
            record_id="rec_1",
            recorded_at="2026-01-01T10:00:00Z",
            summary="Baseline record",
            quality_status="acceptable",
            image_available=True,
        ),
        AuthorizedHistoryRecord(
            user_id="user_a",
            lesion_id="les_2",
            record_id="rec_other_lesion",
            recorded_at="2026-01-02T10:00:00Z",
            summary="Different lesion",
            quality_status="acceptable",
            image_available=True,
        ),
        AuthorizedHistoryRecord(
            user_id="user_b",
            lesion_id="les_1",
            record_id="rec_other_user",
            recorded_at="2026-01-03T10:00:00Z",
            summary="Other user record",
            quality_status="acceptable",
            image_available=True,
        ),
        AuthorizedHistoryRecord(
            user_id="user_a",
            lesion_id="les_1",
            record_id="rec_missing_img",
            recorded_at="2026-01-04T10:00:00Z",
            summary="Older photo",
            quality_status="fair",
            image_available=False,
        ),
    ]

    repo = BackendProvidedHistoryRepository(
        records,
        expected_user_id="user_a",
        expected_lesion_id="les_1",
    )

    res = await repo.get_user_history("user_a", limit=5)
    assert res.status == "available"
    assert [r.record_id for r in res.records] == ["rec_missing_img", "rec_1"]
    assert res.rejected_count == 2
    assert res.records[0].image_available is False
    assert "unavailable" in res.records[0].summary.lower()

    # Cross-user call rejected explicitly
    bad_user = await repo.get_user_history("user_b", limit=5)
    assert bad_user.status == "error"
    assert bad_user.records == ()

    # Unauthenticated rejected
    unauth = await repo.get_user_history(None, limit=5)
    assert unauth.status == "unauthenticated"

    # Empty repository
    empty_repo = BackendProvidedHistoryRepository((), expected_user_id="user_a", expected_lesion_id="les_9")
    empty_res = await empty_repo.get_user_history("user_a")
    assert empty_res.status == "empty"


def test_same_lesion_verification_blocks_invalid_cases() -> None:
    # Valid passes
    verify_same_lesion_comparison(
        ComparisonVerificationInput(
            authenticated_user_id="user_a",
            lesion_id="les_1",
            previous_record_id="rec_1",
            current_record_id="rec_2",
            user_confirmed_same_lesion=True,
            previous_lesion_id="les_1",
            current_lesion_id="les_1",
            previous_user_id="user_a",
            current_user_id="user_a",
        )
    )

    with pytest.raises(ImageProcessingError) as e_unauth:
        verify_same_lesion_comparison(
            ComparisonVerificationInput(None, "les_1", "rec_1", "rec_2", True)
        )
    assert e_unauth.value.code == "UNAUTHENTICATED_USER"

    with pytest.raises(ImageProcessingError) as e_confirm:
        verify_same_lesion_comparison(
            ComparisonVerificationInput("user_a", "les_1", "rec_1", "rec_2", False)
        )
    assert e_confirm.value.code == "SAME_LESION_CONFIRMATION_REQUIRED"

    with pytest.raises(ImageProcessingError) as e_user:
        verify_same_lesion_comparison(
            ComparisonVerificationInput(
                "user_a", "les_1", "rec_1", "rec_2", True, previous_user_id="user_b"
            )
        )
    assert e_user.value.code == "CROSS_USER_ACCESS_DENIED"

    with pytest.raises(ImageProcessingError) as e_lesion:
        verify_same_lesion_comparison(
            ComparisonVerificationInput(
                "user_a", "les_1", "rec_1", "rec_2", True, current_lesion_id="les_2"
            )
        )
    assert e_lesion.value.code == "LESION_ID_MISMATCH"

    with pytest.raises(ImageProcessingError) as e_dup:
        verify_same_lesion_comparison(
            ComparisonVerificationInput("user_a", "les_1", "rec_1", "rec_1", True)
        )
    assert e_dup.value.code == "DUPLICATE_RECORD_SELECTION"


def test_alignment_success_failure_and_scale_rotation() -> None:
    prev = _make_textured_lesion()
    curr_shifted = _make_textured_lesion(shift_xy=(12, -8), rotation_deg=6.0, scale=1.05)

    aligned, H, report = align_lesion_images(prev, curr_shifted)
    assert report.status == "succeeded"
    assert report.is_reliable is True
    assert aligned is not None and H is not None
    assert report.inlier_matches >= 8

    # Uniform low-texture images must fail alignment cleanly rather than blindly warping
    u1 = make_uniform_image(240, 240, (180, 195, 215))
    u2 = make_uniform_image(240, 240, (175, 190, 210))
    aligned_u, H_u, report_u = align_lesion_images(u1, u2)
    assert report_u.is_reliable is False
    assert report_u.status == "failed"
    assert aligned_u is None and H_u is None


def test_comparison_reliable_limited_unreliable_and_corrupted_images() -> None:
    prev = _make_textured_lesion()
    curr = _make_textured_lesion(shift_xy=(8, 4))
    prev_bytes = encode_bgr(prev, ".png")
    curr_bytes = encode_bgr(curr, ".png")

    meta = ComparisonRequestMetadata(
        lesion_id="les_1",
        previous_record_id="rec_1",
        current_record_id="rec_2",
        user_confirmed_same_lesion=True,
    )

    result = compare_lesion_images_sync(
        previous_bytes=prev_bytes,
        previous_filename="prev.png",
        previous_content_type="image/png",
        current_bytes=curr_bytes,
        current_filename="curr.png",
        current_content_type="image/png",
        metadata=meta,
        authenticated_user_id="user_a",
        validation_limits=_limits(),
        quality_thresholds=_thresholds(),
        include_artifacts=True,
    )
    assert result.reliability in ("reliable", "limited")
    assert result.alignment.is_reliable is True
    assert result.artifacts is not None
    assert result.artifacts.difference_png_b64 is not None
    assert result.artifacts.overlay_png_b64 is not None
    assert "NOT CONFIRMED BIOLOGICAL CHANGE" in result.artifacts.label

    # Lighting & scale difference should yield limited or warning flags
    bright_curr = _make_textured_lesion(brightness_delta=45, scale=1.22)
    bright_res = compare_lesion_images_sync(
        previous_bytes=prev_bytes,
        previous_filename="prev.png",
        previous_content_type="image/png",
        current_bytes=encode_bgr(bright_curr, ".png"),
        current_filename="bright.png",
        current_content_type="image/png",
        metadata=meta,
        authenticated_user_id="user_a",
        validation_limits=_limits(),
        quality_thresholds=_thresholds(),
        include_artifacts=True,
    )
    assert bright_res.detected_differences.lighting_difference_detected is True
    assert bright_res.reliability in ("limited", "unreliable")

    # Poor quality blurred image -> unreliable & alignment skipped & unavailable measurements noted
    blur_bytes = encode_bgr(make_blurred_image(256, 256), ".png")
    poor_res = compare_lesion_images_sync(
        previous_bytes=prev_bytes,
        previous_filename="prev.png",
        previous_content_type="image/png",
        current_bytes=blur_bytes,
        current_filename="blur.png",
        current_content_type="image/png",
        metadata=meta,
        authenticated_user_id="user_a",
        validation_limits=_limits(),
        quality_thresholds=_thresholds(),
        include_artifacts=True,
    )
    assert poor_res.reliability == "unreliable"
    assert poor_res.alignment.status == "skipped"
    assert poor_res.artifacts is not None
    assert poor_res.artifacts.overlay_png_b64 is None
    assert len(poor_res.unavailable_measurements) > 0

    # Corrupted image rejected cleanly
    with pytest.raises(ImageProcessingError):
        compare_lesion_images_sync(
            previous_bytes=b"not-an-image",
            previous_filename="bad.png",
            previous_content_type="image/png",
            current_bytes=curr_bytes,
            current_filename="curr.png",
            current_content_type="image/png",
            metadata=meta,
            authenticated_user_id="user_a",
            validation_limits=_limits(),
            quality_thresholds=_thresholds(),
        )


def test_comparison_endpoint_auth_and_validation() -> None:
    settings = _make_settings()
    app = create_app(settings)
    client = TestClient(app)

    prev_bytes = encode_bgr(_make_textured_lesion(), ".png")
    curr_bytes = encode_bgr(_make_textured_lesion(shift_xy=(6, 4)), ".png")
    meta_json = json.dumps(
        {
            "lesion_id": "les_1",
            "previous_record_id": "rec_1",
            "current_record_id": "rec_2",
            "user_confirmed_same_lesion": True,
        }
    )

    # Missing internal token -> 401
    r_unauth = client.post(
        "/api/v1/comparisons/compare",
        files={
            "previous_file": ("p.png", prev_bytes, "image/png"),
            "current_file": ("c.png", curr_bytes, "image/png"),
        },
        data={"metadata": meta_json},
    )
    assert r_unauth.status_code == 401

    # Missing confirmation -> 400
    r_noconfirm = client.post(
        "/api/v1/comparisons/compare",
        headers={
            "X-Internal-Service-Token": TEST_SERVICE_TOKEN,
            "X-Authenticated-User-Id": "user_a",
        },
        files={
            "previous_file": ("p.png", prev_bytes, "image/png"),
            "current_file": ("c.png", curr_bytes, "image/png"),
        },
        data={
            "metadata": json.dumps(
                {
                    "lesion_id": "les_1",
                    "previous_record_id": "rec_1",
                    "current_record_id": "rec_2",
                    "user_confirmed_same_lesion": False,
                }
            )
        },
    )
    assert r_noconfirm.status_code == 400
    assert r_noconfirm.json()["error"]["code"] == "SAME_LESION_CONFIRMATION_REQUIRED"

    # Valid call -> 200
    r_ok = client.post(
        "/api/v1/comparisons/compare",
        headers={
            "X-Internal-Service-Token": TEST_SERVICE_TOKEN,
            "X-Authenticated-User-Id": "user_a",
        },
        files={
            "previous_file": ("p.png", prev_bytes, "image/png"),
            "current_file": ("c.png", curr_bytes, "image/png"),
        },
        data={"metadata": meta_json},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()["data"]
    assert data["lesion_id"] == "les_1"
    assert data["user_confirmed_same_lesion"] is True
    assert data["artifacts"]["difference_png_b64"] is not None


class _ScriptedBoundModel:
    def __init__(self, handler):
        self._handler = handler

    async def ainvoke(self, messages: list[BaseMessage], config: Any = None) -> AIMessage:
        _ = config
        idx = sum(1 for msg in messages if isinstance(msg, AIMessage))
        return self._handler(messages, idx)


class _ScriptedModel:
    def __init__(self, handler):
        self._handler = handler

    def bind_tools(self, _tools):
        return _ScriptedBoundModel(self._handler)


@pytest.mark.anyio
async def test_langgraph_blocks_unconfirmed_and_cross_lesion_comparisons() -> None:
    def script(_msgs, step):
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "1", "name": "image_quality_tool", "args": {}},
                    {"id": "2", "name": "historical_record_retrieval_tool", "args": {}},
                ],
            )
        if step == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "3", "name": "lesion_image_comparison_tool", "args": {}},
                    {"id": "4", "name": "safety_validation_tool", "args": {}},
                    {"id": "5", "name": "report_generation_tool", "args": {}},
                ],
            )
        return AIMessage(content="Educational review complete.")

    graph = build_lesion_analysis_graph(_ScriptedModel(script))
    settings = _make_settings()
    executor = BoundedImageExecutor(max_workers=1, max_queue=2)
    try:
        prev_bytes = encode_bgr(_make_textured_lesion(), ".png")
        curr_bytes = encode_bgr(_make_textured_lesion(shift_xy=(5, 3)), ".png")
        repo = BackendProvidedHistoryRepository(
            [
                AuthorizedHistoryRecord(
                    user_id="user_a",
                    lesion_id="les_1",
                    record_id="rec_1",
                    recorded_at="2026-01-01T00:00:00Z",
                    summary="Prior upload",
                )
            ],
            expected_user_id="user_a",
            expected_lesion_id="les_1",
        )

        # Unconfirmed comparison must be blocked deterministically even when Gemini invokes tool
        ctx_unconfirmed = AgentRuntimeContext(
            request_id="req-p5-unconf",
            raw_image_bytes=curr_bytes,
            filename="curr.png",
            content_type="image/png",
            authenticated_user_id="user_a",
            analysis_request="Compare with my prior photo.",
            analysis_context={"compare_with_history": True, "lesion_id": "les_1"},
            settings=settings,
            image_executor=executor,
            history_repository=repo,
            reference_provider=UnavailableReferenceComparisonProvider(),
            lesion_id="les_1",
            previous_record_id="rec_1",
            current_record_id="rec_2",
            user_confirmed_same_lesion=False,
            previous_image_bytes=prev_bytes,
        )
        res = await run_lesion_analysis_workflow(graph=graph, ctx=ctx_unconfirmed)
        assert res.lesion_comparison is not None
        assert res.lesion_comparison.status == "blocked"
        assert res.historical_records is not None
        assert res.historical_records.status == "available"

        # Cross-lesion comparison blocked even when user_confirmed_same_lesion=True
        ctx_cross = AgentRuntimeContext(
            request_id="req-p5-cross",
            raw_image_bytes=curr_bytes,
            filename="curr.png",
            content_type="image/png",
            authenticated_user_id="user_a",
            analysis_request="Compare with prior photo.",
            analysis_context={"lesion_id": "les_1"},
            settings=settings,
            image_executor=executor,
            history_repository=repo,
            reference_provider=UnavailableReferenceComparisonProvider(),
            lesion_id="les_1",
            previous_lesion_id="les_999",
            current_lesion_id="les_1",
            previous_record_id="rec_1",
            current_record_id="rec_2",
            user_confirmed_same_lesion=True,
            previous_image_bytes=prev_bytes,
        )
        res_cross = await run_lesion_analysis_workflow(graph=graph, ctx=ctx_cross)
        assert res_cross.lesion_comparison is not None
        assert res_cross.lesion_comparison.status == "blocked"

        # Confirmed valid comparison runs safely without putting raw PNG bytes into LLM context
        ctx_ok = AgentRuntimeContext(
            request_id="req-p5-ok",
            raw_image_bytes=curr_bytes,
            filename="curr.png",
            content_type="image/png",
            authenticated_user_id="user_a",
            analysis_request="Compare with confirmed prior photo.",
            analysis_context={"lesion_id": "les_1"},
            settings=settings,
            image_executor=executor,
            history_repository=repo,
            reference_provider=UnavailableReferenceComparisonProvider(),
            lesion_id="les_1",
            previous_lesion_id="les_1",
            current_lesion_id="les_1",
            previous_user_id="user_a",
            current_user_id="user_a",
            previous_record_id="rec_1",
            current_record_id="rec_2",
            user_confirmed_same_lesion=True,
            previous_image_bytes=prev_bytes,
        )
        res_ok = await run_lesion_analysis_workflow(graph=graph, ctx=ctx_ok)
        assert res_ok.lesion_comparison is not None
        assert res_ok.lesion_comparison.status == "available"
        assert res_ok.lesion_comparison.reliability in ("reliable", "limited")
        assert "artifacts" not in json.dumps(res_ok.model_dump())

        # Narrative claiming confirmed biological progression must be rejected
        claims = detect_prohibited_claims(
            "This difference confirms biological progression of the lesion."
        )
        assert any("biological_change_claim" in c for c in claims)
        safety = run_deterministic_safety_validation(
            ctx_ok,
            candidate_summary="This difference confirms growth and malignancy.",
        )
        assert safety.passed is False
    finally:
        executor.shutdown()


def test_h4_one_sided_segmentation_failure_returns_unreliable() -> None:
    """H4: Either mask unreliable MUST classify comparison as 'unreliable', never 'limited' or 'reliable'."""
    from app.schemas.comparison import AlignmentReportSchema
    from app.tools.image_comparison import _classify_reliability

    good_align = AlignmentReportSchema(status="succeeded", is_reliable=True, inlier_matches=20)

    r_both, _ = _classify_reliability(
        prev_quality_status="acceptable",
        curr_quality_status="acceptable",
        prev_seg_reliable=True,
        curr_seg_reliable=True,
        alignment=good_align,
        lighting_diff=False,
        scale_diff=False,
        resolution_diff=False,
    )
    assert r_both == "reliable"

    r_prev_only, reasons_p = _classify_reliability(
        prev_quality_status="acceptable",
        curr_quality_status="acceptable",
        prev_seg_reliable=True,
        curr_seg_reliable=False,
        alignment=good_align,
        lighting_diff=False,
        scale_diff=False,
        resolution_diff=False,
    )
    assert r_prev_only == "unreliable"
    assert any("segmented" in r.lower() for r in reasons_p)

    r_curr_only, _ = _classify_reliability(
        prev_quality_status="acceptable",
        curr_quality_status="acceptable",
        prev_seg_reliable=False,
        curr_seg_reliable=True,
        alignment=good_align,
        lighting_diff=False,
        scale_diff=False,
        resolution_diff=False,
    )
    assert r_curr_only == "unreliable"

    r_neither, _ = _classify_reliability(
        prev_quality_status="acceptable",
        curr_quality_status="acceptable",
        prev_seg_reliable=False,
        curr_seg_reliable=False,
        alignment=good_align,
        lighting_diff=False,
        scale_diff=False,
        resolution_diff=False,
    )
    assert r_neither == "unreliable"


def test_m1_m2_m3_overlap_masking_background_lighting_and_clipping() -> None:
    """M1/M2/M3: visual overlap masking, background-referenced Lab compensation, and clip detection."""
    import base64
    from app.tools.image_comparison import (
        _INVALID_OVERLAP_GRAY_BGR,
        _compute_color_differences,
        _detect_mask_clipping,
        _generate_artifacts,
    )

    prev = _make_textured_lesion(320, 320)
    curr = _make_textured_lesion(320, 320, shift_xy=(25, 0))
    meta = ComparisonRequestMetadata(
        lesion_id="les_m123",
        previous_record_id="rec_1",
        current_record_id="rec_2",
        user_confirmed_same_lesion=True,
    )
    res = compare_lesion_images_sync(
        previous_bytes=encode_bgr(prev, ".png"),
        previous_filename="p.png",
        previous_content_type="image/png",
        current_bytes=encode_bgr(curr, ".png"),
        current_filename="c.png",
        current_content_type="image/png",
        metadata=meta,
        authenticated_user_id="user_a",
        validation_limits=_limits(),
        quality_thresholds=_thresholds(),
        include_artifacts=True,
    )
    assert res.artifacts is not None
    assert res.artifacts.invalid_overlap_masked is True
    assert res.detected_differences.shape_boundary_difference.previous_preprocess_scale is not None
    assert res.detected_differences.shape_boundary_difference.current_preprocess_scale is not None

    # Decode difference PNG and confirm neutral gray mask pixels exist outside overlap
    diff_raw = base64.b64decode(res.artifacts.difference_png_b64)
    diff_img = cv2.imdecode(np.frombuffer(diff_raw, np.uint8), cv2.IMREAD_COLOR)
    body = diff_img[28:-24, :, :]
    gray_matches = np.all(body == np.array(_INVALID_OVERLAP_GRAY_BGR, dtype=np.uint8), axis=2)
    assert int(np.count_nonzero(gray_matches)) > 0

    # M2: Uniform lighting offset with background mask keeps compensated diff near zero
    h_id = np.eye(3, dtype=np.float32)
    base_img = make_symmetric_circle_lesion(240, 240, radius=40)
    bright_img = np.clip(base_img.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    mask = np.zeros((240, 240), dtype=np.uint8)
    cv2.circle(mask, (120, 120), 40, 255, thickness=-1)
    cd_bg, _, _ = _compute_color_differences(
        base_img, bright_img, base_img, h_id, mask, mask, aligned_prev_mask=mask
    )
    assert cd_bg.background_reference_used is True
    assert cd_bg.lighting_compensation_applied is True
    assert cd_bg.normalized_difference_mean_delta_e is not None
    assert cd_bg.normalized_difference_mean_delta_e < 3.0

    # M2: Unavailable masks skip compensation cleanly
    cd_nomask, _, _ = _compute_color_differences(
        base_img, bright_img, base_img, h_id, None, None, aligned_prev_mask=None
    )
    assert cd_nomask.lighting_compensation_applied is False
    assert cd_nomask.background_reference_used is False

    # M2: Changed lesion with unchanged surrounding background does not shift background
    changed_lesion = base_img.copy()
    cv2.circle(changed_lesion, (120, 120), 40, (10, 15, 25), thickness=-1)
    cd_changed, diff_changed, _ = _compute_color_differences(
        base_img, changed_lesion, base_img, h_id, mask, mask, aligned_prev_mask=mask
    )
    assert cd_changed.background_reference_used is True
    bg_region_diff = diff_changed[mask == 0]
    assert float(np.mean(bg_region_diff)) < 1.0

    # M3: Mask clipping detected when translation pushes lesion off destination frame
    h_clip = np.array([[1.0, 0.0, 110.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    warped_m = cv2.warpPerspective(mask, h_clip, (240, 240), flags=cv2.INTER_NEAREST)
    clipped, reason = _detect_mask_clipping(mask, warped_m, h_clip, (240, 240))
    assert clipped is True
    assert reason is not None and "clipped" in reason.lower()


def test_h3_live_http_agent_analyze_history_and_comparison() -> None:
    """H3: Live HTTP POST /agent/analyze populates per-request history repo & previous image bytes."""
    def script(_msgs, step):
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "1", "name": "image_quality_tool", "args": {}},
                    {"id": "2", "name": "historical_record_retrieval_tool", "args": {}},
                ],
            )
        if step == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "3", "name": "lesion_image_comparison_tool", "args": {}},
                    {"id": "4", "name": "safety_validation_tool", "args": {}},
                    {"id": "5", "name": "report_generation_tool", "args": {}},
                ],
            )
        return AIMessage(content="Educational review finished.")

    settings = _make_settings()
    app = create_app(settings)
    app.state.agent_graph = build_lesion_analysis_graph(_ScriptedModel(script))
    client = TestClient(app)

    prev_bytes = encode_bgr(_make_textured_lesion(), ".png")
    curr_bytes = encode_bgr(_make_textured_lesion(shift_xy=(8, 4)), ".png")
    history_json = json.dumps(
        [
            {
                "user_id": "user_a",
                "lesion_id": "les_http_1",
                "record_id": "rec_p1",
                "recorded_at": "2026-01-01T00:00:00Z",
                "summary": "Authorized prior record",
                "quality_status": "acceptable",
                "image_available": True,
            },
            {
                "user_id": "user_a",
                "lesion_id": "les_http_1",
                "record_id": "rec_c1",
                "recorded_at": "2026-02-01T00:00:00Z",
                "summary": "Authorized current record",
                "quality_status": "acceptable",
                "image_available": True,
            },
            {
                "user_id": "user_other",
                "lesion_id": "les_http_1",
                "record_id": "rec_leaked",
                "recorded_at": "2026-01-02T00:00:00Z",
                "summary": "Must be excluded",
                "quality_status": "acceptable",
                "image_available": True,
            },
        ]
    )

    # Confirmed live HTTP call succeeds and isolates cross-user history record
    r_ok = client.post(
        "/agent/analyze",
        headers={
            "X-Internal-Service-Token": TEST_SERVICE_TOKEN,
            "X-Authenticated-User-Id": "user_a",
        },
        files={
            "file": ("curr.png", curr_bytes, "image/png"),
            "previous_file": ("prev.png", prev_bytes, "image/png"),
        },
        data={
            "context": json.dumps(
                {
                    "lesion_id": "les_http_1",
                    "previous_record_id": "rec_p1",
                    "current_record_id": "rec_c1",
                    "previous_lesion_id": "les_http_1",
                    "current_lesion_id": "les_http_1",
                    "user_confirmed_same_lesion": True,
                    "compare_with_history": True,
                }
            ),
            "history_records": history_json,
        },
    )
    assert r_ok.status_code == 200
    data = r_ok.json()["data"]
    assert data["historical_records"]["status"] == "available"
    assert [r["record_id"] for r in data["historical_records"]["records"]] == ["rec_c1", "rec_p1"]
    assert data["historical_records"]["rejected_count"] == 1
    assert data["lesion_comparison"]["status"] == "available"
    assert "previous_png_b64" not in json.dumps(data)

    # Global app.state.history_repository must remain untouched (still UnavailableHistoryRepository)
    assert type(app.state.history_repository).__name__ == "UnavailableHistoryRepository"

    # Malformed history_records JSON rejected with 400
    r_bad_hist = client.post(
        "/agent/analyze",
        headers={
            "X-Internal-Service-Token": TEST_SERVICE_TOKEN,
            "X-Authenticated-User-Id": "user_a",
        },
        files={"file": ("curr.png", curr_bytes, "image/png")},
        data={"history_records": "{not-json"},
    )
    assert r_bad_hist.status_code == 400
    assert r_bad_hist.json()["error"]["code"] == "INVALID_HISTORY_RECORDS"

    # Mismatched previous_record_id ownership in history_records rejected with 403
    r_mismatch = client.post(
        "/agent/analyze",
        headers={
            "X-Internal-Service-Token": TEST_SERVICE_TOKEN,
            "X-Authenticated-User-Id": "user_a",
        },
        files={
            "file": ("curr.png", curr_bytes, "image/png"),
            "previous_file": ("prev.png", prev_bytes, "image/png"),
        },
        data={
            "context": json.dumps(
                {
                    "lesion_id": "les_http_1",
                    "previous_record_id": "rec_leaked",
                    "current_record_id": "rec_c1",
                    "previous_lesion_id": "les_http_1",
                    "current_lesion_id": "les_http_1",
                    "user_confirmed_same_lesion": True,
                    "compare_with_history": True,
                }
            ),
            "history_records": history_json,
        },
    )
    assert r_mismatch.status_code == 403
    assert r_mismatch.json()["error"]["code"] == "HISTORY_RECORD_CONTEXT_MISMATCH"


def test_m_new_3_strict_longitudinal_context_enforcement() -> None:
    """M-New-3: compare_with_history longitudinal requests require complete identity and both records in history."""

    class SpyRefProvider:
        def __init__(self) -> None:
            self.called = False

        async def compare_image(self, image_bgr, *, max_matches: int = 3):
            self.called = True
            raise AssertionError("Reference provider must never be called for longitudinal requests!")

    def script(_msgs, step):
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "1", "name": "image_quality_tool", "args": {}},
                    {"id": "2", "name": "lesion_image_comparison_tool", "args": {}},
                ],
            )
        return AIMessage(content="Educational summary only.")

    settings = _make_settings()
    app = create_app(settings)
    spy_ref = SpyRefProvider()
    app.state.reference_provider = spy_ref
    app.state.agent_graph = build_lesion_analysis_graph(_ScriptedModel(script))
    client = TestClient(app)

    prev_bytes = encode_bgr(_make_textured_lesion(), ".png")
    curr_bytes = encode_bgr(_make_textured_lesion(shift_xy=(8, 4)), ".png")
    headers = {
        "X-Internal-Service-Token": TEST_SERVICE_TOKEN,
        "X-Authenticated-User-Id": "user_a",
    }
    valid_history = [
        {
            "user_id": "user_a",
            "lesion_id": "les_1",
            "record_id": "rec_p1",
            "recorded_at": "2026-01-01T00:00:00Z",
            "summary": "Baseline",
            "image_available": True,
        },
        {
            "user_id": "user_a",
            "lesion_id": "les_1",
            "record_id": "rec_c1",
            "recorded_at": "2026-02-01T00:00:00Z",
            "summary": "Follow-up",
            "image_available": True,
        },
    ]
    base_ctx = {
        "lesion_id": "les_1",
        "previous_record_id": "rec_p1",
        "current_record_id": "rec_c1",
        "previous_lesion_id": "les_1",
        "current_lesion_id": "les_1",
        "user_confirmed_same_lesion": True,
        "compare_with_history": True,
    }

    def post_case(ctx_obj, history_list):
        return client.post(
            "/agent/analyze",
            headers=headers,
            files={
                "file": ("curr.png", curr_bytes, "image/png"),
                "previous_file": ("prev.png", prev_bytes, "image/png"),
            },
            data={
                "context": json.dumps(ctx_obj),
                "history_records": json.dumps(history_list),
            },
        )

    # Missing previous_lesion_id
    c_no_prev_lesion = {k: v for k, v in base_ctx.items() if k != "previous_lesion_id"}
    r = post_case(c_no_prev_lesion, valid_history)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INCOMPLETE_LONGITUDINAL_CONTEXT"

    # Missing current_lesion_id
    c_no_curr_lesion = {k: v for k, v in base_ctx.items() if k != "current_lesion_id"}
    r = post_case(c_no_curr_lesion, valid_history)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INCOMPLETE_LONGITUDINAL_CONTEXT"

    # Missing previous record from history
    r = post_case(base_ctx, [valid_history[1]])
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "MISSING_HISTORY_RECORD"

    # Missing current record from history
    r = post_case(base_ctx, [valid_history[0]])
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "MISSING_HISTORY_RECORD"

    # Mismatched user_id in history
    wrong_user_hist = [{**valid_history[0], "user_id": "user_b"}, valid_history[1]]
    r = post_case(base_ctx, wrong_user_hist)
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "HISTORY_RECORD_CONTEXT_MISMATCH"

    # Mismatched lesion_id in context
    r = post_case({**base_ctx, "previous_lesion_id": "les_other"}, valid_history)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "LESION_ID_MISMATCH"

    # Missing confirmation
    r = post_case({**base_ctx, "user_confirmed_same_lesion": False}, valid_history)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "SAME_LESION_CONFIRMATION_REQUIRED"

    # Valid complete context succeeds and reference provider is never called
    r_ok = post_case(base_ctx, valid_history)
    assert r_ok.status_code == 200
    assert spy_ref.called is False

    # M3: compare_with_history=False MUST NOT bypass longitudinal checks
    r_false = post_case({**base_ctx, "compare_with_history": False}, [valid_history[0]])
    assert r_false.status_code == 400
    assert r_false.json()["error"]["code"] == "MISSING_HISTORY_RECORD"

    # M3: Omitted compare_with_history MUST NOT bypass longitudinal checks
    ctx_omitted = {k: v for k, v in base_ctx.items() if k != "compare_with_history"}
    r_omit = post_case(ctx_omitted, [valid_history[1]])
    assert r_omit.status_code == 400
    assert r_omit.json()["error"]["code"] == "MISSING_HISTORY_RECORD"

    # M3: previous_file supplied without history_records MUST be rejected
    r_no_hist = client.post(
        "/agent/analyze",
        headers=headers,
        files={
            "file": ("curr.png", curr_bytes, "image/png"),
            "previous_file": ("prev.png", prev_bytes, "image/png"),
        },
        data={"context": json.dumps(ctx_omitted)},
    )
    assert r_no_hist.status_code == 400
    assert r_no_hist.json()["error"]["code"] == "INCOMPLETE_LONGITUDINAL_CONTEXT"
    assert spy_ref.called is False


@pytest.mark.anyio
async def test_m2_unexpected_comparison_exception_preserves_longitudinal_ids(monkeypatch) -> None:
    """M2: Unexpected exceptions in lesion_image_comparison_tool preserve validated IDs and leak nothing."""
    import app.tools.agent_tools as agent_tools_mod

    def boom(**_kwargs):
        raise RuntimeError("secret /app/internal/private.key token=abc123")

    monkeypatch.setattr(agent_tools_mod, "compare_lesion_images_sync", boom)

    def script(_msgs, step):
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "image_quality_tool", "args": {}}],
            )
        if step == 1:
            return AIMessage(
                content="",
                tool_calls=[{"id": "2", "name": "lesion_image_comparison_tool", "args": {}}],
            )
        return AIMessage(content="Educational summary only.")

    graph = build_lesion_analysis_graph(_ScriptedModel(script))
    settings = _make_settings()
    executor = BoundedImageExecutor(max_workers=1, max_queue=2)
    try:
        prev_bytes = encode_bgr(_make_textured_lesion(), ".png")
        curr_bytes = encode_bgr(_make_textured_lesion(shift_xy=(8, 4)), ".png")
        repo = BackendProvidedHistoryRepository(
            [
                AuthorizedHistoryRecord(
                    user_id="user_a",
                    lesion_id="les_m2",
                    record_id="rec_p",
                    recorded_at="2026-01-01T00:00:00Z",
                    summary="Baseline",
                ),
                AuthorizedHistoryRecord(
                    user_id="user_a",
                    lesion_id="les_m2",
                    record_id="rec_c",
                    recorded_at="2026-02-01T00:00:00Z",
                    summary="Current",
                ),
            ],
            expected_user_id="user_a",
            expected_lesion_id="les_m2",
        )
        ctx = AgentRuntimeContext(
            request_id="req-m2-err",
            raw_image_bytes=curr_bytes,
            filename="curr.png",
            content_type="image/png",
            authenticated_user_id="user_a",
            analysis_request="Compare.",
            analysis_context={"lesion_id": "les_m2"},
            settings=settings,
            image_executor=executor,
            history_repository=repo,
            reference_provider=UnavailableReferenceComparisonProvider(),
            lesion_id="les_m2",
            previous_lesion_id="les_m2",
            current_lesion_id="les_m2",
            previous_record_id="rec_p",
            current_record_id="rec_c",
            user_confirmed_same_lesion=True,
            previous_image_bytes=prev_bytes,
            previous_filename="prev.png",
            previous_content_type="image/png",
        )
        res = await run_lesion_analysis_workflow(graph=graph, ctx=ctx)
        assert res.lesion_comparison is not None
        assert res.lesion_comparison.status == "error"
        assert res.lesion_comparison.reference_source == "longitudinal_same_lesion"
        assert res.lesion_comparison.lesion_id == "les_m2"
        assert res.lesion_comparison.previous_record_id == "rec_p"
        assert res.lesion_comparison.current_record_id == "rec_c"
        serialized = json.dumps(res.model_dump())
        assert "private.key" not in serialized
        assert "abc123" not in serialized
    finally:
        executor.shutdown()


@pytest.mark.anyio
async def test_m6_and_m7_incomplete_lesion_and_stale_report_invalidation() -> None:
    """M6: lesion_id-only never falls through to reference provider; corrupted previous_file preserves error code.
    M7: report_generation_tool called before history/comparison is invalidated so final report includes them.
    """
    def script_out_of_order(_msgs, step):
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "1", "name": "image_quality_tool", "args": {}},
                    {"id": "2", "name": "report_generation_tool", "args": {}},
                ],
            )
        if step == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "3", "name": "historical_record_retrieval_tool", "args": {}},
                    {"id": "4", "name": "lesion_image_comparison_tool", "args": {}},
                ],
            )
        return AIMessage(content="Educational review finished.")

    graph = build_lesion_analysis_graph(_ScriptedModel(script_out_of_order))
    settings = _make_settings()
    executor = BoundedImageExecutor(max_workers=1, max_queue=2)
    try:
        curr_bytes = encode_bgr(_make_textured_lesion(), ".png")
        repo = BackendProvidedHistoryRepository(
            [
                AuthorizedHistoryRecord(
                    user_id="user_a",
                    lesion_id="les_m67",
                    record_id="rec_prev",
                    recorded_at="2026-01-01T00:00:00Z",
                    summary="Prior record",
                )
            ],
            expected_user_id="user_a",
            expected_lesion_id="les_m67",
        )

        # Incomplete lesion_id-only request is blocked (never falls through) AND appears in final report (M7)
        ctx_incomplete = AgentRuntimeContext(
            request_id="req-m6-inc",
            raw_image_bytes=curr_bytes,
            filename="curr.png",
            content_type="image/png",
            authenticated_user_id="user_a",
            analysis_request="Compare this spot.",
            analysis_context={"lesion_id": "les_m67"},
            settings=settings,
            image_executor=executor,
            history_repository=repo,
            reference_provider=UnavailableReferenceComparisonProvider(),
            lesion_id="les_m67",
        )
        res_inc = await run_lesion_analysis_workflow(graph=graph, ctx=ctx_incomplete)
        assert res_inc.lesion_comparison is not None
        assert res_inc.lesion_comparison.status == "blocked"
        assert res_inc.lesion_comparison.reference_source == "longitudinal_same_lesion"
        assert res_inc.final_report is not None
        assert res_inc.final_report.historical_comparison is not None
        assert res_inc.final_report.historical_comparison.status == "available"
        assert res_inc.final_report.reference_comparison is not None
        assert res_inc.final_report.reference_comparison.status == "blocked"

        # Corrupted previous_image_bytes preserves CORRUPTED_IMAGE error code
        ctx_corrupt = AgentRuntimeContext(
            request_id="req-m6-bad",
            raw_image_bytes=curr_bytes,
            filename="curr.png",
            content_type="image/png",
            authenticated_user_id="user_a",
            analysis_request="Compare.",
            analysis_context={"lesion_id": "les_m67"},
            settings=settings,
            image_executor=executor,
            history_repository=repo,
            reference_provider=UnavailableReferenceComparisonProvider(),
            lesion_id="les_m67",
            previous_lesion_id="les_m67",
            current_lesion_id="les_m67",
            previous_record_id="rec_prev",
            current_record_id="rec_curr",
            user_confirmed_same_lesion=True,
            previous_image_bytes=b"\x89PNG\r\n\x1a\nbad_truncated",
            previous_filename="bad.png",
            previous_content_type="image/png",
        )
        res_bad = await run_lesion_analysis_workflow(graph=graph, ctx=ctx_corrupt)
        assert res_bad.lesion_comparison is not None
        assert res_bad.lesion_comparison.status == "error"
        cmp_exec = next(
            e for e in res_bad.tool_execution_history if e.tool_name == "lesion_image_comparison_tool"
        )
        assert cmp_exec.error_code == "CORRUPTED_IMAGE"
    finally:
        executor.shutdown()


def test_task3_consolidated_longitudinal_validation_preserves_all_checks() -> None:
    """Task 3: Single consolidated validation path preserves every longitudinal rejection and Phase 4 non-longitudinal lookup."""

    def script(_msgs, step):
        if step == 0:
            return AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "image_quality_tool", "args": {}}],
            )
        return AIMessage(content="Educational summary only.")

    settings = _make_settings()
    app = create_app(settings)
    app.state.agent_graph = build_lesion_analysis_graph(_ScriptedModel(script))
    client = TestClient(app)

    prev_bytes = encode_bgr(_make_textured_lesion(), ".png")
    curr_bytes = encode_bgr(_make_textured_lesion(shift_xy=(8, 4)), ".png")
    auth_headers = {
        "X-Internal-Service-Token": TEST_SERVICE_TOKEN,
        "X-Authenticated-User-Id": "user_a",
    }
    valid_history = [
        {
            "user_id": "user_a",
            "lesion_id": "les_t3",
            "record_id": "rec_p",
            "recorded_at": "2026-01-01T00:00:00Z",
            "summary": "Baseline",
            "image_available": True,
        },
        {
            "user_id": "user_a",
            "lesion_id": "les_t3",
            "record_id": "rec_c",
            "recorded_at": "2026-02-01T00:00:00Z",
            "summary": "Current",
            "image_available": True,
        },
    ]

    # 1. Missing authenticated user header with longitudinal context -> 401
    r_unauth = client.post(
        "/agent/analyze",
        headers={"X-Internal-Service-Token": TEST_SERVICE_TOKEN},
        files={"file": ("curr.png", curr_bytes, "image/png"), "previous_file": ("prev.png", prev_bytes, "image/png")},
        data={"history_records": json.dumps(valid_history)},
    )
    assert r_unauth.status_code == 401
    assert r_unauth.json()["error"]["code"] == "UNAUTHENTICATED_USER"

    # 2. previous_file with no analysis_context -> 400
    r_no_ctx = client.post(
        "/agent/analyze",
        headers=auth_headers,
        files={"file": ("curr.png", curr_bytes, "image/png"), "previous_file": ("prev.png", prev_bytes, "image/png")},
    )
    assert r_no_ctx.status_code == 400
    assert r_no_ctx.json()["error"]["code"] == "INCOMPLETE_LONGITUDINAL_CONTEXT"

    # 3. Duplicate record IDs -> 400
    r_dup = client.post(
        "/agent/analyze",
        headers=auth_headers,
        files={"file": ("curr.png", curr_bytes, "image/png"), "previous_file": ("prev.png", prev_bytes, "image/png")},
        data={
            "context": json.dumps({
                "lesion_id": "les_t3",
                "previous_record_id": "rec_p",
                "current_record_id": "rec_p",
                "previous_lesion_id": "les_t3",
                "current_lesion_id": "les_t3",
                "user_confirmed_same_lesion": True,
            }),
            "history_records": json.dumps(valid_history),
        },
    )
    assert r_dup.status_code == 400
    assert r_dup.json()["error"]["code"] == "DUPLICATE_RECORD_SELECTION"

    # 4. Cross-lesion record entry in history -> 403
    r_cross = client.post(
        "/agent/analyze",
        headers=auth_headers,
        files={"file": ("curr.png", curr_bytes, "image/png"), "previous_file": ("prev.png", prev_bytes, "image/png")},
        data={
            "context": json.dumps({
                "lesion_id": "les_t3",
                "previous_record_id": "rec_p",
                "current_record_id": "rec_c",
                "previous_lesion_id": "les_t3",
                "current_lesion_id": "les_t3",
                "user_confirmed_same_lesion": True,
            }),
            "history_records": json.dumps([valid_history[0], {**valid_history[1], "lesion_id": "les_other"}]),
        },
    )
    assert r_cross.status_code == 403
    assert r_cross.json()["error"]["code"] == "HISTORY_RECORD_CONTEXT_MISMATCH"

    # 5. Whitespace-padded matching IDs are normalized cleanly -> 200
    r_ws = client.post(
        "/agent/analyze",
        headers=auth_headers,
        files={"file": ("curr.png", curr_bytes, "image/png"), "previous_file": ("prev.png", prev_bytes, "image/png")},
        data={
            "context": json.dumps({
                "lesion_id": " les_t3 ",
                "previous_record_id": " rec_p ",
                "current_record_id": " rec_c ",
                "previous_lesion_id": " les_t3 ",
                "current_lesion_id": " les_t3 ",
                "user_confirmed_same_lesion": True,
            }),
            "history_records": json.dumps(valid_history),
        },
    )
    assert r_ws.status_code == 200

    # 6. Phase 4 non-longitudinal lookup (compare_with_history=True, no IDs/previous_file/history) -> 200
    r_p4 = client.post(
        "/agent/analyze",
        headers=auth_headers,
        files={"file": ("curr.png", curr_bytes, "image/png")},
        data={"context": json.dumps({"body_location": "forearm", "compare_with_history": True})},
    )
    assert r_p4.status_code == 200
