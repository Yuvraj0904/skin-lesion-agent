"""Integration tests for /api/v1/images/* endpoints, middleware, errors, and concurrency."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config.settings import load_settings
from app.factory import create_app
from tests.image_fixtures import (
    encode_bgr,
    make_sharp_textured_image,
    make_symmetric_circle_lesion,
    make_synthetic_png_with_header_dimensions,
    make_uniform_image,
)


def _create_client(
    *,
    max_upload_mb: int = 1,
    rate_limit: int = 60,
    preprocess_max_dim: int = 1024,
) -> TestClient:
    settings = load_settings(
        {
            "ENVIRONMENT": "test",
            "GEMINI_API_KEY": "test-non-placeholder-key",
            "GEMINI_MODEL": "gemini-2.5-flash",
            "ALLOWED_ORIGINS": "http://localhost:5000",
            "STORAGE_TYPE": "local",
            "STORAGE_LOCAL_DIR": "./storage",
            "MAX_UPLOAD_SIZE_MB": str(max_upload_mb),
            "RATE_LIMIT_REQUESTS_PER_MINUTE": str(rate_limit),
            "IMAGE_PREPROCESS_MAX_DIMENSION": str(preprocess_max_dim),
            "LOG_LEVEL": "WARNING",
        }
    )
    app = create_app(settings)
    return TestClient(app)


def _assert_security_headers(response) -> None:
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert response.headers["cache-control"] == "no-store"
    assert "x-request-id" in response.headers


def test_quality_endpoint_valid_upload_returns_structured_schema() -> None:
    raw = encode_bgr(make_sharp_textured_image(), ".png")
    with _create_client() as client:
        resp = client.post(
            "/api/v1/images/quality",
            files={"file": ("sharp.png", raw, "image/png")},
            headers={"X-Request-Id": "img-qual-0001"},
        )

    assert resp.status_code == 200
    assert resp.headers["x-request-id"] == "img-qual-0001"
    _assert_security_headers(resp)
    body = resp.json()
    assert body["success"] is True
    data = body["data"]
    assert data["validation"]["detected_format"] == "png"
    assert data["blur"]["status"] == "good"
    assert "overall_status" in data
    assert "disclaimer" in data
    assert "thresholds_used" in data


def test_preprocess_endpoint_resizes_and_preserves_aspect_ratio_without_raw_arrays() -> None:
    raw = encode_bgr(make_symmetric_circle_lesion(1200, 600, radius=150), ".jpg")
    with _create_client(preprocess_max_dim=600) as client:
        resp = client.post(
            "/api/v1/images/preprocess",
            files={"file": ("wide.jpg", raw, "image/jpeg")},
        )

    assert resp.status_code == 200
    _assert_security_headers(resp)
    data = resp.json()["data"]
    assert data["original_width"] == 1200
    assert data["original_height"] == 600
    assert data["output_width"] == 600
    assert data["output_height"] == 300
    assert data["was_resized"] is True
    assert data["aspect_ratio_delta"] < 0.001
    assert data["output_color_space"] == "RGB"
    assert data["original_preserved"] is True
    assert "image_data" not in data
    assert "pixels" not in data


def test_features_endpoint_valid_lesion_and_segmentation_failure() -> None:
    circle_bytes = encode_bgr(make_symmetric_circle_lesion(256, 256, radius=55), ".png")
    uniform_bytes = encode_bgr(make_uniform_image(256, 256), ".png")

    with _create_client() as client:
        ok_resp = client.post(
            "/api/v1/images/features",
            files={"file": ("circle.png", circle_bytes, "image/png")},
        )
        fail_resp = client.post(
            "/api/v1/images/features",
            files={"file": ("blank.png", uniform_bytes, "image/png")},
        )

    assert ok_resp.status_code == 200
    _assert_security_headers(ok_resp)
    ok_data = ok_resp.json()["data"]
    assert ok_data["segmentation"]["status"] == "succeeded"
    assert ok_data["overall_reliability"] == "experimental_computed"
    assert ok_data["area"]["physical_scale_calibrated"] is False
    assert ok_data["area"]["physical_area_mm2"] is None
    assert ok_data["area"]["physical_diameter_mm"] is None
    assert "abcd" not in {k.lower() for k in ok_data}

    assert fail_resp.status_code == 200
    _assert_security_headers(fail_resp)
    fail_data = fail_resp.json()["data"]
    assert fail_data["segmentation"]["status"] == "failed"
    assert fail_data["overall_reliability"] == "unavailable"
    assert fail_data["asymmetry"]["combined_asymmetry_index"] is None
    assert fail_data["area"]["pixel_area"] is None


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/v1/images/quality",
        "/api/v1/images/preprocess",
        "/api/v1/images/features",
    ],
)
def test_all_endpoints_reject_invalid_uploads_with_uniform_errors(endpoint: str) -> None:
    png_bytes = encode_bgr(make_symmetric_circle_lesion(64, 64), ".png")
    bomb_bytes = make_synthetic_png_with_header_dimensions(9000, 9000)

    with _create_client() as client:
        empty_resp = client.post(endpoint, files={"file": ("empty.png", b"", "image/png")})
        assert empty_resp.status_code == 400
        assert empty_resp.json()["error"]["code"] == "EMPTY_FILE"
        _assert_security_headers(empty_resp)

        mismatch_resp = client.post(endpoint, files={"file": ("fake.jpg", png_bytes, "image/jpeg")})
        assert mismatch_resp.status_code == 415
        assert mismatch_resp.json()["error"]["code"] == "FORMAT_MISMATCH"
        _assert_security_headers(mismatch_resp)

        bomb_resp = client.post(endpoint, files={"file": ("bomb.png", bomb_bytes, "image/png")})
        assert bomb_resp.status_code == 400
        assert bomb_resp.json()["error"]["code"] == "INVALID_IMAGE_DIMENSIONS"
        _assert_security_headers(bomb_resp)

        missing_resp = client.post(endpoint)
        assert missing_resp.status_code == 422
        assert missing_resp.json()["error"]["code"] == "VALIDATION_ERROR"
        _assert_security_headers(missing_resp)


def test_oversized_upload_and_query_param_rejection_and_no_exception_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # > 1 MiB file + 64 KiB overhead rejected with 413 by middleware
    oversized = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (2 * 1024 * 1024))
    with _create_client(max_upload_mb=1) as client:
        big_resp = client.post(
            "/api/v1/images/quality",
            files={"file": ("big.png", oversized, "image/png")},
        )
        assert big_resp.status_code == 413
        assert big_resp.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
        _assert_security_headers(big_resp)

        # File slightly above max_upload_bytes (1 MiB) but under max_request_bytes (1 MiB + 64 KiB)
        # is rejected by the bounded reader in the service layer with 413 FILE_TOO_LARGE.
        boundary_over = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (1024 * 1024 + 1024))
        boundary_resp = client.post(
            "/api/v1/images/quality",
            files={"file": ("edge.png", boundary_over, "image/png")},
        )
        assert boundary_resp.status_code == 413
        assert boundary_resp.json()["error"]["code"] == "FILE_TOO_LARGE"
        _assert_security_headers(boundary_resp)

        qp_resp = client.post(
            "/api/v1/images/quality?debug=1",
            files={"file": ("ok.png", encode_bgr(make_sharp_textured_image(64, 64), ".png"), "image/png")},
        )
        assert qp_resp.status_code == 422
        assert qp_resp.json()["error"]["code"] == "VALIDATION_ERROR"

    # Unexpected internal error must not leak internal details or stack traces
    def _boom(*args, **kwargs):
        raise RuntimeError("SECRET_INTERNAL_STACK_MARKER")

    import app.services.image_processing_service as svc

    monkeypatch.setattr(svc, "validate_and_decode_image", _boom)
    png_bytes = encode_bgr(make_sharp_textured_image(64, 64), ".png")
    with TestClient(_create_client().app, raise_server_exceptions=False) as client_no_raise:
        err_resp = client_no_raise.post(
            "/api/v1/images/quality",
            files={"file": ("ok.png", png_bytes, "image/png")},
        )
    assert err_resp.status_code == 500
    assert err_resp.json()["error"]["code"] == "INTERNAL_ERROR"
    assert "SECRET_INTERNAL_STACK_MARKER" not in err_resp.text
    _assert_security_headers(err_resp)
