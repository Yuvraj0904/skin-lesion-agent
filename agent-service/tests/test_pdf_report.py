"""Phase 6 unit & API tests for safety-validated ReportLab PDF generation."""

from __future__ import annotations

import base64
import re
import zlib

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config.settings import Settings
from app.factory import create_app
from app.schemas.report import PdfReportRequest
from app.services.pdf_report_service import generate_pdf_report_bytes
from app.tools.image_exceptions import ImageProcessingError

_TEST_TOKEN = "test-internal-token-phase6"


def _make_settings() -> Settings:
    return Settings(
        environment="test",
        gemini_api_key="test-gemini-key-not-real",
        gemini_model="gemini-3.5-flash-lite",
        allowed_origins=("http://localhost:5000",),
        storage_type="local",
        storage_local_dir="./storage",
        internal_service_token=_TEST_TOKEN,
    )


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Decompress ReportLab content streams (ASCII85+Flate or Flate) for content assertions."""
    chunks: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\n?endstream", pdf_bytes, re.DOTALL):
        raw = match.group(1).strip()
        decoded = raw
        if decoded.endswith(b"~>"):
            try:
                decoded = base64.a85decode(decoded, adobe=True)
            except Exception:
                pass
        try:
            chunks.append(zlib.decompress(decoded).decode("latin-1", errors="ignore"))
        except zlib.error:
            chunks.append(decoded.decode("latin-1", errors="ignore"))
    return "\n".join(chunks)


def _sample_payload(**overrides) -> dict:
    base = {
        "user_reference": "user_abcd1234",
        "lesion_id": "les_phase6_test",
        "lesion_name": "Synthetic QA Lesion",
        "current_record_id": "rec_curr_002",
        "previous_record_id": "rec_prev_001",
        "image_upload_date": "2026-12-26T10:00:00Z",
        "previous_image_upload_date": "2026-12-20T10:00:00Z",
        "image_sha256": "a" * 64,
        "completion_status": "completed_with_warnings",
        "image_quality": {
            "overall_status": "fair",
            "blur": {"status": "good", "laplacian_variance": 670.25},
            "brightness": {"status": "good", "mean_brightness": 187.8},
            "illumination": {"status": "warning", "region_std": 33.01, "region_range": 105.83},
        },
        "visual_features": {
            "overall_reliability": "experimental_computed",
            "segmentation": {"status": "succeeded", "method": "lab_border_delta_e_otsu_v1"},
            "asymmetry": {"combined_asymmetry_index": 0.0123},
            "border": {"circularity": 0.8992, "solidity": 0.9924},
            "area": {"contour_area_px": 10388.0},
            "shape": {"equivalent_diameter_px": 115.02},
        },
        "historical_comparison": {
            "status": "available",
            "reliability": "limited",
            "comparison_id": "cmp_001",
            "alignment": {"status": "succeeded", "inlier_matches": 80},
            "detected_differences": {"color": {"mean_delta_e": 6.15, "p95_delta_e": 13.32}},
            "message": "Photographic differences do not confirm biological change.",
        },
        "educational_explanation": (
            "### Overview\n"
            "Mean difference: $\\Delta E$ = 6.15 ($\\pm 1.2$), rotation 0.7^\\circ.\n"
            "- Experimental measurements are non-clinical.\n"
        ),
        "warnings": ["Potentially uneven illumination detected across 3x3 regions."],
        "limitations": ["Experimental analysis only."],
        "missing_information": [],
    }
    base.update(overrides)
    return base


def _generate_ascii_pdf_bytes(monkeypatch, req: PdfReportRequest) -> bytes:
    """Force built-in Helvetica so FlateDecode content streams contain inspectable ASCII text."""
    import app.services.pdf_report_service as svc

    monkeypatch.setattr(svc, "_ensure_fonts", lambda: ("Helvetica", "Helvetica-Bold", False))
    return generate_pdf_report_bytes(req)


def test_generate_pdf_success_with_all_eight_sections(monkeypatch) -> None:
    req = PdfReportRequest.model_validate(_sample_payload())
    pdf_bytes = _generate_ascii_pdf_bytes(monkeypatch, req)

    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes[-64:]
    extracted = _extract_pdf_text(pdf_bytes)
    for expected in (
        "1. User and Record Reference",
        "2. Image Upload Date and Integrity Metadata",
        "3. Image Quality Assessment",
        "4. Extracted Visual Features",
        "5. Historical Comparison Findings",
        "6. AI-Generated Educational Explanation",
        "7. Limitations, Warnings, and Missing Information",
        "8. Professional Medical Evaluation Disclaimer",
        "user_abcd1234",
        "les_phase6_test",
        "rec_curr_002",
        "Page 1 of",
    ):
        assert expected in extracted, f"Missing section/content in PDF: {expected}"


def test_generate_pdf_unicode_default_font_produces_valid_pdf() -> None:
    req = PdfReportRequest.model_validate(_sample_payload())
    pdf_bytes = generate_pdf_report_bytes(req)
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes[-64:]


def test_generate_pdf_missing_optional_fields_and_comparison(monkeypatch) -> None:
    req = PdfReportRequest(
        user_reference="user_minimal",
        lesion_id="les_min",
        current_record_id="rec_1",
        image_upload_date="2026-12-26T00:00:00Z",
    )
    pdf_bytes = _generate_ascii_pdf_bytes(monkeypatch, req)
    assert pdf_bytes.startswith(b"%PDF-")
    extracted = _extract_pdf_text(pdf_bytes)
    assert "No historical comparison findings are available" in extracted
    assert "Image quality assessment data is not available" in extracted
    assert "NOT a medical device" in extracted


def test_generate_pdf_long_text_overflows_to_multiple_pages(monkeypatch) -> None:
    long_para = " ".join(
        [
            "This educational summary describes image-space quality observations without making any diagnosis."
            for _ in range(180)
        ]
    )
    req = PdfReportRequest.model_validate(_sample_payload(educational_explanation=long_para))
    pdf_bytes = _generate_ascii_pdf_bytes(monkeypatch, req)
    extracted = _extract_pdf_text(pdf_bytes)
    assert re.search(r"Page 1 of ([2-9]|\d{2,})", extracted)
    assert "Page 2 of" in extracted


def test_pdf_request_schema_rejects_invalid_data() -> None:
    with pytest.raises(ValidationError):
        PdfReportRequest.model_validate(_sample_payload(lesion_id="../traversal"))
    with pytest.raises(ValidationError):
        PdfReportRequest.model_validate(_sample_payload(image_sha256="not-a-sha"))
    with pytest.raises(ValidationError):
        PdfReportRequest.model_validate(_sample_payload(unexpected_field="nope"))


@pytest.mark.parametrize(
    "unsafe_text",
    [
        "This lesion is diagnosed with melanoma.",
        "The spot looks clearly malignant.",
        "Your ABCD score is 8.",
        "There is a 90% chance of skin cancer.",
        "Estimated diameter is 6.5 mm.",
        "This confirms biological progression.",
        "This confirms melanoma and biological progression.",
        "This confirms\nbiological progression.",
        "You have me\u200blanoma.",
        "This spot looks **clearly malignant**.",
        "Apply hydrocortisone cream daily and no need to see a doctor.",
    ],
)
def test_generate_pdf_blocks_unsafe_medical_claims(unsafe_text: str) -> None:
    req = PdfReportRequest.model_validate(_sample_payload(educational_explanation=unsafe_text))
    with pytest.raises(ImageProcessingError) as exc_info:
        generate_pdf_report_bytes(req)
    assert exc_info.value.code == "REPORT_SAFETY_REJECTED"
    assert exc_info.value.status_code == 422


def test_reports_pdf_endpoint_auth_headers_and_safety_rejection() -> None:
    app = create_app(_make_settings())
    client = TestClient(app)

    # Missing internal token -> 401
    r_no_auth = client.post("/api/v1/reports/pdf", json=_sample_payload())
    assert r_no_auth.status_code == 401

    # Wrong internal token -> 401
    r_bad_auth = client.post(
        "/api/v1/reports/pdf",
        json=_sample_payload(),
        headers={"X-Internal-Service-Token": "wrong-token"},
    )
    assert r_bad_auth.status_code == 401

    # Valid internal token -> 200 PDF
    r_ok = client.post(
        "/api/v1/reports/pdf",
        json=_sample_payload(),
        headers={"X-Internal-Service-Token": _TEST_TOKEN},
    )
    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"] == "application/pdf"
    assert "attachment; filename=\"dermaguard-report-les_phase6_test-rec_curr_002.pdf\"" in r_ok.headers["content-disposition"]
    assert r_ok.headers["cache-control"] == "private, no-store"
    assert r_ok.headers["x-content-type-options"] == "nosniff"
    assert r_ok.content.startswith(b"%PDF-")
    assert _TEST_TOKEN.encode() not in r_ok.content

    # Unsafe content -> 422 REPORT_SAFETY_REJECTED (no PDF emitted)
    r_unsafe = client.post(
        "/api/v1/reports/pdf",
        json=_sample_payload(educational_explanation="You have melanoma."),
        headers={"X-Internal-Service-Token": _TEST_TOKEN},
    )
    assert r_unsafe.status_code == 422
    assert r_unsafe.json()["error"]["code"] == "REPORT_SAFETY_REJECTED"


def test_generate_pdf_blocks_unsafe_claims_smuggled_in_warnings_and_limitations() -> None:
    req_warn = PdfReportRequest.model_validate(
        _sample_payload(warnings=["Apply hydrocortisone cream to this lesion."])
    )
    with pytest.raises(ImageProcessingError) as exc_warn:
        generate_pdf_report_bytes(req_warn)
    assert exc_warn.value.code == "REPORT_SAFETY_REJECTED"

    req_lim = PdfReportRequest.model_validate(
        _sample_payload(limitations=["This confirms melanoma."])
    )
    with pytest.raises(ImageProcessingError) as exc_lim:
        generate_pdf_report_bytes(req_lim)
    assert exc_lim.value.code == "REPORT_SAFETY_REJECTED"


def test_generate_pdf_allows_safe_educational_disclaimers_without_false_positives() -> None:
    safe_text = (
        "This system does not diagnose skin cancer, classify lesions as benign or malignant, "
        "generate clinical ABCD scores, or prove biological progression. "
        "Consult a qualified dermatologist if you notice any changing spot."
    )
    req = PdfReportRequest.model_validate(_sample_payload(educational_explanation=safe_text))
    pdf_bytes = generate_pdf_report_bytes(req)
    assert pdf_bytes.startswith(b"%PDF-")
