"""In-memory structured PDF report generator using ReportLab (Phase 6).

Enforces deterministic medical safety validation BEFORE rendering any PDF bytes.
Never writes permanent public report files; renders exclusively into BytesIO.
"""

from __future__ import annotations

import io
import os
import re
from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.agents.runtime_context import AGENT_EDUCATIONAL_DISCLAIMER
from app.schemas.report import PdfReportRequest
from app.tools.agent_tools import detect_prohibited_claims
from app.tools.image_exceptions import ImageProcessingError

# Additional Phase 6 guards for unsupported treatment, confirmation, and biological-change phrasing.
_EXTRA_PDF_SAFETY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "treatment_recommendation",
        re.compile(
            r"\b("
            r"prescribe\s+(?:you\s+)?(?:medication|cream|ointment|antibiotics?|steroids?)|"
            r"start\s+taking\s+(?:antibiotics?|medication|steroids?|chemotherapy)|"
            r"apply\s+(?:hydrocortisone|steroid|chemotherapy|antibiotic)\s+cream|"
            r"self[- ]treat|home\s+(?:cure|remedy)\s+for\s+(?:cancer|melanoma|skin\s+cancer)|"
            r"perform\s+(?:a\s+)?biopsy\s+(?:at\s+home|yourself)|"
            r"no\s+need\s+to\s+see\s+a\s+(?:doctor|dermatologist|clinician)"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "diagnosis_confirmation",
        re.compile(
            r"\b(confirms?\s+(?:melanoma|carcinoma|malignancy|benign|skin\s+cancer)|"
            r"has\s+melanoma|is\s+melanoma)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "biological_progression_claim",
        re.compile(
            r"\b(proves?\s+(?:biological\s+)?(?:progression|regression|growth|shrinkage)|"
            r"confirms?\b[^.]{0,40}\bbiological\s+progression)\b",
            re.IGNORECASE,
        ),
    ),
)

# Register a Unicode-capable TTF font when available on Linux/Windows; fall back safely to Helvetica.
_UNICODE_FONT_CANDIDATES: tuple[tuple[str, str, str], ...] = (
    (
        "DGUnicode",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
    (
        "DGUnicode",
        "C:\\Windows\\Fonts\\arial.ttf",
        "C:\\Windows\\Fonts\\arialbd.ttf",
    ),
)

_FONT_REGULAR = "Helvetica"
_FONT_BOLD = "Helvetica-Bold"
_UNICODE_FONT_LOADED = False


def _ensure_fonts() -> tuple[str, str, bool]:
    global _FONT_REGULAR, _FONT_BOLD, _UNICODE_FONT_LOADED
    if _UNICODE_FONT_LOADED:
        return _FONT_REGULAR, _FONT_BOLD, True
    for family, regular_path, bold_path in _UNICODE_FONT_CANDIDATES:
        if os.path.isfile(regular_path) and os.path.isfile(bold_path):
            try:
                pdfmetrics.registerFont(TTFont(family, regular_path))
                pdfmetrics.registerFont(TTFont(f"{family}-Bold", bold_path))
                _FONT_REGULAR = family
                _FONT_BOLD = f"{family}-Bold"
                _UNICODE_FONT_LOADED = True
                return _FONT_REGULAR, _FONT_BOLD, True
            except Exception:
                continue
    return _FONT_REGULAR, _FONT_BOLD, False


_LATEX_TO_UNICODE: tuple[tuple[str, str], ...] = (
    (r"\\Delta(?![a-zA-Z])", "Δ"),
    (r"\\delta(?![a-zA-Z])", "δ"),
    (r"\\alpha(?![a-zA-Z])", "α"),
    (r"\\beta(?![a-zA-Z])", "β"),
    (r"\\gamma(?![a-zA-Z])", "γ"),
    (r"\\sigma(?![a-zA-Z])", "σ"),
    (r"\\pm(?![a-zA-Z])", "±"),
    (r"\\approx(?![a-zA-Z])", "≈"),
    (r"\\leq?(?![a-zA-Z])", "≤"),
    (r"\\geq?(?![a-zA-Z])", "≥"),
    (r"\\neq?(?![a-zA-Z])", "≠"),
    (r"\\times(?![a-zA-Z])", "×"),
    (r"\^\s*\{\s*\\circ\s*\}|\^\\circ", "°"),
    (r"\\rightarrow(?![a-zA-Z])|\\to(?![a-zA-Z])", "→"),
    (r"\^2(?![0-9a-zA-Z])", "²"),
    (r"\^3(?![0-9a-zA-Z])", "³"),
)

_UNICODE_TO_ASCII_FALLBACK: dict[str, str] = {
    "Δ": "Delta",
    "δ": "delta",
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "σ": "sigma",
    "±": "+/-",
    "≈": "~=",
    "≤": "<=",
    "≥": ">=",
    "≠": "!=",
    "×": "x",
    "°": " deg",
    "→": "->",
    "²": "^2",
    "³": "^3",
    "—": "-",
    "–": "-",
    "•": "*",
    "“": '"',
    "”": '"',
    "’": "'",
    "‘": "'",
}

_BRAND_INDIGO = colors.HexColor("#312E81")
_BRAND_SLATE = colors.HexColor("#1E293B")
_MUTED_TEXT = colors.HexColor("#475569")
_LIGHT_BG = colors.HexColor("#F8FAFC")
_BORDER_COLOR = colors.HexColor("#CBD5E1")
_WARN_BG = colors.HexColor("#FFFBEB")
_WARN_BORDER = colors.HexColor("#F59E0B")
_DISCLAIMER_BG = colors.HexColor("#FEF2F2")
_DISCLAIMER_BORDER = colors.HexColor("#DC2626")

_DEFAULT_LIMITATIONS: tuple[str, ...] = (
    "Computational image analysis is experimental and NOT clinically validated.",
    "Image quality, lighting, skin tone, hair, shadows, and framing affect measurement reliability.",
    "Pixel-space area and diameter are uncalibrated and NOT equivalent to physical millimeters.",
    "Asymmetry, border, color, and shape metrics are computational observations, not clinical ABCD scores.",
    "Photographic comparisons reflect image-space differences only and do NOT confirm biological change.",
)


def _normalize_text_for_pdf(raw: str | None, *, unicode_font: bool) -> str:
    """Convert light Markdown/LaTeX markers to readable text and escape for ReportLab XML."""
    text = str(raw or "")
    # Replace simple inline LaTeX delimiters
    text = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", text)
    for pattern, symbol in _LATEX_TO_UNICODE:
        text = re.sub(pattern, symbol, text)
    text = text.replace("$", "").replace(r"\(", "").replace(r"\)", "")
    # Strip control characters except newline/tab
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    if not unicode_font:
        for u_char, replacement in _UNICODE_TO_ASCII_FALLBACK.items():
            text = text.replace(u_char, replacement)
        text = text.encode("latin-1", errors="replace").decode("latin-1")
    return text.strip()


def _safe_xml(raw: str | None, *, unicode_font: bool) -> str:
    return escape(_normalize_text_for_pdf(raw, unicode_font=unicode_font))


def _format_num(value: Any, *, digits: int = 2, suffix: str = "") -> str:
    if isinstance(value, bool) or value is None:
        return "Not available"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}{suffix}" if isinstance(value, float) else f"{value}{suffix}"
    return str(value)


_ZERO_WIDTH_CHARS = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")


def _normalize_for_safety_scan(text: str) -> str:
    """Strip formatting/zero-width obfuscation and collapse whitespace for safety matching."""
    cleaned = _ZERO_WIDTH_CHARS.sub("", text)
    cleaned = cleaned.replace("*", " ").replace("_", " ").replace("`", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


_NEGATION_PREFIX_PATTERN = re.compile(
    r"(?:\b(?:does\s+not|do\s+not|cannot|never|not|without)\b[^.;!?]{0,120}\b(?:or|and|nor)?\s*)$",
    re.IGNORECASE,
)


def _is_negated_educational_clause(text: str, start_idx: int) -> bool:
    """Return True when a progression phrase is clearly negated in an educational disclaimer."""
    prefix = text[max(0, start_idx - 140) : start_idx]
    return bool(_NEGATION_PREFIX_PATTERN.search(prefix))


def validate_report_safety(payload: PdfReportRequest) -> list[str]:
    """Run deterministic medical-safety checks before any PDF bytes are generated."""
    findings: list[str] = []
    texts_to_check: list[tuple[str, str]] = [
        ("lesion_name", payload.lesion_name),
        ("educational_explanation", payload.educational_explanation),
        ("recommended_next_step", payload.recommended_next_step),
    ]
    for idx, item in enumerate(payload.warnings):
        texts_to_check.append((f"warnings[{idx}]", item))
    for idx, item in enumerate(payload.limitations):
        texts_to_check.append((f"limitations[{idx}]", item))
    for idx, item in enumerate(payload.missing_information):
        texts_to_check.append((f"missing_information[{idx}]", item))

    for field_name, text in texts_to_check:
        if not text:
            continue
        candidates = (text, _normalize_for_safety_scan(text))
        seen_for_field: set[str] = set()
        for candidate in candidates:
            for hit in detect_prohibited_claims(candidate):
                entry = f"{field_name}: {hit}"
                if entry not in seen_for_field:
                    seen_for_field.add(entry)
                    findings.append(entry)
            for label, pattern in _EXTRA_PDF_SAFETY_PATTERNS:
                extra_match = pattern.search(candidate)
                if extra_match:
                    if label == "biological_progression_claim" and _is_negated_educational_clause(
                        candidate, extra_match.start()
                    ):
                        continue
                    entry = f"{field_name}: {label}: '{extra_match.group(0)}'"
                    if entry not in seen_for_field:
                        seen_for_field.add(entry)
                        findings.append(entry)
    return findings


class _NumberedCanvas(Canvas):
    """Two-pass ReportLab canvas rendering consistent headers and 'Page X of Y' footers."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:  # noqa: N802 (ReportLab API)
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        page_count = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(page_count)
            super().showPage()
        super().save()

    def _draw_chrome(self, page_count: int) -> None:
        font_regular, _, _ = _ensure_fonts()
        width, height = A4
        self.saveState()
        self.setStrokeColor(_BORDER_COLOR)
        self.setLineWidth(0.5)
        # Running header (pages 2+)
        if self._pageNumber > 1:
            self.setFont(font_regular, 8)
            self.setFillColor(_MUTED_TEXT)
            self.drawString(18 * mm, height - 11 * mm, "DermaGuard AI - Educational Risk-Awareness Report")
            self.line(18 * mm, height - 13 * mm, width - 18 * mm, height - 13 * mm)
        # Footer on every page
        self.line(18 * mm, 14 * mm, width - 18 * mm, 14 * mm)
        self.setFont(font_regular, 7.5)
        self.setFillColor(_MUTED_TEXT)
        self.drawString(
            18 * mm,
            9.5 * mm,
            "Educational & Risk-Awareness Use Only - NOT a medical diagnosis or clinical device.",
        )
        self.drawRightString(
            width - 18 * mm,
            9.5 * mm,
            f"Page {self._pageNumber} of {page_count}",
        )
        self.restoreState()


def _kv_table(rows: list[tuple[str, str]], *, font_regular: str, font_bold: str, unicode_font: bool) -> Table:
    label_style = ParagraphStyle(
        "DGKVLabel",
        fontName=font_bold,
        fontSize=8.5,
        leading=11,
        textColor=_BRAND_SLATE,
    )
    value_style = ParagraphStyle(
        "DGKVValue",
        fontName=font_regular,
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#0F172A"),
    )
    data = [
        [
            Paragraph(_safe_xml(k, unicode_font=unicode_font), label_style),
            Paragraph(_safe_xml(v, unicode_font=unicode_font), value_style),
        ]
        for k, v in rows
    ]
    tbl = Table(data, colWidths=[58 * mm, 116 * mm], repeatRows=0)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), _LIGHT_BG),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.4, _BORDER_COLOR),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _build_explanation_flowables(
    raw_text: str,
    *,
    body_style: ParagraphStyle,
    subhead_style: ParagraphStyle,
    bullet_style: ParagraphStyle,
    unicode_font: bool,
) -> list[Any]:
    normalized = _normalize_text_for_pdf(raw_text, unicode_font=unicode_font)
    if not normalized:
        return [
            Paragraph(
                "No additional AI-generated explanation was provided for this report.",
                body_style,
            )
        ]

    flowables: list[Any] = []
    for raw_line in normalized.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^(?:---+|\*\*\*+)$", line):
            flowables.append(Spacer(1, 2 * mm))
            flowables.append(HRFlowable(width="100%", thickness=0.4, color=_BORDER_COLOR))
            flowables.append(Spacer(1, 2 * mm))
            continue
        heading_match = re.match(r"^#{1,3}\s+(.+)$", line)
        if heading_match:
            clean = heading_match.group(1).replace("**", "").replace("`", "")
            flowables.append(Paragraph(escape(clean), subhead_style))
            continue
        bullet_match = re.match(r"^(?:[-*+]|\d+\.)\s+(.+)$", line)
        if bullet_match:
            clean = bullet_match.group(1).replace("**", "").replace("`", "")
            flowables.append(Paragraph(f"- {escape(clean)}", bullet_style))
            continue
        clean = line.replace("**", "").replace("`", "")
        flowables.append(Paragraph(escape(clean), body_style))
    return flowables


def generate_pdf_report_bytes(payload: PdfReportRequest) -> bytes:
    """Validate safety and render a structured, multi-section PDF report in memory.

    Raises ``ImageProcessingError(code="REPORT_SAFETY_REJECTED", status_code=422)``
    if prohibited diagnostic, classification, ABCD, uncalibrated physical-size,
    biological-progression, or treatment claims are present.
    """
    safety_violations = validate_report_safety(payload)
    if safety_violations:
        raise ImageProcessingError(
            code="REPORT_SAFETY_REJECTED",
            message=(
                "PDF report generation was blocked because the report content failed "
                "deterministic medical-safety validation."
            ),
            status_code=422,
            details=[{"reason": item} for item in safety_violations[:10]],
        )

    font_regular, font_bold, unicode_font = _ensure_fonts()
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DGTitle",
        parent=styles["Title"],
        fontName=font_bold,
        fontSize=16,
        leading=20,
        textColor=_BRAND_INDIGO,
        alignment=0,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "DGSubtitle",
        fontName=font_regular,
        fontSize=9,
        leading=12,
        textColor=_MUTED_TEXT,
        spaceAfter=8,
    )
    section_style = ParagraphStyle(
        "DGSection",
        fontName=font_bold,
        fontSize=11,
        leading=14,
        textColor=_BRAND_INDIGO,
        spaceBefore=10,
        spaceAfter=4,
    )
    tag_style = ParagraphStyle(
        "DGTag",
        fontName=font_regular,
        fontSize=7.5,
        leading=10,
        textColor=_MUTED_TEXT,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "DGBody",
        fontName=font_regular,
        fontSize=8.8,
        leading=12.5,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=3,
    )
    subhead_style = ParagraphStyle(
        "DGSubhead",
        fontName=font_bold,
        fontSize=9.3,
        leading=12.5,
        textColor=_BRAND_SLATE,
        spaceBefore=4,
        spaceAfter=2,
    )
    bullet_style = ParagraphStyle(
        "DGBullet",
        fontName=font_regular,
        fontSize=8.6,
        leading=12,
        leftIndent=10,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=1.5,
    )

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=19 * mm,
        title=f"DermaGuard AI Report - {payload.lesion_id}",
        author="DermaGuard AI (Educational Risk-Awareness System)",
        subject="Structured Educational Skin Lesion Report (Non-Diagnostic)",
    )

    generated_at = datetime.now(timezone.utc).isoformat()
    disclaimer_text = payload.disclaimer or AGENT_EDUCATIONAL_DISCLAIMER
    story: list[Any] = []

    # Document Header
    story.append(Paragraph("DermaGuard AI - Educational Skin Lesion Report", title_style))
    story.append(
        Paragraph(
            _safe_xml(
                f"Structured Educational Summary (Non-Diagnostic) | Generated: {generated_at}",
                unicode_font=unicode_font,
            ),
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.2, color=_BRAND_INDIGO))
    story.append(Spacer(1, 4 * mm))

    # Section 1: User / Record Reference
    story.append(Paragraph("1. User and Record Reference", section_style))
    story.append(
        _kv_table(
            [
                ("User Reference", payload.user_reference),
                ("Lesion ID", payload.lesion_id),
                ("Lesion Label", payload.lesion_name),
                ("Current Record ID", payload.current_record_id),
                ("Previous Record ID", payload.previous_record_id or "Not provided / single-record report"),
                ("Report Status", payload.completion_status or "record_summary"),
                ("Analysis Timestamp", payload.analysis_timestamp or generated_at),
            ],
            font_regular=font_regular,
            font_bold=font_bold,
            unicode_font=unicode_font,
        )
    )

    # Section 2: Image Upload Date & Integrity
    story.append(Paragraph("2. Image Upload Date and Integrity Metadata", section_style))
    story.append(
        _kv_table(
            [
                ("Current Image Upload Date", payload.image_upload_date),
                ("Previous Image Upload Date", payload.previous_image_upload_date or "Not applicable"),
                ("Original Image SHA-256", payload.image_sha256 or "Not provided"),
                ("Original Image Handling", "Preserved read-only; never overwritten during analysis"),
            ],
            font_regular=font_regular,
            font_bold=font_bold,
            unicode_font=unicode_font,
        )
    )

    # Section 3: Image Quality Assessment (Measured / Observed)
    story.append(Paragraph("3. Image Quality Assessment", section_style))
    story.append(Paragraph("Source: Deterministic image-quality heuristics (measured/observed data).", tag_style))
    iq = payload.image_quality if isinstance(payload.image_quality, dict) else None
    if iq:
        blur = iq.get("blur") if isinstance(iq.get("blur"), dict) else {}
        brightness = iq.get("brightness") if isinstance(iq.get("brightness"), dict) else {}
        illumination = iq.get("illumination") if isinstance(iq.get("illumination"), dict) else {}
        story.append(
            _kv_table(
                [
                    ("Overall Quality Status", str(iq.get("overall_status") or "unavailable")),
                    (
                        "Blur Assessment",
                        f"{blur.get('status', 'N/A')} (Laplacian variance: {_format_num(blur.get('laplacian_variance'))})",
                    ),
                    (
                        "Brightness Assessment",
                        f"{brightness.get('status', 'N/A')} (mean intensity: {_format_num(brightness.get('mean_brightness'))})",
                    ),
                    (
                        "Illumination Assessment",
                        f"{illumination.get('status', 'N/A')} (regional std: {_format_num(illumination.get('region_std'))}, range: {_format_num(illumination.get('region_range'))})",
                    ),
                ],
                font_regular=font_regular,
                font_bold=font_bold,
                unicode_font=unicode_font,
            )
        )
    else:
        story.append(Paragraph("Image quality assessment data is not available for this report.", body_style))

    # Section 4: Extracted Visual Features (Measured / Experimental)
    story.append(Paragraph("4. Extracted Visual Features (Experimental)", section_style))
    story.append(
        Paragraph(
            "Source: Classical OpenCV image-space measurements (uncalibrated pixel units; NOT clinical ABCD scores or diagnoses).",
            tag_style,
        )
    )
    vf = payload.visual_features if isinstance(payload.visual_features, dict) else None
    if vf:
        seg = vf.get("segmentation") if isinstance(vf.get("segmentation"), dict) else {}
        asym = vf.get("asymmetry") if isinstance(vf.get("asymmetry"), dict) else {}
        border = vf.get("border") if isinstance(vf.get("border"), dict) else {}
        area = vf.get("area") if isinstance(vf.get("area"), dict) else {}
        shape = vf.get("shape") if isinstance(vf.get("shape"), dict) else {}
        story.append(
            _kv_table(
                [
                    ("Overall Reliability", str(vf.get("overall_reliability") or "unavailable")),
                    ("Segmentation Status", f"{seg.get('status', 'N/A')} ({seg.get('method', 'N/A')})"),
                    ("Combined Asymmetry Index", _format_num(asym.get("combined_asymmetry_index"), digits=4)),
                    (
                        "Border Geometry",
                        f"Circularity: {_format_num(border.get('circularity'), digits=4)}, Solidity: {_format_num(border.get('solidity'), digits=4)}",
                    ),
                    (
                        "Contour Area (Uncalibrated)",
                        f"{_format_num(area.get('contour_area_px'), digits=1, suffix=' px^2')} (physical scale calibrated: False; mm unavailable)",
                    ),
                    (
                        "Equivalent Diameter (Uncalibrated)",
                        _format_num(shape.get("equivalent_diameter_px"), digits=2, suffix=" px"),
                    ),
                ],
                font_regular=font_regular,
                font_bold=font_bold,
                unicode_font=unicode_font,
            )
        )
    else:
        story.append(
            Paragraph(
                "Experimental visual feature measurements were unavailable or blocked (no values were fabricated).",
                body_style,
            )
        )

    if payload.ml_prediction:
        ml = payload.ml_prediction
        story.append(Paragraph("Research model scores", section_style))
        story.append(Paragraph("Stored prediction for this photograph. Scores do not establish a diagnosis.", body_style))
        rows = [("Model version", ml.version), ("Artifact SHA-256 prefix", ml.artifact_sha256[:16])]
        for name, score in ml.raw.model_dump().items():
            calibrated = f" / calibrated {getattr(ml.calibrated, name):.2%}" if ml.calibrated else ""
            rows.append((name, f"Raw {score:.2%}" + calibrated))
        story.append(_kv_table(rows, font_regular=font_regular, font_bold=font_bold, unicode_font=unicode_font))

    # Section 5: Historical Comparison Findings
    story.append(Paragraph("5. Historical Comparison Findings", section_style))
    story.append(
        Paragraph(
            "Source: User-confirmed photographic comparison (image-space differences only; NOT biological progression).",
            tag_style,
        )
    )
    hc = payload.historical_comparison if isinstance(payload.historical_comparison, dict) else None
    if hc:
        details = hc.get("longitudinal_details") if isinstance(hc.get("longitudinal_details"), dict) else hc
        alignment = details.get("alignment") if isinstance(details.get("alignment"), dict) else {}
        diffs = details.get("detected_differences") if isinstance(details.get("detected_differences"), dict) else {}
        color_diff = diffs.get("color") if isinstance(diffs.get("color"), dict) else {}
        story.append(
            _kv_table(
                [
                    ("Comparison Status", str(hc.get("status") or "unavailable")),
                    ("Reliability Classification", str(hc.get("reliability") or details.get("reliability") or "unavailable")),
                    ("Comparison ID", str(hc.get("comparison_id") or details.get("comparison_id") or "Not recorded")),
                    (
                        "Alignment Summary",
                        f"Status: {alignment.get('status', 'N/A')}, Inliers: {alignment.get('inlier_matches', 'N/A')}",
                    ),
                    (
                        "Photographic Color Diff (Delta E)",
                        f"Mean: {_format_num(color_diff.get('mean_delta_e'))}, 95th pct: {_format_num(color_diff.get('p95_delta_e'))}",
                    ),
                    ("Summary Note", str(hc.get("message") or "Photographic differences do not confirm biological change.")),
                ],
                font_regular=font_regular,
                font_bold=font_bold,
                unicode_font=unicode_font,
            )
        )
    else:
        story.append(
            Paragraph(
                "No historical comparison findings are available for this record.",
                body_style,
            )
        )

    # Section 6: Agent-Generated Educational Explanation (Clearly Distinguished)
    story.append(Paragraph("6. AI-Generated Educational Explanation", section_style))
    story.append(
        Paragraph(
            "Source: Educational narrative based solely on verified tool outputs above. Clearly distinct from measured image values.",
            tag_style,
        )
    )
    story.extend(
        _build_explanation_flowables(
            payload.educational_explanation,
            body_style=body_style,
            subhead_style=subhead_style,
            bullet_style=bullet_style,
            unicode_font=unicode_font,
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        Paragraph(
            f"<b>Recommended Next Step:</b> {_safe_xml(payload.recommended_next_step, unicode_font=unicode_font)}",
            body_style,
        )
    )

    # Section 7: Limitations, Warnings & Missing Information
    story.append(Paragraph("7. Limitations, Warnings, and Missing Information", section_style))
    if payload.warnings:
        warn_items = [
            Paragraph(f"- {_safe_xml(w, unicode_font=unicode_font)}", bullet_style)
            for w in payload.warnings
        ]
        warn_box = Table([[warn_items]], colWidths=[174 * mm])
        warn_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), _WARN_BG),
                    ("BOX", (0, 0), (-1, -1), 0.7, _WARN_BORDER),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(Paragraph("Warnings:", subhead_style))
        story.append(warn_box)
        story.append(Spacer(1, 2 * mm))

    merged_limitations = list(dict.fromkeys([*payload.limitations, *_DEFAULT_LIMITATIONS]))
    story.append(Paragraph("Key Limitations:", subhead_style))
    for lim in merged_limitations:
        story.append(Paragraph(f"- {_safe_xml(lim, unicode_font=unicode_font)}", bullet_style))

    if payload.missing_information:
        story.append(Paragraph("Missing or Unavailable Information:", subhead_style))
        for item in payload.missing_information:
            story.append(Paragraph(f"- {_safe_xml(item, unicode_font=unicode_font)}", bullet_style))

    # Section 8: Professional Medical Evaluation Disclaimer
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("8. Professional Medical Evaluation Disclaimer", section_style))
    disc_box = Table(
        [[Paragraph(_safe_xml(disclaimer_text, unicode_font=unicode_font), body_style)]],
        colWidths=[174 * mm],
    )
    disc_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _DISCLAIMER_BG),
                ("BOX", (0, 0), (-1, -1), 0.9, _DISCLAIMER_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(disc_box)

    try:
        doc.build(story, canvasmaker=_NumberedCanvas)
        return buffer.getvalue()
    except ImageProcessingError:
        raise
    except Exception as exc:
        raise ImageProcessingError(
            code="PDF_GENERATION_FAILED",
            message="Failed to render the educational PDF report.",
            status_code=500,
        ) from exc
    finally:
        buffer.close()
