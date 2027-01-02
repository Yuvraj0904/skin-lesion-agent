"""In-memory structured PDF report generator using ReportLab (Phase 6).

Enforces deterministic medical safety validation BEFORE rendering any PDF bytes.
Never writes permanent public report files; renders exclusively into BytesIO.
"""

from __future__ import annotations

import io
import math
import os
import re
from datetime import datetime, timezone

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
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
        ("patient_name", payload.patient_name or ""),
        ("notes", payload.notes),
        ("previous_notes", payload.previous_notes),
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


CATEGORIES = {
    "ACK": "Actinic keratosis", "BCC": "Basal cell carcinoma",
    "MEL": "Melanoma", "NEV": "Melanocytic nevus",
    "SCC": "Squamous cell carcinoma", "SEK": "Seborrheic keratosis",
}


def _photo(encoded, digest):
    import base64
    import hashlib
    from PIL import Image, ImageOps
    if not encoded:
        return None
    try:
        data = base64.b64decode(encoded, validate=True)
        if len(data) > 10 * 1024**2 or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError
            result = ImageOps.exif_transpose(image).convert("RGB")
            result.thumbnail((1100, 1100), Image.Resampling.LANCZOS)
            return result
    except (ValueError, OSError, Image.DecompressionBombError):
        raise ImageProcessingError(code="INVALID_REPORT_IMAGE", status_code=422,
                                   message="Unable to verify the photograph.") from None


def _attention(photo, encoded):
    import base64
    from PIL import Image
    if photo is None or not encoded:
        return None
    try:
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as layer:
            if layer.format != "PNG" or layer.mode != "RGBA" or max(layer.size) > 224:
                raise ValueError
            scale = 224 / max(photo.size)
            expected = tuple(max(1, round(n * scale)) for n in photo.size)
            if any(abs(a-b)>1 for a,b in zip(expected,layer.size)):
                raise ValueError
            layer = layer.resize(photo.size, Image.Resampling.BILINEAR)
            layer.putalpha(layer.getchannel("A").point(lambda a: round(a * .6)))
            return Image.alpha_composite(photo.convert("RGBA"), layer).convert("RGB")
    except (ValueError, OSError, Image.DecompressionBombError):
        raise ImageProcessingError(code="INVALID_REPORT_IMAGE", status_code=422,
                                   message="Could not verify the attention map.") from None


def generate_pdf_report_bytes(payload: PdfReportRequest) -> bytes:
    """Render only verified record facts, with a fixed page budget."""
    import hashlib
    from reportlab.lib.utils import ImageReader
    if validate_report_safety(payload):
        raise ImageProcessingError(code="REPORT_SAFETY_REJECTED", status_code=422,
                                   message="The report did not pass the medical safety check.")
    original = _photo(payload.photo_base64, payload.image_sha256)
    previous = _photo(payload.previous_photo_base64, payload.previous_image_sha256)
    comparison = payload.historical_comparison or {}
    paired = bool(payload.previous_record_id and comparison.get("status") == "available")
    prediction = None if payload.abstained else payload.ml_prediction
    values = prediction.raw.model_dump() if prediction else {}
    unique = values and list(values.values()).count(max(values.values())) == 1
    overlay = _attention(original, payload.attention_base64) if unique else None
    ref = hashlib.sha256((payload.user_reference + "|" + payload.current_record_id).encode()).hexdigest()[:8].upper()
    regular, bold, _ = _ensure_fonts()
    output = io.BytesIO()
    canvas = Canvas(output, pagesize=A4, pageCompression=1)
    canvas.setTitle("DermaGuard AI - Skin Assessment Report")
    width, height = A4
    forest, muted, ink, line, warm = "#193C34", "#52796F", "#242823", "#E2E5DB", "#F5F3EA"
    margin = 39
    end = width - margin
    span = end - margin

    def label(x, y, text, size=10, color=ink, font=regular, right=False):
        canvas.setFillColor(colors.HexColor(color))
        canvas.setFont(font, size)
        (canvas.drawRightString if right else canvas.drawString)(x, height-y, str(text))

    def rule(y):
        canvas.setStrokeColor(colors.HexColor(line))
        canvas.line(margin, height-y, end, height-y)

    def block(x, y, text, maximum, size=10, lines=3, leading=14, *, suffix="..."):
        words = str(text).split()
        text = " ".join(words)
        for i in range(lines):
            if not text:
                break
            limit = min(len(text), 180)
            while limit and pdfmetrics.stringWidth(text[:limit],regular,size)>maximum:
                limit -= 1
            if limit < len(text) and " " in text[:limit]:
                limit = text[:limit].rfind(" ")
            if not limit:
                break
            part = text[:limit]
            text = text[limit:].lstrip()
            if i == lines-1 and text:
                while part and pdfmetrics.stringWidth(part + suffix, regular, size) > maximum:
                    part = part[:-1]
                part = part.rstrip() + suffix
            label(x,y+i*leading,part,size)

    def date(value):
        try:
            return datetime.fromisoformat(value.replace("Z","+00:00")).strftime("%d %b %Y")
        except (ValueError, AttributeError):
            return "Date unavailable"

    def header(page, title):
        canvas.setFillColor(colors.HexColor(forest))
        canvas.rect(0, height-85, width, 85, fill=1, stroke=0)
        label(margin,31,"DermaGuard AI",13,"#FFFFFF",bold)
        label(end,31,"Reference  DG-"+ref,10,"#FFFFFF",regular,True)
        label(margin,64,title,23,"#FFFFFF","Times-Roman")
        label(end,64,date(payload.image_upload_date),10,"#FFFFFF",regular,True)
        rule(778)
        label(margin,797,"AI-assisted assessment. Not a confirmed medical diagnosis.",9,forest,bold)
        label(margin,816,"Generated "+datetime.now(timezone.utc).strftime("%d %b %Y"),9,muted)
        label(end,816,f"Page {page} of {2 if paired else 1}",9,muted,regular,True)

    def picture(x, y, image, caption, box_width, box_height):
        canvas.setFillColor(colors.HexColor(warm))
        canvas.rect(x,height-y-box_height,box_width,box_height,stroke=0,fill=1)
        if image:
            factor = min(box_width/image.width,box_height/image.height)
            w,h = image.width*factor,image.height*factor
            canvas.drawImage(ImageReader(image),x+(box_width-w)/2,height-y-(box_height+h)/2,w,h)
        else:
            label(x+15,y+box_height/2,"Photograph unavailable",10,muted)
        label(x,y+box_height+16,caption,10,forest,bold)

    header(1,"Skin Assessment Report")
    label(margin,111,"Follow-up assessment" if paired else "Individual assessment",11,forest,bold)
    label(end,111,"Photo quality  "+str((payload.image_quality or {}).get("overall_status","unavailable")).capitalize(),10,muted,regular,True)
    block(margin,132,payload.lesion_name,span,11,1)
    if payload.patient_name:
        block(margin,150,"Patient  "+payload.patient_name,span,10,1)
    note_suffix = "...  Full note available in your journal."
    if payload.notes:
        block(margin,168 if payload.patient_name else 151,"Your note  "+payload.notes,span,9.5,3 if payload.patient_name else 4,13, suffix=note_suffix)
    box = (span-18)/2
    photo_height = 164 if prediction else 300
    offset = photo_height - 164
    picture(margin,211,original,"Original photograph",box if overlay else span,photo_height)
    if overlay:
        picture(margin+box+18,211,overlay,"Model attention map",box,164)
    label(margin,422+offset,"Assessment findings",14,forest,bold)
    quality = (payload.image_quality or {}).get("overall_status")
    summary = {"poor":"Lighting or focus limited the review. Consider a clearer photograph.",
               "fair":"The photograph has some quality limitations.",
               "acceptable":"The photograph passed the recorded quality checks."}.get(quality,"Photo quality information is unavailable.")
    block(margin,442+offset,summary,span,10,2)
    rule(465+offset)
    if prediction:
        label(margin,489,"AI model findings",14,forest,bold)
        label(end,489,"Raw, uncalibrated scores",10,muted,bold,True)
        for i,(code,value) in enumerate(sorted(values.items(),key=lambda item:-item[1])):
            y = 511+i*22
            label(margin,y,CATEGORIES[code],10)
            label(end,y,f"{value:.1%}",10,forest,bold,True)
            rule(y+6)
        block(margin,650,"The model covers only six categories and cannot reliably recognize other conditions. These scores do not measure your chance of disease.",span,10,3)
    else:
        label(margin,491+offset,"Model findings",14,forest,bold)
        block(margin,515+offset,"The model could not assess this photograph." if payload.abstained else "No model result is available for this photograph.",span)
    label(margin,703,"Next steps",14,forest,bold)
    block(margin,724,"Keep a dated photograph for comparison. If the spot changes or concerns you, speak with a qualified healthcare professional.",span,10,3)
    canvas.showPage()
    if paired:
        header(2,"Follow-up comparison")
        picture(margin,112,previous,"Previous  "+date(payload.previous_image_upload_date),box,218)
        picture(margin+box+18,112,original,"Current  "+date(payload.image_upload_date),box,218)
        label(margin,389,"What the photographs show",14,forest,bold)
        reliability = comparison.get("reliability")
        finding = {"unreliable":"The photographs could not be aligned reliably. A dependable comparison was not possible.",
                   "limited":"The photographs could be compared only to a limited extent.",
                   "reliable":"The photographs were aligned for comparison."}.get(reliability,"Comparison quality is unavailable.")
        block(margin,415,finding,span,11,3,16)
        diff = comparison.get("detected_differences") or {}
        color = diff.get("color_difference") or diff.get("color") or {}
        if reliability in ("limited","reliable") and isinstance(color,dict):
            brightness = color.get("global_luminance_delta_l")
            if isinstance(brightness,(float,int)) and math.isfinite(brightness):
                label(margin,474,f"Measured image brightness difference  {brightness:+.1f} units",10)
        block(margin,507 if reliability != "unreliable" else 469,"Light, distance and camera angle can change the appearance of a spot. Photographic differences do not confirm biological change.",span,11,3,16)
        if payload.previous_notes:
            label(margin,580,"Previous note",13,forest,bold)
            block(margin,603,payload.previous_notes,span,10,5, suffix=note_suffix)
        label(margin,703,"Next steps",14,forest,bold)
        block(margin,724,"Use similar lighting and distance for future photos. Discuss any concerns with a healthcare professional.",span)
        canvas.showPage()
    canvas.save()
    return output.getvalue()
