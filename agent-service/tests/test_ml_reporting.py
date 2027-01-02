import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.schemas.ml import Scores
from app.schemas.report import PdfReportRequest
from app.services.pdf_report_service import generate_pdf_report_bytes
from app.workflows import ml_explanation
from tests.test_agent_orchestration import _make_settings
from tests.test_pdf_report import _sample_payload, _extract_pdf_text


def scores():
    return Scores(version="fixture-v1", artifact_sha256="b"*64, image_sha256="a"*64,
                  raw=dict(ACK=.5, BCC=.2, MEL=.1, NEV=.1, SCC=.05, SEK=.05), calibrated=None)


def test_grounded_graph(monkeypatch):
    prompts = []

    class Fake:
        text = "compare ACK BCC"

        async def ainvoke(self, prompt):
            prompts.append(prompt)
            return SimpleNamespace(text=self.text)

    monkeypatch.setattr(ml_explanation, "create_gemini_chat_model", lambda _: Fake())
    assert asyncio.run(ml_explanation.explain(scores(), _make_settings())) is None
    assert not prompts
    settings = _make_settings(ML_GEMINI_EXPLANATIONS="true")
    result = asyncio.run(ml_explanation.explain(scores(), settings))
    assert result and "ACK (50.00%)" in result and "BCC (20.00%)" in result
    assert prompts[0].endswith(json.dumps(scores().raw.model_dump()))
    assert "fixture-v1" not in prompts[0]
    for reply in ("lead MEL", "lead ACK extra unverified text", "compare ACK SEK"):
        Fake.text = reply
        assert asyncio.run(ml_explanation.explain(scores(), settings)) is None

    snapshot = scores().model_dump()
    snapshot["calibrated"] = dict(snapshot["raw"], ACK=.2, BCC=.5)
    verified = Scores(**snapshot)
    for Fake.text in ("lead BCC 99%", "lead ACK", "compare BCC ACK\nMEL: 100%"):
        assert asyncio.run(ml_explanation.explain(verified, settings)) is None
        assert verified.model_dump() == snapshot
    Fake.text = "lead BCC"
    assert "calibrated model score is BCC (50.00%)" in asyncio.run(
        ml_explanation.explain(verified, settings))
    assert verified.model_dump() == snapshot
    tied = Scores(**dict(snapshot, calibrated=dict(snapshot["raw"], ACK=.35, BCC=.35)))
    Fake.text = "lead ACK"
    assert asyncio.run(ml_explanation.explain(tied, settings)) is None


def test_verified_score_tool_excludes_identity():
    result = scores()
    output = ml_explanation.verified_model_scores.invoke({"result": result})
    assert output == {"basis": "raw", "values": result.raw.model_dump()}
    with pytest.raises(ValidationError):
        ml_explanation.verified_model_scores.invoke({"result": {**result.model_dump(), "raw": {"ACK": 1}}})


def test_pdf_verified_only():
    result = scores().model_dump()
    report = PdfReportRequest(**_sample_payload(ml_prediction=result))
    text = _extract_pdf_text(generate_pdf_report_bytes(report))
    assert "fixture-v1" not in text and "50.0%" in text and "Melanoma" in text
    assert "Raw, uncalibrated" in text
    with pytest.raises(ValidationError):
        PdfReportRequest(**_sample_payload(ml_prediction=result, image_sha256="c"*64))
    with pytest.raises(ValidationError):
        PdfReportRequest(**_sample_payload(ml_prediction={**result, "raw": {"MEL": 1}}))


def test_pdf_rejects_prose_scores_even_with_verified_data():
    from app.services.pdf_report_service import validate_report_safety

    for text in ("MEL 99%", "Model score is 0.94"):
        payload = PdfReportRequest(**_sample_payload(
            ml_prediction=scores().model_dump(), educational_explanation=text))
        assert any("unsupported_model_score" in hit for hit in validate_report_safety(payload))
