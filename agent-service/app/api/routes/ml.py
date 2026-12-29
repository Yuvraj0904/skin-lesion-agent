"""Internal research model endpoints. No agent or generative fallback."""
import logging
import hashlib

from fastapi import APIRouter, Depends, File, Request, UploadFile
from pydantic import BaseModel
from app.schemas.ml import Prediction, Version, Digest, Scores
from app.workflows.ml_explanation import explain

from app.api.dependencies import require_internal_service_auth, validate_no_query_params
from app.schemas.common import ApiSuccessResponse, ErrorResponse
from app.services.image_processing_service import _validation_limits_from_settings, read_upload_bounded
from app.tools.image_exceptions import ImageProcessingError
from app.tools.image_validation import validate_and_decode_image

router = APIRouter(prefix="/api/v1/ml", tags=["ml"],
                   dependencies=[Depends(require_internal_service_auth), Depends(validate_no_query_params)],
                   responses={503: {"model": ErrorResponse}})


class Status(BaseModel):
    available: bool
    version: Version | None
    artifact_sha256: Digest | None


def load_predictor(settings):
    if settings.ml_artifact_dir and settings.ml_metadata_sha256:
        try:
            from ml.runtime import Predictor
            return Predictor(settings.ml_artifact_dir, settings.ml_metadata_sha256)
        except Exception as exc:
            logging.getLogger("agent_service").warning("ML unavailable (%s)", type(exc).__name__)
    return None


@router.get("/status")
def status(request: Request) -> ApiSuccessResponse[Status]:
    model = request.app.state.predictor
    return ApiSuccessResponse(message="Model status", data=Status(
        available=model is not None, version=model.version if model is not None else None,
        artifact_sha256=model.digest if model is not None else None))


@router.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)) -> ApiSuccessResponse[Prediction]:
    state = request.app.state
    settings = state.settings
    raw = await read_upload_bounded(file, settings.max_upload_bytes)

    def run():
        validate_and_decode_image(raw, limits=_validation_limits_from_settings(settings),
                                  filename=file.filename, content_type=file.content_type)
        if state.predictor is None:
            raise ImageProcessingError(code="MODEL_UNAVAILABLE", status_code=503,
                                       message="No approved model is available.")
        try:
            model = state.predictor
            result = model.predict(raw)
            if result["version"] != model.version or "explanation" in result:
                raise ValueError("Inconsistent prediction")
            return Prediction(**result, image_sha256=hashlib.sha256(raw).hexdigest(),
                              artifact_sha256=model.digest)
        except Exception:
            raise ImageProcessingError(code="INFERENCE_FAILED", status_code=503,
                                       message="Model inference failed.") from None

    prediction = await state.image_executor.run(run)
    verified = Scores.model_validate(prediction.model_dump(include=set(Scores.model_fields)))
    prediction.explanation = await explain(verified, settings)
    return ApiSuccessResponse(message="Research output only. Not a diagnosis.", data=prediction)
