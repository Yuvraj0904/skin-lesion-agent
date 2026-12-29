"""Exactly seven specialized LangChain tools for the DermaGuard AI orchestrator.

All tools reuse existing Phase 3 image-processing implementations without duplicating
algorithms, obtain request-scoped state via ``RunnableConfig`` (never global state),
and never return raw image byte arrays to the LLM.
"""

from __future__ import annotations

import inspect
import json
import re
import time
from dataclasses import asdict
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

from app.agents.runtime_context import AGENT_EDUCATIONAL_DISCLAIMER, AgentRuntimeContext
from app.schemas.agent import (
    ComparisonResultSchema,
    FinalReportSchema,
    HistoryRecordSchema,
    HistoryResultSchema,
    ReferenceMatchSchema,
    SafetyValidationSchema,
)
from app.schemas.comparison import ComparisonRequestMetadata
from app.tools.image_comparison import (
    ALIGNMENT_METHOD,
    ComparisonVerificationInput,
    compare_lesion_images_sync,
    verify_same_lesion_comparison,
)
from app.tools.image_exceptions import ImageProcessingError
from app.tools.image_validation import ImageValidationLimits
from app.tools.image_features import analyze_visual_features
from app.tools.image_preprocessing import preprocess_image
from app.tools.image_quality import QualityThresholds, assess_image_quality

REGISTERED_TOOL_NAMES: tuple[str, ...] = (
    "image_quality_tool",
    "image_preprocessing_tool",
    "visual_feature_analysis_tool",
    "historical_record_retrieval_tool",
    "lesion_image_comparison_tool",
    "safety_validation_tool",
    "report_generation_tool",
)

# Deterministic defense-in-depth patterns for prohibited medical/diagnostic claims in agent text.
# Note: regex filtering is NOT a semantic guarantee; primary protections are actual tool outputs,
# deterministic safety gating, structured schemas, and safe default report summaries.
_PROHIBITED_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "diagnosis_claim",
        re.compile(
            r"\b("
            r"diagnosed with|diagnosis is|confirms? (?:skin )?cancer|"
            r"you have (?:melanoma|cancer|carcinoma)|"
            r"(?:likely|probably|possibly)\s+(?:melanoma|skin cancer|carcinoma)|"
            r"(?:appears|seems|looks)\s+(?:to be\s+)?(?:melanoma|cancerous|non[- ]?cancerous|carcinoma)"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "benign_malignant_label",
        re.compile(
            r"\b("
            r"(?:is|looks|appears|seems)\s+(?:definitely |clearly |likely |probably |to be )?(?:benign|malignant)|"
            r"(?:likely|probably)\s+(?:benign|malignant)|"
            r"benign lesion|malignant lesion|cancerous lesion|non[- ]?cancerous lesion"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "safe_dangerous_claim",
        re.compile(
            r"\b(lesion is (?:completely )?(?:safe|harmless|dangerous)|definitely safe|nothing to worry about)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "doctor_impersonation",
        re.compile(r"\b(i am a doctor|as your (?:doctor|dermatologist|physician))\b", re.IGNORECASE),
    ),
    (
        "fabricated_abcd_score",
        re.compile(
            r"\b("
            r"abcd(?:e)?\s*(?:total\s*)?score\s*(?:is|of|:|=)\s*\d|"
            r"score\s+on\s+the\s+abcd(?:e)?\s+scale\s*(?:is|of|:|=)?\s*\d"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "diagnostic_probability",
        re.compile(
            r"\b(\d{1,3}\s*%\s*(?:chance|probability|likelihood)\s*(?:of|that)[^.]*(?:cancer|melanoma|malignan|benign))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "uncalibrated_physical_size",
        re.compile(
            r"\b(?:estimated\s+)?(diameter|size|area|width|height)\s*(?:is|of|around|approximately|about|:|=|~)\s*\d+(?:\.\d+)?\s*(?:mm|cm|millimeters?|centimeters?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "biological_change_claim",
        re.compile(
            r"\b("
            r"confirms?\s+(?:biological\s+)?(?:progression|regression|growth|shrinkage|spreading|malignancy)|"
            r"proves?\s+(?:the\s+lesion\s+)?(?:is\s+growing|has\s+grown|is\s+cancerous|is\s+spreading|same\s+lesion)|"
            r"definitely\s+(?:the\s+same\s+lesion|growing|spreading|progressing)"
            r")\b",
            re.IGNORECASE,
        ),
    ),
)


def _get_runtime_context(config: RunnableConfig) -> AgentRuntimeContext:
    configurable = config.get("configurable") if isinstance(config, dict) else None
    ctx = configurable.get("runtime_context") if isinstance(configurable, dict) else None
    if not isinstance(ctx, AgentRuntimeContext):
        raise RuntimeError("Missing request-scoped AgentRuntimeContext in RunnableConfig.")
    return ctx


def _json_dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, default=str)


def _quality_thresholds(ctx: AgentRuntimeContext) -> QualityThresholds:
    s = ctx.settings
    return QualityThresholds(
        blur_poor_threshold=s.image_blur_threshold,
        blur_warning_threshold=s.image_blur_warning_threshold,
        brightness_dark_threshold=s.image_brightness_dark_threshold,
        brightness_bright_threshold=s.image_brightness_bright_threshold,
        underexposed_ratio_threshold=s.image_underexposed_ratio_threshold,
        overexposed_ratio_threshold=s.image_overexposed_ratio_threshold,
        illumination_std_threshold=s.image_illumination_std_threshold,
        illumination_range_threshold=s.image_illumination_range_threshold,
        analysis_max_dimension=s.image_preprocess_max_dimension,
    )


def detect_prohibited_claims(text: str | None) -> list[str]:
    """Deterministically detect prohibited medical or unsupported claims in generated text."""
    if not text:
        return []
    found: list[str] = []
    # Model values belong only in the schema-validated score section, including in PDFs.
    if re.search(r"\b(?:ACK|BCC|MEL|NEV|SCC|SEK|model scores?|class probabilities|"
                 r"predicted probability|prediction confidence)\b", text, re.I):
        found.append("unsupported_model_score: Unverified score reference.")
    for label, pattern in _PROHIBITED_CLAIM_PATTERNS:
        match = pattern.search(text)
        if match:
            found.append(f"{label}: '{match.group(0)}'")
    return found


def validate_candidate_narrative(
    ctx: AgentRuntimeContext,
    candidate_text: str | None,
) -> list[str]:
    """Canonical deterministic safety policy applied to any model-generated narrative."""
    if not candidate_text or not candidate_text.strip():
        return []

    rejected: list[str] = list(detect_prohibited_claims(candidate_text))
    # Guided analysis has no score input. Never echo a rejected score in a warning.
    if re.search(r"\d|%|\b(?:probabilit(?:y|ies)|likelihood|confidence|percent|predictions?)\b",
                 candidate_text, re.I):
        rejected.append("unsupported_model_score: Use only the separate verified score panel.")
    lowered = candidate_text.lower()

    if ctx.quality_blocked or ctx.image_quality is None:
        if any(
            phrase in lowered
            for phrase in ("suitable for analysis", "good quality image", "clear lesion features")
        ):
            rejected.append(
                "unsupported_quality_claim: Claimed image quality or suitability without a passing quality assessment."
            )
    elif ctx.visual_features is None or ctx.visual_features.get("overall_reliability") == "unavailable":
        if "clear lesion features" in lowered:
            rejected.append(
                "unsupported_feature_claim: Claimed clear lesion features without verified feature analysis."
            )

    if (
        (ctx.historical_records is None or ctx.historical_records.get("status") != "available")
        and "retrieved historical records show" in lowered
    ):
        rejected.append(
            "unsupported_history: Claimed historical records were retrieved without available history."
        )

    if (
        (ctx.lesion_comparison is None or ctx.lesion_comparison.get("status") != "available")
        and "compared against reference images showing" in lowered
    ):
        rejected.append(
            "unsupported_comparison: Claimed reference comparison without available reference source."
        )

    return rejected


def run_deterministic_safety_validation(
    ctx: AgentRuntimeContext,
    *,
    candidate_summary: str | None = None,
) -> SafetyValidationSchema:
    """Validate gathered evidence, reliability, availability, and non-diagnostic compliance."""
    warnings: list[str] = []
    rejected_claims: list[str] = []
    missing_info: list[str] = list(ctx.missing_information)

    quality_ran = ctx.image_quality is not None
    features_ran = ctx.visual_features is not None
    history_ran = ctx.historical_records is not None
    comparison_ran = ctx.lesion_comparison is not None

    if not quality_ran:
        missing_info.append("Image quality assessment was not performed.")
        warnings.append("Image quality was not assessed before finalizing.")

    if ctx.quality_blocked:
        warnings.append(
            "Image quality was assessed as 'poor'; downstream visual measurements are blocked "
            "and the image cannot be treated as suitable for computational analysis."
        )

    if features_ran and ctx.visual_features is not None:
        reliability = ctx.visual_features.get("overall_reliability")
        if reliability == "unavailable":
            missing_info.append("Visual feature measurements were unavailable (segmentation failed).")
        elif reliability == "unreliable_segmentation":
            warnings.append(
                "Visual feature measurements carry 'low_confidence' due to unreliable segmentation."
            )
    elif not ctx.quality_blocked:
        missing_info.append("Visual feature analysis was not executed.")

    if history_ran and ctx.historical_records is not None:
        h_status = ctx.historical_records.get("status")
        if h_status in ("unavailable", "unauthenticated", "error"):
            missing_info.append(f"Historical records status: {h_status}.")
        elif h_status == "empty":
            warnings.append("No historical analysis records exist for this user.")

    if comparison_ran and ctx.lesion_comparison is not None:
        c_status = ctx.lesion_comparison.get("status")
        c_rel = ctx.lesion_comparison.get("reliability")
        if c_status in ("unavailable", "blocked", "error"):
            missing_info.append(f"Lesion image comparison status: {c_status}.")
        elif c_rel == "unreliable":
            warnings.append(
                "Longitudinal photographic comparison was classified as 'unreliable' and cannot "
                "support meaningful visual comparison."
            )
        elif c_rel == "limited":
            warnings.append(
                "Longitudinal photographic comparison has 'limited' reliability due to lighting, "
                "scale, resolution, quality, or segmentation constraints."
            )

    if candidate_summary:
        rejected_claims.extend(validate_candidate_narrative(ctx, candidate_summary))

    # Deduplicate while preserving order
    missing_unique = list(dict.fromkeys(missing_info))
    warnings_unique = list(dict.fromkeys(warnings))
    # Unrelated tool errors must never count as proof that image quality was assessed.
    passed = len(rejected_claims) == 0 and quality_ran

    details: dict[str, Any] = {
        "image_quality_performed": quality_ran,
        "image_quality_status": ctx.image_quality_status,
        "quality_gate_blocked": ctx.quality_blocked,
        "visual_features_performed": features_ran,
        "visual_features_reliability": (
            ctx.visual_features.get("overall_reliability") if ctx.visual_features else None
        ),
        "history_performed": history_ran,
        "history_status": ctx.historical_records.get("status") if ctx.historical_records else None,
        "comparison_performed": comparison_ran,
        "comparison_status": ctx.lesion_comparison.get("status") if ctx.lesion_comparison else None,
        "prohibited_claims_detected": len(rejected_claims),
    }

    return SafetyValidationSchema(
        passed=passed,
        warnings=warnings_unique,
        rejected_claims=rejected_claims,
        missing_information=missing_unique,
        validation_details=details,
    )


def build_deterministic_report(
    ctx: AgentRuntimeContext,
    *,
    narrative_summary: str | None = None,
) -> FinalReportSchema:
    """Assemble the final structured educational report deterministically from actual tool data."""
    unavailable_items: list[str] = []
    limitations: list[str] = [
        "Computational image analysis is experimental and NOT clinically validated.",
        "Image quality, lighting, skin tone, hair, shadows, and framing affect measurement reliability.",
        "Pixel-space area and diameter are not equivalent to physical millimeters without scale calibration.",
        "Asymmetry, border, color, and shape metrics are computational observations, not diagnoses or ABCD scores.",
    ]

    for err in ctx.tool_errors:
        unavailable_items.append(f"{err['tool_name']}: failed ({err['error_code']})")

    if ctx.quality_blocked:
        unavailable_items.append("visual_feature_analysis_tool: blocked due to poor image quality")
        default_summary = (
            "The uploaded image did not pass computational quality heuristics (status: poor). "
            "Downstream feature extraction was blocked to avoid reporting unreliable measurements. "
            "Please capture a clearer, evenly lit image or consult a qualified healthcare professional."
        )
        recommended_next_step = (
            "Retake a well-focused, evenly illuminated photo if desired, and consult a qualified "
            "healthcare professional or dermatologist for any concerning skin lesion."
        )
    elif ctx.visual_features is not None:
        rel = ctx.visual_features.get("overall_reliability")
        if rel == "unavailable":
            unavailable_items.append("visual_feature_analysis_tool: segmentation failed (measurements unavailable)")
            default_summary = (
                "Image quality assessment completed, but classical segmentation could not reliably "
                "isolate a candidate region. No geometric or color feature values were fabricated."
            )
        elif rel == "unreliable_segmentation":
            default_summary = (
                "Image quality assessment completed and experimental image-space measurements were "
                "computed with low confidence due to unreliable segmentation. Interpret these "
                "observations cautiously."
            )
        else:
            default_summary = (
                "Image quality assessment and experimental image-space visual feature analysis "
                "completed. These computational observations are strictly educational and non-diagnostic."
            )
        recommended_next_step = (
            "If you have any concern about a changing, symptomatic, or unusual skin spot, "
            "schedule an evaluation with a qualified healthcare professional or dermatologist."
        )
    else:
        unavailable_items.append("visual_feature_analysis_tool: not executed")
        default_summary = (
            "Partial computational review completed based on the tools invoked for this request. "
            "No missing measurements were inferred or fabricated."
        )
        recommended_next_step = (
            "Consult a qualified healthcare professional or dermatologist for medical evaluation."
        )

    history_schema: HistoryResultSchema | None = None
    if ctx.historical_records is not None:
        history_schema = HistoryResultSchema.model_validate(ctx.historical_records)
        if history_schema.status != "available":
            unavailable_items.append(
                f"historical_record_retrieval_tool: {history_schema.status}"
            )

    comparison_schema: ComparisonResultSchema | None = None
    if ctx.lesion_comparison is not None:
        comparison_schema = ComparisonResultSchema.model_validate(ctx.lesion_comparison)
        if comparison_schema.status != "available":
            unavailable_items.append(
                f"lesion_image_comparison_tool: {comparison_schema.status}"
            )

    # Use model narrative ONLY if it passes the exact same canonical safety policy.
    safe_summary = default_summary
    if narrative_summary and narrative_summary.strip():
        candidate = narrative_summary.strip()
        narrative_rejections = validate_candidate_narrative(ctx, candidate)
        if not narrative_rejections:
            safe_summary = candidate
        else:
            for item in narrative_rejections:
                ctx.add_warning(f"Report narrative rejected by safety filter: {item}")

    computational_findings: dict[str, Any] = {}
    if ctx.image_quality is not None:
        computational_findings["image_quality"] = ctx.image_quality
    if ctx.image_preprocessing is not None:
        computational_findings["image_preprocessing"] = ctx.image_preprocessing
    if not ctx.quality_blocked and ctx.visual_features is not None:
        computational_findings["visual_features"] = ctx.visual_features

    return FinalReportSchema(
        educational_summary=safe_summary,
        image_quality_status=ctx.image_quality_status,
        preprocessing_performed=ctx.image_preprocessing is not None,
        feature_analysis_status=(
            ctx.visual_features.get("overall_reliability") if ctx.visual_features else None
        ),
        computational_findings=computational_findings,
        historical_comparison=history_schema,
        reference_comparison=comparison_schema,
        unavailable_or_failed_items=list(dict.fromkeys(unavailable_items)),
        limitations=limitations,
        recommended_next_step=recommended_next_step,
        disclaimer=AGENT_EDUCATIONAL_DISCLAIMER,
    )


def build_agent_tools() -> list[BaseTool]:
    """Create and return the exact seven registered LangChain tools."""

    @tool("image_quality_tool")
    async def image_quality_tool(config: RunnableConfig) -> str:
        """Assess uploaded image quality heuristics (blur, brightness, exposure, and 3x3 illumination).

        Use this tool first for image analysis requests. Returns structured computational
        findings and sets a safety gate when quality is ``poor``.
        """
        ctx = _get_runtime_context(config)
        start = time.perf_counter()
        try:
            validated = await ctx.get_or_validate_image()
            quality = await ctx.image_executor.run(
                lambda: assess_image_quality(
                    validated.image_bgr,
                    thresholds=_quality_thresholds(ctx),
                )
            )
            payload: dict[str, Any] = {
                "overall_status": quality.overall_status,
                "blur": asdict(quality.blur),
                "brightness": asdict(quality.brightness),
                "illumination": asdict(quality.illumination),
                "warnings": list(validated.metadata.warnings) + list(quality.warnings),
                "analyzed_width": quality.analyzed_width,
                "analyzed_height": quality.analyzed_height,
                "downscaled_for_analysis": quality.downscaled_for_analysis,
                "thresholds_used": quality.thresholds_used,
                "processing_time_ms": quality.processing_time_ms,
                "disclaimer": quality.disclaimer,
            }
            ctx.image_quality = payload
            ctx.image_quality_status = quality.overall_status
            if quality.overall_status == "poor":
                ctx.quality_blocked = True
                # Invalidate any stale downstream results if quality fails after earlier calls.
                if ctx.visual_features is not None or ctx.lesion_comparison is not None:
                    ctx.add_warning(
                        "Earlier downstream visual/comparison results were invalidated because "
                        "image quality was subsequently assessed as 'poor'."
                    )
                ctx.visual_features = None
                ctx.lesion_comparison = None
                ctx.final_report = None
                ctx.safety_validation = None
                ctx.add_warning(
                    "Image quality is 'poor'; image is not suitable for reliable computational analysis."
                )
            for w in payload["warnings"]:
                ctx.add_warning(w)
            duration_ms = (time.perf_counter() - start) * 1000.0
            ctx.record_tool_execution(
                tool_name="image_quality_tool",
                status="succeeded",
                duration_ms=duration_ms,
                result=payload,
            )
            return _json_dump(payload)
        except ImageProcessingError as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            ctx.quality_blocked = True
            ctx.visual_features = None
            ctx.lesion_comparison = None
            ctx.final_report = None
            ctx.safety_validation = None
            ctx.record_tool_execution(
                tool_name="image_quality_tool",
                status="failed",
                duration_ms=duration_ms,
                error_code=exc.code,
                message=exc.message,
            )
            return _json_dump({"status": "failed", "error_code": exc.code, "message": exc.message})

    @tool("image_preprocessing_tool")
    async def image_preprocessing_tool(config: RunnableConfig) -> str:
        """Validate and preprocess the uploaded image while preserving the original bytes.

        Performs aspect-ratio-preserving downscaling (no upscaling) and explicit BGR-to-RGB
        metadata extraction. Returns structured metadata without raw pixel arrays.
        """
        ctx = _get_runtime_context(config)
        start = time.perf_counter()
        try:
            validated = await ctx.get_or_validate_image()
            preprocessed = await ctx.image_executor.run(
                lambda: preprocess_image(
                    validated.image_bgr,
                    max_dimension=ctx.settings.image_preprocess_max_dimension,
                    convert_to_rgb=True,
                )
            )
            meta = preprocessed.metadata
            payload = asdict(meta)
            payload["validation"] = {
                "detected_format": validated.metadata.detected_format,
                "width": validated.metadata.width,
                "height": validated.metadata.height,
                "file_size_bytes": validated.metadata.file_size_bytes,
                "sha256": validated.metadata.sha256,
            }
            ctx.image_preprocessing = payload
            duration_ms = (time.perf_counter() - start) * 1000.0
            ctx.record_tool_execution(
                tool_name="image_preprocessing_tool",
                status="succeeded",
                duration_ms=duration_ms,
                result=payload,
            )
            return _json_dump(payload)
        except ImageProcessingError as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            ctx.record_tool_execution(
                tool_name="image_preprocessing_tool",
                status="failed",
                duration_ms=duration_ms,
                error_code=exc.code,
                message=exc.message,
            )
            return _json_dump({"status": "failed", "error_code": exc.code, "message": exc.message})

    @tool("visual_feature_analysis_tool")
    async def visual_feature_analysis_tool(config: RunnableConfig) -> str:
        """Run classical Lab/Otsu segmentation and extract experimental image-space visual features.

        Returns asymmetry, border geometry, CIE Lab/HSV color statistics, shape, pixel area
        (no physical mm dimensions, no ABCD scores, no diagnosis), and reliability status.
        Blocked deterministically if ``image_quality_tool`` reported ``poor`` quality.
        """
        ctx = _get_runtime_context(config)
        start = time.perf_counter()
        if ctx.quality_blocked or ctx.image_quality is None:
            if ctx.quality_blocked:
                msg = (
                    "Visual feature analysis was blocked because image quality was assessed as "
                    "'poor' or image validation failed."
                )
            else:
                msg = (
                    "Visual feature analysis was blocked because image_quality_tool has not "
                    "been executed yet."
                )
            blocked_payload = {
                "status": "blocked",
                "overall_reliability": "unavailable",
                "message": msg,
            }
            ctx.clear_tool_missing_information("visual_feature_analysis_tool")
            ctx.add_missing_information(msg, tool_name="visual_feature_analysis_tool")
            ctx.record_tool_execution(
                tool_name="visual_feature_analysis_tool",
                status="blocked",
                duration_ms=(time.perf_counter() - start) * 1000.0,
                result=blocked_payload,
                message=msg,
            )
            return _json_dump(blocked_payload)

        try:
            validated = await ctx.get_or_validate_image()

            def _compute() -> dict[str, Any]:
                prep = preprocess_image(
                    validated.image_bgr,
                    max_dimension=ctx.settings.image_preprocess_max_dimension,
                    convert_to_rgb=False,
                )
                features = analyze_visual_features(prep.image_bgr)
                return {
                    "overall_reliability": features.overall_reliability,
                    "segmentation": {
                        "status": features.segmentation_status,
                        "method": features.segmentation_method,
                        "is_reliable": features.segmentation_is_reliable,
                        "mask_pixel_count": features.segmentation_mask_pixels,
                        "image_area_fraction": features.segmentation_area_fraction,
                        "border_touch_fraction": features.segmentation_border_touch_fraction,
                        "foreground_background_delta_e": features.segmentation_delta_e_separation,
                        "competing_regions_detected": features.segmentation_competing_regions,
                        "failure_reason": features.segmentation_failure_reason,
                    },
                    "asymmetry": asdict(features.asymmetry),
                    "border": asdict(features.border),
                    "color_variation": asdict(features.color_variation),
                    "shape": asdict(features.shape),
                    "area": asdict(features.area),
                    "warnings": list(features.warnings),
                    "analyzed_width": features.analyzed_width,
                    "analyzed_height": features.analyzed_height,
                    "was_downscaled_for_analysis": prep.metadata.was_resized,
                    "processing_time_ms": features.processing_time_ms,
                    "disclaimer": features.disclaimer,
                }

            payload = await ctx.image_executor.run(_compute)
            ctx.visual_features = payload
            for w in payload["warnings"]:
                ctx.add_warning(w)
            duration_ms = (time.perf_counter() - start) * 1000.0
            ctx.record_tool_execution(
                tool_name="visual_feature_analysis_tool",
                status="succeeded",
                duration_ms=duration_ms,
                result=payload,
            )
            return _json_dump(payload)
        except ImageProcessingError as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            ctx.record_tool_execution(
                tool_name="visual_feature_analysis_tool",
                status="failed",
                duration_ms=duration_ms,
                error_code=exc.code,
                message=exc.message,
            )
            return _json_dump({"status": "failed", "error_code": exc.code, "message": exc.message})

    @tool("historical_record_retrieval_tool")
    async def historical_record_retrieval_tool(config: RunnableConfig) -> str:
        """Retrieve past analysis records for the verified authenticated user.

        Invoke only when historical context or tracking over time is relevant to the request.
        Distinguishes empty history, unauthenticated requests, and unavailable backend storage.
        Scoped to the verified lesion ID when provided.
        """
        ctx = _get_runtime_context(config)
        start = time.perf_counter()
        try:
            sig = inspect.signature(ctx.history_repository.get_user_history)
            if "lesion_id" in sig.parameters:
                history = await ctx.history_repository.get_user_history(
                    ctx.authenticated_user_id,
                    limit=5,
                    lesion_id=ctx.lesion_id,
                )
            else:
                history = await ctx.history_repository.get_user_history(
                    ctx.authenticated_user_id,
                    limit=5,
                )
            schema = HistoryResultSchema(
                status=history.status,
                records=[
                    HistoryRecordSchema(
                        record_id=r.record_id,
                        recorded_at=r.recorded_at,
                        summary=r.summary,
                        image_sha256=r.image_sha256,
                        quality_status=r.quality_status,
                        lesion_id=getattr(r, "lesion_id", None),
                        image_available=bool(getattr(r, "image_available", True)),
                    )
                    for r in history.records
                ],
                message=history.message,
                source=history.source,
                lesion_id=getattr(history, "lesion_id", None),
                rejected_count=int(getattr(history, "rejected_count", 0)),
            )
            payload = schema.model_dump()
            ctx.historical_records = payload
            # Invalidate any earlier report/safety state so finalization includes latest history (M7).
            ctx.final_report = None
            ctx.safety_validation = None
            if schema.status in ("unavailable", "unauthenticated", "error"):
                ctx.clear_tool_missing_information("historical_record_retrieval_tool")
                ctx.add_missing_information(schema.message, tool_name="historical_record_retrieval_tool")
                exec_status = "unavailable" if schema.status != "error" else "failed"
            else:
                exec_status = "succeeded"
            ctx.record_tool_execution(
                tool_name="historical_record_retrieval_tool",
                status=exec_status,
                duration_ms=(time.perf_counter() - start) * 1000.0,
                result=payload,
                message=schema.message if exec_status != "succeeded" else None,
            )
            return _json_dump(payload)
        except Exception:
            duration_ms = (time.perf_counter() - start) * 1000.0
            msg = "Historical record retrieval encountered an unexpected error."
            payload = HistoryResultSchema(
                status="error",
                records=[],
                message=msg,
                source="backend_repository",
            ).model_dump()
            ctx.historical_records = payload
            ctx.final_report = None
            ctx.safety_validation = None
            ctx.clear_tool_missing_information("historical_record_retrieval_tool")
            ctx.add_missing_information(msg, tool_name="historical_record_retrieval_tool")
            ctx.record_tool_execution(
                tool_name="historical_record_retrieval_tool",
                status="failed",
                duration_ms=duration_ms,
                result=payload,
                error_code="HISTORY_RETRIEVAL_ERROR",
                message=msg,
            )
            return _json_dump(payload)

    @tool("lesion_image_comparison_tool")
    async def lesion_image_comparison_tool(config: RunnableConfig) -> str:
        """Compare the uploaded image against an explicitly configured reference-image source.

        Invoke only when reference comparison is requested or clearly relevant. Returns an
        explicit ``unavailable`` status when no curated reference source is configured.
        Similarity scores are never diagnostic probabilities.
        """
        ctx = _get_runtime_context(config)
        start = time.perf_counter()
        is_longitudinal_request = any(
            (
                ctx.lesion_id is not None,
                ctx.previous_record_id is not None,
                ctx.current_record_id is not None,
                ctx.previous_image_bytes is not None,
            )
        )
        if ctx.quality_blocked or ctx.image_quality is None:
            if is_longitudinal_request:
                msg = (
                    "Longitudinal image comparison blocked because image quality was assessed as 'poor'."
                    if ctx.quality_blocked
                    else "Longitudinal image comparison blocked because image_quality_tool has not been executed yet."
                )
            else:
                msg = (
                    "Reference image comparison blocked because image quality was assessed as 'poor'."
                    if ctx.quality_blocked
                    else "Reference image comparison blocked because image_quality_tool has not been executed yet."
                )
            payload = ComparisonResultSchema(
                status="blocked",
                method=None,
                reference_source="longitudinal_same_lesion" if is_longitudinal_request else None,
                matches=[],
                limitations=[
                    "Image quality check must pass before image comparison can run."
                ],
                message=msg,
                lesion_id=ctx.lesion_id if is_longitudinal_request else None,
                previous_record_id=ctx.previous_record_id if is_longitudinal_request else None,
                current_record_id=ctx.current_record_id if is_longitudinal_request else None,
            ).model_dump()
            ctx.lesion_comparison = payload
            ctx.clear_tool_missing_information("lesion_image_comparison_tool")
            ctx.add_missing_information(msg, tool_name="lesion_image_comparison_tool")
            ctx.record_tool_execution(
                tool_name="lesion_image_comparison_tool",
                status="blocked",
                duration_ms=(time.perf_counter() - start) * 1000.0,
                result=payload,
                message=msg,
            )
            return _json_dump(payload)

        try:
            # Any lesion_id-scoped request or explicit prior record/image MUST go through
            # longitudinal verification rather than falling through to reference comparison (M6).
            if is_longitudinal_request:
                try:
                    verify_same_lesion_comparison(
                        ComparisonVerificationInput(
                            authenticated_user_id=ctx.authenticated_user_id,
                            lesion_id=ctx.lesion_id,
                            previous_record_id=ctx.previous_record_id,
                            current_record_id=ctx.current_record_id,
                            user_confirmed_same_lesion=ctx.user_confirmed_same_lesion,
                            previous_lesion_id=ctx.previous_lesion_id,
                            current_lesion_id=ctx.current_lesion_id,
                            previous_user_id=ctx.previous_user_id,
                            current_user_id=ctx.current_user_id,
                            require_explicit_lesion_ids=True,
                        )
                    )
                except ImageProcessingError as exc:
                    payload = ComparisonResultSchema(
                        status="blocked",
                        method=ALIGNMENT_METHOD,
                        reference_source="longitudinal_same_lesion",
                        matches=[],
                        limitations=[
                            "Longitudinal comparison requires matching user ownership, matching "
                            "lesion ID, valid distinct record IDs, and explicit user confirmation.",
                            "The AI orchestrator cannot override verification failures.",
                        ],
                        message=exc.message,
                        lesion_id=ctx.lesion_id,
                        previous_record_id=ctx.previous_record_id,
                        current_record_id=ctx.current_record_id,
                    ).model_dump()
                    ctx.lesion_comparison = payload
                    ctx.final_report = None
                    ctx.safety_validation = None
                    ctx.clear_tool_missing_information("lesion_image_comparison_tool")
                    ctx.add_missing_information(exc.message, tool_name="lesion_image_comparison_tool")
                    ctx.record_tool_execution(
                        tool_name="lesion_image_comparison_tool",
                        status="blocked",
                        duration_ms=(time.perf_counter() - start) * 1000.0,
                        result=payload,
                        error_code=exc.code,
                        message=exc.message,
                    )
                    return _json_dump(payload)

                if not ctx.previous_image_bytes:
                    msg = (
                        "Previous lesion image bytes are unavailable for longitudinal comparison. "
                        "No comparison findings were fabricated."
                    )
                    payload = ComparisonResultSchema(
                        status="unavailable",
                        method=ALIGNMENT_METHOD,
                        reference_source="longitudinal_same_lesion",
                        matches=[],
                        limitations=[
                            "Both original image files must be accessible through authorized backend storage."
                        ],
                        message=msg,
                        lesion_id=ctx.lesion_id,
                        previous_record_id=ctx.previous_record_id,
                        current_record_id=ctx.current_record_id,
                    ).model_dump()
                    ctx.lesion_comparison = payload
                    ctx.final_report = None
                    ctx.safety_validation = None
                    ctx.clear_tool_missing_information("lesion_image_comparison_tool")
                    ctx.add_missing_information(msg, tool_name="lesion_image_comparison_tool")
                    ctx.record_tool_execution(
                        tool_name="lesion_image_comparison_tool",
                        status="unavailable",
                        duration_ms=(time.perf_counter() - start) * 1000.0,
                        result=payload,
                        message=msg,
                    )
                    return _json_dump(payload)

                limits = ImageValidationLimits(
                    max_file_bytes=ctx.settings.max_upload_bytes,
                    min_dimension=ctx.settings.image_min_dimension,
                    max_dimension=ctx.settings.image_max_dimension,
                    max_pixels=ctx.settings.image_max_pixels,
                )
                metadata = ComparisonRequestMetadata(
                    lesion_id=ctx.lesion_id or "",
                    previous_record_id=ctx.previous_record_id or "",
                    current_record_id=ctx.current_record_id or "",
                    user_confirmed_same_lesion=True,
                    previous_lesion_id=ctx.previous_lesion_id,
                    current_lesion_id=ctx.current_lesion_id,
                    previous_user_id=ctx.previous_user_id,
                    current_user_id=ctx.current_user_id,
                )
                prev_bytes = ctx.previous_image_bytes
                curr_bytes = ctx.raw_image_bytes
                cmp_result = await ctx.image_executor.run(
                    lambda: compare_lesion_images_sync(
                        previous_bytes=prev_bytes,
                        previous_filename=ctx.previous_filename,
                        previous_content_type=ctx.previous_content_type,
                        current_bytes=curr_bytes,
                        current_filename=ctx.filename,
                        current_content_type=ctx.content_type,
                        metadata=metadata,
                        authenticated_user_id=ctx.authenticated_user_id,
                        validation_limits=limits,
                        quality_thresholds=_quality_thresholds(ctx),
                        preprocess_max_dimension=ctx.settings.image_preprocess_max_dimension,
                        include_artifacts=False,
                    )
                )
                details = cmp_result.model_dump(exclude={"artifacts"})
                msg = (
                    f"Longitudinal photographic comparison completed with reliability "
                    f"'{cmp_result.reliability}'. Photographic differences do not confirm biological change."
                )
                payload = ComparisonResultSchema(
                    status="available",
                    method=cmp_result.alignment.method,
                    reference_source="longitudinal_same_lesion",
                    matches=[],
                    limitations=list(cmp_result.limitations),
                    message=msg,
                    reliability=cmp_result.reliability,
                    comparison_id=cmp_result.comparison_id,
                    lesion_id=cmp_result.lesion_id,
                    previous_record_id=cmp_result.previous_record_id,
                    current_record_id=cmp_result.current_record_id,
                    longitudinal_details=details,
                ).model_dump()
                ctx.lesion_comparison = payload
                ctx.final_report = None
                ctx.safety_validation = None
                for w in cmp_result.warnings:
                    ctx.add_warning(w)
                ctx.record_tool_execution(
                    tool_name="lesion_image_comparison_tool",
                    status="succeeded",
                    duration_ms=(time.perf_counter() - start) * 1000.0,
                    result=payload,
                )
                if cmp_result.reliability == "unreliable":
                    ctx.add_missing_information(
                        "Longitudinal comparison reliability is 'unreliable'; results are unsuitable for visual trend review.",
                        tool_name="lesion_image_comparison_tool",
                    )
                return _json_dump(payload)

            validated = await ctx.get_or_validate_image()
            comparison = await ctx.reference_provider.compare_image(
                validated.image_bgr,
                max_matches=3,
            )
            schema = ComparisonResultSchema(
                status=comparison.status,
                method=comparison.method,
                reference_source=comparison.reference_source,
                matches=[
                    ReferenceMatchSchema(
                        reference_id=m.reference_id,
                        similarity_score=m.similarity_score,
                        similarity_metric=m.similarity_metric,
                        notes=m.notes,
                    )
                    for m in comparison.matches
                ],
                limitations=list(comparison.limitations),
                message=comparison.message,
            )
            payload = schema.model_dump()
            ctx.lesion_comparison = payload
            ctx.final_report = None
            ctx.safety_validation = None
            if schema.status != "available":
                ctx.clear_tool_missing_information("lesion_image_comparison_tool")
                ctx.add_missing_information(schema.message, tool_name="lesion_image_comparison_tool")
                exec_status = "unavailable" if schema.status == "unavailable" else "failed"
            else:
                exec_status = "succeeded"
            ctx.record_tool_execution(
                tool_name="lesion_image_comparison_tool",
                status=exec_status,
                duration_ms=(time.perf_counter() - start) * 1000.0,
                result=payload,
                message=schema.message if exec_status != "succeeded" else None,
            )
            return _json_dump(payload)
        except ImageProcessingError as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            payload = ComparisonResultSchema(
                status="error",
                method=ALIGNMENT_METHOD if is_longitudinal_request else None,
                reference_source="longitudinal_same_lesion" if is_longitudinal_request else None,
                matches=[],
                limitations=["Comparison failed safely without fabricating results."],
                message=exc.message,
                lesion_id=ctx.lesion_id if is_longitudinal_request else None,
                previous_record_id=ctx.previous_record_id if is_longitudinal_request else None,
                current_record_id=ctx.current_record_id if is_longitudinal_request else None,
            ).model_dump()
            ctx.lesion_comparison = payload
            ctx.final_report = None
            ctx.safety_validation = None
            ctx.clear_tool_missing_information("lesion_image_comparison_tool")
            ctx.add_missing_information(exc.message, tool_name="lesion_image_comparison_tool")
            ctx.record_tool_execution(
                tool_name="lesion_image_comparison_tool",
                status="failed",
                duration_ms=duration_ms,
                result=payload,
                error_code=exc.code,
                message=exc.message,
            )
            return _json_dump(payload)
        except Exception:
            duration_ms = (time.perf_counter() - start) * 1000.0
            msg = "Lesion image comparison encountered an unexpected error."
            payload = ComparisonResultSchema(
                status="error",
                method=ALIGNMENT_METHOD if is_longitudinal_request else None,
                reference_source="longitudinal_same_lesion" if is_longitudinal_request else None,
                matches=[],
                limitations=["Comparison failed safely without fabricating matches."],
                message=msg,
                lesion_id=ctx.lesion_id if is_longitudinal_request else None,
                previous_record_id=ctx.previous_record_id if is_longitudinal_request else None,
                current_record_id=ctx.current_record_id if is_longitudinal_request else None,
            ).model_dump()
            ctx.lesion_comparison = payload
            ctx.final_report = None
            ctx.safety_validation = None
            ctx.clear_tool_missing_information("lesion_image_comparison_tool")
            ctx.add_missing_information(msg, tool_name="lesion_image_comparison_tool")
            ctx.record_tool_execution(
                tool_name="lesion_image_comparison_tool",
                status="failed",
                duration_ms=duration_ms,
                result=payload,
                error_code="COMPARISON_ERROR",
                message=msg,
            )
            return _json_dump(payload)

    @tool("safety_validation_tool")
    async def safety_validation_tool(
        config: RunnableConfig,
        candidate_summary: str | None = None,
    ) -> str:
        """Deterministically validate gathered tool outputs and check for prohibited medical claims.

        Must be called before finalizing the educational risk-awareness report.
        """
        ctx = _get_runtime_context(config)
        start = time.perf_counter()
        result = run_deterministic_safety_validation(ctx, candidate_summary=candidate_summary)
        payload = result.model_dump()
        ctx.safety_validation = payload
        ctx.record_tool_execution(
            tool_name="safety_validation_tool",
            status="succeeded",
            duration_ms=(time.perf_counter() - start) * 1000.0,
            result=payload,
        )
        return _json_dump(payload)

    @tool("report_generation_tool")
    async def report_generation_tool(
        config: RunnableConfig,
        narrative_summary: str | None = None,
    ) -> str:
        """Assemble the final structured educational risk-awareness report strictly from verified outputs.

        Never fabricates missing measurements or overrides deterministic safety checks.
        """
        ctx = _get_runtime_context(config)
        start = time.perf_counter()
        report = build_deterministic_report(ctx, narrative_summary=narrative_summary)
        payload = report.model_dump()
        ctx.final_report = payload
        ctx.record_tool_execution(
            tool_name="report_generation_tool",
            status="succeeded",
            duration_ms=(time.perf_counter() - start) * 1000.0,
            result=payload,
        )
        return _json_dump(payload)

    return [
        image_quality_tool,
        image_preprocessing_tool,
        visual_feature_analysis_tool,
        historical_record_retrieval_tool,
        lesion_image_comparison_tool,
        safety_validation_tool,
        report_generation_tool,
    ]
