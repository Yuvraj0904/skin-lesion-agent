"""Modular OpenCV/NumPy longitudinal lesion image comparison engine (Phase 5).

Educational & non-diagnostic only. Reuses Phase 3 validation, quality assessment,
preprocessing, and classical segmentation. Never modifies original image bytes,
never treats raw pixel differences as biological changes, and never fabricates
unavailable measurements.
"""

from __future__ import annotations

import base64
import math
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import cv2
import numpy as np

from app.agents.runtime_context import AGENT_EDUCATIONAL_DISCLAIMER
from app.schemas.comparison import (
    AlignmentReportSchema,
    ColorDifferenceSchema,
    ComparisonArtifactsSchema,
    ComparisonImageQualitySummary,
    ComparisonReliability,
    ComparisonRequestMetadata,
    LongitudinalComparisonResponseData,
    PhotographicDifferencesSchema,
    ShapeBoundaryDifferenceSchema,
)
from app.tools.image_exceptions import ImageProcessingError
from app.tools.image_preprocessing import preprocess_image
from app.tools.image_quality import QualityThresholds, assess_image_quality
from app.tools.image_segmentation import segment_lesion_region
from app.tools.image_validation import (
    ImageValidationLimits,
    ValidatedImage,
    validate_and_decode_image,
)

_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")

ALIGNMENT_METHOD = "orb_ransac_homography_v1"
ARTIFACT_LABEL = "PHOTOGRAPHIC DIFFERENCE ONLY — NOT CONFIRMED BIOLOGICAL CHANGE"

# Geometric alignment safety thresholds (conservative to reject misleading warps)
_MIN_GOOD_MATCHES = 12
_MIN_INLIER_MATCHES = 8
_MIN_INLIER_RATIO = 0.35
_LOWE_RATIO = 0.75
_MIN_SCALE_RATIO = 0.40
_MAX_SCALE_RATIO = 2.50
_MAX_ASPECT_RATIO_DISTORTION = 1.65
_MIN_CORNER_AREA_RATIO = 0.20
_MAX_CORNER_AREA_RATIO = 4.50
_MAX_ROTATION_RELIABLE_DEG = 35.0
_MAX_PERSPECTIVE_RATIO = 0.004

# Lighting / color thresholds (heuristic photographic change indicators, not clinical)
_LIGHTING_SHIFT_DELTA_L = 12.0
_HIGH_DIFF_DELTA_E_THRESHOLD = 15.0
_SCALE_DIFF_RATIO_THRESHOLD = 0.15
_RESOLUTION_DIFF_RATIO_THRESHOLD = 0.25
_MIN_BACKGROUND_REF_PIXELS = 100
_MASK_CLIP_LOSS_RATIO_THRESHOLD = 0.02
_INVALID_OVERLAP_GRAY_BGR = (75, 80, 90)

DEFAULT_COMPARISON_LIMITATIONS: tuple[str, ...] = (
    "Photographic comparisons reflect image-space differences only and do NOT confirm "
    "biological lesion progression, regression, growth, shrinkage, or malignancy.",
    "Mathematical feature alignment does NOT prove that two photographs capture the same physical lesion.",
    "Lighting, white balance, camera angle, lens distortion, skin tone, hair, shadows, and "
    "compression affect visual comparison metrics.",
    "Lighting-normalized images and difference heatmaps are visual aids only and are NOT medically equivalent.",
    "Pixel-space area and shape measurements are uncalibrated and cannot be interpreted as millimeters.",
)


@dataclass(frozen=True)
class ComparisonVerificationInput:
    """Verified identity fields checked independently before any OpenCV comparison runs."""

    authenticated_user_id: str | None
    lesion_id: str | None
    previous_record_id: str | None
    current_record_id: str | None
    user_confirmed_same_lesion: bool
    previous_lesion_id: str | None = None
    current_lesion_id: str | None = None
    previous_user_id: str | None = None
    current_user_id: str | None = None
    require_explicit_lesion_ids: bool = False


def verify_same_lesion_comparison(verification: ComparisonVerificationInput) -> None:
    """Enforce deterministic ownership, lesion-ID, record-ID, and explicit confirmation checks.

    Raises ``ImageProcessingError`` on any violation. Never trusts LLM assertions or image similarity.
    """
    user_id = (verification.authenticated_user_id or "").strip()
    if not user_id or not _ID_PATTERN.match(user_id):
        raise ImageProcessingError(
            code="UNAUTHENTICATED_USER",
            message="A verified authenticated user identifier is required for lesion comparison.",
            status_code=401,
        )

    lesion_id = (verification.lesion_id or "").strip()
    if not lesion_id or not _ID_PATTERN.match(lesion_id):
        raise ImageProcessingError(
            code="INVALID_LESION_ID",
            message="A valid stable lesion identifier is required for comparison.",
            status_code=400,
        )

    prev_id = (verification.previous_record_id or "").strip()
    curr_id = (verification.current_record_id or "").strip()
    if not prev_id or not _ID_PATTERN.match(prev_id) or not curr_id or not _ID_PATTERN.match(curr_id):
        raise ImageProcessingError(
            code="INVALID_RECORD_ID",
            message="Valid previous and current record identifiers are required for comparison.",
            status_code=400,
        )

    if prev_id == curr_id:
        raise ImageProcessingError(
            code="DUPLICATE_RECORD_SELECTION",
            message="Comparison requires two distinct historical image records.",
            status_code=400,
        )

    # Reject cross-user record mismatches explicitly.
    for label, supplied_user in (
        ("previous", verification.previous_user_id),
        ("current", verification.current_user_id),
    ):
        if supplied_user is not None and supplied_user.strip() != user_id:
            raise ImageProcessingError(
                code="CROSS_USER_ACCESS_DENIED",
                message=f"The {label} image record does not belong to the authenticated user.",
                status_code=403,
            )

    # Reject missing or cross-lesion record identifiers explicitly.
    for label, supplied_lesion in (
        ("previous", verification.previous_lesion_id),
        ("current", verification.current_lesion_id),
    ):
        if supplied_lesion is None or not supplied_lesion.strip():
            if verification.require_explicit_lesion_ids:
                raise ImageProcessingError(
                    code="INCOMPLETE_LONGITUDINAL_CONTEXT",
                    message=(
                        f"Explicit {label} lesion identifier is required for longitudinal comparison."
                    ),
                    status_code=400,
                )
            continue
        if supplied_lesion.strip() != lesion_id:
            raise ImageProcessingError(
                code="LESION_ID_MISMATCH",
                message=f"The {label} image record does not belong to lesion '{lesion_id}'.",
                status_code=400,
            )

    if verification.user_confirmed_same_lesion is not True:
        raise ImageProcessingError(
            code="SAME_LESION_CONFIRMATION_REQUIRED",
            message=(
                "Explicit user confirmation that both records represent the same physical lesion "
                "is required before image comparison can run."
            ),
            status_code=400,
        )


def _bgr_to_cie_lab(image_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR uint8 image to float32 CIE Lab (L in [0,100], a/b in [-128,127])."""
    lab_u8 = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_u8[:, :, 0] *= 100.0 / 255.0
    lab_u8[:, :, 1] -= 128.0
    lab_u8[:, :, 2] -= 128.0
    return lab_u8


def _safe_float(value: float | np.floating | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    f = float(value)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _compute_quad_geometry(corners: np.ndarray, width: int, height: int) -> tuple[bool, float, float]:
    """Validate warped image corners are convex, non-self-intersecting, and preserve reasonable area/aspect."""
    pts = corners.reshape(4, 2).astype(np.float32)
    if not np.all(np.isfinite(pts)):
        return False, 0.0, float("inf")

    if not cv2.isContourConvex(pts.reshape(-1, 1, 2)):
        return False, 0.0, float("inf")

    original_area = float(width * height)
    warped_area = float(abs(cv2.contourArea(pts)))
    if original_area <= 0 or warped_area <= 0:
        return False, 0.0, float("inf")

    area_ratio = warped_area / original_area

    # Edge lengths (top, right, bottom, left)
    top = float(np.linalg.norm(pts[1] - pts[0]))
    right = float(np.linalg.norm(pts[2] - pts[1]))
    bottom = float(np.linalg.norm(pts[3] - pts[2]))
    left = float(np.linalg.norm(pts[0] - pts[3]))
    if min(top, right, bottom, left) < 1e-3:
        return False, area_ratio, float("inf")

    horiz_ratio = max(top, bottom) / min(top, bottom)
    vert_ratio = max(left, right) / min(left, right)
    aspect_distortion = max(horiz_ratio, vert_ratio)
    return True, area_ratio, aspect_distortion


def align_lesion_images(
    previous_bgr: np.ndarray,
    current_bgr: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, AlignmentReportSchema]:
    """Attempt cautious ORB + RANSAC homography alignment from previous image onto current frame.

    Returns ``(aligned_previous_bgr, homography, alignment_report)``.
    When alignment is unreliable or geometrically implausible, ``aligned_previous_bgr`` is ``None``
    to prevent displaying misleading visual correspondences.
    """
    prev_h, prev_w = previous_bgr.shape[:2]
    curr_h, curr_w = current_bgr.shape[:2]

    prev_gray = cv2.cvtColor(previous_bgr, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(current_bgr, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=1500, fastThreshold=10)
    kp_prev, desc_prev = orb.detectAndCompute(prev_gray, None)
    kp_curr, desc_curr = orb.detectAndCompute(curr_gray, None)

    n_kp_prev = len(kp_prev) if kp_prev is not None else 0
    n_kp_curr = len(kp_curr) if kp_curr is not None else 0

    if desc_prev is None or desc_curr is None or n_kp_prev < _MIN_GOOD_MATCHES or n_kp_curr < _MIN_GOOD_MATCHES:
        return (
            None,
            None,
            AlignmentReportSchema(
                status="failed",
                method=ALIGNMENT_METHOD,
                is_reliable=False,
                keypoints_previous=n_kp_prev,
                keypoints_current=n_kp_curr,
                reason="Insufficient detectable visual features for reliable geometric alignment.",
                warnings=[
                    "Alignment could not be performed due to low texture or sparse keypoints."
                ],
            ),
        )

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        raw_matches = matcher.knnMatch(desc_prev, desc_curr, k=2)
    except cv2.error:
        return (
            None,
            None,
            AlignmentReportSchema(
                status="failed",
                method=ALIGNMENT_METHOD,
                is_reliable=False,
                keypoints_previous=n_kp_prev,
                keypoints_current=n_kp_curr,
                reason="Feature descriptor matching failed.",
            ),
        )

    good_matches = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < _LOWE_RATIO * n.distance:
                good_matches.append(m)

    if len(good_matches) < _MIN_GOOD_MATCHES:
        return (
            None,
            None,
            AlignmentReportSchema(
                status="failed",
                method=ALIGNMENT_METHOD,
                is_reliable=False,
                keypoints_previous=n_kp_prev,
                keypoints_current=n_kp_curr,
                good_matches=len(good_matches),
                reason=(
                    f"Only {len(good_matches)} reliable feature match(es) found "
                    f"(minimum {_MIN_GOOD_MATCHES} required)."
                ),
                warnings=[
                    "Insufficient matching features between images; viewpoints, lighting, or framing may differ substantially."
                ],
            ),
        )

    src_pts = np.float32([kp_prev[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_curr[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if homography is None or inlier_mask is None or not np.all(np.isfinite(homography)):
        return (
            None,
            None,
            AlignmentReportSchema(
                status="failed",
                method=ALIGNMENT_METHOD,
                is_reliable=False,
                keypoints_previous=n_kp_prev,
                keypoints_current=n_kp_curr,
                good_matches=len(good_matches),
                reason="Homography transformation estimation failed.",
            ),
        )

    # Normalize homography safely
    if abs(float(homography[2, 2])) < 1e-8:
        return (
            None,
            None,
            AlignmentReportSchema(
                status="unreliable",
                method=ALIGNMENT_METHOD,
                is_reliable=False,
                keypoints_previous=n_kp_prev,
                keypoints_current=n_kp_curr,
                good_matches=len(good_matches),
                reason="Degenerate homography transformation rejected.",
            ),
        )
    homography = homography / homography[2, 2]

    inliers = int(np.count_nonzero(inlier_mask))
    inlier_ratio = float(inliers) / float(len(good_matches))

    # Extract linear affine approximation metrics
    linear = homography[:2, :2]
    det = float(np.linalg.det(linear))
    scale_ratio = math.sqrt(abs(det)) if math.isfinite(det) and det != 0 else 0.0
    rotation_deg = math.degrees(math.atan2(float(linear[1, 0]), float(linear[0, 0])))
    tx, ty = float(homography[0, 2]), float(homography[1, 2])
    persp_mag = max(abs(float(homography[2, 0])), abs(float(homography[2, 1])))

    corners = np.float32([[0, 0], [prev_w, 0], [prev_w, prev_h], [0, prev_h]]).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(corners, homography)
    is_convex, area_ratio, aspect_distortion = _compute_quad_geometry(warped_corners, prev_w, prev_h)

    rejection_reasons: list[str] = []
    warnings: list[str] = []

    if inliers < _MIN_INLIER_MATCHES:
        rejection_reasons.append(f"Too few RANSAC inliers ({inliers} < {_MIN_INLIER_MATCHES}).")
    if inlier_ratio < _MIN_INLIER_RATIO:
        rejection_reasons.append(f"Low inlier ratio ({inlier_ratio:.2f} < {_MIN_INLIER_RATIO:.2f}).")
    if det <= 0:
        rejection_reasons.append("Transformation contains reflection or inversion.")
    if scale_ratio < _MIN_SCALE_RATIO or scale_ratio > _MAX_SCALE_RATIO:
        rejection_reasons.append(
            f"Implausible scale factor ({scale_ratio:.2f}x outside [{_MIN_SCALE_RATIO}, {_MAX_SCALE_RATIO}])."
        )
    if not is_convex:
        rejection_reasons.append("Warped frame corners are non-convex or self-intersecting.")
    if area_ratio < _MIN_CORNER_AREA_RATIO or area_ratio > _MAX_CORNER_AREA_RATIO:
        rejection_reasons.append(
            f"Warped frame area ratio ({area_ratio:.2f}) is geometrically implausible."
        )
    if aspect_distortion > _MAX_ASPECT_RATIO_DISTORTION:
        rejection_reasons.append(
            f"Excessive perspective/aspect distortion ({aspect_distortion:.2f} > {_MAX_ASPECT_RATIO_DISTORTION})."
        )
    if persp_mag > _MAX_PERSPECTIVE_RATIO:
        rejection_reasons.append("Excessive camera tilt / perspective warp detected.")

    if rejection_reasons:
        return (
            None,
            None,
            AlignmentReportSchema(
                status="unreliable",
                method=ALIGNMENT_METHOD,
                is_reliable=False,
                keypoints_previous=n_kp_prev,
                keypoints_current=n_kp_curr,
                good_matches=len(good_matches),
                inlier_matches=inliers,
                inlier_ratio=_safe_float(inlier_ratio),
                estimated_scale_ratio=_safe_float(scale_ratio),
                estimated_rotation_deg=_safe_float(rotation_deg, 2),
                estimated_translation_px=(round(tx, 1), round(ty, 1)) if math.isfinite(tx) and math.isfinite(ty) else None,
                aspect_ratio_distortion=_safe_float(aspect_distortion),
                corner_area_ratio=_safe_float(area_ratio),
                reason=" ".join(rejection_reasons),
                warnings=rejection_reasons,
            ),
        )

    if abs(rotation_deg) > _MAX_ROTATION_RELIABLE_DEG:
        warnings.append(
            f"Substantial rotation ({rotation_deg:.1f} deg) between photographs may reduce comparison consistency."
        )
    if abs(scale_ratio - 1.0) > _SCALE_DIFF_RATIO_THRESHOLD:
        warnings.append(
            f"Estimated camera scale difference ({scale_ratio:.2f}x) detected between photographs."
        )

    aligned_prev = cv2.warpPerspective(
        previous_bgr,
        homography,
        (curr_w, curr_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    return (
        aligned_prev,
        homography,
        AlignmentReportSchema(
            status="succeeded",
            method=ALIGNMENT_METHOD,
            is_reliable=True,
            keypoints_previous=n_kp_prev,
            keypoints_current=n_kp_curr,
            good_matches=len(good_matches),
            inlier_matches=inliers,
            inlier_ratio=_safe_float(inlier_ratio),
            estimated_scale_ratio=_safe_float(scale_ratio),
            estimated_rotation_deg=_safe_float(rotation_deg, 2),
            estimated_translation_px=(round(tx, 1), round(ty, 1)),
            aspect_ratio_distortion=_safe_float(aspect_distortion),
            corner_area_ratio=_safe_float(area_ratio),
            warnings=warnings,
        ),
    )


def _compute_overlap_mask(prev_h: int, prev_w: int, curr_h: int, curr_w: int, homography: np.ndarray) -> np.ndarray:
    """Compute binary mask of valid pixels belonging to both images after warping."""
    ones = np.full((prev_h, prev_w), 255, dtype=np.uint8)
    warped = cv2.warpPerspective(ones, homography, (curr_w, curr_h), flags=cv2.INTER_NEAREST)
    return warped > 0


def _compute_color_differences(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    aligned_prev_bgr: np.ndarray | None,
    homography: np.ndarray | None,
    prev_mask: np.ndarray | None,
    curr_mask: np.ndarray | None,
    aligned_prev_mask: np.ndarray | None = None,
) -> tuple[ColorDifferenceSchema, np.ndarray | None, np.ndarray | None]:
    """Compute lighting-aware CIE Lab differences without treating raw pixel shifts as biology.

    Estimates illumination offset from surrounding background pixels (outside both lesion masks)
    when available, clamps compensated Lab values to valid gamut bounds, and returns both the
    masked difference map and the binary overlap mask for artifact rendering.
    """
    prev_lab_global = _bgr_to_cie_lab(prev_bgr)
    curr_lab_global = _bgr_to_cie_lab(curr_bgr)
    prev_global_mean = np.mean(prev_lab_global.reshape(-1, 3), axis=0)
    curr_global_mean = np.mean(curr_lab_global.reshape(-1, 3), axis=0)
    global_delta_l = float(curr_global_mean[0] - prev_global_mean[0])
    global_delta_e = float(np.linalg.norm(curr_global_mean - prev_global_mean))

    # Region-based color stats if both segmentations succeeded
    region_dl: float | None = None
    region_da: float | None = None
    region_db: float | None = None
    region_de: float | None = None
    if prev_mask is not None and curr_mask is not None and np.any(prev_mask) and np.any(curr_mask):
        p_reg = np.mean(prev_lab_global[prev_mask > 0], axis=0)
        c_reg = np.mean(curr_lab_global[curr_mask > 0], axis=0)
        region_dl = float(c_reg[0] - p_reg[0])
        region_da = float(c_reg[1] - p_reg[1])
        region_db = float(c_reg[2] - p_reg[2])
        region_de = float(np.linalg.norm(c_reg - p_reg))

    # Spatial Lab ΔE difference map after alignment
    if aligned_prev_bgr is None or homography is None:
        status = "limited" if region_de is not None else "not_assessable"
        return (
            ColorDifferenceSchema(
                status=status,
                global_luminance_delta_l=_safe_float(global_delta_l, 2),
                global_color_shift_delta_e=_safe_float(global_delta_e, 2),
                region_mean_delta_l=_safe_float(region_dl, 2),
                region_mean_delta_a=_safe_float(region_da, 2),
                region_mean_delta_b=_safe_float(region_db, 2),
                region_mean_delta_e=_safe_float(region_de, 2),
                lighting_compensation_applied=False,
                background_reference_used=False,
                reason=(
                    "Spatial pixel-wise color difference map unavailable because reliable alignment "
                    "could not be established."
                ),
            ),
            None,
            None,
        )

    overlap = _compute_overlap_mask(
        prev_bgr.shape[0], prev_bgr.shape[1], curr_bgr.shape[0], curr_bgr.shape[1], homography
    )
    if not np.any(overlap):
        return (
            ColorDifferenceSchema(
                status="not_assessable",
                global_luminance_delta_l=_safe_float(global_delta_l, 2),
                global_color_shift_delta_e=_safe_float(global_delta_e, 2),
                lighting_compensation_applied=False,
                background_reference_used=False,
                reason="Aligned images have no overlapping valid pixels.",
            ),
            None,
            None,
        )

    aligned_lab = _bgr_to_cie_lab(aligned_prev_bgr)

    # Prefer surrounding background pixels (inside overlap, outside both lesion masks)
    # so genuine lesion color changes do NOT distort the illumination offset estimate (M2).
    bg_mask = overlap.copy()
    has_lesion_mask = False
    if curr_mask is not None and np.any(curr_mask):
        bg_mask &= ~(curr_mask > 0)
        has_lesion_mask = True
    if aligned_prev_mask is not None and np.any(aligned_prev_mask):
        bg_mask &= ~(aligned_prev_mask > 0)
        has_lesion_mask = True

    bg_count = int(np.count_nonzero(bg_mask))
    lighting_compensation_applied = False
    background_reference_used = False
    comp_reason: str | None = None

    if has_lesion_mask and bg_count >= _MIN_BACKGROUND_REF_PIXELS:
        prev_ref = np.median(aligned_lab[bg_mask], axis=0)
        curr_ref = np.median(curr_lab_global[bg_mask], axis=0)
        aligned_lab_comp = aligned_lab + (curr_ref - prev_ref)
        lighting_compensation_applied = True
        background_reference_used = True
    elif bg_count >= _MIN_BACKGROUND_REF_PIXELS and not has_lesion_mask:
        # No lesion mask available — background cannot be separated from region of interest.
        aligned_lab_comp = aligned_lab
        comp_reason = (
            "Background illumination compensation was skipped because a reliable lesion mask "
            "was unavailable to separate surrounding skin from the region of interest."
        )
    else:
        aligned_lab_comp = aligned_lab
        comp_reason = (
            "Insufficient surrounding background reference pixels for reliable illumination "
            "offset estimation; uncompensated aligned Lab differences are reported."
        )

    # Clamp compensated CIE Lab channels to valid gamut ranges (L in [0,100], a/b in [-128,127]).
    aligned_lab_comp = aligned_lab_comp.copy()
    aligned_lab_comp[:, :, 0] = np.clip(aligned_lab_comp[:, :, 0], 0.0, 100.0)
    aligned_lab_comp[:, :, 1] = np.clip(aligned_lab_comp[:, :, 1], -128.0, 127.0)
    aligned_lab_comp[:, :, 2] = np.clip(aligned_lab_comp[:, :, 2], -128.0, 127.0)

    diff_map = np.linalg.norm(curr_lab_global - aligned_lab_comp, axis=2)
    diff_map = np.where(overlap, diff_map, 0.0).astype(np.float32)

    valid_diffs = diff_map[overlap]
    mean_de = float(np.mean(valid_diffs))
    p95_de = float(np.percentile(valid_diffs, 95))
    high_frac = float(np.count_nonzero(valid_diffs >= _HIGH_DIFF_DELTA_E_THRESHOLD)) / float(len(valid_diffs))

    color_status = "measured" if lighting_compensation_applied else "limited"
    return (
        ColorDifferenceSchema(
            status=color_status,
            global_luminance_delta_l=_safe_float(global_delta_l, 2),
            global_color_shift_delta_e=_safe_float(global_delta_e, 2),
            region_mean_delta_l=_safe_float(region_dl, 2),
            region_mean_delta_a=_safe_float(region_da, 2),
            region_mean_delta_b=_safe_float(region_db, 2),
            region_mean_delta_e=_safe_float(region_de, 2),
            normalized_difference_mean_delta_e=_safe_float(mean_de, 2),
            normalized_difference_p95_delta_e=_safe_float(p95_de, 2),
            high_difference_pixel_fraction=_safe_float(high_frac, 4),
            lighting_compensation_applied=lighting_compensation_applied,
            background_reference_used=background_reference_used,
            reason=comp_reason,
        ),
        diff_map,
        overlap,
    )


def _contour_metrics(contour: np.ndarray | None) -> tuple[float | None, float | None, float | None, float | None]:
    if contour is None:
        return None, None, None, None
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    if area <= 0 or perimeter <= 0:
        return None, None, None, None
    circularity = min(1.0, (4.0 * math.pi * area) / (perimeter * perimeter))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = (area / hull_area) if hull_area > 0 else None
    _, _, bw, bh = cv2.boundingRect(contour)
    aspect = (float(bw) / float(bh)) if bh > 0 else None
    return area, circularity, solidity, aspect


def _detect_mask_clipping(
    prev_mask: np.ndarray | None,
    aligned_prev_mask: np.ndarray | None,
    homography: np.ndarray | None,
    dest_shape: tuple[int, int],
) -> tuple[bool, str | None]:
    """Detect whether warping the previous lesion mask clips pixels outside destination canvas."""
    if prev_mask is None or aligned_prev_mask is None or homography is None:
        return False, None

    ys, xs = np.nonzero(prev_mask > 0)
    if len(xs) == 0:
        return False, None

    dest_h, dest_w = dest_shape
    pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1).reshape(-1, 1, 2)
    warped_pts = cv2.perspectiveTransform(pts, homography).reshape(-1, 2)
    in_bounds = (
        (warped_pts[:, 0] >= 0.0)
        & (warped_pts[:, 0] < float(dest_w))
        & (warped_pts[:, 1] >= 0.0)
        & (warped_pts[:, 1] < float(dest_h))
    )
    lost_count = int(len(in_bounds) - np.count_nonzero(in_bounds))
    loss_ratio = float(lost_count) / float(len(in_bounds))

    if loss_ratio > _MASK_CLIP_LOSS_RATIO_THRESHOLD:
        return (
            True,
            (
                f"Approximately {loss_ratio * 100.0:.1f}% of the previous segmented lesion mask "
                "was clipped outside the aligned frame; area ratio and IoU are not assessable."
            ),
        )
    return False, None


def _compute_shape_differences(
    prev_seg,
    curr_seg,
    aligned_prev_mask: np.ndarray | None,
    alignment_reliable: bool,
    *,
    mask_clipped: bool = False,
    clip_reason: str | None = None,
    previous_preprocess_scale: float | None = None,
    current_preprocess_scale: float | None = None,
) -> ShapeBoundaryDifferenceSchema:
    prev_ok = prev_seg.mask is not None and prev_seg.is_reliable
    curr_ok = curr_seg.mask is not None and curr_seg.is_reliable

    p_area, p_circ, p_sol, p_asp = _contour_metrics(prev_seg.contour if prev_seg.mask is not None else None)
    c_area, c_circ, c_sol, c_asp = _contour_metrics(curr_seg.contour if curr_seg.mask is not None else None)

    if not prev_ok or not curr_ok:
        return ShapeBoundaryDifferenceSchema(
            status="not_assessable",
            previous_segmentation_status=prev_seg.status,
            current_segmentation_status=curr_seg.status,
            previous_preprocess_scale=_safe_float(previous_preprocess_scale, 4),
            current_preprocess_scale=_safe_float(current_preprocess_scale, 4),
            reason=(
                "Shape and boundary comparison is not assessable because the candidate region "
                "could not be reliably localized in one or both photographs."
            ),
        )

    aligned_area_ratio: float | None = None
    mask_iou: float | None = None
    if alignment_reliable and not mask_clipped and aligned_prev_mask is not None and curr_seg.mask is not None:
        p_bin = aligned_prev_mask > 0
        c_bin = curr_seg.mask > 0
        p_cnt = int(np.count_nonzero(p_bin))
        c_cnt = int(np.count_nonzero(c_bin))
        if p_cnt > 0:
            aligned_area_ratio = float(c_cnt) / float(p_cnt)
        union = int(np.count_nonzero(p_bin | c_bin))
        if union > 0:
            mask_iou = float(np.count_nonzero(p_bin & c_bin)) / float(union)

    circ_delta = (c_circ - p_circ) if (c_circ is not None and p_circ is not None) else None
    sol_delta = (c_sol - p_sol) if (c_sol is not None and p_sol is not None) else None
    asp_delta = (c_asp - p_asp) if (c_asp is not None and p_asp is not None) else None

    if mask_clipped:
        shape_status = "not_assessable"
        reason = clip_reason
    elif not alignment_reliable:
        shape_status = "limited"
        reason = "Unreliable alignment; spatial overlap metrics omitted."
    else:
        shape_status = "measured"
        reason = None

    return ShapeBoundaryDifferenceSchema(
        status=shape_status,
        previous_segmentation_status=prev_seg.status,
        current_segmentation_status=curr_seg.status,
        previous_area_px2=_safe_float(p_area, 1),
        current_area_px2=_safe_float(c_area, 1),
        aligned_area_ratio=_safe_float(aligned_area_ratio, 3),
        previous_circularity=_safe_float(p_circ, 4),
        current_circularity=_safe_float(c_circ, 4),
        circularity_delta=_safe_float(circ_delta, 4),
        previous_solidity=_safe_float(p_sol, 4),
        current_solidity=_safe_float(c_sol, 4),
        solidity_delta=_safe_float(sol_delta, 4),
        previous_aspect_ratio=_safe_float(p_asp, 4),
        current_aspect_ratio=_safe_float(c_asp, 4),
        aspect_ratio_delta=_safe_float(asp_delta, 4),
        mask_iou_after_alignment=_safe_float(mask_iou, 4),
        mask_clipped_after_alignment=mask_clipped,
        previous_preprocess_scale=_safe_float(previous_preprocess_scale, 4),
        current_preprocess_scale=_safe_float(current_preprocess_scale, 4),
        reason=reason,
    )


def _encode_png_b64(image_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ImageProcessingError(
            code="ARTIFACT_ENCODING_FAILED",
            message="Failed to encode comparison visualization artifact.",
            status_code=500,
        )
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _stamp_banner(image_bgr: np.ndarray, title: str, subtitle: str | None = None) -> np.ndarray:
    """Add a clean educational header/footer banner onto a visualization copy (never mutates original)."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    bar_h = 28
    top = np.full((bar_h, w, 3), (24, 32, 46), dtype=np.uint8)
    cv2.putText(
        top,
        title[:60],
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (235, 244, 255),
        1,
        cv2.LINE_AA,
    )
    if subtitle:
        bottom = np.full((24, w, 3), (38, 22, 18), dtype=np.uint8)
        cv2.putText(
            bottom,
            subtitle[:85],
            (8, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (253, 214, 150),
            1,
            cv2.LINE_AA,
        )
        return np.vstack([top, canvas, bottom])
    return np.vstack([top, canvas])


def _resize_for_panel(image_bgr: np.ndarray, target_h: int = 360) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((target_h, target_h, 3), dtype=np.uint8)
    scale = target_h / float(h)
    new_w = max(64, int(round(w * scale)))
    return cv2.resize(image_bgr, (new_w, target_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def _generate_artifacts(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    aligned_prev_bgr: np.ndarray | None,
    diff_map: np.ndarray | None,
    overlap_mask: np.ndarray | None = None,
) -> ComparisonArtifactsSchema:
    """Create clearly labeled comparison visualizations without altering original images."""
    prev_copy = _stamp_banner(prev_bgr, "PREVIOUS RECORD")
    curr_copy = _stamp_banner(curr_bgr, "CURRENT RECORD")

    aligned_b64: str | None = None
    overlay_b64: str | None = None
    diff_b64: str | None = None
    invalid_overlap_masked = False

    panels: list[np.ndarray] = [
        _resize_for_panel(prev_copy),
        _resize_for_panel(curr_copy),
    ]

    if aligned_prev_bgr is not None:
        aligned_vis = aligned_prev_bgr.copy()
        if overlap_mask is not None:
            aligned_vis[~overlap_mask] = _INVALID_OVERLAP_GRAY_BGR
            invalid_overlap_masked = True
        aligned_labeled = _stamp_banner(
            aligned_vis,
            "ALIGNED PREVIOUS",
            "Gray = outside overlap (invalid)" if invalid_overlap_masked else None,
        )
        aligned_b64 = _encode_png_b64(aligned_labeled)

        # Blend ONLY inside valid overlap; outside overlap retain neutral gray instead of black border bleed (M1).
        overlay = cv2.addWeighted(aligned_prev_bgr, 0.5, curr_bgr, 0.5, 0)
        if overlap_mask is not None:
            overlay[~overlap_mask] = _INVALID_OVERLAP_GRAY_BGR
        overlay_labeled = _stamp_banner(
            overlay,
            "OVERLAY (50/50 BLEND)",
            "Gray=no overlap | Photographic only, not medical change",
        )
        overlay_b64 = _encode_png_b64(overlay_labeled)
        panels.append(_resize_for_panel(overlay_labeled))

    if diff_map is not None:
        scaled = np.clip((diff_map / 40.0) * 255.0, 0, 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
        if overlap_mask is not None:
            heatmap[~overlap_mask] = _INVALID_OVERLAP_GRAY_BGR
            invalid_overlap_masked = True
        diff_labeled = _stamp_banner(
            heatmap,
            "PHOTOGRAPHIC DIFFERENCE (Lab dE)",
            "Gray=invalid/no overlap | NOT confirmed biological change",
        )
        diff_b64 = _encode_png_b64(diff_labeled)
        panels.append(_resize_for_panel(diff_labeled))

    # Build a clean horizontal composite panel with matching heights
    max_h = max(p.shape[0] for p in panels)
    normalized_panels = []
    for p in panels:
        if p.shape[0] < max_h:
            pad = np.full((max_h - p.shape[0], p.shape[1], 3), (15, 23, 42), dtype=np.uint8)
            p = np.vstack([p, pad])
        normalized_panels.append(p)
    composite_body = np.hstack(normalized_panels)
    composite = _stamp_banner(
        composite_body,
        "DERMAGUARD AI — PHOTOGRAPHIC COMPARISON",
        ARTIFACT_LABEL,
    )

    return ComparisonArtifactsSchema(
        previous_png_b64=_encode_png_b64(prev_copy),
        current_png_b64=_encode_png_b64(curr_copy),
        aligned_png_b64=aligned_b64,
        overlay_png_b64=overlay_b64,
        difference_png_b64=diff_b64,
        composite_png_b64=_encode_png_b64(composite),
        invalid_overlap_masked=invalid_overlap_masked,
        label=ARTIFACT_LABEL,
    )


def _classify_reliability(
    *,
    prev_quality_status: str,
    curr_quality_status: str,
    prev_seg_reliable: bool,
    curr_seg_reliable: bool,
    alignment: AlignmentReportSchema,
    lighting_diff: bool,
    scale_diff: bool,
    resolution_diff: bool,
) -> tuple[ComparisonReliability, list[str]]:
    """Deterministically classify photographic comparison reliability (NOT medical certainty)."""
    reasons: list[str] = []

    if prev_quality_status == "poor" or curr_quality_status == "poor":
        reasons.append("One or both photographs failed computational image-quality checks ('poor').")
    if not alignment.is_reliable:
        reasons.append(f"Image alignment was {alignment.status}: {alignment.reason or 'unreliable correspondence.'}")
    if not prev_seg_reliable or not curr_seg_reliable:
        reasons.append("The candidate region could not be reliably segmented in one or both images.")

    if (
        prev_quality_status == "poor"
        or curr_quality_status == "poor"
        or not alignment.is_reliable
        or not prev_seg_reliable
        or not curr_seg_reliable
    ):
        return "unreliable", list(dict.fromkeys(reasons))

    if prev_quality_status == "fair" or curr_quality_status == "fair":
        reasons.append("One or both photographs received a 'fair' image-quality assessment.")
    if lighting_diff:
        reasons.append("Notable global lighting/luminance difference detected between photographs.")
    if scale_diff:
        reasons.append("Estimated framing scale difference detected between photographs.")
    if resolution_diff:
        reasons.append("Substantial resolution difference between the original photographs.")
    if alignment.warnings:
        reasons.extend(alignment.warnings)

    if reasons:
        return "limited", list(dict.fromkeys(reasons))

    return (
        "reliable",
        [
            "Both photographs passed computational quality heuristics, segmentation succeeded, "
            "and geometric alignment met plausibility thresholds. This rating reflects photographic "
            "comparability only, not medical certainty."
        ],
    )


def _summarize_quality(record_id: str, validated: ValidatedImage, quality) -> ComparisonImageQualitySummary:
    return ComparisonImageQualitySummary(
        record_id=record_id,
        overall_status=quality.overall_status,
        blur_status=quality.blur.status,
        blur_variance=round(float(quality.blur.laplacian_variance), 2),
        brightness_status=quality.brightness.status,
        brightness_mean=round(float(quality.brightness.mean), 2),
        illumination_status=quality.illumination.status,
        width=validated.metadata.width,
        height=validated.metadata.height,
        detected_format=validated.metadata.detected_format,
        sha256=validated.metadata.sha256,
        warnings=list(validated.metadata.warnings) + list(quality.warnings),
    )


def compare_lesion_images_sync(
    *,
    previous_bytes: bytes,
    previous_filename: str | None,
    previous_content_type: str | None,
    current_bytes: bytes,
    current_filename: str | None,
    current_content_type: str | None,
    metadata: ComparisonRequestMetadata,
    authenticated_user_id: str | None,
    validation_limits: ImageValidationLimits,
    quality_thresholds: QualityThresholds,
    preprocess_max_dimension: int = 1024,
    include_artifacts: bool = True,
) -> LongitudinalComparisonResponseData:
    """Validate, cautiously align, and compare two images belonging to the same confirmed lesion."""
    # 1. Hard verification gate (never delegated to LLM or similarity).
    verify_same_lesion_comparison(
        ComparisonVerificationInput(
            authenticated_user_id=authenticated_user_id,
            lesion_id=metadata.lesion_id,
            previous_record_id=metadata.previous_record_id,
            current_record_id=metadata.current_record_id,
            user_confirmed_same_lesion=metadata.user_confirmed_same_lesion,
            previous_lesion_id=metadata.previous_lesion_id,
            current_lesion_id=metadata.current_lesion_id,
            previous_user_id=metadata.previous_user_id,
            current_user_id=metadata.current_user_id,
        )
    )

    # 2. Reuse Phase 3 validation & decoding for both images independently.
    prev_validated = validate_and_decode_image(
        previous_bytes,
        limits=validation_limits,
        filename=previous_filename,
        content_type=previous_content_type,
    )
    curr_validated = validate_and_decode_image(
        current_bytes,
        limits=validation_limits,
        filename=current_filename,
        content_type=current_content_type,
    )

    # 3. Reuse Phase 3 image-quality heuristics.
    prev_quality = assess_image_quality(prev_validated.image_bgr, thresholds=quality_thresholds)
    curr_quality = assess_image_quality(curr_validated.image_bgr, thresholds=quality_thresholds)

    prev_q_summary = _summarize_quality(metadata.previous_record_id, prev_validated, prev_quality)
    curr_q_summary = _summarize_quality(metadata.current_record_id, curr_validated, curr_quality)

    # 4. Preprocess copies (originals remain untouched).
    prev_prep = preprocess_image(
        prev_validated.image_bgr,
        max_dimension=preprocess_max_dimension,
        convert_to_rgb=False,
    )
    curr_prep = preprocess_image(
        curr_validated.image_bgr,
        max_dimension=preprocess_max_dimension,
        convert_to_rgb=False,
    )
    prev_bgr = prev_prep.image_bgr
    curr_bgr = curr_prep.image_bgr

    warnings: list[str] = []
    unavailable_measurements: list[str] = []
    for w in prev_q_summary.warnings:
        warnings.append(f"Previous image: {w}")
    for w in curr_q_summary.warnings:
        warnings.append(f"Current image: {w}")

    # Resolution difference check based on original dimensions.
    prev_max_dim = max(prev_validated.metadata.width, prev_validated.metadata.height)
    curr_max_dim = max(curr_validated.metadata.width, curr_validated.metadata.height)
    res_ratio_diff = abs(curr_max_dim - prev_max_dim) / float(max(prev_max_dim, curr_max_dim, 1))
    resolution_diff = res_ratio_diff > _RESOLUTION_DIFF_RATIO_THRESHOLD
    if resolution_diff:
        warnings.append(
            f"Original resolution differs substantially ({prev_validated.metadata.width}x{prev_validated.metadata.height} "
            f"vs {curr_validated.metadata.width}x{curr_validated.metadata.height})."
        )

    poor_quality = prev_quality.overall_status == "poor" or curr_quality.overall_status == "poor"

    # 5. Alignment (skip when either image failed quality check).
    if poor_quality:
        aligned_prev_bgr = None
        homography = None
        alignment = AlignmentReportSchema(
            status="skipped",
            method=ALIGNMENT_METHOD,
            is_reliable=False,
            reason="Alignment skipped because one or both photographs failed image-quality checks ('poor').",
            warnings=["Poor image quality prevents reliable feature matching and alignment."],
        )
        prev_seg = segment_lesion_region(prev_bgr)
        curr_seg = segment_lesion_region(curr_bgr)
    else:
        aligned_prev_bgr, homography, alignment = align_lesion_images(prev_bgr, curr_bgr)
        prev_seg = segment_lesion_region(prev_bgr)
        curr_seg = segment_lesion_region(curr_bgr)

    warnings.extend(alignment.warnings)

    # 6. Warp previous lesion mask into current frame only when alignment succeeded reliably.
    aligned_prev_mask: np.ndarray | None = None
    mask_clipped = False
    clip_reason: str | None = None
    if alignment.is_reliable and homography is not None and prev_seg.mask is not None:
        aligned_prev_mask = cv2.warpPerspective(
            prev_seg.mask,
            homography,
            (curr_bgr.shape[1], curr_bgr.shape[0]),
            flags=cv2.INTER_NEAREST,
        )
        mask_clipped, clip_reason = _detect_mask_clipping(
            prev_seg.mask if prev_seg.is_reliable else None,
            aligned_prev_mask if prev_seg.is_reliable else None,
            homography,
            (curr_bgr.shape[0], curr_bgr.shape[1]),
        )
        if mask_clipped and clip_reason:
            warnings.append(clip_reason)

    # 7. Color and lighting analysis (background-referenced & gamut-clamped, M2).
    color_diff, diff_map, overlap_mask = _compute_color_differences(
        prev_bgr,
        curr_bgr,
        aligned_prev_bgr,
        homography,
        prev_seg.mask if prev_seg.is_reliable else None,
        curr_seg.mask if curr_seg.is_reliable else None,
        aligned_prev_mask=aligned_prev_mask if prev_seg.is_reliable else None,
    )
    if color_diff.reason:
        warnings.append(color_diff.reason)
    lighting_diff = (
        color_diff.global_luminance_delta_l is not None
        and abs(color_diff.global_luminance_delta_l) >= _LIGHTING_SHIFT_DELTA_L
    )
    if lighting_diff:
        warnings.append(
            f"Global luminance difference (delta L* = {color_diff.global_luminance_delta_l:+.1f}) "
            "detected; lighting or exposure differences likely affect visual appearance."
        )

    scale_diff = (
        alignment.estimated_scale_ratio is not None
        and abs(alignment.estimated_scale_ratio - 1.0) > _SCALE_DIFF_RATIO_THRESHOLD
    )

    shape_diff = _compute_shape_differences(
        prev_seg,
        curr_seg,
        aligned_prev_mask,
        alignment_reliable=alignment.is_reliable,
        mask_clipped=mask_clipped,
        clip_reason=clip_reason,
        previous_preprocess_scale=prev_prep.metadata.scale_factor,
        current_preprocess_scale=curr_prep.metadata.scale_factor,
    )

    # Record unavailable measurements honestly (never fabricate).
    if color_diff.status in ("not_assessable", "unavailable"):
        unavailable_measurements.append("Spatial pixel-wise color difference map (normalized Lab dE)")
    if color_diff.region_mean_delta_e is None:
        unavailable_measurements.append("Segmented region mean Lab color delta (delta L*, delta a*, delta b*)")
    if shape_diff.status in ("not_assessable", "unavailable"):
        unavailable_measurements.append("Shape, border, and uncalibrated pixel-area differences")
    elif shape_diff.mask_iou_after_alignment is None:
        unavailable_measurements.append("Aligned region overlap (IoU) and aligned area ratio")

    observations: list[str] = []
    if alignment.is_reliable:
        observations.append(
            f"ORB+RANSAC alignment succeeded with {alignment.inlier_matches} inliers "
            f"(ratio {alignment.inlier_ratio})."
        )
    else:
        observations.append(
            f"Geometric alignment was {alignment.status}: {alignment.reason or 'unreliable correspondence.'}"
        )
    if color_diff.normalized_difference_mean_delta_e is not None:
        observations.append(
            f"Lighting-compensated photographic Lab dE mean: {color_diff.normalized_difference_mean_delta_e:.2f} "
            f"(p95: {color_diff.normalized_difference_p95_delta_e:.2f})."
        )
    if shape_diff.circularity_delta is not None:
        observations.append(
            f"Uncalibrated contour circularity difference: {shape_diff.circularity_delta:+.4f}."
        )
    if unavailable_measurements:
        observations.append("One or more visual measurements were marked unavailable due to reliability limits.")

    reliability, reliability_reasons = _classify_reliability(
        prev_quality_status=prev_quality.overall_status,
        curr_quality_status=curr_quality.overall_status,
        prev_seg_reliable=prev_seg.is_reliable,
        curr_seg_reliable=curr_seg.is_reliable,
        alignment=alignment,
        lighting_diff=lighting_diff,
        scale_diff=scale_diff,
        resolution_diff=resolution_diff,
    )

    artifacts: ComparisonArtifactsSchema | None = None
    if include_artifacts:
        artifacts = _generate_artifacts(
            prev_bgr,
            curr_bgr,
            aligned_prev_bgr,
            diff_map,
            overlap_mask=overlap_mask,
        )

    comparison_id = metadata.comparison_id or f"cmp_{uuid.uuid4().hex[:16]}"
    timestamp = datetime.now(timezone.utc).isoformat()

    return LongitudinalComparisonResponseData(
        comparison_id=comparison_id,
        lesion_id=metadata.lesion_id,
        previous_record_id=metadata.previous_record_id,
        current_record_id=metadata.current_record_id,
        comparison_timestamp=timestamp,
        user_confirmed_same_lesion=True,
        reliability=reliability,
        reliability_reasons=reliability_reasons,
        previous_image_quality=prev_q_summary,
        current_image_quality=curr_q_summary,
        alignment=alignment,
        detected_differences=PhotographicDifferencesSchema(
            scale_difference_detected=scale_diff,
            resolution_difference_detected=resolution_diff,
            lighting_difference_detected=lighting_diff,
            color_difference=color_diff,
            shape_boundary_difference=shape_diff,
            summary_observations=observations,
        ),
        unavailable_measurements=list(dict.fromkeys(unavailable_measurements)),
        warnings=list(dict.fromkeys(warnings)),
        limitations=list(DEFAULT_COMPARISON_LIMITATIONS),
        artifacts=artifacts,
        disclaimer=AGENT_EDUCATIONAL_DISCLAIMER,
    )
