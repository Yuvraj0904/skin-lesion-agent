# DermaGuard AI — Python Image Processing Module (`agent-service`)

Phase 3 implements the modular OpenCV and NumPy image-processing module inside the existing FastAPI `agent-service`. It provides image validation, computational quality assessment, aspect-ratio-preserving preprocessing, classical segmentation, and experimental image-space visual feature analysis.

> **Scientific & Medical Disclaimer:** This module is strictly an educational, computational image-analysis component for the DermaGuard AI risk-awareness project. It is **not** a medical device, does **not** diagnose skin cancer, does **not** classify lesions as benign or malignant, does **not** fabricate clinical ABCD scores, and does **not** estimate physical lesion size without a validated scale reference or camera calibration.

---

## 1. Module Architecture

```text
agent-service/app/
├── api/
│   ├── dependencies.py             # Shared FastAPI dependencies (settings, query validation, image executor)
│   ├── exceptions.py               # Centralized non-leaking JSON error handlers (incl. ImageProcessingError)
│   ├── middleware.py               # Request IDs, streamed body-size caps, asyncio timeout, rate limits, headers
│   └── routes/
│       ├── health.py               # GET /health (canonical service health endpoint)
│       └── images.py               # POST /api/v1/images/{quality,preprocess,features}
├── config/
│   ├── logging.py                  # Structured redacting JSON logging
│   └── settings.py                 # Centralized Pydantic v2 configuration & image invariants
├── schemas/
│   ├── common.py                   # ApiSuccessResponse[T] and ErrorResponse
│   ├── health.py                   # Health endpoint schemas
│   └── images.py                   # Strict Pydantic v2 (extra="forbid") image-processing schemas
├── services/
│   ├── health_service.py           # Health status builder
│   └── image_processing_service.py # Bounded worker pool, chunked reader, shared validation pipeline
├── tools/
│   ├── image_exceptions.py         # Domain exception class (ImageProcessingError)
│   ├── image_validation.py         # Magic bytes, header dimension guards, format consistency, OpenCV decode
│   ├── image_quality.py            # Blur, brightness/exposure, and 3x3 illumination heuristics
│   ├── image_preprocessing.py      # Aspect-preserving downscale and explicit BGR/RGB handling
│   ├── image_segmentation.py       # Classical Lab border-delta-E + Otsu segmentation
│   └── image_features.py           # Experimental asymmetry, border, color, shape, and pixel-area metrics
├── utils/
│   └── redaction.py                # Secret redaction and path sanitization
└── factory.py                      # FastAPI application factory & executor lifespan shutdown
```

Processing pipeline:
1. `RequestGuardMiddleware` validates `Content-Length` / streamed bytes against `max_request_bytes` (`max_upload_bytes + max_multipart_overhead_bytes`), assigns `X-Request-Id`, applies security headers, and enforces `request_timeout_seconds`.
2. `InMemoryRateLimitMiddleware` enforces per-client sliding-window rate limits.
3. `read_upload_bounded()` reads multipart file bytes in fixed `64 KiB` chunks and enforces `max_upload_bytes`.
4. `BoundedImageExecutor` enforces bounded admission (`IMAGE_PROCESSING_MAX_WORKERS + IMAGE_PROCESSING_MAX_QUEUE`), keeps each slot occupied until its worker future genuinely completes (or is cancelled prior to starting), rejects excess load immediately with `503 SERVICE_BUSY`, and synchronizes shutdown with submission to return `503 SERVICE_UNAVAILABLE`.
5. `validate_and_decode_image()` validates magic bytes, declared extension/MIME consistency, header dimensions/pixel limits, PNG chunk framing/CRCs/IDAT/trailing bytes, JPEG EOI marker, header-vs-decoded dimension equality, and safely decodes into a read-only 3-channel `uint8` BGR array.
6. Downstream tool computes quality, preprocessing metadata, or experimental segmentation + visual features and returns a strict `ApiSuccessResponse[T]` JSON payload.

---

## 2. Dependencies Added

Declared in `requirements.txt` and locked in `requirements.lock` (verified on Python `3.14.7`):

- `opencv-python-headless==5.1.0.95`
- `numpy==2.5.5`
- `python-multipart==0.0.37`

---

## 3. Configuration Values and Defaults

All new settings are optional environment variables in `app/config/settings.py`:

| Variable | Default | Bounds | Purpose |
| :--- | :--- | :--- | :--- |
| `MAX_UPLOAD_SIZE_MB` | `10` | `1..50` | Maximum raw uploaded image file size (existing setting). |
| `MAX_MULTIPART_OVERHEAD_BYTES` | `65536` | `0..1048576` | Framing allowance added above `max_upload_bytes` for `RequestGuardMiddleware`. |
| `IMAGE_MIN_DIMENSION` | `16` | `1..512` | Minimum image width and height in pixels. |
| `IMAGE_MAX_DIMENSION` | `4096` | `64..16384` | Maximum image width or height in pixels (checked from header before decode). |
| `IMAGE_MAX_PIXELS` | `16000000` | `4096..100000000` | Maximum total pixel count (`width * height`, decompression-bomb protection). |
| `IMAGE_PREPROCESS_MAX_DIMENSION` | `1024` | `64..4096` | Longest-side target for aspect-preserving downscaling (never upscales). |
| `IMAGE_PROCESSING_MAX_WORKERS` | `2` | `1..16` | Maximum concurrent CPU-bound image worker threads. |
| `IMAGE_PROCESSING_MAX_QUEUE` | `4` | `0..64` | Maximum finite queued jobs waiting for worker threads before returning `503 SERVICE_BUSY`. |
| `IMAGE_BLUR_THRESHOLD` | `100.0` | `> 0` | Laplacian variance below this is classified as `severely_blurred` (`poor`). |
| `IMAGE_BLUR_WARNING_THRESHOLD` | `200.0` | `> 0` | Laplacian variance below this is classified as `soft_focus` (`warning`). |
| `IMAGE_BRIGHTNESS_DARK_THRESHOLD` | `55.0` | `0 <= v < 255` | Mean grayscale intensity below this triggers `too_dark`. |
| `IMAGE_BRIGHTNESS_BRIGHT_THRESHOLD` | `205.0` | `0 < v <= 255` | Mean grayscale intensity above this triggers `too_bright`. |
| `IMAGE_UNDEREXPOSED_RATIO_THRESHOLD` | `0.15` | `0 < v <= 1` | Fraction of pixels `<= 15` above which `too_dark` triggers. |
| `IMAGE_OVEREXPOSED_RATIO_THRESHOLD` | `0.15` | `0 < v <= 1` | Fraction of pixels `>= 245` above which `too_bright` triggers. |
| `IMAGE_ILLUMINATION_STD_THRESHOLD` | `35.0` | `> 0` | 3x3 regional mean std above this flags `uneven` illumination. |
| `IMAGE_ILLUMINATION_RANGE_THRESHOLD` | `85.0` | `> 0` | 3x3 regional mean max-min range above this flags `uneven` illumination. |

---

## 4. Supported Formats & Limits

Although the installed OpenCV `5.1.0` build can encode/decode additional legacy formats (such as BMP and TIFF), `agent-service` restricts accepted uploads to:

- **JPEG** (`.jpg`, `.jpeg`, `image/jpeg`, `image/jpg`) — verifies EOI marker (`0xFF 0xD9`) and header-vs-decoded dimension equality.
- **PNG** (`.png`, `image/png`, `image/x-png`) — includes pure-Python chunk framing, CRC-32 validation, `IHDR`/`IDAT`/`IEND` checks, duplicate-`IHDR` rejection, and trailing-byte rejection before OpenCV decoding.
- **WebP** (`.webp`, `image/webp`) — verifies header-vs-decoded dimension equality.

Rejected uploads include:
- Empty files (`400 EMPTY_FILE`)
- Corrupted or truncated files (`400 CORRUPTED_IMAGE`)
- Unsupported formats (`415 UNSUPPORTED_FORMAT`)
- Misleading filename extensions or `Content-Type` headers that disagree with detected magic bytes (`415 FORMAT_MISMATCH`)
- Oversized requests/uploads (`413 PAYLOAD_TOO_LARGE` at middleware or `413 FILE_TOO_LARGE` at bounded upload reader)
- Images below `IMAGE_MIN_DIMENSION` or above `IMAGE_MAX_DIMENSION` (`400 INVALID_IMAGE_DIMENSIONS`)
- Images exceeding `IMAGE_MAX_PIXELS` (`413 IMAGE_PIXELS_EXCEEDED`)

Application code does **not** explicitly persist uploaded images or write them to application-managed storage, and decoded arrays passed to analysis tools are marked read-only (`write=False`). Note that Starlette's default `MultiPartParser` may temporarily spool multipart uploads exceeding `1 MiB` (`spool_max_size`) to an operating-system temporary file before the bounded application reader consumes them.

---

## 5. API Endpoints

All three endpoints accept `multipart/form-data` with a required `file` field, forbid unexpected query parameters (`422 VALIDATION_ERROR`), and return `ApiSuccessResponse[T]`.

### `POST /api/v1/images/quality`
Returns `ApiSuccessResponse[ImageQualityData]` containing:
- `validation`: detected format, size, SHA-256 digest, dimensions, channels, bit depth, alpha flag, warnings.
- `overall_status`: `"acceptable" | "fair" | "poor"`.
- `blur`: `status`, `laplacian_variance`, `finding`.
- `brightness`: `status`, `mean`, `median`, `std`, `min_value`, `max_value`, `underexposed_ratio`, `overexposed_ratio`, `finding`.
- `illumination`: `status`, `grid_rows`, `grid_cols`, `regional_means` (9 values), `regional_mean_std`, `regional_mean_range`, `coefficient_of_variation`, `finding`.
- `warnings`, `analyzed_width`, `analyzed_height`, `downscaled_for_analysis`, `thresholds_used`, `processing_time_ms`, and `disclaimer`.

---

## 6. Phase 5 — Historical Retrieval & Longitudinal Image Comparison

- **No Direct MongoDB Access**: `BackendProvidedHistoryRepository` (`app/services/history_repository.py`) accepts strictly backend-authorized records and enforces user ownership and stable `lesion_id` scoping independently of Gemini.
- **Endpoint**: `POST /api/v1/comparisons/compare` (protected by `X-Internal-Service-Token` and `X-Authenticated-User-Id`). Accepts `previous_file`, `current_file`, `metadata` JSON (`ComparisonRequestMetadata`), and `include_artifacts`.
- **Same-Lesion Gate**: Rejects any request missing explicit `user_confirmed_same_lesion=true`, valid distinct record IDs, matching `user_id`, or matching `lesion_id`.
- **Alignment & Limitations**: Uses cautious ORB + BFMatcher + Lowe ratio + RANSAC homography (`app/tools/image_comparison.py`). Alignment is rejected or marked `unreliable` when feature count, inlier ratio, determinant, scale, convexity, area ratio, aspect distortion, or perspective tilt fail conservative thresholds. Successful mathematical alignment does **not** prove two photographs depict the same lesion.
- **Reliability Classification**:
  - `reliable`: both images pass quality heuristics, segmentation succeeded, and alignment met plausibility thresholds.
  - `limited`: fair quality, single-image segmentation limit, lighting/scale/resolution differences, or rotation warnings remain.
  - `unreliable`: poor image quality, failed/implausible alignment, or both segmentations unreliable.
- **Disclaimer**: Visualizations are stamped `PHOTOGRAPHIC DIFFERENCE ONLY — NOT CONFIRMED BIOLOGICAL CHANGE`. Measurements that cannot be computed reliably are returned as `not_assessable` / `unavailable` rather than fabricated.
- **Testing**: `pytest tests -k "not gemini_live" -v` (includes `tests/test_image_comparison.py` covering verification, alignment, lighting/scale/poor quality, endpoint auth, and LangGraph integration).

### `POST /api/v1/images/preprocess`
Returns `ApiSuccessResponse[ImagePreprocessData]` containing metadata only (no raw pixel arrays):
- `validation`
- Original and output dimensions, channels, aspect ratios, `aspect_ratio_delta`
- `was_resized`, `scale_factor`, `resize_strategy`, `interpolation`
- `original_color_space` (`"BGR"`), `output_color_space` (`"RGB"`), `channel_order_converted`
- `original_preserved` (`true`)
- `normalization_range` (`[0.0, 1.0]`), `rgb_channel_means_normalized`, `rgb_channel_stds_normalized`
- `processing_time_ms`

### `POST /api/v1/images/features`
Returns `ApiSuccessResponse[ImageFeaturesData]` containing:
- `validation`
- `overall_reliability`: `"experimental_computed" | "unreliable_segmentation" | "unavailable"`
- `segmentation`: `status` (`"succeeded" | "unreliable" | "failed"`), `method`, `is_reliable`, `mask_pixel_count`, `image_area_fraction`, `border_touch_fraction`, `foreground_background_delta_e`, `competing_regions_detected`, `failure_reason`.
- `asymmetry`: principal-axis alignment + horizontal/vertical/combined flip XOR/UNION index (`[0.0, 1.0]`).
- `border`: contour area (`px^2`), perimeter (`px`), convex hull area/perimeter, circularity, solidity, convexity.
- `color_variation`: CIE Lab (`L*`, `a*`, `b*`) channel statistics, circular HSV hue mean/variance, HSV `S`/`V` stats, RMS Lab spread, and count of coarse quantized Lab bins occupying `>= 2%` of mask pixels.
- `shape`: bounding box (`px`), `bbox_aspect_ratio`, `extent`, `equivalent_diameter_px`, ellipse-fit `major_axis_px`/`minor_axis_px`/`elongation_ratio`, `unit: "px"`.
- `area`: `pixel_area`, `contour_area_px2`, `image_total_pixels`, `image_area_fraction`, `area_unit: "px^2"`, `physical_scale_calibrated: false`, `physical_area_mm2: null`, `physical_diameter_mm: null`, `calibration_note`.
- `warnings`, `analyzed_width`, `analyzed_height`, `was_downscaled_for_analysis`, `processing_time_ms`, and `disclaimer`.

---

## 6. Algorithms and Heuristics

- **Quality heuristics**:
  - *Blur*: variance of `cv2.Laplacian(gray, cv2.CV_64F)` (large images downscaled to `IMAGE_PREPROCESS_MAX_DIMENSION` using `INTER_AREA` to bound transient memory).
  - *Brightness*: grayscale summary stats plus shadow-clipping ratio (`<= 15`) and highlight-clipping ratio (`>= 245`).
  - *Illumination*: `3x3` spatial grid mean brightness std, max-min range, and coefficient of variation.
  - Thresholds are configurable computational heuristics and are **not** clinically validated.
- **Preprocessing**:
  - Downscale-only resizing preserving original aspect ratio (`cv2.INTER_AREA` when `max(w, h) > max_dimension`).
  - Explicit `BGR -> RGB` conversion (`cv2.COLOR_BGR2RGB`) only when requested; input arrays remain unmutated.
- **Segmentation (`lab_border_delta_e_otsu_v1`)**:
  - Converts BGR to standard CIE Lab scale (`L* in [0, 100]`, `a*, b* in [-128, 127]`).
  - Computes median outer-border (`5%` margin) reference color and per-pixel CIE76 `ΔE*` distance.
  - Applies Gaussian smoothing (`5x5`), clips upper normalization robustly via `min(max_smoothed, max(p99, 25.0))` so small high-contrast artifacts do not suppress lower-contrast regions, runs Otsu thresholding, and applies elliptical morphological open/close cleanup.
  - Rejects (`failed`) uniform/low-contrast images, degenerate masks, tiny (`< 0.5%`) or frame-filling (`> 85%`) masks, and weak foreground/background separation (`< 5.0 ΔE*`). Reports `foreground_background_delta_e: null` when separation was not measured.
  - Flags (`unreliable`) contours touching `> 25%` of frame borders, individual competing regions `>= 40%` of primary area, or aggregate secondary regions `>= 50%` of primary area.
- **Visual features**:
  - Establishes a single canonical mask + contour source of truth derived from the validated mask; mismatched or invalid caller-supplied contours downgrade `overall_reliability` to `unreliable_segmentation` and mark measurements `low_confidence`.
  - When segmentation `failed`, all feature sections return `status: "unavailable"` with `null` numeric values.
  - `overall_reliability` never reports `experimental_computed` when any feature group is `unavailable`.
  - Asymmetry aligns around the actual mask centroid (`cx, cy`); when second-order covariance is isotropic (ambiguous principal axis such as circles, squares, or rotated 4-fold symmetric shapes), `principal_axis_angle_deg` is `null` and candidate axes `[0°, 85°]` are scanned in `5°` steps.
  - Circular HSV hue statistics exclude achromatic/near-achromatic pixels (`S < 25/255`) and return `null` circular mean when hue is unavailable or opposite hues cancel out.
  - Feature analysis runs on the aspect-preserving downscaled BGR image (avoiding an extra RGB copy).

---

## 7. Known Limitations

- Image quality heavily affects downstream computational measurements.
- Classical border-referenced Lab + Otsu segmentation may fail or degrade with uneven lighting, shadows, skin-tone variation, low lesion contrast, hair occlusion, ruler markings, or busy backgrounds.
- All geometric measurements depend directly on the segmentation mask.
- Color measurements depend on illumination, white balance, and camera sensor response.
- Asymmetry, border, color, and shape numbers are experimental computational observations, not clinical evaluations or diagnoses.
- Pixel area/diameter values cannot be converted to millimeters without a valid physical scale reference or camera calibration.
- `asyncio.wait_for` timeouts cannot preempt synchronous C++ OpenCV execution already in progress; bounded admission, strict pixel/dimension caps, and cooperative cancellation mitigate resource exhaustion.
- Checking the JPEG EOI marker (`0xFF 0xD9`) catches truncated JPEGs and trailing garbage, but OpenCV/`libjpeg` may still silently recover from certain mid-stream bit errors inside a structurally terminated JPEG.
- Starlette's default `MultiPartParser` spools multipart uploads larger than `1 MiB` to OS temporary files prior to `read_upload_bounded()`; application code does not persist images to disk.

---

## 8. Running Tests

From `agent-service/`:

```powershell
# Activate virtual environment if needed
.\.venv\Scripts\python.exe -m pytest -v
```

All image tests use deterministic synthetic NumPy/OpenCV fixtures in `tests/image_fixtures.py` with no external image downloads.

---

## 9. Consumption by Later Phases

Future workflow and backend integration phases can call these endpoints (or import the pure functions in `app/tools/` directly inside orchestrated workflows) to:
- Gate poor-quality images before expensive downstream processing using `overall_status` and `warnings`.
- Reuse aspect-preserving preprocessing metadata and `validation.sha256` fingerprints for integrity checks.
- Consume experimental `segmentation` status and `overall_reliability` flags explicitly so unavailable or `low_confidence` observations are never presented as reliable findings.

---

## 10. Phase 4 — Agentic AI Orchestration (`POST /agent/analyze`)

Phase 4 adds a single central Gemini orchestrator powered by **LangGraph** (`StateGraph` + `ToolNode`) and **LangChain Core** (`langchain-google-genai`), dynamically selecting among **exactly seven specialized tools** at runtime.

### Architecture
- `app/agents/prompts.py` — centralized, versioned system prompt (`SYSTEM_PROMPT_VERSION = "1.0.0"`).
- `app/agents/runtime_context.py` — isolated per-request `AgentRuntimeContext` injected via `RunnableConfig` (zero global mutable state; raw image bytes and private records never enter LLM messages or logs).
- `app/agents/orchestrator.py` — `ChatGoogleGenerativeAI` factory using `GEMINI_API_KEY`/`GEMINI_MODEL` and safe non-leaking error mapping (`MODEL_TIMEOUT`, `MODEL_AUTH_FAILED`, `MODEL_QUOTA_EXCEEDED`, `MODEL_UNAVAILABLE`, `MODEL_EXECUTION_FAILED`).
- `app/tools/agent_tools.py` — exact 7 registered tools reusing Phase 3 implementations.
- `app/workflows/state.py` & `app/workflows/lesion_analysis_graph.py` — LangGraph `StateGraph` supporting both `LLM -> tools -> LLM -> ... -> finalize` and direct `LLM -> finalize`, bounded by `AGENT_MAX_TOOL_ITERATIONS` and `AGENT_RECURSION_LIMIT`.
- `app/services/history_repository.py` — dependency-injected `HistoryRepository` protocol (default `UnavailableHistoryRepository`; Python never connects directly to MongoDB).
- `app/services/reference_comparison.py` — dependency-injected `ReferenceComparisonProvider` protocol (default `UnavailableReferenceComparisonProvider`; no fabricated datasets or external downloads).
- `app/services/agent_service.py` — bounded upload reading, upfront image validation before invoking Gemini, and isolated workflow execution.
- `app/api/routes/agent.py` — internal `POST /agent/analyze` endpoint protected by `X-Internal-Service-Token`.

### Seven Registered Tools
1. `image_quality_tool` — reuses Phase 3 blur/brightness/illumination checks; sets deterministic `quality_blocked` gate when `overall_status == "poor"`.
2. `image_preprocessing_tool` — reuses Phase 3 preprocessing metadata without redundant decoding.
3. `visual_feature_analysis_tool` — reuses Phase 3 segmentation & feature analysis; blocked deterministically if quality is `poor`.
4. `historical_record_retrieval_tool` — queries `HistoryRepository` using verified `X-Authenticated-User-Id` only (never client-supplied form `user_id`). Returns explicit `unauthenticated` / `unavailable` / `empty` / `available` / `error`.
5. `lesion_image_comparison_tool` — conditional comparison via `ReferenceComparisonProvider`; returns explicit `unavailable` when no trusted reference dataset is configured.
6. `safety_validation_tool` — deterministic validator requiring `image_quality_tool` before passing, enforcing reliability/availability truthfulness, and applying the canonical defense-in-depth claim filter (regex filtering is not a semantic guarantee; primary protections are actual tool outputs, deterministic gating, structured schemas, and safe default reporting).
7. `report_generation_tool` — deterministic Pydantic assembly (`FinalReportSchema`) reusing the exact same canonical narrative validation policy as `safety_validation_tool`.

### Phase 4 Dependencies
- `langgraph==1.3.5`
- `langchain-core==1.9.5`
- `langchain-google-genai==4.6.0`

### Phase 4 Environment Variables
- `INTERNAL_SERVICE_TOKEN` — required shared secret sent via `X-Internal-Service-Token` (`POST /agent/analyze` fails closed with `503 SERVICE_AUTH_NOT_CONFIGURED` when unset).
- `AGENT_MAX_TOOL_ITERATIONS` (default `8`, bounds `1..20`).
- `AGENT_RECURSION_LIMIT` (default `24`, bounds `4..60`).
- `GEMINI_TIMEOUT_SECONDS` (default `35.0`, bounds `1.0..120.0`).
- `GEMINI_MAX_RETRIES` (default `2`, bounds `0..3`).
- `GEMINI_RETRY_BASE_DELAY_SECONDS` (default `1.0`, bounds `0.0..15.0`).
- `GEMINI_RETRY_MAX_DELAY_SECONDS` (default `8.0`, bounds `0.0..30.0`).

### Endpoint: `POST /agent/analyze`
Accepts `multipart/form-data`:
- `file` (required): JPEG, PNG, or WebP image.
- `analysis_request` (optional, max 1000 chars): natural-language request.
- `context` (optional): JSON string validated by `AnalysisContextInput` (`extra="forbid"`; rejects spoofed `user_id`).

Headers:
- `X-Internal-Service-Token` (required; constant-time comparison).
- `X-Authenticated-User-Id` (optional; trusted only from verified backend caller).

Returns `ApiSuccessResponse[AgentAnalyzeResponseData]` with `request_id`, `completion_status`, `agent_summary`, `prompt_version`, `tools_selected`, `tools_executed`, `tool_execution_history`, structured findings, availability statuses, `safety_validation`, `final_report`, `missing_information`, `warnings`, `iterations`, and `disclaimer`.

Existing Phase 3 endpoints (`/api/v1/images/quality`, `/api/v1/images/preprocess`, `/api/v1/images/features`) remain unchanged.

### Running Optional Live Gemini Tests
Normal tests mock Gemini and consume zero API quota. To run the opt-in live smoke test:

```powershell
$env:RUN_LIVE_GEMINI_TESTS="1"
.\.venv\Scripts\python.exe -m pytest -v tests/test_agent_gemini_live.py
```
