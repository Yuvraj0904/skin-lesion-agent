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
│       ├── health.py               # GET /health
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
