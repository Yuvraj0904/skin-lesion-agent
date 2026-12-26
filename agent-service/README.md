# DermaGuard AI — Python Agentic AI & Imaging Service (`agent-service`)

The `agent-service` is the internal FastAPI microservice responsible for computational skin-lesion image processing, cautious longitudinal photographic comparison, 7-tool LangGraph/Gemini orchestration, medical-safety validation, and in-memory educational PDF report generation.

It has **no direct MongoDB access** and is designed to sit on a private internal network (`agent_net`) behind the authenticated Node.js/Express backend.

> **Scientific & Medical Disclaimer:** This service is strictly an educational, computational component for the DermaGuard AI risk-awareness project. It is **not** a medical device, does **not** diagnose skin cancer, does **not** classify lesions as benign or malignant, does **not** produce clinical ABCD scores, does **not** measure calibrated physical lesion size, and does **not** confirm biological progression or regression.

---

## 1. Service Architecture

```text
agent-service/
├── main.py                         # ASGI entrypoint
├── pytest.ini                      # Pytest discovery config (pythonpath = ., testpaths = tests)
├── requirements.txt                # Direct pinned dependencies
├── requirements.lock               # Full locked transitive dependencies
├── app/
│   ├── factory.py                  # FastAPI app factory, middleware stack, lifespan shutdown
│   ├── agents/
│   │   ├── orchestrator.py         # ChatGoogleGenerativeAI factory, retry/timeout & safe error mapping
│   │   ├── prompts.py              # Versioned system prompt (SYSTEM_PROMPT_VERSION)
│   │   └── runtime_context.py      # Per-request isolated context (zero global mutable state)
│   ├── api/
│   │   ├── dependencies.py         # Settings, query validation, image executor, internal auth checks
│   │   ├── exceptions.py           # Non-leaking JSON error handlers
│   │   ├── middleware.py           # Request ID, size caps, asyncio timeouts, rate limits, headers
│   │   └── routes/
│   │       ├── health.py           # GET  /health
│   │       ├── images.py           # POST /api/v1/images/{quality,preprocess,features}
│   │       ├── comparisons.py      # POST /api/v1/comparisons/compare
│   │       ├── agent.py            # POST /agent/analyze
│   │       └── reports.py          # POST /api/v1/reports/pdf
│   ├── config/
│   │   ├── logging.py              # Structured secret-redacting JSON logger
│   │   └── settings.py             # Validated Pydantic v2 Settings
│   ├── schemas/
│   │   ├── common.py               # ApiSuccessResponse[T] and ErrorResponse
│   │   ├── health.py               # Health check schema
│   │   ├── images.py               # Image validation, quality, preprocess, feature schemas
│   │   ├── comparison.py           # Longitudinal comparison metadata & response schemas
│   │   ├── agent.py                # Analysis context, history records & report schemas
│   │   └── report.py               # Strict PdfReportRequest schema
│   ├── services/
│   │   ├── health_service.py       # Service health builder
│   │   ├── image_processing_service.py   # BoundedImageExecutor & chunked upload reader
│   │   ├── image_comparison_service.py   # Longitudinal comparison pipeline
│   │   ├── history_repository.py   # HistoryRepository protocol, Unavailable & BackendProvided implementations
│   │   ├── reference_comparison.py # ReferenceComparisonProvider protocol & Unavailable default
│   │   ├── agent_service.py        # Bounded upload & isolated LangGraph execution pipeline
│   │   └── pdf_report_service.py   # Safety validation & in-memory ReportLab PDF builder
│   ├── tools/
│   │   ├── image_exceptions.py     # Domain exception (ImageProcessingError)
│   │   ├── image_validation.py     # Magic bytes, header guards, CRC/EOI checks, OpenCV decode
│   │   ├── image_quality.py        # Blur, brightness/exposure & 3×3 illumination heuristics
│   │   ├── image_preprocessing.py  # Aspect-preserving downscale & BGR→RGB conversion
│   │   ├── image_segmentation.py   # Lab border-referenced ΔE + Otsu segmentation
│   │   ├── image_features.py       # Experimental asymmetry, border, color, shape & pixel area
│   │   ├── image_comparison.py     # ORB+RANSAC alignment, ΔE difference map & 6 artifacts
│   │   └── agent_tools.py          # The 7 registered LangGraph tools & safety validator
│   ├── utils/
│   │   └── redaction.py            # Secret redaction & path sanitization
│   └── workflows/
│       ├── state.py                # LangGraph workflow state definition
│       └── lesion_analysis_graph.py # StateGraph + ToolNode orchestration graph
└── tests/                          # Synthetic fixtures & unit/API/agent/PDF test suites
```

---

## 2. Direct Dependencies

Declared in `requirements.txt` and fully locked in `requirements.lock`:

- **API & Validation:** `fastapi==0.168.0`, `uvicorn==0.57.0`, `pydantic==2.14.4`, `pydantic-settings==2.16.4`, `python-dotenv==1.2.4`, `python-multipart==0.0.37`
- **Image Processing & Numerics:** `opencv-python-headless==5.1.0.95`, `numpy==2.5.5`
- **Agent Orchestration:** `langgraph==1.3.5`, `langchain-core==1.9.5`, `langchain-google-genai==4.6.0`
- **PDF Generation:** `reportlab==5.2.0`
- **Testing:** `pytest==9.2.0`, `httpx==0.29.0`

---

## 3. Service Authentication & Request Guards

### Middleware Pipeline
1. `CORSMiddleware` — strict `ALLOWED_ORIGINS` allowlist.
2. `RequestGuardMiddleware` — assigns `X-Request-Id`, checks `Content-Length` and streamed bytes against `max_upload_bytes + max_multipart_overhead_bytes`, applies baseline security headers, and enforces `REQUEST_TIMEOUT_SECONDS` (or `AGENT_REQUEST_TIMEOUT_SECONDS` for `/agent/analyze`).
3. `InMemoryRateLimitMiddleware` — per-client sliding-window limiter (`RATE_LIMIT_REQUESTS_PER_MINUTE`, `RATE_LIMIT_MAX_CLIENTS`). Single-instance only; trusts raw `scope["client"][0]`.

### Inter-Service Authentication
- `POST /agent/analyze`, `POST /api/v1/comparisons/compare`, and `POST /api/v1/reports/pdf` require `X-Internal-Service-Token` validated with constant-time comparison. When `INTERNAL_SERVICE_TOKEN` is unset, these endpoints fail closed with `503 SERVICE_AUTH_NOT_CONFIGURED`.
- `X-Authenticated-User-Id` is trusted only from the verified Node.js backend caller (never from client form fields).
- `POST /api/v1/images/{quality,preprocess,features}` do **not** currently require `X-Internal-Service-Token` and rely on private Docker network isolation (`agent_net`).

---

## 4. API Endpoints

### 4.1 `GET /health`
Returns service status, environment, configured `gemini_model`, honest `gemini_configured` flag, storage mode, and uptime.

### 4.2 Image Processing Endpoints (`POST /api/v1/images/*`)

All three endpoints accept `multipart/form-data` with a required `file` field (JPEG, PNG, or WebP), reject unexpected query parameters (`422`), run through `BoundedImageExecutor` (rejecting overflow with `503 SERVICE_BUSY`), and return `ApiSuccessResponse[T]`.

- **`POST /api/v1/images/quality`** — Computes `overall_status` (`"acceptable" | "fair" | "poor"`), Laplacian blur score, brightness/exposure ratios, `3×3` illumination uniformity metrics, warnings, dimensions, and disclaimer.
- **`POST /api/v1/images/preprocess`** — Returns metadata only (no raw pixel arrays): original/output dimensions, channels, aspect ratios, `was_resized`, `scale_factor`, `original_color_space` (`"BGR"`), `output_color_space` (`"RGB"`), `original_preserved` (`true`), and normalized RGB channel stats.
- **`POST /api/v1/images/features`** — Runs classical Lab border-referenced ΔE + Otsu segmentation (`lab_border_delta_e_otsu_v1`) and returns experimental asymmetry, border geometry, Lab/HSV color statistics, shape metrics, pixel area (`physical_scale_calibrated: false`, `physical_diameter_mm: null`), `overall_reliability`, warnings, and disclaimer.

### 4.3 `POST /api/v1/comparisons/compare`
Protected by `X-Internal-Service-Token` and `X-Authenticated-User-Id`. Accepts `multipart/form-data`:
- `previous_file` (required): JPEG, PNG, or WebP.
- `current_file` (required): JPEG, PNG, or WebP.
- `metadata` (required): JSON string matching `ComparisonRequestMetadata`.
- `include_artifacts` (optional, default `true`): return base64-encoded labeled visualization PNGs (`previous`, `current`, `aligned`, `overlay`, `difference`, `composite`).

### 4.4 `POST /agent/analyze`
Protected by `X-Internal-Service-Token` (optional `X-Authenticated-User-Id`). Accepts `multipart/form-data`:
- `file` (required): current JPEG, PNG, or WebP image.
- `analysis_request` (optional, max 1000 chars): natural-language request.
- `context` (optional): JSON string validated by `AnalysisContextInput` (`extra="forbid"`; rejects spoofed `user_id`).
- `previous_file` (optional): authorized previous image for confirmed longitudinal comparison.
- `history_records` (optional): JSON array of `AuthorizedHistoryRecordInput` supplied by the Node.js backend.

Returns `ApiSuccessResponse[AgentAnalyzeResponseData]` with `request_id`, `completion_status`, `agent_summary`, `prompt_version`, `tools_selected`, `tools_executed`, `tool_execution_history`, structured tool findings, `safety_validation`, `final_report`, `missing_information`, `warnings`, `iterations`, and `disclaimer`.

### 4.5 `POST /api/v1/reports/pdf`
Protected by `X-Internal-Service-Token`. Accepts JSON matching `PdfReportRequest` (`extra="forbid"`):
- Runs medical-safety validation **before** generating any PDF bytes (`422 REPORT_SAFETY_REJECTED` if rejected).
- Builds a multi-section ReportLab PDF strictly in memory (with clear separation between measured/observed computational data and AI-generated educational narrative, page numbering, Unicode support, and `try/finally` buffer cleanup).
- Returns `application/pdf` with `Content-Disposition: attachment; filename="dermaguard-report-<lesion>-<record>.pdf"`, `Cache-Control: private, no-store`, and `X-Content-Type-Options: nosniff`.

---

## 5. Image Validation, Quality & Feature Algorithms

- **Supported formats:** JPEG (checks EOI marker `0xFF 0xD9`), PNG (pure-Python chunk framing, CRC-32, duplicate-`IHDR`, and trailing-byte checks), and WebP. Magic bytes, extension, and MIME type must agree.
- **Rejected uploads:** Empty (`400`), corrupted/truncated (`400`), unsupported format or format mismatch (`415`), oversized (`413`), out-of-range dimensions (`400`), exceeding `IMAGE_MAX_PIXELS` (`413`).
- **Quality heuristics:** Blur (`cv2.Laplacian` variance), brightness/exposure ratios, and `3×3` regional illumination spread. Thresholds are configurable heuristics, not clinically validated standards.
- **Preprocessing:** Downscale-only aspect-ratio-preserving resize (`cv2.INTER_AREA`) and non-mutating `BGR -> RGB` conversion.
- **Segmentation & features:** Classical CIE Lab border-referenced ΔE + Otsu thresholding with morphological cleanup. Poor separation or degenerate masks return `status: "failed"` with `unavailable` feature sections. Asymmetry aligns around mask centroid (with candidate-axis scanning when isotropic). Color metrics exclude near-achromatic pixels for circular hue.

---

## 6. Agentic AI Orchestration & Seven Tools

A single central Gemini orchestrator (`gemini-3.5-flash-lite` by default) executes inside a LangGraph `StateGraph` + `ToolNode` loop bounded by `AGENT_MAX_TOOL_ITERATIONS` (`8`) and `AGENT_RECURSION_LIMIT` (`24`). Per-call Gemini timeouts (`GEMINI_TIMEOUT_SECONDS`) are clamped against remaining workflow time (`AGENT_REQUEST_TIMEOUT_SECONDS`), with bounded retries (`GEMINI_MAX_RETRIES`) on transient errors. Raw image bytes never enter LLM messages.

### Seven Registered Tools (`app/tools/agent_tools.py`)
1. **`image_quality_tool`** — runs blur/brightness/illumination checks and sets the deterministic `quality_blocked` gate when `overall_status == "poor"`.
2. **`image_preprocessing_tool`** — computes preprocessing metadata without redundant decoding.
3. **`visual_feature_analysis_tool`** — runs segmentation and experimental visual features; deterministically blocked if quality prerequisite has not passed.
4. **`historical_record_retrieval_tool`** — queries the injected `HistoryRepository` using verified `X-Authenticated-User-Id` only. Returns explicit `unauthenticated` / `unavailable` / `empty` / `available` / `error`.
5. **`lesion_image_comparison_tool`** — performs confirmed longitudinal same-lesion comparison (`app/tools/image_comparison.py`) when longitudinal context and `previous_file` are supplied; falls back to `ReferenceComparisonProvider` (`UnavailableReferenceComparisonProvider`) and explicitly reports `unavailable` for non-longitudinal requests.
6. **`safety_validation_tool`** — enforces prerequisite checks, reliability truthfulness, and defense-in-depth prohibited-claim filtering.
7. **`report_generation_tool`** — deterministically assembles `FinalReportSchema` reusing the canonical safety policy.

When a tool initially fails a prerequisite check (e.g., called before `image_quality_tool`) and later succeeds, deterministic state management clears the superseded blocker from final `missing_information` / `tool_errors` while keeping attempt history visible in `tool_execution_history`.

---

## 7. History & Longitudinal Comparison Integrations

- **History Repository (`app/services/history_repository.py`):**
  - `BackendProvidedHistoryRepository` — active runtime implementation instantiated per request when the Node.js backend passes `history_records`, enforcing matching `user_id` and stable `lesion_id` scoping.
  - `UnavailableHistoryRepository` — default fallback when no backend-supplied records are provided.
- **Reference Comparison (`app/services/reference_comparison.py`):**
  - `UnavailableReferenceComparisonProvider` is the **only** concrete implementation; no curated external reference-image dataset exists.
- **Longitudinal Comparison (`app/tools/image_comparison.py`):**
  - Independently requires matching `user_id`, matching `lesion_id`, distinct record IDs, and `user_confirmed_same_lesion=true`.
  - Uses cautious ORB + BFMatcher + Lowe ratio + RANSAC homography with conservative geometric plausibility checks (inlier count/ratio, determinant, scale, convexity, area ratio, aspect distortion, perspective tilt).
  - Computes lighting-compensated CIE Lab ΔE visual difference maps and uncalibrated pixel-space shape/boundary metrics (`not_assessable` when unreliable).
  - Classifies photographic comparability as `reliable`, `limited`, or `unreliable`, and stamps visualizations `PHOTOGRAPHIC DIFFERENCE ONLY — NOT CONFIRMED BIOLOGICAL CHANGE`.

---

## 8. Environment Variables

Defined in `app/config/settings.py` (see `.env.example` for template defaults):

| Variable | Default | Bounds / Notes | Purpose |
| :--- | :--- | :--- | :--- |
| `ENVIRONMENT` | *(required)* | `development \| test \| production` | Runtime environment |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Port `1..65535` | Bind address and port |
| `GEMINI_API_KEY` | *(required)* | `SecretStr` | Google Gemini API key (non-placeholder required in `production`) |
| `GEMINI_MODEL` | *(required)* | e.g. `gemini-3.5-flash-lite` | Target Gemini model name |
| `INTERNAL_SERVICE_TOKEN` | `None` | `SecretStr` | Shared secret for `/agent/analyze`, `/compare`, `/reports/pdf` (endpoints return `503` when unset) |
| `ALLOWED_ORIGINS` | *(required)* | Comma-separated origins | Strict CORS allowlist |
| `STORAGE_TYPE` / `STORAGE_LOCAL_DIR` | *(required)* | `local` / path | Service storage configuration |
| `MAX_UPLOAD_SIZE_MB` | `10` | `1..50` | Raw upload byte limit |
| `MAX_MULTIPART_OVERHEAD_BYTES` | `65536` | `0..1048576` | Multipart framing allowance |
| `REQUEST_TIMEOUT_SECONDS` | `30` | `1..300` | General & image/comparison timeout |
| `AGENT_REQUEST_TIMEOUT_SECONDS` | `90` | `1..300` | Total workflow timeout for `/agent/analyze` |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | `60` | `1..10000` | Per-client sliding-window request limit |
| `RATE_LIMIT_MAX_CLIENTS` | `10000` | `10..100000` | Max tracked clients in in-memory limiter |
| `AGENT_MAX_TOOL_ITERATIONS` | `8` | `1..20` | Max tool loop iterations |
| `AGENT_RECURSION_LIMIT` | `24` | `4..60` | LangGraph recursion cap |
| `GEMINI_TIMEOUT_SECONDS` | `35.0` | `1.0..120.0` | Per-invocation Gemini timeout (clamped to remaining budget) |
| `GEMINI_MAX_RETRIES` | `2` | `0..3` | Transient error retries after initial attempt |
| `GEMINI_RETRY_BASE_DELAY_SECONDS` | `1.0` | `0.0..15.0` | Retry exponential backoff base |
| `GEMINI_RETRY_MAX_DELAY_SECONDS` | `8.0` | `0.0..30.0` | Retry backoff cap |
| `IMAGE_MIN_DIMENSION` / `IMAGE_MAX_DIMENSION` | `16` / `4096` | `1..512` / `64..16384` | Allowed image dimensions (px) |
| `IMAGE_MAX_PIXELS` | `16000000` | `4096..100000000` | Decompression-bomb guard |
| `IMAGE_PREPROCESS_MAX_DIMENSION` | `1024` | `64..4096` | Downscale longest-side target |
| `IMAGE_PROCESSING_MAX_WORKERS` / `MAX_QUEUE` | `2` / `4` | `1..16` / `0..64` | Bounded worker pool & queue |
| `IMAGE_BLUR_THRESHOLD` / `WARNING_THRESHOLD` | `100.0` / `200.0` | `> 0` | Blur classification thresholds |
| `IMAGE_BRIGHTNESS_DARK` / `BRIGHT_THRESHOLD` | `55.0` / `205.0` | `0..255` | Brightness thresholds |
| `IMAGE_UNDEREXPOSED` / `OVEREXPOSED_RATIO_THRESHOLD` | `0.15` / `0.15` | `(0, 1]` | Exposure clipping ratios |
| `IMAGE_ILLUMINATION_STD` / `RANGE_THRESHOLD` | `35.0` / `85.0` | `> 0` | `3×3` illumination spread thresholds |
| `LOG_LEVEL` | `INFO` | `DEBUG \| INFO \| WARNING \| ERROR` | Structured log threshold |

---

## 9. Running Tests

`pytest.ini` configures `pythonpath = .` and `testpaths = tests`, so both invocation styles work cleanly from `agent-service/`:

```powershell
# Using venv Python directly
.\.venv\Scripts\python.exe -m pytest -v --tb=short

# Or with .venv activated
pytest -v --tb=short
```

Normal tests use synthetic NumPy/OpenCV fixtures (`tests/image_fixtures.py`) and mock Gemini, consuming zero API quota. The live Gemini smoke test is skipped unless explicitly opted in:

```powershell
$env:RUN_LIVE_GEMINI_TESTS="1"
.\.venv\Scripts\python.exe -m pytest -v tests/test_agent_gemini_live.py
```

---

## 10. Known Limitations

- Classical Lab + Otsu segmentation degrades under uneven lighting, shadows, low contrast, hair occlusion, ruler marks, or cluttered backgrounds.
- All color, shape, and asymmetry measurements depend on camera/lighting conditions and mask accuracy; they are experimental computational observations, not clinical findings.
- Pixel measurements cannot be converted to millimeters without physical scale calibration.
- `asyncio.wait_for` cannot preempt synchronous C++ OpenCV calls already executing; bounded admission and pixel caps mitigate exhaustion.
- OpenCV/`libjpeg` may still silently recover from some mid-stream bit errors inside a JPEG that has a valid EOI marker.
- Starlette's default `MultiPartParser` may spool uploads larger than `1 MiB` to OS temporary files before bounded consumption; application code does not persist uploaded images.
- `InMemoryRateLimitMiddleware` is single-instance only and trusts `scope["client"][0]`.
- `INTERNAL_SERVICE_TOKEN` is enforced at request time (fail-closed `503`) rather than at startup, and `/api/v1/images/*` endpoints currently rely on `agent_net` isolation.
- Regex-based medical-safety filtering is defense-in-depth, not a semantic guarantee.
