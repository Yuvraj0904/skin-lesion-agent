# HTTP API

Local browser requests go to `http://localhost:5000/api` with credentials included. Use JSON except for image uploads. Response bodies use a message and data on success or a structured error on failure. Binary routes return bytes on success and can still return JSON errors. Use server-issued identifiers.

## Health and session

| Method and path relative to /api | Input and result |
| --- | --- |
| GET /health, /health/live, /health/ready | Service status, liveness or readiness |
| POST /auth/register | name, email and password. Sign in after creation |
| POST /auth/login | email and password. Sets HTTP-only session cookie |
| GET /auth/me | Current profile or 401 |
| POST /auth/logout | Clears cookie |

## Lesions

All routes below require a session. Replace `L`, `R` and `C` with a lesion, record and comparison ID respectively. Paths are relative to `/api/lesions`.

| Method and path | Request and result |
| --- | --- |
| GET / | Owner's lesions |
| POST / | Required name, optional description and notes. Use multipart field image for an initial photo |
| GET /L | Summary, records and comparisons |
| GET /L/records | Chronological history |
| POST /L/records | Multipart image and optional notes. Adds a new timestamped record |
| GET /L/records/R/image | Original after digest verification |
| GET /ml/status | available, version and artifact_sha256. Last two are null when disabled |
| POST /L/records/R/predict | No client scores or replacement file. Returns the cached or newly verified active result |
| POST /L/records/R/analyze | Previous record ID in previousRecordId and confirmSameLesion set to true. R identifies the current image |
| POST /L/comparisons | previousRecordId, currentRecordId and confirmSameLesion set to true |
| GET /L/comparisons/C | Stored pair, reliability and limitations |
| GET /L/comparisons/C/artifacts/A | Available PNG named previous, current, aligned, overlay, difference or composite |
| POST /L/records/R/report/pdf | Send an empty JSON object for the stored summary. Optional previousRecordId and persisted comparisonId scope the comparison |

For a guided PDF the allowlist also accepts educationalExplanation, recommendedNextStep, completionStatus, analysisTimestamp, warnings, limitations and missingInformation. Send only the applicable analysis context. The server obtains model data from storage. An in-memory comparison ID cannot identify a saved comparison.

A prediction contains version, artifact_sha256, image_sha256, raw, nullable calibrated, optional heatmap and explanation, and the backend timestamp predictedAt. See [storage invariants](DATABASE_SCHEMA.md). No query parameters are needed. Reject unexpected fields and handle validation errors (400, 413, 415 or 422), missing sessions (401), inaccessible records (404), throttling (429) and service failures separately. A valid prediction request without a model returns 503 MODEL_UNAVAILABLE. Do not retry a failed analysis as a prediction.

## Private FastAPI

Only Express should call the internal service. Keep the internal token and authenticated identity out of frontend code.

| Route | Boundary and purpose |
| --- | --- |
| GET /health | Private network health probe |
| POST /api/v1/images/quality, /api/v1/images/preprocess, /api/v1/images/features | Private network only. Image checks, transformation metadata and experimental features |
| POST /api/v1/comparisons/compare | Internal token and authenticated user ID. Pair analysis |
| POST /agent/analyze | Internal token, optional user identity and analysis context. Guided graph |
| POST /api/v1/reports/pdf | Internal token. Validated ReportLab request |
| GET /api/v1/ml/status | Internal token. Checks loaded predictor |
| POST /api/v1/ml/predict | Internal token. Multipart field file. Validates bytes before inference |

Use `X-Internal-Service-Token` and, where applicable, `X-Authenticated-User-Id`. Consult `backend/src/validators/lesion.validator.js` and `agent-service/app/schemas` for exact field constraints.
