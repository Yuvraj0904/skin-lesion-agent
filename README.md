# Agentic AI-Based Skin Lesion Analysis and Risk Awareness System

A production-minded, modular, security-first three-tier web application designed for educational skin lesion image analysis and risk awareness.

> **Disclaimer:** This system is strictly an educational and risk-awareness tool. It is **not** a medical device and does not provide clinical diagnoses.

---

## 1. Project Overview

The platform separates user-facing presentation, application security/persistence, and Agentic AI orchestration into independent, horizontally scalable services:

1. **Frontend (`frontend/`)**: React + Vite + Tailwind CSS SPA providing a clean UI and communicating exclusively with the Application Backend.
2. **Application Backend (`backend/`)**: Node.js (ES Modules) + Express + Mongoose API gateway handling authentication, authorization, input sanitization, rate limiting, and persistent user/report data (auth and persistence models arrive in Phase 2).
3. **Agentic AI Service (`agent-service/`)**: Python + FastAPI service hosting future LangGraph workflows, OpenCV image preprocessing tools, and Google Gemini multimodal integration (Phase 3+).

---

## 2. System Architecture

```text
[ User Browser ]
       │  HTTPS / HTTP (React + Vite)
       ▼
[ Nginx Reverse Proxy (Optional / Prod) ]
       │  /api/*
       ▼
[ Node.js + Express Backend ] ──────► [ MongoDB / MongoDB Atlas ]
       │  Internal HTTP (strict allowlist)
       ▼
[ Python + FastAPI Agent Service ] ──► [ Storage Abstraction / Google Gemini API ]
```

### Key Architectural Boundaries
- **Service Isolation**: Neither `mongodb` nor `agent-service` is exposed to public browser traffic in Docker Compose; all client traffic enters through the frontend and Express API.
- **Centralized Configuration**: Each service validates mandatory environment variables at startup and fails fast without logging secrets.
- **Non-blocking & Stateless Design**: Services avoid in-process session state and apply request timeouts, payload size caps, and rate limiting.

---

## 3. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React.js 19, Vite 7, Tailwind CSS 4, React Router 7, Axios, Vitest |
| **Application Backend** | Node.js (ESM), Express 4, Mongoose 9, Helmet, CORS, `express-rate-limit`, `cookie-parser`, `node:test` + Supertest |
| **Agentic AI Service** | Python 3.12+ (tested on 3.14.7), FastAPI, Pydantic v2, `pydantic-settings`, Uvicorn, OpenCV (`opencv-python-headless`), NumPy, `python-multipart`, LangGraph, LangChain Core, `langchain-google-genai` (Gemini API), Pytest, HTTPX |
| **Database & Storage** | MongoDB / MongoDB Atlas, local storage abstraction (extensible to object storage) |
| **Infrastructure** | Docker, Docker Compose, Nginx reverse proxy template |

---

## 4. Folder Structure

```text
skin-lesion-agent/
├── frontend/
│   ├── src/
│   │   ├── components/         # Reusable UI primitives & layout
│   │   ├── config/             # Centralized VITE_* env validation
│   │   ├── constants/          # Route & API endpoint constants
│   │   ├── context/            # React Context state management
│   │   ├── features/           # Feature-scoped modules (e.g., health/)
│   │   ├── hooks/              # Custom React hooks
│   │   ├── pages/              # Route-level page views
│   │   ├── routes/             # React Router configuration
│   │   ├── services/           # Axios client & interceptors
│   │   └── utils/              # Shared formatting helpers
│   ├── tests/                  # Vitest + Testing Library tests
│   ├── .env.example
│   ├── Dockerfile
│   ├── package.json
│   └── vite.config.js
├── backend/
│   ├── src/
│   │   ├── config/             # Env validation, Mongoose DB, CORS config
│   │   ├── constants/          # HTTP status codes & security defaults
│   │   ├── controllers/        # Thin HTTP request/response handlers
│   │   ├── middleware/         # Rate limits, NoSQL sanitization, logging, errors
│   │   ├── models/             # Mongoose schemas (Phase 2+)
│   │   ├── routes/             # Express route definitions
│   │   ├── services/           # Business & health-check logic
│   │   ├── utils/              # ApiError, ApiResponse, asyncHandler, redacting logger
│   │   ├── validators/         # Input validation schemas/rules
│   │   └── app.js              # Express app factory
│   ├── tests/                  # Node test runner + Supertest suite
│   ├── .env.example
│   ├── Dockerfile
│   ├── package.json
│   └── server.js
├── agent-service/
│   ├── app/
│   │   ├── agents/             # LangGraph agents (Phase 3+)
│   │   ├── api/                # FastAPI routes, middleware, dependencies, exceptions
│   │   ├── config/             # Pydantic Settings & JSON redacting logger
│   │   ├── schemas/            # Strict Pydantic v2 request/response models
│   │   ├── services/           # Service layer logic
│   │   ├── tools/              # OpenCV/NumPy validation, quality, preprocessing, segmentation & feature tools
│   │   ├── utils/              # Sensitive-data redaction utilities
│   │   ├── workflows/          # LangGraph orchestration workflows (Phase 3+)
│   │   └── factory.py          # FastAPI app factory
│   ├── tests/                  # Pytest + FastAPI TestClient suite
│   ├── .env.example
│   ├── Dockerfile
│   ├── main.py                 # ASGI & CLI entrypoint
│   └── requirements.txt
├── infrastructure/
│   ├── nginx/
│   │   └── default.conf.template
│   └── README.md
├── .env.example
├── .gitignore
├── docker-compose.yml
└── README.md
```

---

## 5. Prerequisites

- **Node.js** `>= 20.x` and **npm**
- **Python** `>= 3.12` (with `venv` and `pip`)
- **MongoDB** (local MongoDB Community Server or MongoDB Atlas URI)
- **Docker** & **Docker Compose** (optional, for containerized development)

---

## 6. Installation Instructions

### Frontend
```bash
cd frontend
npm install
```
> **Note for Windows Smart App Control users:** `frontend/package.json` includes a `rollup` override to `@rollup/wasm-node` so Vite and Vitest run cleanly even when unsigned native `.node` binaries are restricted by Windows Application Control policies.

### Backend
```bash
cd backend
npm install
```

### Python Agent Service
```bash
cd agent-service
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
```
- `requirements.txt` pins direct dependencies; `requirements.lock` locks all transitive versions for reproducible local and Docker builds.

---

## 7. Environment Variable Setup

Never commit `.env` files. Copy each `.env.example` to `.env` and fill in real values:

```bash
cp .env.example .env
cp frontend/.env.example frontend/.env
cp backend/.env.example backend/.env
cp agent-service/.env.example agent-service/.env
```

- **`frontend/.env`**: `VITE_API_BASE_URL` (public URL only; **never** put secrets in `VITE_*` variables).
- **`backend/.env`**: `PORT`, `NODE_ENV`, `MONGODB_URI`, `JWT_SECRET`, `FRONTEND_URL`, `AGENT_SERVICE_URL`, cookie and rate-limit settings.
- **`agent-service/.env`**: `ENVIRONMENT`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `ALLOWED_ORIGINS`, `STORAGE_TYPE`, `STORAGE_LOCAL_DIR`, timeout/upload/rate-limit settings.

Both `backend` and `agent-service` fail fast at startup if mandatory variables are missing or malformed.

---

## 8. Running Each Service Locally

### Frontend
```bash
cd frontend
npm run dev
# Production build: npm run build
# Unit tests:       npm test
```
Runs at `http://localhost:5173`.

### Backend
```bash
cd backend
npm run dev
# Production start: npm start
# Tests:            npm test
```
Runs at `http://localhost:5000`.

### Python Agent Service
```bash
cd agent-service
# Ensure .venv is activated
uvicorn main:app --host 0.0.0.0 --port 8000 --reload --no-access-log
# Tests: pytest -v
```
Runs at `http://localhost:8000`.

---

## 9. Running with Docker Compose (Development)

`docker-compose.yml` is strictly for **local development** (hot reload, bind-mounted source folders, non-TLS loopback ports).

1. Create root `.env` from `.env.example` and provide strong passwords/secrets.
2. Start the development stack:
```bash
docker compose up --build
```
- Frontend: `http://127.0.0.1:5173`
- Backend: `http://127.0.0.1:5000/api/health`
- **Network Segmentation**: `mongodb` runs on an internal-only `db_net` (no internet egress, reachable only by `backend`); `agent-service` runs on private `agent_net` without host ports; `frontend` sits on `edge_net`.
- **Production Note**: Production deployments must build static frontend assets, remove dev bind mounts and `--reload` / `npm run dev` commands, enforce `NODE_ENV=production`, `ENVIRONMENT=production`, `COOKIE_SECURE=true`, and terminate TLS at Nginx (`infrastructure/nginx/default.conf.template`).

---

## 10. Health-Check Endpoints

| Service | Method & Path | Purpose |
| :--- | :--- | :--- |
| **Backend** | `GET /api/health` | Reports service status (`ok` / `degraded`), uptime, environment, and live MongoDB connection state |
| **Agent Service** | `GET /health` | Reports service status, environment, configured Gemini model, honest `gemini_configured` flag, storage mode, and uptime |

---

## 11. Security Measures Implemented (Phase 1)

- **HTTP Security Headers**: `helmet` in Express (strict CSP, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, `X-Powered-By` disabled, production HSTS) and baseline security headers in FastAPI.
- **Strict CORS Allowlisting**: Configured via `FRONTEND_URL` (backend) and `ALLOWED_ORIGINS` (agent service); rejects unapproved origins.
- **Rate Limiting**: `express-rate-limit` general limiter + strict auth/expensive limiter factory in Express; per-minute sliding-window limiter middleware in FastAPI.
- **Payload & Timeout Protections**: `100kb` JSON/urlencoded limits and HTTP server timeouts in Express; `MAX_UPLOAD_SIZE_MB` enforcement on both `Content-Length` and streamed ASGI bodies (with `REQUEST_TIMEOUT_SECONDS` cooperative asyncio timeout) in FastAPI.
- **NoSQL Injection & Prototype Pollution Defense**: Defense-in-depth stripping of `$`/`.`/prototype keys in `req.body` and `req.params` (without mutating `req.query`), paired with strict allowlisted query validation. Generic sanitization alone does not prevent NoSQL injection; services must also enforce strict DTOs and explicit Mongoose query construction.
- **Strict Input Validation**: Centralized validation middleware rejecting unexpected parameters (`VALIDATION_ERROR`) and strict Pydantic v2 `extra="forbid"` schemas in FastAPI.
- **Centralized Non-Leaking Error Handling**: Uniform JSON error payloads with correlation `requestId` and no stack trace leakage to clients.
- **Sensitive-Data Redacting Structured Logging**: JSON loggers in both Node.js and Python mask passwords, tokens, JWTs, MongoDB URI credentials, and API keys.
- **Secure Cookie Defaults**: Centralized helper configuring `httpOnly: true`, `sameSite`, and production `secure: true` ready for Phase 2 JWT cookies.
- **Container Least Privilege**: Non-root users (`appuser`) in service Dockerfiles.

---

## 12. Current Implementation Status

- **Completed (Phase 1 — Foundation)**:
  - Monorepo folder structure for `frontend`, `backend`, `agent-service`, and `infrastructure`
  - Centralized environment validation and `.env.example` templates
  - Security middleware, structured redacting logging, and error handling
  - `GET /api/health` (Express) and `GET /health` (FastAPI) endpoints
  - Frontend React + Vite + Tailwind + React Router + Axios foundation with System Health UI
  - Automated unit/integration test suites for all three services
  - Dockerfiles and development `docker-compose.yml`
- **Completed (Phase 2 — Authentication)**:
  - User authentication (JWT in HTTP-only cookies, `bcryptjs`), Mongoose user model & MongoDB integration, protected frontend dashboard flows
- **Completed (Phase 3 — Python Image Processing Module)**:
  - OpenCV/NumPy image validation (magic bytes, extension/MIME consistency, header dimension/pixel limits, PNG chunk completeness, safe decode)
  - Computational image-quality assessment (blur, brightness/exposure, 3x3 illumination uniformity)
  - Aspect-ratio-preserving preprocessing and explicit BGR/RGB handling
  - Classical border-referenced Lab ΔE + Otsu segmentation and experimental visual feature extraction (pixel units only, no diagnoses/ABCD scores/physical calibration)
  - FastAPI endpoints: `POST /api/v1/images/quality`, `POST /api/v1/images/preprocess`, `POST /api/v1/images/features` with bounded worker pool and cooperative cancellation
  - Comprehensive synthetic-image unit and API integration tests (`52 passed`) and `agent-service/README.md`
- **Completed (Phase 4 — Agentic AI Orchestration)**:
  - Single central Gemini orchestrator (`ChatGoogleGenerativeAI` via `langchain-google-genai`) built with LangGraph `StateGraph` + `ToolNode` dynamic tool calling
  - Exactly 7 registered tools reusing Phase 3 implementations (`image_quality_tool`, `image_preprocessing_tool`, `visual_feature_analysis_tool`, `historical_record_retrieval_tool`, `lesion_image_comparison_tool`, `safety_validation_tool`, `report_generation_tool`)
  - Request-scoped `AgentRuntimeContext` (zero global state; no raw image bytes in LLM messages), dependency-injected `HistoryRepository` and `ReferenceComparisonProvider` boundaries (MongoDB remains backend-only)
  - Internal `POST /agent/analyze` endpoint protected by `X-Internal-Service-Token` (fails closed when unset) with strict Pydantic v2 schemas and deterministic non-diagnostic safety validation
- **Completed (Phase 5 — Historical Lesion Retrieval & Image Comparison)**:
  - Persistent MongoDB/Mongoose schemas (`Lesion`, `LesionRecord`, `LesionComparison`) with compound owner/lesion unique indexes and immutable timestamped upload history
  - Owner-scoped local image & comparison-artifact storage (`STORAGE_LOCAL_DIR`, originals written with `flag: 'wx'`, never overwritten, no raw bytes in MongoDB, no raw paths leaked to clients)
  - Authenticated Node.js APIs (`/api/lesions`, `/api/lesions/:lesionId`, `/api/lesions/:lesionId/records`, `/api/lesions/:lesionId/records/:recordId/image`, `/api/lesions/:lesionId/comparisons`, `/api/lesions/:lesionId/comparisons/:comparisonId`, `/api/lesions/:lesionId/comparisons/:comparisonId/artifacts/:artifactName`)
  - Python `BackendProvidedHistoryRepository` (zero direct MongoDB access) enforcing user ownership and stable lesion-ID scoping
  - Modular OpenCV/NumPy longitudinal comparison engine (`app/tools/image_comparison.py`) with independent same-lesion verification, cautious ORB+RANSAC homography alignment with geometric plausibility checks, lighting-compensated CIE Lab ΔE analysis, labeled non-biological visualization artifacts, and `reliable` / `limited` / `unreliable` photographic reliability classification
  - Internal `POST /api/v1/comparisons/compare` endpoint protected by `X-Internal-Service-Token` + `X-Authenticated-User-Id`
  - LangGraph integration preserving exact 7 registered tools, deterministic confirmation/ownership gating outside Gemini, and expanded biological-change narrative safety checks
  - Protected React UI screens: Lesion History (`/lesions`), Individual Lesion Details & Chronological Timeline (`/lesions/:lesionId`), explicit same-lesion confirmation modal, and photographic comparison viewer
  - Educational tracking & risk-awareness only — **not** a medical diagnostic tool; photographic differences never confirm biological progression, regression, growth, or cancer

## 13. Phase 5 — Historical Lesion Architecture & Verification Summary

### Data Ownership & Security
- Ownership (`userId`) is always derived from the verified HttpOnly JWT cookie session — client-supplied `userId` values are rejected.
- Python `agent-service` never connects to MongoDB; authorized metadata and image bytes cross strictly over internal HTTP authenticated by `X-Internal-Service-Token` and `X-Authenticated-User-Id`.
- Longitudinal comparison requires ALL of: matching authenticated `userId`, matching stable `lesionId`, valid distinct `previousRecordId`/`currentRecordId`, and explicit `confirmSameLesion === true` confirmation in the UI and backend. Gemini cannot bypass these checks.

### Image Comparison Methodology & Reliability
- Reuses Phase 3 validation, blur/brightness/illumination quality checks, preprocessing, and Lab/Otsu segmentation.
- Uses ORB feature detection + Lowe ratio filtering + RANSAC homography alignment only when geometric plausibility checks pass (inlier count/ratio, positive determinant, bounded scale/area/aspect/perspective).
- Computes lighting-compensated CIE Lab ΔE visual difference maps (explicitly labeled non-biological and not medically equivalent) and uncalibrated pixel-space shape/boundary metrics (`not_assessable` when segmentation or alignment fails).
- Reliability ratings describe photographic comparability only: `reliable`, `limited`, or `unreliable`.

### Additional Environment Variables (Phase 5)
- **Backend (`backend/.env`)**: `STORAGE_LOCAL_DIR` (default `./storage`), `INTERNAL_SERVICE_TOKEN`, `AGENT_SERVICE_TIMEOUT_MS` (default `30000`), `MAX_UPLOAD_SIZE_MB` (default `10`), `AUTH_RATE_LIMIT_MAX_REQUESTS` (default `10`), `ANALYSIS_RATE_LIMIT_MAX_REQUESTS` (default `10`, valid range `1–1000`, independent per-user limit for guided longitudinal analysis).
- **Agent Service (`agent-service/.env`)**: `INTERNAL_SERVICE_TOKEN` (must match backend for internal comparison and agent endpoints), `GEMINI_TIMEOUT_SECONDS` (default `35.0`), `GEMINI_MAX_RETRIES` (default `2`), `GEMINI_RETRY_BASE_DELAY_SECONDS` (default `1.0`), `GEMINI_RETRY_MAX_DELAY_SECONDS` (default `8.0`).

### Operational Readiness Notes (Unverified Live Infrastructure)
- **Distributed Rate Limiting (Redis)**: `createGeneralRateLimiter()`, `createStrictRateLimiter()`, and `createAnalysisRateLimiter()` use `express-rate-limit`'s default in-memory store (single-instance only). Redis is not currently a project dependency (`backend/package.json`). Multi-replica deployments must add a shared store (e.g. `rate-limit-redis` + Redis client configured via a validated `REDIS_URL`), attach it to all three limiters with distinct key prefixes (`rl:general:`, `rl:auth:`, `rl:analysis:`), and verify `TRUST_PROXY` behind TLS termination.
- **MongoDB Concurrency & Atomicity**: Atomic single-document `$inc`/`$max`/`$push` and original-image election (`findOneAndUpdate` with `isOriginal: false` filter) work safely on a single primary, and multi-replica production deployments should run a MongoDB replica set (or MongoDB Atlas) with `retryWrites=true&w=majority` so primary failover and optional future multi-document transactions (replacing compensating rollback on partial upload/comparison failures) are supported.
- **Live Gemini Smoke Test**: Excluded by default (`-k "not gemini_live"`). Prerequisites to run manually: set `RUN_LIVE_GEMINI_TESTS=1` and a valid non-placeholder `GEMINI_API_KEY`, then run `.\.venv\Scripts\python.exe -m pytest -v tests/test_agent_gemini_live.py`. `GEMINI_API_KEY` is stored as Pydantic `SecretStr`, logger redaction masks API keys/tokens/cookies/JWTs/DB credentials, and raw image bytes/base64 PNG artifacts never enter Gemini messages.
- **Docker Compose Topology**: [docker-compose.yml](docker-compose.yml) defines development-only builds (`./agent-service`, `./backend`, `./frontend`) with health checks on `mongodb` (`mongosh ping`), `agent-service` (`/health`), and `backend` (`/api/health`); `depends_on` waits for healthy `mongodb` and `agent-service` before starting `backend`, and healthy `backend` before `frontend`. `INTERNAL_SERVICE_TOKEN` is required via Compose fail-fast interpolation (`:?`), and `STORAGE_LOCAL_DIR`, `AUTH_RATE_LIMIT_MAX_REQUESTS`, `ANALYSIS_RATE_LIMIT_MAX_REQUESTS`, `GEMINI_TIMEOUT_SECONDS`, `GEMINI_MAX_RETRIES`, `GEMINI_RETRY_BASE_DELAY_SECONDS`, and `GEMINI_RETRY_MAX_DELAY_SECONDS` are forwarded cleanly with matching defaults. Production deployments must replace dev bind-mounts/`--reload` with built images behind TLS termination (see `infrastructure/nginx/default.conf.template`), `NODE_ENV=production`, `ENVIRONMENT=production`, `COOKIE_SECURE=true`, and strong secrets.
