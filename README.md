# DermaGuard AI

**Skin lesion photo history and educational image analysis**  
React · Express · MongoDB · FastAPI · OpenCV · LangGraph

DermaGuard helps users organize photographs by date, check image quality and compare two photos of the same skin lesion. A user can review alignment limits and download an educational PDF from a saved record.

> **Medical & Educational Disclaimer:** DermaGuard AI is strictly an educational and risk-awareness tool. It is **not** a medical device and does **not** diagnose skin cancer, classify lesions as benign or malignant, compute clinical ABCD scores, measure calibrated physical lesion size, or confirm biological change. Always consult a qualified healthcare professional or dermatologist for evaluation of any skin concern.

[Try the synthetic demo](docs/DEMO_GUIDE.md) · [Explore the architecture](docs/ARCHITECTURE.md) · [Read the model card](docs/MODEL_CARD.md) · [Check project status](docs/PROJECT_STATUS.md)

## Current development status

**Research in progress.** M3 fine-tuning is active. The application runs with the classifier disabled. The code includes model status, inference, attribution and versioned storage, but development evaluation, export review and trained-model validation are pending. There is no approved model or verified performance claim. See the [release procedure](docs/FINAL_ACTIVATION.md) and [acceptance checklist](docs/FINAL_ACCEPTANCE.md).

### First walkthrough

Use a disposable account and two synthetic images. Follow sections 5–7 for setup and leave the model digest empty.

| Step | What to try | What to check |
| --- | --- | --- |
| 1 · Upload | Add a photo to a named record. | Review image quality and the capture limitations. |
| 2 · Compare | Add a second photo and confirm the pair. | Check alignment reliability before reviewing visual differences. |
| 3 · Report | Open a saved record and request its educational PDF. | Confirm that the report describes the selected record and its limitations. |
| 4 · Model status | Refresh status without an approved bundle. | The model should appear unavailable and the app should offer no prediction. |

| Developer task | Guide |
| --- | --- |
| Follow a request | [Architecture and workflows](docs/ARCHITECTURE.md) · [API](docs/API_REFERENCE.md) |
| Inspect persistence or recover a system | [MongoDB schema](docs/DATABASE_SCHEMA.md) · [Deployment and recovery](docs/DEPLOYMENT.md) |
| Review evidence and pending work | [Model card](docs/MODEL_CARD.md) · [Project status](docs/PROJECT_STATUS.md) |

## 1. Project Purpose & Capabilities

DermaGuard AI combines a React SPA, an authenticated Node.js/Express API, MongoDB persistence, and a Python/FastAPI imaging and agentic AI service to support:

- **Secure Authentication:** Registration, login, logout, session inspection, `bcryptjs` password hashing, and HTTP-only JWT cookies.
- **Image Validation & Computational Analysis:** Magic-byte/format validation (JPEG, PNG, WebP), header dimension/pixel guards, blur/brightness/illumination quality checks, aspect-preserving preprocessing, and experimental image-space visual features (pixel units only).
- **Agentic AI Orchestration:** A single central Gemini orchestrator (`gemini-3.5-flash-lite`) built with LangGraph `StateGraph` and `ToolNode` dynamically invoking seven specialized tools with bounded retries, timeouts, and deterministic safety gating.
- **Longitudinal Lesion Tracking & Comparison:** Private per-user lesion histories, immutable timestamped image records with SHA-256 integrity checks, explicit same-lesion user confirmation, cautious ORB+RANSAC homography alignment, reliability classification (`reliable` / `limited` / `unreliable`), and six labeled photographic-difference visualization artifacts.
- **Educational Reports & Secure PDF Export:** Zero-dependency XSS-safe Markdown and simple LaTeX summary rendering in the browser (`SafeEducationalSummary.jsx`) and in-memory, safety-validated ReportLab PDF report generation streamed through the authenticated backend.

---

## 2. System Architecture

```mermaid
flowchart TD
    A["Browser"] --> B["React and Vite"]
    B -->|"Authenticated API requests"| C["Node.js and Express"]
    C --> D["MongoDB 7"]
    C --> E["Owner-scoped files"]
    C --> F["Private FastAPI service"]
    F --> G["OpenCV and NumPy"]
    F --> H["LangGraph and Gemini"]
    F --> I["ReportLab PDF generation"]
```

In development, the frontend and backend bind to loopback ports `5173` and `5000` on `edge_net`. The backend verifies the HTTP-only JWT cookie, applies the CORS allowlist and controls access to `backend_storage`. MongoDB on `db_net` and FastAPI on `agent_net` have no published host ports. Production deployment requires HTTPS through a TLS proxy.

### Service Responsibilities & Boundaries
- **Frontend (`frontend/`):** Presentation, protected routing, explicit same-lesion confirmation modal, safe educational summary rendering, and PDF download handling. Communicates exclusively with `backend/`.
- **Application Backend (`backend/`):** Public API boundary handling HS256 JWT cookie authentication (`node:crypto` in `src/utils/jwt.js`), owner/lesion authorization, zero-dependency bounded multipart upload parsing (`src/middleware/uploadImage.js`), SHA-256 original-image integrity verification, MongoDB persistence, owner-scoped disk storage, and authenticated proxying to `agent-service/`.
- **Agentic AI Service (`agent-service/`):** Internal FastAPI service with **zero direct MongoDB access**. Executes image quality/preprocessing/feature pipelines, longitudinal comparison, 7-tool LangGraph/Gemini orchestration, medical-safety validation, and in-memory PDF generation.
- **MongoDB (`mongodb`):** Persistent storage for `users`, `lesions`, `lesion_records`, and `lesion_comparisons`.
- **Reverse Proxy Reference (`infrastructure/nginx/default.conf.template`):** Provided strictly as a **reference template** for future production/staging deployments. It is **not** wired into `docker-compose.yml`.

---

## 3. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 19, Vite 7, Tailwind CSS 4, React Router 7, Axios, Vitest, Testing Library |
| **Application Backend** | Node.js (ESM), Express 4, Mongoose 9, `bcryptjs`, `node:crypto` (HS256 JWT), Helmet, CORS, `express-rate-limit`, `cookie-parser`, custom bounded multipart parser, `node:test` + Supertest |
| **Agentic AI Service** | Python 3.12+ (verified on 3.14.7), FastAPI, Pydantic v2, `pydantic-settings`, Uvicorn, OpenCV (`opencv-python-headless`), NumPy, `python-multipart`, LangGraph, LangChain Core, `langchain-google-genai` (Gemini API), ReportLab `5.2.0`, Pytest, HTTPX |
| **Database & Storage** | MongoDB 7 (local container or Atlas URI), owner-scoped local filesystem storage (`STORAGE_LOCAL_DIR`) |
| **Infrastructure** | Docker, Docker Compose (development stack), Nginx template (reference only, not wired into Compose) |

---

## 4. Folder Structure

```text
skin-lesion-agent/
├── frontend/
│   ├── src/
│   │   ├── components/         # Layout & reusable UI primitives
│   │   ├── config/             # VITE_* environment validation
│   │   ├── constants/          # Route & API endpoint definitions
│   │   ├── context/            # AppContext & AuthContext
│   │   ├── features/           # auth/, health/, lesions/ (incl. SafeEducationalSummary)
│   │   ├── hooks/              # Custom React hooks
│   │   ├── pages/              # Route-level page views
│   │   ├── routes/             # React Router configuration & guards
│   │   ├── services/           # Axios client configuration
│   │   └── utils/              # Shared formatting helpers
│   ├── tests/                  # Vitest + Testing Library suite
│   ├── .env.example
│   ├── Dockerfile
│   ├── package.json
│   └── vite.config.js
├── backend/
│   ├── src/
│   │   ├── config/             # Env validation, Mongoose DB, CORS config
│   │   ├── constants/          # HTTP statuses & security defaults
│   │   ├── controllers/        # auth, health, lesion controllers
│   │   ├── middleware/         # Auth, rate limits, upload, sanitization, logging, errors
│   │   ├── models/             # User, Lesion, LesionRecord, LesionComparison
│   │   ├── routes/             # health, auth, lesion Express routers
│   │   ├── services/           # auth, health, imageStorage, agentClient, lesion services
│   │   ├── utils/              # ApiError, ApiResponse, asyncHandler, redacting logger
│   │   ├── validators/         # Strict request validators
│   │   └── app.js              # Express app factory
│   ├── tests/                  # Node test runner + Supertest suite
│   ├── .env.example
│   ├── Dockerfile
│   ├── package.json
│   └── server.js
├── agent-service/
│   ├── app/
│   │   ├── agents/             # Gemini orchestrator, prompts, per-request runtime context
│   │   ├── api/                # FastAPI dependencies, middleware, exceptions, routes/
│   │   │   └── routes/         # health.py, images.py, comparisons.py, agent.py, reports.py
│   │   ├── config/             # Pydantic Settings & JSON redacting logger
│   │   ├── schemas/            # Strict Pydantic v2 schemas (common, health, images, comparison, agent, report)
│   │   ├── services/           # health, image_processing, image_comparison, history_repository, reference_comparison, agent_service, pdf_report_service
│   │   ├── tools/              # image_validation, quality, preprocessing, segmentation, features, comparison, agent_tools, exceptions
│   │   ├── utils/              # Sensitive-data redaction & path sanitization
│   │   ├── workflows/          # LangGraph state.py & lesion_analysis_graph.py
│   │   └── factory.py          # FastAPI app factory & lifespan cleanup
│   ├── tests/                  # Pytest + TestClient suite (synthetic fixtures)
│   ├── .env.example
│   ├── Dockerfile
│   ├── main.py                 # ASGI entrypoint
│   ├── pytest.ini              # pythonpath = . & testpaths = tests
│   ├── README.md               # Detailed Python service documentation
│   ├── requirements.txt        # Direct pinned dependencies
│   └── requirements.lock       # Full locked transitive dependencies
├── infrastructure/
│   ├── nginx/
│   │   └── default.conf.template  # Reference reverse-proxy template (not wired into Compose)
│   └── README.md
├── .env.example
├── .gitignore
├── docker-compose.yml          # Development-only Compose stack
└── README.md
```

---

## 5. Prerequisites

- **Node.js** `>= 20.x` and **npm**
- **Python** `>= 3.12` (with `venv` and `pip`)
- **MongoDB 7** (via Docker Compose, local server, or MongoDB Atlas URI)
- **Docker** & **Docker Compose** (for containerized local development)
- **Google Gemini API key** (use the template placeholder for local offline development. A real key is required for live calls and production)

---

## 6. Installation & Environment Setup

### Install Dependencies (Local / Non-Docker)

```powershell
# Frontend
cd frontend
npm install

# Backend
cd ..\backend
npm install

# Python Agent Service (Windows PowerShell)
cd ..\agent-service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
```

On Linux/macOS, activate the virtual environment with `source .venv/bin/activate`.

> **Windows Smart App Control note:** `frontend/package.json` includes a `rollup` override to `@rollup/wasm-node` so Vite and Vitest run cleanly even when unsigned native `.node` binaries are restricted.

### Copy Environment Templates

Never commit `.env` files or expose secret values. Create only missing files. Compose reads the root template values from .env. Per-service files support standalone development. Keep existing credentials intact.

```powershell
# Windows PowerShell
Copy-Item .env.example .env
Copy-Item frontend\.env.example frontend\.env
Copy-Item backend\.env.example backend\.env
Copy-Item agent-service\.env.example agent-service\.env
```

```bash
# Linux/macOS
cp .env.example .env
cp frontend/.env.example frontend/.env
cp backend/.env.example backend/.env
cp agent-service/.env.example agent-service/.env
```

### Key Environment Variables

- **Root `.env` (Docker Compose):**
  - Database: `MONGO_INITDB_ROOT_USERNAME`, `MONGO_INITDB_ROOT_PASSWORD`, `MONGO_INITDB_DATABASE`, `BACKEND_MONGODB_URI`
  - Auth & CORS: `JWT_SECRET`, `FRONTEND_URL`, `VITE_API_BASE_URL`
  - Internal service auth: `INTERNAL_SERVICE_TOKEN` (shared secret required by Compose interpolation)
  - Gemini & timeouts: `GEMINI_API_KEY`, `GEMINI_MODEL` (Compose fallback: `gemini-3.5-flash-lite`; mandatory in `agent-service/.env`), `AGENT_SERVICE_TIMEOUT_MS` (`30000`), `AGENT_ANALYSIS_TIMEOUT_MS` (`105000`), `REQUEST_TIMEOUT_SECONDS` (`30`), `AGENT_REQUEST_TIMEOUT_SECONDS` (`90`), `GEMINI_TIMEOUT_SECONDS` (`35.0`), `GEMINI_MAX_RETRIES` (`2`), `GEMINI_RETRY_BASE_DELAY_SECONDS` (`1.0`), `GEMINI_RETRY_MAX_DELAY_SECONDS` (`8.0`)
  - Storage, rate limits & logging: `STORAGE_TYPE` (`local`), `STORAGE_LOCAL_DIR` (`/app/storage`), `BACKEND_STORAGE_LOCAL_DIR` (`/app/storage`), `AUTH_RATE_LIMIT_MAX_REQUESTS` (`10`), `ANALYSIS_RATE_LIMIT_MAX_REQUESTS` (`10`), `LOG_LEVEL` (`info`)
  - Note: `docker-compose.yml` fixes `NODE_ENV=development` and `ENVIRONMENT=development` for local development. `AGENT_SERVICE_PORT` and `NGINX_PORT` in `.env.example` are reference-only and not published/wired in development Compose.
- **`frontend/.env`:** `VITE_API_BASE_URL` (public URL only; never put secrets in `VITE_*`).
- **`backend/.env`:** `NODE_ENV`, `PORT`, `MONGODB_URI`, `JWT_SECRET`, `FRONTEND_URL`, `AGENT_SERVICE_URL`, `AGENT_SERVICE_TIMEOUT_MS`, `AGENT_ANALYSIS_TIMEOUT_MS`, `INTERNAL_SERVICE_TOKEN`, `STORAGE_LOCAL_DIR`, `MAX_UPLOAD_SIZE_MB`, cookie settings, rate-limit settings, `TRUST_PROXY`, `LOG_LEVEL`.
- **`agent-service/.env`:** See [agent-service/README.md](agent-service/README.md) for the complete variable table (including `RATE_LIMIT_MAX_CLIENTS`, `AGENT_MAX_TOOL_ITERATIONS`, `AGENT_RECURSION_LIMIT`, and image-quality thresholds).

Both `backend` and `agent-service` validate mandatory settings at startup and fail fast without printing secret values.

---

## 7. Running the Application

### With Docker Compose (Development)

`docker-compose.yml` is strictly for **local development** (bind-mounted source folders, `COOKIE_SECURE: "false"`, hot-reload dev servers, and loopback-only published ports).

```powershell
# Validate Compose config
docker compose config --quiet

# Build and start all four services (mongodb, agent-service, backend, frontend)
docker compose up --build
```

- Frontend: `http://127.0.0.1:5173`
- Backend health: `http://127.0.0.1:5000/api/health`
- `mongodb` (`db_net`, `internal: true`) and `agent-service` (`agent_net`) have **no host ports published**.
- Health checks govern startup ordering: `backend` waits for healthy `mongodb` and `agent-service`; `frontend` waits for healthy `backend`.
- On Windows Docker Desktop, bind-mounted file-watching (`node --watch`, Vite HMR) may not reliably receive `inotify` events; restart the affected container after code edits if needed.

### Running Services Individually

```powershell
# Frontend (http://localhost:5173)
cd frontend
npm run dev

# Backend (http://localhost:5000)
cd backend
npm run dev

# Agent Service (http://localhost:8000)
cd agent-service
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload --no-access-log
```

---

## 8. API Endpoints

### Public Backend API (`backend/`, base path `/api`)

| Group | Method | Path | Auth | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Health** | `GET` | `/api/health` | Public | Overall status, uptime, environment, MongoDB state |
| | `GET` | `/api/health/live` | Public | Liveness probe |
| | `GET` | `/api/health/ready` | Public | Readiness probe |
| **Auth** | `POST` | `/api/auth/register` | Public | Create user account (strict rate limit) |
| | `POST` | `/api/auth/login` | Public | Authenticate and set HTTP-only JWT cookie |
| | `POST` | `/api/auth/logout` | Public | Clear authentication cookie |
| | `GET` | `/api/auth/me` | JWT Cookie | Return authenticated user profile |
| **ML** | `GET` | `/api/lesions/ml/status` | JWT Cookie | Check research model availability |
| | `POST` | `/api/lesions/:lesionId/records/:recordId/predict` | JWT Cookie | Run or retrieve verified scores for the active artifact |
| **Lesions** | `POST` | `/api/lesions` | JWT Cookie | Create lesion (metadata-only or with initial image) |
| | `GET` | `/api/lesions` | JWT Cookie | List authenticated user's lesions |
| | `GET` | `/api/lesions/:lesionId` | JWT Cookie | Retrieve lesion details, records, and comparisons |
| | `GET` | `/api/lesions/:lesionId/records` | JWT Cookie | List lesion records chronologically |
| | `POST` | `/api/lesions/:lesionId/records` | JWT Cookie | Upload a new timestamped lesion image record |
| | `GET` | `/api/lesions/:lesionId/records/:recordId/image` | JWT Cookie | Stream original image (verified via SHA-256) |
| | `POST` | `/api/lesions/:lesionId/records/:currentRecordId/analyze` | JWT Cookie | Run Guided Analysis via LangGraph/Gemini (dedicated analysis rate limit) |
| | `POST` | `/api/lesions/:lesionId/records/:currentRecordId/report/pdf` | JWT Cookie | Generate and stream safety-validated educational PDF report |
| | `POST` | `/api/lesions/:lesionId/comparisons` | JWT Cookie | Run confirmed longitudinal OpenCV comparison |
| | `GET` | `/api/lesions/:lesionId/comparisons/:comparisonId` | JWT Cookie | Retrieve stored comparison metadata |
| | `GET` | `/api/lesions/:lesionId/comparisons/:comparisonId/artifacts/:artifactName` | JWT Cookie | Stream one of 6 labeled comparison PNG artifacts |

### Internal Agent Service API (`agent-service/`, private `agent_net`)

| Method | Path | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/ml/status` | Internal token | Loaded version and artifact digest |
| `POST` | `/api/v1/ml/predict` | Internal token | Multipart file for approved CPU inference |
| `GET` | `/health` | Internal network | Status, model name, `gemini_configured`, storage mode, uptime |
| `POST` | `/api/v1/images/quality` | Internal network* | Blur, brightness/exposure, and 3×3 illumination assessment |
| `POST` | `/api/v1/images/preprocess` | Internal network* | Aspect-preserving preprocessing metadata (`BGR -> RGB`) |
| `POST` | `/api/v1/images/features` | Internal network* | Classical segmentation and experimental visual features |
| `POST` | `/api/v1/comparisons/compare` | `X-Internal-Service-Token` + `X-Authenticated-User-Id` | Confirmed ORB+RANSAC photographic comparison + artifacts |
| `POST` | `/agent/analyze` | `X-Internal-Service-Token` (optional `X-Authenticated-User-Id`) | Dynamic 7-tool LangGraph/Gemini educational analysis |
| `POST` | `/api/v1/reports/pdf` | `X-Internal-Service-Token` | Safety-validated in-memory ReportLab PDF generation |

*\*`/api/v1/images/*` endpoints currently rely on private Docker network isolation rather than `X-Internal-Service-Token`.*

---

## 9. Testing Commands

```powershell
# Python agent-service (agent-service/pytest.ini configures pythonpath and testpaths)
cd agent-service
.\.venv\Scripts\python.exe -m pytest -v --tb=short
# Or, with .venv activated:
pytest -v --tb=short

# Optional live Gemini smoke test (consumes API quota; skipped by default)
$env:RUN_LIVE_GEMINI_TESTS="1"
.\.venv\Scripts\python.exe -m pytest -v tests/test_agent_gemini_live.py

# Backend (Node test runner + Supertest)
cd ..\backend
npm test

# Frontend (Vitest + production build)
cd ..\frontend
npm test
npm run build
```

All normal test suites use deterministic synthetic fixtures and mocked Gemini/in-memory stores with zero external API costs.

---

## 10. Security Controls & Medical Safety

- **Authentication & Authorization:** `bcryptjs` password hashing, HTTP-only JWT cookies (`SameSite` configurable, `Secure` mandatory when `NODE_ENV=production`), strict `userId` ownership scoping on all lesion/record/comparison/artifact/PDF queries.
- **Internal Service Boundary:** `INTERNAL_SERVICE_TOKEN` protects `/agent/analyze`, `/api/v1/comparisons/compare`, and `/api/v1/reports/pdf` (endpoints fail closed with `503 SERVICE_AUTH_NOT_CONFIGURED` when unset). Internal `401` errors are never relayed as browser session expiry.
- **File & Integrity Guards:** Magic-byte/MIME/extension checks, header dimension & pixel-bomb limits, bounded worker pool, immutable original uploads (`flag: 'wx'`), and SHA-256 verification when reading original record images.
- **Report Safety & XSS Defense:** `SafeEducationalSummary.jsx` avoids `dangerouslySetInnerHTML`, raw HTML injection, and unsafe URLs. Python re-validates PDF report content against medical-safety rules **before** rendering (`422 REPORT_SAFETY_REJECTED`), sets `Cache-Control: private, no-store`, `X-Content-Type-Options: nosniff`, and safe `Content-Disposition: attachment` filenames.
- **HTTP Hardening & Logging:** Helmet headers, strict CORS allowlists, request size/timeout limits, `express-rate-limit` middleware, NoSQL/prototype key stripping, and secret-redacting structured JSON logs.

---

## 11. Known Limitations

- **Not for clinical or diagnostic use:** Computational quality heuristics, Lab/Otsu segmentation, experimental visual features, and photographic comparisons are **not** clinically validated and cannot establish diagnoses or biological change.
- **No Guided Analysis persistence:** Completed Guided Analysis reports live in transient React state only and are cleared on page refresh. Downloading a PDF without an active in-memory analysis generates a summary strictly from stored MongoDB metadata and applicable comparison data and the latest verified scores for the requested photograph, when available.
- **No reference-image dataset:** `ReferenceComparisonProvider` contains only `UnavailableReferenceComparisonProvider`, so non-longitudinal `lesion_image_comparison_tool` calls explicitly report `unavailable`.
- **No delete/edit endpoints:** Creating lesions, records, comparisons, and PDFs is supported; deleting or editing records/accounts is not implemented.
- **Development-only Compose & production gaps:** `docker-compose.yml` uses dev servers, bind mounts, and `COOKIE_SECURE: "false"`. `infrastructure/nginx/default.conf.template` is **not** wired into Compose and currently sets `proxy_read_timeout 60s` (shorter than `AGENT_ANALYSIS_TIMEOUT_MS=105000ms` — must be increased before production use).
- **Single-instance rate limiting & minor startup checks:** Rate limiters use in-memory stores (no Redis); `INTERNAL_SERVICE_TOKEN` is checked at request time rather than startup; `/api/v1/images/*` lack internal token middleware; comparison PNG artifacts do not yet store/verify SHA-256 digests; the regular backend suite uses in-memory stores. Run `node --test backend/tests/ml.mongo.integration.js` with Docker for isolated MongoDB concurrency coverage.
- **Regex safety filter limits:** Automated claim validation is defense-in-depth rather than a semantic guarantee, and negated disclaimer phrasing can occasionally trigger a conservative safety fallback.
