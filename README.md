# DermaGuard AI

**A private skin photo journal and educational image analysis prototype.**

React · Express · MongoDB · FastAPI · OpenCV · LangGraph · ONNX Runtime

DermaGuard lets a user keep dated photographs, assess image quality, compare follow-ups and download a concise report. The optional **dg-v1** research model produces six uncalibrated scores and a model attention map.

> AI-assisted assessment. Not a confirmed medical diagnosis.

[Try the synthetic demo](docs/DEMO_GUIDE.md) · [Eight-minute walkthrough](docs/DEMO_SCRIPT.md) · [Model card](docs/MODEL_CARD.md) · [Evaluation results](docs/RESULTS.md)

![DermaGuard public overview](docs/screenshots/overview.png)

## First walkthrough

Use a disposable account and synthetic photographs. The application starts with inference disabled unless you use the pinned activation script. To check the fallback, open a new record with the model unavailable and confirm that it shows no scores or attention map.

1. Sign in and choose **New assessment**. Add a name, a photograph and an optional note. Review the focus and lighting feedback.
2. Open the saved assessment. With dg-v1 loaded, select **Run assessment**. Inspect the six scores and adjust the attention map opacity. Without a model, you can still use the journal and download reports.
3. Add a follow-up. Select the earlier and later photographs and confirm they show the same spot. Check alignment quality before interpreting any differences. Lighting and angle can change the image.
4. Download the one-page assessment or two-page comparison PDF. The journal retains technical identifiers and full notes.

![Assessment page with genuine dg-v1 scores and attention map for a synthetic circle](docs/screenshots/assessment.png)

The screenshots show the running application with synthetic input. The scores in the screenshot are specific to that image.

## System architecture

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
    F --> J["ONNX Runtime CPU"]
    K["Read-only dg-v1 bundle"] --> J
```

Express verifies the HTTP-only JWT cookie, checks ownership and validates uploaded JPEG, PNG and WebP images. It verifies the stored image digest before inference or reporting. MongoDB and FastAPI have no published host ports. Only the frontend and API bind to loopback in development.

**Guided review.** LangGraph coordinates image quality, preprocessing, feature analysis, history, comparison, safety and reporting tools. Gemini can plan tool calls when configured. The service validates the educational output before display. Optional score explanations use a separate constrained workflow and are disabled by default. Use synthetic images for demonstrations involving external services.

## Research pipeline and measured results

The PAD-UFES-20 development partition contains 1,929 images from 1,165 patients. Five patient-grouped folds compared frozen and fine-tuned EfficientNet-B0 transfer learning. Each development out-of-fold (OOF) prediction came from one model that held out the patient. Selection used macro F1, balanced accuracy and lower negative log-likelihood in that order.

The locked dg-v1 ensemble averages five fine-tuned members’ logits before softmax. The independent test used 340 images from 206 different patients. The test partition is closed.

| Evaluation | Accuracy | Macro F1 | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Frozen backbone, development OOF | 59.98% | 53.45% | 56.33% |
| Fine-tuned, development OOF | 70.92% | 66.39% | 66.22% |
| **Independent five-member ensemble** | **72.94%** | **66.44%** | **66.99%** |

**Limitations.** Independent squamous cell carcinoma recall was 8/27 (29.63%). Melanoma recall was 4/7 (57.14%), with only five patients represented. The single-region dataset has class imbalance and limited darker skin phototype coverage. Scores are uncalibrated and cannot estimate disease probability. The classifier cannot reliably recognize conditions outside its six categories. Attention maps have no validated clinical localization meaning. External and clinical validation remain outstanding.

[Patient-cluster intervals and error analysis](docs/RESULTS.md) · [Architecture and workflows](docs/ARCHITECTURE.md) · [Release controls](docs/FINAL_ACTIVATION.md)

## Local installation

Use Docker Desktop with Compose, PowerShell and Python 3.12. The Docker images include Node 22. For local JavaScript tests use Node 22.12+ on the 22 series or Node 24.

```powershell
git clone https://github.com/Yuvraj0904/skin-lesion-agent.git
Set-Location skin-lesion-agent
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Edit the root environment file before starting. Set private MongoDB initialization credentials and the corresponding backend connection URI. Generate separate strong values for JWT_SECRET and INTERNAL_SERVICE_TOKEN. Set GEMINI_API_KEY for live guided review. Keep private values out of VITE variables. The template defaults to an empty model pin.

```powershell
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
```

Open [localhost:5173](http://localhost:5173/). The API is on loopback port 5000. See [environment configuration and recovery](docs/DEPLOYMENT.md) for standalone services and backup requirements.

### Approved local model

The repository excludes weights, private manifests and evaluation inputs. Place the separately verified archive at **artifacts/dg-v1-verified.zip**. From the project root, prepare the ML environment once and run the activation script.

```powershell
python -m venv .venv-ml
.\.venv-ml\Scripts\python.exe -m pip install -r ml/requirements-m4.txt
.\scripts\dg_v1_local.ps1 -Activate
```

The script checks the archive, eight checksums, evaluation linkage, five model contracts and the pinned metadata digest. It verifies a read-only mount and the authenticated service status. Use the activation command for subsequent model-enabled starts. The same script without a switch verifies the archive only. The -Rollback switch disables new inference while retaining saved results.

## Testing

Run from the repository root. The suites use synthetic fixtures. The live Gemini smoke test is opt-in. Prepare the ML environment above for the ML suite even if you skip activation.

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
npm.cmd --prefix backend ci
python -m venv agent-service/.venv
.\agent-service\.venv\Scripts\python.exe -m pip install -r agent-service/requirements.lock
Push-Location agent-service
.\.venv\Scripts\python.exe -m pytest -q
Pop-Location
npm.cmd --prefix backend test
node --test backend/tests/ml.mongo.integration.js
.\.venv-ml\Scripts\python.exe -m pytest -q ml/tests
```

## Project structure and academic material

| Directory | Purpose |
| --- | --- |
| [frontend](frontend/) | React, Vite, Tailwind, journal and comparison views |
| [backend](backend/) | Express, MongoDB, authenticated image storage and report delivery |
| [agent-service](agent-service/) | FastAPI, OpenCV, LangGraph, Gemini, ONNX and ReportLab |
| [ml](ml/) | Patient grouping, training, evaluation, provenance checks and export |
| [scripts](scripts/) · [infrastructure](infrastructure/) | Local activation, recovery workflows and proxy configuration |
| [docs](docs/) | [API](docs/API_REFERENCE.md), [database](docs/DATABASE_SCHEMA.md), [project status](docs/PROJECT_STATUS.md) and [acceptance gates](docs/FINAL_ACCEPTANCE.md) |

This academic project aligns with UN Sustainable Development Goal 3 through health awareness. See the [project report](docs/academic/PROJECT_REPORT.md), [paper draft](docs/academic/RESEARCH_PAPER_DRAFT.md), [presentation](docs/academic/PRESENTATION_OUTLINE.md), [viva questions](docs/academic/VIVA_QUESTIONS.md) and [references](docs/academic/REFERENCES.md). Formal acceptance and production recovery verification remain open.
