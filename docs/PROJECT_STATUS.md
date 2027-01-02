# DermaGuard AI continuity

Research and education only. Baseline `main` at `2cef54c77ac659f4b9ab345454bfdd6dd4b37529`. The original ML tree was untracked at handoff. The release includes the ML source. Private manifests remain local.

## Application

React/Vite → Express → MongoDB for authentication, lesion records and comparisons. The backend calls FastAPI for bounded OpenCV analysis, comparison, LangGraph tool orchestration with Gemini, and educational PDFs. Guided analysis lives in React memory. PDFs can fall back to stored metadata and comparisons. Direct agent history and reference providers default to unavailable. Existing analysis, history and PDF routes have no classifier dependency.

## Milestones and data boundary

- M1 audit and follow-up reports exist in `ml/reports`. Original data lives at `D:\DermaGuard-data\PAD-UFES-20`. No image access is needed for M4.
- M2 approved manifests passed checksums and leakage tests. Keep the three files byte-identical. Never regenerate assignments. Use only `outer_split=dev` and `dev_fold`. The five folds hold 387, 386, 384, 388 and 384 images across 1,165 unique patients. MEL has 45 images from 31 patients. Low support and limited population diversity constrain generalization. Quality heuristics must not automatically exclude images.
- M3 loader, EfficientNetB0 training, resume logic and notebook exist. CPU fixture tests passed. The T4 smoke run and full training are external to this workspace. No verified full-CV result yet.
- **M4 pending real evaluation.** Infrastructure tested on synthetic folds only. No frozen-test access, model approval or clinical validation.

## Run from PowerShell

```powershell
Set-Location 'D:\Minor project\skin-lesion-agent'
# First setup only if .venv-ml is absent
agent-service\.venv\Scripts\python.exe -m venv .venv-ml
.\.venv-ml\Scripts\python.exe -m pip install -r ml/requirements-m4.txt
.\.venv-ml\Scripts\python.exe -m pytest -q ml/tests
Push-Location agent-service
.\.venv\Scripts\python.exe -m pytest -q
Pop-Location
npm.cmd --prefix frontend test
npm.cmd --prefix backend test
```

Leave the opt-in live Gemini test disabled. The ML environment is isolated from the agent. See the root README for the existing application startup commands.

## Historical Drive workflow

Install or start Google Drive for desktop, sign in to the account with My Drive/DermaGuard and enable streaming or mirroring. Confirm that `skin-lesion-agent/ml` and `training artifacts` are visible under the same DermaGuard folder. The PowerShell process uses that mounted filesystem independently of the chat connector. No API key or OAuth file is required.

```powershell
Set-Location 'D:\Minor project\skin-lesion-agent'
.\scripts\run_ml_workflow.ps1
```

Run once while training is active and leave the terminal open. The default checks every 120 seconds. Ctrl+C stops local monitoring safely. Restart the same command to resume. Use `-DriveRoot 'G:\My Drive\DermaGuard'` or set `DG_DRIVE_ROOT` for a custom path. Multiple detected projects require an explicit choice. Optional switches:

- `-StatusOnly` reads progress once with no writes.
- `-SyncOnly` synchronizes just the M4 evaluation files.
- `-Once` synchronizes and checks once, running evaluation only if ready.
- `-PollSeconds 300` changes the polling interval. `-NoNotification` suppresses the Windows balloon.

The local copies of `artifacts.py`, `evaluate.py`, `requirements-m4.txt` and `notebooks/m4_development.ipynb` are authoritative under the Drive project's ml folder. Changed M4 files are replaced. All M3 files stay read-only. The script verifies mounted bytes. Drive for desktop handles subsequent cloud propagation.

Progress reports the last persisted epoch using history or checkpoint metadata. Best-checkpoint fallback can lag training. Ten complete fold summaries plus the required files trigger a new local snapshot. It includes available histories, resume checkpoints and variant summaries. The workflow compares SHA-256 hashes before and after transfer, runs the existing development evaluator and publishes `artifacts/workflow/latest.json` only on success. Its `run` field points to the directory containing `m3_full_cv`, `verified.json` and `m4/README.md` with linked matrices. The console prints the report path and attempts a Windows notification. Unchanged verified runs are reused. A failed snapshot remains isolated. Resolve sync or validation errors and rerun. No export, deployment or frozen evaluation is triggered.

## Manual Colab alternative

1. Sync the current ML sources and exact M2 manifests to `/content/drive/MyDrive/DermaGuard/skin-lesion-agent`. Open `ml/notebooks/m4_development.ipynb` in a fresh CPU runtime and run all cells. It reads `/content/drive/MyDrive/DermaGuard/training artifacts/m3_full_cv` and writes a new sibling `m4_dev_v1`. Overrides are `DG_REPO_DIR` and `DG_ARTIFACT_DIR`. M3's checked-in default is different (`m3_artifacts`).
2. Require both `efficientnet_b0_frozen` and `efficientnet_b0_finetuned`, each with `fold_0` through `fold_4`. Each needs `fold_config.json`, `fold_metrics.json`, `best_checkpoint.pt` and `val_oof_logits.npz`. Use trusted, quiescent artifacts. M4 checks the M3 notebook settings (seed 42, batch 32, stages 6/0 and 6/24), fingerprints, class weights, best epoch, state tensors, exact sorted IDs, labels, classification metrics and weighted loss. Investigate any mismatch against the actual run before proceeding. M3 lacks signed source hashes, so these checks cannot prove which weights produced every logit. Archive M4's SHA-256 inventory. Resume pickles are unnecessary.
3. Review `README.md`, confusion SVGs, `classes.csv` and `evaluation.json`. For local evaluation place an unchanged copy under the ignored directory below. Choose a fresh output directory on each run.

```powershell
.\.venv-ml\Scripts\python.exe -m ml.evaluate artifacts/m3_full_cv artifacts/m4_dev_v1
```

## Analysis and selection protocol

Pool one held-out prediction per development image. Majority votes use training-fold counts, lowest index on ties and a 1e-15 probability floor. Majority NLL depends on this convention. PR area uses trapezoidal integration. Undefined one-vs-rest areas are null. Brier sums squared errors over six classes. ECE uses 15 equal-width top-confidence bins. Report percentile 95% intervals using 2,000 whole-patient resamples, seed 42, preserving image multiplicity. MEL recall omits draws without MEL. These intervals condition on fitted models and temperatures.

Rank raw EfficientNet variants by pooled macro-F1, then balanced accuracy (both six decimals), then lower NLL, then frozen. Majority is a sanity check. Stop for review if the candidate fails to beat majority on macro-F1. Review per-class errors and support before approval. Validation-based epoch and variant selection can inflate performance. Scalar temperature minimizes development OOF NLL over [0.05, 20]. Rescoring those same rows is optimistic.

The proposed final predictor averages all five selected checkpoints' **logits** equally, then applies softmax. Each OOF row represents only one held-out model. Averaging all five on development would leak training examples. Export defaults to raw probabilities. Require independent development calibration evidence and separate approval before adding a temperature to ensemble metadata. Lock weights, class order, preprocessing, aggregation, calibration and evaluation protocol before any separately authorized frozen-test run.

## Export and service boundary

After candidate review only, run the following against the locally reviewed report and original artifacts.

```powershell
.\.venv-ml\Scripts\python.exe -m ml.export artifacts/m3_full_cv artifacts/m4_dev_v1/evaluation.json artifacts/dg-v1 dg-v1
```

Export verifies the selected source hashes and writes five fixed-shape CPU ONNX graphs plus versioned metadata. Parity probes compare logits at rtol 1e-4 and atol 1e-5. Repeat parity on approved representative development inputs before release. Grad-CAM in `ml.export.grad_cam` uses each model's last convolutional feature block. It visualizes model attribution in letterboxed coordinates and has no clinically validated localization meaning.

## Prediction integration and inactive defaults

The default Compose configuration starts with inference disabled. For the approved local model, use the pinned startup script. An approved deployment requires a separate decision after M4 review. Existing image upload, comparison, Guided Analysis and educational reports remain independent of the model.

- Authenticated Express routes are `GET /api/lesions/ml/status` and `POST /api/lesions/:lesionId/records/:recordId/predict`. Send an empty request body. Express loads the owner's photograph, verifies its SHA-256 and uses internal-token FastAPI routes `GET /api/v1/ml/status` and multipart `POST /api/v1/ml/predict`. Missing artifacts yield unavailable status and HTTP 503 on prediction.
- MongoDB stores `mlPredictions` on each lesion record. A conditional append deduplicates concurrent writes by artifact SHA-256. Earlier versions stay accessible. Image and bundle digests, version, timestamp, raw and optional calibrated scores, optional transparent overlay and optional explanation travel together. Old records need no migration. Monitor document size if many versions accumulate.
- The timeline offers explicit inference per photo, historical version selection, raw/calibrated display and previous-photo scores for the same artifact only. Stored results remain visible offline from the model. The PDF service accepts the latest saved scores only from the authenticated backend and checks the image hash again. It omits that section without a verified result.
- New ONNX exports return logits and six signed 7x7 class maps per member. With global average pooling and a linear head the gradient equals the class weight divided by spatial area. Average signed contributions over five folds for the highest scoring class, rectify, resize and remove the centered M3 padding. The UI overlays this PNG on the original oriented photo with adjustable opacity. Logits-only bundles and zero positive attribution omit the overlay. Attribution cannot establish clinical localization or biological change.
- `ML_GEMINI_EXPLANATIONS=false` by default. When enabled, a separate LangGraph workflow sends only validated six-class scores to Gemini for new predictions. It accepts only a correct ranked selection and renders numbers locally. Invalid responses, ties at the top, outages and timeouts yield no explanation. No user notes, images or identifiers go into this request. The existing seven-tool Guided Analysis workflow remains separate.

## Packaging and checks

Build from the project root with `docker compose build agent-service`. The allowlisted Docker build context packages Pillow, ONNX Runtime and the two shared runtime modules. No model files are baked into the image. Compose mounts `ML_MODEL_DIR` (default `./artifacts/approved`) read-only at `/models`. Leave `ML_METADATA_SHA256` empty until the actual bundle and its digest are approved. For non-Docker use, put the repository root on PYTHONPATH, install ONNX Runtime and Pillow in the deployment environment and point `ML_ARTIFACT_DIR` at the reviewed directory. No training or monitoring process needs restarting.

Regression checks include the standard suites above plus `npm.cmd --prefix frontend run build`, `docker compose config --quiet` and `node --test backend/tests/ml.mongo.integration.js` (requires Docker and launches an ephemeral MongoDB 7 instance). CPU fixtures verify Grad-CAM equivalence, ONNX parity and output shape. The offline image smoke test verified model-unavailable handling.

## Historical Compose QA · 2026-12-28

Started the stack with `docker compose up -d --build --wait`. The React app served at http://localhost:5173, Express health at http://localhost:5000/api/health showed MongoDB connected and the private FastAPI agent passed its health check. Chrome QA used generated circular test images and separate local accounts. No clinical data or training images were used.

- Verified registration, blank-field errors, login, refresh persistence, logout, protected-route redirects, lesion creation, follow-up upload, stored history, and explicit comparison consent. An unsupported file type was blocked in the UI and a corrupt PNG upload returned 422.
- Verified OpenCV quality and feature processing and persistence of the comparison. The low-texture pair produced fair quality, uneven illumination and unreliable alignment. The app withheld unavailable visualizations. A second authenticated owner received 404 for lesion details, image, prediction and PDF. The denial page exposed no other owner's record.
- Live Guided Analysis used Gemini and LangGraph, executed seven tools and completed with warnings. A three-page PDF downloaded in Chrome (9,480 bytes), contained the QA record and omitted model scores. The record-only endpoint also returned a PDF. Status showed no approved model and a valid prediction request returned 503 MODEL_UNAVAILABLE.
- Fixed a PDF 404 caused by forwarding an ephemeral comparison ID. Express now resolves the saved comparison for the authorized pair. PDF safety rejection remains enforced. Blob errors retain their code and the user can explicitly request a separate stored-record summary. This rejection branch was tested with a mocked error after an earlier live 422. The final live guided report passed safety validation.
- Fixed clipped mobile confirmation controls, dialog focus containment and restoration, comparison history overflow, low-contrast labels, missing icon and stale Vite bind-mount updates. Checked all routes including 404 at 1366, 360 and 320 CSS pixels and ran desktop axe WCAG A/AA scans. No violations reported in the final scanned states. The pre-redesign build used a dark theme. Signed-out session probes return expected 401s. Rapid repeated QA reached 429 with a readable retry message. Limits were unchanged.
- Tests passed on 45 frontend, 145 backend and 126 agent cases. The separately gated live Gemini pytest was skipped. The Vite production build and Compose builds passed. Screenshots, synthetic fixtures and the sample PDF remain local under ignored `artifacts/qa/`. QA accounts and synthetic records remain in the local development database.

M3 is paused per developer report. Leave training, monitoring, checkpoints and approved manifests alone. Real M4 evaluation, trained-model probabilities, calibration, attribution overlays, model-grounded Gemini, versioned model history and PDFs with genuine predictions still require reviewed artifacts. Verify on approved development inputs before release. No frozen-test authorization.

## GPU-independent readiness

All 29 exclusion decisions match the original map fingerprint. All three private manifest hashes passed. Preparation refuses existing manifest outputs. Git ignores the private files.

Chrome checked ten views at 320, 360 and 1366 pixels with no horizontal overflow or desktop axe findings. Synthetic uploads and comparison persisted. Missing inference returned MODEL_UNAVAILABLE. Historical scores require matching version, digest and score basis. Guided text uses conservative score filters. The optional explanation graph and stored results reject unsupported score statements.

Passed 41 ML, 146 backend, 47 frontend, 127 agent and one isolated MongoDB test. Live Gemini pytest skipped. Vite build, both Compose checks and seven Mermaid renders passed. ONNX Runtime 1.32.0 imported with read-only /models. Real model validation and a recovery drill remained pending at that checkpoint.

## GPU-independent checkpoint · 2026-12-29

Fine-tuning is active per developer report. The local history-only restart guard and release checks passed affected CPU regressions. The actual Fold 2 restart cause remains unresolved. See [recovery investigation](CHECKPOINT_RECOVERY.md) and [release procedure](FINAL_ACTIVATION.md).

The isolated synthetic restore passed for two documents, indexes, one original image, owner access, cross-owner denial and corruption detection. See [recovery evidence](DEPLOYMENT.md#synthetic-recovery-evidence--2026-12-29). Production recovery and trained-model validation remain pending. The [acceptance checklist](FINAL_ACCEPTANCE.md) tracks remaining evidence.

## M4 evidence review

The developer reports ten completed runs and exact T4 replay of 3,858 development predictions, with five cross-precision loss discrepancies. Historical runtime identity and the arithmetic mechanism remain unresolved. The complete original transcript and source snapshot are required for independent verification. Use the [controlled release procedure](FINAL_ACTIVATION.md) and the [single Colab notebook](../ml/notebooks/m4_development.ipynb). The original five-phase checklist remains in force. Real evaluation, candidate selection, export and activation remain pending. No frozen evaluation is authorized.

## Historical checkpoint — dg-v1 independent evaluation preparation

All eight archive checksums matched. The five signed-map ONNX members loaded in CPU Runtime 1.32.0. The release record links the approved development digest and reports 150 parity comparisons, 150 signed-gradient checks and maximum absolute logit error 1.4781951904296875e-05. The original development metric table is unavailable locally.

An isolated FastAPI container, disposable MongoDB, Express, React and Chrome verified two synthetic uploads, prediction persistence, owner restrictions, comparison, opacity and PDF delivery. Direct inference and HTTP scores were identical. Decoded overlay pixels matched. A simulated Gemini planner exercised the real LangGraph score path. The normal deployment remains inactive. The [locked notebook](../ml/notebooks/dg_v1_frozen_evaluation.ipynb) awaits explicit authorization. No frozen images were accessed.

## Historical checkpoint — independent evaluation reviewed

The three supplied archives passed linkage checks. The full T4 transcript passed the pinned evidence gate. The original development and independent matrices reproduce the reported classification scores. See [results](RESULTS.md) for the estimates, intervals, limitations and runtime. No frozen inference was repeated. The normal application remains inactive pending explicit approval.

The isolated model test verified genuine ONNX scores and decoded CAM pixels, versioned MongoDB history, authorization, comparison and PDF output. A separately exercised live Gemini call used only the verified vector from a synthetic input. The returned ranking passed the restricted graph. Normal score explanations remain off. The [local script](DEPLOYMENT.md#local-dg-v1-activation) passed verification-only mode. See [acceptance](FINAL_ACCEPTANCE.md) for remaining decisions.

## Current local status — dg-v1 activated

The botanical journal replaces the earlier dark interface. Its patient PDFs use one A4 page for an assessment and two for a comparison. They include verified photographs and eligible attention maps. Model identifiers stay in the journal. Truncated notes point to the full entry. See the [demo](DEMO_SCRIPT.md) and [independent results](RESULTS.md).

The owner authorized local research activation. The normal stack passed deployment checks. The pinned dg-v1 bundle is mounted read-only. MongoDB is connected and the optional score explanation flag is off. Chrome exercised two synthetic images, six raw scores, attribution, saved history, comparison and PDF generation. The guided analysis returned HTTP 200 with seven tools and warnings. Four cross-owner requests returned 404. The direct ONNX result matched the saved scores and decoded overlay pixels.

Rollback disabled inference and returned MODEL_UNAVAILABLE while preserving saved scores. Reactivation restored the same version and digest. The active browser rehearsal lasted eight minutes, excluding rollback. The local account and synthetic history created during this run remain in the development database. The [acceptance checklist](FINAL_ACCEPTANCE.md) distinguishes local checks from formal approvals and production recovery.

The separate unavailable-model rehearsal also lasted eight minutes. The fallback PDF omitted model scores. Ten diagrams rendered successfully. Both rehearsals used scripted timing, without narration.
