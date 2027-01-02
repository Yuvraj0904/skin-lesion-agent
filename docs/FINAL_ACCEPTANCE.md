# Final acceptance

The five application phases follow the original implementation sequence. Local dg-v1 is active for educational research. Research evidence, activation and recovery are cross-cutting gates. Keep private evidence outside Git.

## Phase 1 — Project foundation

- [x] Verified the current build, regression suites and browser evidence for account creation, session expiry, upload validation, quality, history, comparison, mobile layouts and accessible controls.
- [x] Reviewed local cookie settings, origin allowlist, proxy trust, rate limits, network isolation, log redaction and secret configuration. See the [local review](DEPLOYMENT.md#local-configuration-review).
- [ ] Approve educational scope, consent boundaries, permitted data sources and retention. Attach the scope decision and data inventory.

## Phase 2 — Authentication and protected access

- [x] The owner-scoped regression suite covers record, image, comparison artifact, prediction and PDF denials, including spoofed input. The recovery test rejected an altered image digest.

## Phase 3 — Image validation and processing

- [x] Validated synthetic uploads, invalid file rejection, bounded image quality processing and experimental OpenCV features.

## Phase 4 — LangGraph and Gemini orchestration

- [x] The normal app returned HTTP 200 with seven guided tools and completed with warnings. The verified model tool supplied only six synthetic-image scores to live Gemini. The returned plan passed the ranking check. The local renderer preserved the original values.
- [x] Regression tests cover unsupported Gemini plans, fabricated scores, unsafe report text and timeout behavior. The fallback returned MODEL_UNAVAILABLE and preserved the empty prediction history.
- [ ] Retain formal external consent and medical-safety review evidence.

## Phase 5 — Longitudinal tracking and comparison

- [x] Isolated smoke test with two synthetic photos, trained ONNX inference, MongoDB persistence, real browser overlays, history, comparison, PDF and cross-owner denial.

## Research model evidence and activation

- [x] Verified three private manifest hashes, 29 exclusion decisions and patient-grouped separation through the existing ML regressions and report linkage. Private files are excluded from Git.
- [x] Preserved the ten fold inventories and fingerprints in the approved evidence archive. The [Fold 2 investigation](CHECKPOINT_RECOVERY.md) documents the reproduced restart cases and unresolved historical cause.
- [x] Verified the pinned development report and full T4 evidence gate. The archive contains the loss audit, class support, confusion matrices, patient intervals and majority comparison. Historical runtime identity remains unknown.
- [x] Verified staged dg-v1 archive checksums, metadata linkage, five graph contracts and raw-score policy. The release record reports 150 parity and 150 signed-gradient checks.
- [x] Verified the approved development table, ranking, class support and limitations. The [results](RESULTS.md) include SCC and MEL errors.
- [x] Reviewed the supplied independent aggregate ZIP, checked model linkage, reproduced the confusion-matrix metrics and recorded calibration and uncertainty. No test rerun or tuning.
- [x] Checked metadata, member hashes and source linkage. The supplied development record reports 150 parity and 150 signed-gradient checks. Local inference verified decoded attribution pixels against the runtime.
- [x] Received explicit local activation approval after held-out review. Verified the read-only mount, authenticated version, six scores, image binding, persistent history and duplicate suppression. Version isolation is covered by regression tests.
- [x] Verified the six PDF scores against direct ONNX inference. The journal retains model identity in Technical details. Rollback returned 503 and retained the saved record. Restoring dg-v1 recovered the original pin and cached result.

## Handover and recovery

- [x] The disposable MongoDB restore reproduced the synthetic record, image, indexes, owner checks and corruption detection.
- [ ] Restore an encrypted consistent database and storage backup into an isolated environment. Record checksums, recovery duration, recovery point, restored indexes, ownership, image integrity and PDF checks. Follow [deployment guidance](DEPLOYMENT.md).
- [x] Review [abstract](academic/ABSTRACT.md), [project report](academic/PROJECT_REPORT.md), [paper](academic/RESEARCH_PAPER_DRAFT.md), [slides](academic/PRESENTATION_OUTLINE.md), [viva](academic/VIVA_QUESTIONS.md) and [references](academic/REFERENCES.md). Reconcile all values with approved evidence.
- [x] Rehearsed both [demo paths](DEMO_SCRIPT.md) with timed browser automation. Each lasted 480 seconds. The fallback used a disposable stack and a stored-record PDF with no scores. The active rehearsal included live guided analysis. This timing covers scripted actions and pauses, without spoken delivery.
- [ ] Obtain final sign-off after all applicable gates. Production recovery and formal approval remain open.
