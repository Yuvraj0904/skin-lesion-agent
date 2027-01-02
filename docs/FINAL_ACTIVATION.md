# Controlled release procedure

## Current gate — local dg-v1 activation

The independent evaluation is complete. The frozen partition is closed. The [results](RESULTS.md) and [model card](MODEL_CARD.md) document the limitations. Review SCC and MEL errors before any demonstration. The authorized local activation procedure is the [local startup and rollback guide](DEPLOYMENT.md#local-dg-v1-activation). The script defaults to verification only. The owner explicitly authorized dg-v1 for local research use. The authorization excludes production deployment. The original archive and inactive staging directory remain intact.

## Historical development procedure

The following sections preserve the development and recovery record. Do not repeat the frozen test, diagnostics, selection or export for dg-v1.

Run from the repository root in PowerShell after training finishes. Every step requires a successful preceding check. Use a trusted, quiescent local snapshot acquired through an authorized transfer. No desktop sync is required. Keep private manifests under ml/reports. Use fresh, ignored output directories. Record the Git revision, package versions, snapshot inventory and reviewer decisions separately.

## M4 completion for the reported T4 run

Use the self-contained [Colab notebook](../ml/notebooks/m4_development.ipynb). The strict PowerShell path below remains available for runs whose losses agree directly. It will stop on these five discrepancies. Preserve the original diagnostic source snapshot before any source synchronization.

1. Obtain the full original output of the T4 diagnostic. Save only its JSON event lines in order, from runtime through summary, to `DermaGuard/training artifacts/m4_t4.jsonl`. It must contain 25 records, including ten preflight records and ten fold records. Preserve exact bytes and record a SHA-256 from the reviewed original independently of the Drive copy. Do not reconstruct missing events from a narrative.
2. Review the original Colab run, source and custody. The notebook is configured with the operator-supplied SHA-256. Verify it against the original file. The historical diagnostic sources from Git 7f4ea69 are embedded as data and checked against the transcript. SOURCE identifies the Drive project. Point MANIFESTS to the three private manifests if stored separately. The notebook supplies its own reviewed implementation, uses a read-only mount and requires a fresh runtime. It does not install packages. Ensure the listed dependencies are already available.
3. Run all cells with the approval field empty. The notebook publishes a local evaluation directory atomically and downloads an archive. Keep its report, original transcript and checksums private. Review all class metrics, patient intervals, raw and scaled results, majority comparison, and ranking agreement. A failed gate stops the run.
4. After explicit approval of the exact evaluation SHA-256, paste that digest into APPROVED_EVALUATION_SHA256 in the last cell and rerun it in the same session. The notebook checks source hashes again and publishes only a fully verified bundle. Keep the model external and inactive. Any deployment needs a separate decision. If the runtime expires, preserve the downloaded archive and restore its files to the original local evaluation directory before resuming. Never replace an existing release.

### Evidence and numerical policy

The versioned schema `dermaguard.m4.t4.v1` binds the reviewed transcript to five file hashes per fold, all three manifest hashes, the validation function and diagnostic source hashes. The transcript is an operator-attested record. SHA-256 pins integrity after review. It cannot authenticate the original producer or establish the historical runtime. An untrusted digest supplied alongside an untrusted log provides no meaningful assurance. The notebook checks the original source snapshot and the current artifact bytes against the recorded inventory.

The original T4 diagnostic labels cross-precision disagreements unresolved. Preserve those flags. The gate requires exact saved logits and classifications, zero changes, exact CUDA replay and CUDA saved-logit loss agreement with selection, and exact six-decimal final summary rounding. CPU float32 and reconstructed weighted OOF loss must agree at the existing tolerances. The original loss values remain separate from unweighted pooled OOF NLL. No tolerance is enlarged. The precise internal arithmetic mechanism remains unknown.

On the supplied account, the five discrepancies are frozen folds 0, 1 and 3 and fine-tuned folds 3 and 4. These are observations, never exceptions in the code. The pasted transcript was truncated at 1,000 bytes on eleven lines. The gate rejected it. Use the byte-identical original JSONL file. The ten preflight fingerprints match the local development manifests, but the artifact bytes have yet to be checked. The historical validation procedure is corroborated by the reported T4 replay. No real development metrics or approved candidate are available locally.

The deployment policy remains raw mean logits without transferred calibration. The export checks five CPU graphs, all six class maps, fixed input and output signatures and hashes. The development checks use one held-out photograph per class per fold for numerical parity only. They compare signed class contributions against gradients, confirm the ensemble target and validate the overlay alpha channel after removing letterbox padding. A tied maximum or missing positive attribution suppresses the overlay. No confidence threshold has been validated. Failed inference must not produce a substitute prediction.

## 1. Verify ten completed runs

Each of the frozen and fine-tuned variant directories must contain fold_0 through fold_4. Preserve fold_config.json, fold_metrics.json, best_checkpoint.pt and val_oof_logits.npz per fold. Compare the source transfer hashes and completion logs. The audit checks approved manifest hashes, configuration and fingerprints, class weights, completion, checkpoint tensors, OOF identity and order, losses and classification metrics.

```powershell
$py = '.\.venv-ml\Scripts\python.exe'
$root = 'artifacts/m3_full_cv'
$out = 'artifacts/m4_dev_v1'
& $py -m ml.release_checks audit $root
if ($LASTEXITCODE) { throw 'Stop for fold review' }
& $py -m ml.evaluate $root $out
if ($LASTEXITCODE) { throw 'Stop for evaluation review' }
& $py -m ml.release_checks review "$out/evaluation.json"
if ($LASTEXITCODE) { throw 'Stop for ranking or majority review' }
Get-FileHash "$out/evaluation.json" -Algorithm SHA256
```

Compare the printed OOF loss against both summary and checkpoint. The summary rounds a final best-weight pass to six places. The checkpoint records the original selection pass. Recompute weighted cross-entropy in original validation order, with batches of 32 including the remainder. Each batch divides weighted negative log likelihood by its weight sum. Average batch means by sample count. Check float precision, CUDA autocast, evaluation mode, batch boundaries, class order, labels and whether logits came from the same best epoch. Keep relative tolerance 1e-5 and absolute tolerance 2e-6. Stop on disagreement. Preserve evidence and investigate provenance before any authorized rerun. Do not edit recorded values.

## 2. Review development evidence

Inspect evaluation.json, classes.csv, confusion matrices and patient bootstrap intervals. The evaluator ranks raw variants by pooled macro-F1, then balanced accuracy, then lower NLL, with frozen first on an exact tie. Compare the six-decimal values against the approved protocol. Stop if ranking differs or the candidate fails to exceed majority macro-F1. Inspect rare-class errors and support. Each OOF row comes from its held-out member. Five-member scoring on these same patients would include training exposure.

Temperature fitting on these same OOF rows gives optimistic calibration estimates. Review NLL, ECE and class-level behavior. Keep temperature null pending independent evidence and separate approval. Record the candidate, report digest, source hashes and explicit export authorization before proceeding.

## 3. Export only after written approval

In the same shell set the digest from the independent review record. Use a fresh version. Export checks source hashes and tests synthetic probes. Retain the resulting metadata digest for independent verification.

```powershell
$report = "$out/evaluation.json"
if ((Get-FileHash $report).Hash -ne $approvedReportDigest -or !$approvedReportDigest) { throw 'Approval digest required' }
$bundle = 'artifacts/dg-v1'
& $py -m ml.export $root $report $bundle dg-v1
if ($LASTEXITCODE) { throw 'Export failed' }
Get-FileHash "$bundle/metadata.json" -Algorithm SHA256
```

## 4. Verify the candidate before activation

Use the reviewed metadata digest and verified local dataset root. The parity command checks metadata, five member hashes, signatures, evaluation linkage and source hashes. It reads only development members selected by the verified loader, one per class per fold. Archive integrity checks hash archives as opaque bytes. No frozen image is decoded. Keep numerical comparisons separate from performance evaluation.

```powershell
& $py -m ml.release_checks parity $root $report $bundle $reviewedMetadataDigest $datasetRoot
if ($LASTEXITCODE) { throw 'Parity failed' }
```

Require all five members to pass logits at rtol 1e-4 and atol 1e-5, and signed maps at rtol 1e-4 and atol 1e-6. For a representative development input compare the selected class against ml.export.grad_cam using the same PyTorch weights. Check the analytical maps against gradients before rectification. Verify mean signed contributions, removal of padding, orientation and registration on the original photo. Record examples with positive attribution and confirm empty maps omit the overlay. Keep images private.

## 5. Activate only after separate approval

Use the [local startup and rollback guide](DEPLOYMENT.md#local-dg-v1-activation). This starts the local application with the pinned, read-only bundle and checks the internal service status. The following checks apply after approval.

Require false for writable. Verify authenticated GET /api/lesions/ml/status returns the exact approved version and digest. In Chrome upload an authorized development photograph. Compare POST /api/lesions/{lesionId}/records/{recordId}/predict with local Predictor output for identical bytes. Check six finite values, sum within 1e-6, image hash, raw basis, heatmap opacity and PDF values. Reload and repeat to verify one stored entry. Check access denial with a second account. Test compatible and incompatible saved versions where approved bundles exist. With separate consent enable ML_GEMINI_EXPLANATIONS and verify that the plan cannot change any value. Record missing evidence as PENDING.

For rollback restore the previous approved directory and matching pin or clear the pin in the isolated configuration and recreate the agent. Verify unavailable status, 503 for new inference and retained history. Do not publish or open the frozen partition.
