# Controlled release procedure

Run from the repository root in PowerShell after training finishes. Every step requires a successful preceding check. Use a trusted, quiescent local snapshot acquired through an authorized transfer. No desktop sync is required. Keep private manifests under ml/reports. Use fresh, ignored output directories. Record the Git revision, package versions, snapshot inventory and reviewer decisions separately.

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

Use a local isolated application with disposable accounts. Set the approved pin and external directory in the current shell. Rebuild the agent from the root. Keep model explanations off until external processing is authorized.

```powershell
if (!$reviewedMetadataDigest -or (Get-FileHash "$bundle/metadata.json").Hash -ne $reviewedMetadataDigest) { throw 'Pin mismatch' }
$env:ML_MODEL_DIR = (Resolve-Path $bundle).Path
$env:ML_METADATA_SHA256 = $reviewedMetadataDigest
$env:ML_GEMINI_EXPLANATIONS = 'false'
docker compose config --quiet
if ($LASTEXITCODE) { throw 'Configuration failed' }
docker compose up -d --build --wait agent-service
if ($LASTEXITCODE) { throw 'Startup failed' }
docker inspect skin-lesion-agent-service --format '{{range .Mounts}}{{if eq .Destination "/models"}}{{.RW}}{{end}}{{end}}'
```

Require false for writable. Verify authenticated GET /api/lesions/ml/status returns the exact approved version and digest. In Chrome upload an authorized development photograph. Compare POST /api/lesions/{lesionId}/records/{recordId}/predict with local Predictor output for identical bytes. Check six finite values, sum within 1e-6, image hash, raw basis, heatmap opacity and PDF values. Reload and repeat to verify one stored entry. Check access denial with a second account. Test compatible and incompatible saved versions where approved bundles exist. With separate consent enable ML_GEMINI_EXPLANATIONS and verify that the plan cannot change any value. Record missing evidence as PENDING.

For rollback restore the previous approved directory and matching pin or clear the pin in the isolated configuration and recreate the agent. Verify unavailable status, 503 for new inference and retained history. Do not publish or open the frozen partition.
