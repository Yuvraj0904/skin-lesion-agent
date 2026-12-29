# Fold 2 recovery investigation

**Observed cause in Colab — PENDING.** The repository contains the M3 training notebook. Its default root is `/content/drive/MyDrive/DermaGuard/m3_artifacts`, overridden by DG_ARTIFACT_DIR. Compare the resolved root in the original and resumed logs, including any nested training directory. The expected suffix is `efficientnet_b0_finetuned/fold_2/last_checkpoint.pt`. Fold numbers and epoch counters start at zero. The console prints `ep 01 (s1)` for the second epoch, which can be a valid resume after epoch zero. Stage 1 covers epochs 0–5. Stage 2 begins at 6.

## Reproduction

Run `.venv-ml/Scripts/python -m pytest -q ml/tests/test_resume_paths.py ml/tests/test_m3_training_resume.py` locally. The tiny CPU fixture interrupts after saving epoch 1. A different empty root repeats epochs 0 and 1 in stage 1. The original root resumes at epoch 2 in stage 2 under the fixture's two-epoch warm-up. The original checkpoint bytes survive the alternate run.

The trainer used to ignore history alone when last_checkpoint.pt was missing. This reproduced a silent restart and history replacement. The local guard now treats history as evidence of progress and raises before writing configuration. The first test run failed at that assertion before the fix. No notebook, active session or hyperparameter was changed.

## Evidence to collect after the run

1. Preserve both logs and separate read-only snapshots. Compare printed root, variant, fold, epoch and stage. Check for a missing mount, a duplicate project folder, an extra nesting level or interruption before the first saved epoch. A genuinely empty path still starts fresh.
2. Compare fold_config.json, history.json and last checkpoint metadata on a trusted offline copy. History is written before the last checkpoint and may be one epoch ahead. Best checkpoint tracks selection, while last checkpoint controls recovery. Never deserialize an untrusted resume pickle.
3. Recompute TrainingConfig.fingerprint from the actual configuration, fold, split digest, six-decimal class weights and augmentation version. A mismatch raises an error. A valid incomplete checkpoint restores optimizer, scheduler, scaler when applicable, RNG and history, then starts at saved epoch plus one. Completed checkpoints skip training.
4. Keep conflicting snapshots separate. Recover only from the verified original root and matching configuration after the active run ends. If evidence is missing, record the cause as unresolved. Do not rename a best checkpoint into a resume checkpoint.
