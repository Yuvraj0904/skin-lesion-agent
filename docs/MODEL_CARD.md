# Research model card

**Status — paused training, unvalidated model.** No approved model or verified performance measurements are available here. Intended use is development and educational exploration of photographs. No clinical decision, risk threshold, localization or progression claim is supported.

## Training and inference

```mermaid
flowchart TD
  A[PAD-UFES-20] --> B[Private exclusion rules and patient grouping]
  B --> C[Development folds 0 through 4]
  B --> X[Frozen test partition kept closed]
  C --> D[Frozen backbone and fine-tuned EfficientNet-B0]
  D --> E[Verify ten fold outputs and held-out logits]
  E --> F[M4 development evaluation and calibration study]
  F --> G{Independent review and export approval}
  G -->|Only if approved| H[Five CPU ONNX members and pinned metadata]
  H --> I[EXIF orientation and RGB letterbox]
  I --> J[Mean logits and softmax]
  J --> K[Raw scores and optional calibration or attribution]
```

## Population and privacy

[Pacheco et al., PAD-UFES-20 v1](https://data.mendeley.com/datasets/zr7vgbcyr2/1) is the source dataset (CC BY 4.0). Of 2,298 images, 26 conflicting files are quarantined and three redundant copies dropped. The approved development partition contains 1,929 images from 1,165 patients. Each patient belongs to one fold. Low MEL support, single-region acquisition, uneven biopsy coverage and limited representation of darker skin tones constrain interpretation. No demographic inputs enter the CNN. Quality heuristics are unsuitable as automatic exclusion criteria.

Restore the approved private split_manifest.csv, patient_assignments.csv and exclusion_manifest.json into `ml/reports/` from restricted storage. Verify exact bytes with `ml.data_loading.verify_m2_manifests`. Do not recreate assignments from public source. Preparation reads the pinned exclusion manifest before using the private rules and refuses to reuse existing manifest outputs. Only aggregate audit and split summaries belong in Git.

## Evaluation and release gates

Compare the two variants on pooled out-of-fold development predictions, with a majority baseline. Review macro-F1, balanced accuracy, negative log likelihood, confusion matrices and class support. Epoch selection and temperature fitting on the same data can bias estimates. Averaging all five models over development rows would include in-sample predictions. See the [selection protocol](PROJECT_STATUS.md#analysis-and-selection-protocol).

Runtime expects EXIF-corrected RGB, centered 224 × 224 padding, ImageNet normalization and class order ACK, BCC, MEL, NEV, SCC, SEK. Each of five members returns six logits. Softmax follows equal logit averaging. An approved positive temperature can produce a separate calibrated vector. Optional signed class maps from all members support an overlay for the highest score. Missing maps or absent positive attribution leave it unavailable.

Before any use with real artifacts, review provenance, compare PyTorch and ONNX logits on authorized development inputs, check calibration evidence and inspect attribution alignment. Test the full storage, version switching and reporting path. Training completion confers no permission to export, deploy or open the frozen partition.
