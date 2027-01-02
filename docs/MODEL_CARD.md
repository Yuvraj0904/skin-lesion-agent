# Research model card

**Status — dg-v1 authorized for local educational research.** Local activation uses a verified read-only bundle. Independent testing is complete. [Full results](RESULTS.md). Intended use is development and educational exploration of photographs. No clinical decision, risk threshold, localization or progression claim is supported.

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

Restore the approved private split_manifest.csv, patient_assignments.csv and exclusion_manifest.json into `ml/reports/` from restricted storage. Verify exact bytes with `ml.data_loading.verify_m2_manifests`. Do not recreate assignments from public source. Preparation reads the pinned exclusion manifest before using the private rules and refuses to reuse existing manifest outputs. Keep all generated reports and manifests outside Git.

## Evaluation and release gates

Compare the two variants on pooled out-of-fold development predictions, with a majority baseline. Review macro-F1, balanced accuracy, negative log likelihood, confusion matrices and class support. Epoch selection and temperature fitting on the same data can bias estimates. Averaging all five models over development rows would include in-sample predictions. See the [selection protocol](PROJECT_STATUS.md#analysis-and-selection-protocol).

Runtime expects EXIF-corrected RGB, centered 224 × 224 padding, ImageNet normalization and class order ACK, BCC, MEL, NEV, SCC, SEK. Each of five members returns six logits. Softmax follows equal logit averaging. An approved positive temperature can produce a separate calibrated vector. Optional signed class maps from all members support an overlay for the highest score. Missing maps or absent positive attribution leave it unavailable.

Before any use with real artifacts, review provenance, compare PyTorch and ONNX logits on authorized development inputs, check calibration evidence and inspect attribution alignment. Test the full storage, version switching and reporting path. Training completion confers no permission to export, deploy or open the frozen partition.

## Locked dg-v1 evidence

The selected fine-tuned EfficientNet-B0 ensemble has five CPU ONNX members. The approved evaluation digest is `4bcdad05f2378ff755af4ea1aa16975c2e54ceacc7f58fe52f3cb5fb514c209e`. The metadata digest is `2056833771a5527f4a59e539980c37cb70f37910eaff3f151acf315219626690`. All eight archive checksums matched and the five graph contracts loaded on ONNX Runtime 1.32.0.

The release record reports 30 development images × five members, 150 parity comparisons, 150 signed-gradient checks and maximum absolute logit error 1.4781951904296875e-05. All 30 probes yielded visible maps. These checks describe implementation agreement. Fine-tuned OOF macro F1 was 66.3892% and accuracy was 70.9176%.

Development support includes 157 SCC photographs from 110 patients and 45 MEL photographs from 31 patients. SCC performance is a specific concern. Independent SCC recall was 29.6296%, precision 28.5714% and F1 29.0909%. MEL recall was 57.1429% on seven images from five patients. The dataset overrepresents some classes and has limited phototype diversity. The six raw scores are uncalibrated. Clinical utility and localization remain unvalidated.

The locked mean-logit ensemble achieved 72.9412% accuracy and 66.4352% macro F1 on 340 test images from 206 patients. ECE was 0.084858. Mean CPU latency was 216.6618 ms. Keep its results separate from the single-member development OOF estimates. Do not use the test to tune thresholds, weights, calibration or model choice.
