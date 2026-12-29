# Patient-grouped transfer learning and evidence-constrained explanations for longitudinal skin photographs

## Abstract

We describe an educational application and a development study comparing frozen and fine-tuned EfficientNet-B0. The protocol separates patients, evaluates held-out predictions and checks whether generated explanations preserve the numeric evidence. Results are **PENDING**.

## Introduction

Photographic records can support health awareness under SDG 3 [1], yet acquisition variation complicates interpretation. Smartphone data [2], efficient convolutional models [3], attribution [4] and calibration [5] motivate a study of how to present limited evidence. We investigate the integration of these methods with a stateful agent [6] and versioned history. The primary question is whether fine-tuning improves pooled macro-F1. A secondary engineering question concerns safe behavior when inference fails.

## Methods

We use PAD-UFES-20 v1 [2]. After logical quarantine and deduplication, patient assignments define five development folds and a sealed outer partition. The development sample comprises 1,929 images from 1,165 patients. All images belonging to one patient share a fold. We exclude demographic inputs and retain the original assignment checksums.

A pretrained EfficientNet-B0 receives oriented RGB photographs letterboxed to 224 × 224 and normalized with ImageNet statistics. Weighted cross-entropy trains a six-class head. One arm freezes the backbone throughout six epochs. The second adds up to 24 fine-tuning epochs. Each held-out image contributes one prediction from the model trained on the other four folds.

We compare pooled out-of-fold macro-F1, balanced accuracy and negative log likelihood in priority order. A training-fold majority rule supplies the baseline. We inspect class-specific errors and resample patients for uncertainty intervals. Temperature scaling minimizes development NLL [5]. Reusing the fitting rows limits interpretation. The proposed ensemble averages five logits vectors before softmax. Its generalization cannot be estimated by scoring the entire development population with all members.

For Grad-CAM [4], we weight spatial features by their mean target-logit gradients. The linear head after global pooling reduces each weight to the corresponding classifier coefficient divided by the feature plane area. We average signed class maps before rectification. The [project report](PROJECT_REPORT.md) gives the derivation and system diagrams.

## Integration study

The backend binds scores to the owner, photograph digest and model version. A separate graph restricts Gemini to selecting verified rank statements. Guided analysis uses request-scoped tools for quality, features, history and comparison. Test cases cover unsupported score text, unavailable inference, concurrent writes and incompatible historical versions. Real bundle checks require approved development inputs and a pinned artifact digest.

## Results

| Evidence | Status |
| --- | --- |
| Majority and both variants, pooled metrics and intervals | PENDING |
| Per-class errors, calibration and candidate selection | PENDING |
| Trained ONNX parity, attribution and live integration | PENDING |

Synthetic regression tests provide implementation evidence only. We will report the complete development results and failed checks alongside the selected candidate.

## Discussion

Repeated use of validation data for epoch and variant selection may inflate estimates. Small MEL support, limited phototype diversity and single-region recruitment constrain transfer. Registration artifacts can resemble visual change. A heatmap alone cannot establish localization. Future work should investigate independent calibration, external cohorts, attribution stability and user understanding. The study makes no clinical efficacy claim.

[References](REFERENCES.md)
