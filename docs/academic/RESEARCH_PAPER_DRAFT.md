# Patient-grouped transfer learning and evidence-constrained explanations for longitudinal skin photographs

## Abstract

We describe an educational application and a development study comparing frozen and fine-tuned EfficientNet-B0. The protocol separates patients, evaluates held-out predictions and checks whether generated explanations preserve the numeric evidence. The approved release identifies a fine-tuned ensemble. The independent ensemble reached 72.9412% accuracy and 66.4352% macro F1. SCC recall was 29.6296% and MEL recall was 57.1429% on a small sample.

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
| Development model selection | Fine-tuned EfficientNet-B0, dg-v1, five members |
| Development parity and attribution | Release record reports 150 comparisons and 150 signed-gradient checks across 30 photographs. Maximum absolute logit error 1.4781951904296875e-05 |
| Development class metrics and intervals | Fine-tuned OOF macro F1 66.3892%, frozen backbone 53.4483%, majority 8.9588% |
| Isolated integration | Two synthetic photographs exercised trained ONNX inference, history, overlay and PDF delivery |
| Independent held-out ensemble performance | 340 images, 206 patients. Accuracy 72.9412%, macro F1 66.4352%, balanced accuracy 66.9876% |

The [results appendix](../RESULTS.md) gives the class tables, confusion matrices and intervals. Independent accuracy had a patient-cluster 95% interval of 67.9409–78.0912%. Macro F1 ranged from 55.6046% to 73.7857%. Raw scores had NLL 0.774794, Brier score 0.395745 and ECE 0.084858. CPU inference averaged 216.6618 ms. The two partitions used different inference procedures.

## Discussion

Repeated use of validation data for epoch and variant selection may inflate estimates. Only eight of 27 SCC images were classified correctly. Of seven MEL images, four were classified correctly. The MEL recall interval spanned 0–100%. SCC has 157 development images from 110 patients. Small MEL support (45 images from 31 patients), limited phototype diversity and single-region recruitment constrain transfer. Registration artifacts can resemble visual change. A heatmap alone cannot establish localization. Future work should investigate independent calibration, external cohorts, attribution stability and user understanding. The study makes no clinical efficacy claim.

[References](REFERENCES.md)
