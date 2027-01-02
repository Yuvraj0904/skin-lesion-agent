# DermaGuard AI project report

## Problem and objectives

A user may have several photographs of a lesion but little context for differences in lighting, framing or sharpness. A generated explanation can also imply certainty that the available evidence cannot support. The project aims to preserve a traceable photographic record, identify acquisition limitations, evaluate two transfer-learning strategies and constrain model explanations to verified values. Its educational purpose supports SDG 3 awareness [1]. Effects on health outcomes remain unmeasured.

## Literature and research gap

PAD-UFES-20 offers smartphone photographs and patient grouping [2]. EfficientNet balances network depth, width and input resolution [3]. Grad-CAM relates a selected output to spatial features [4]. Temperature scaling addresses confidence calibration [5]. LangGraph provides explicit state transitions for multi-step requests [6]. These sources motivate individual methods. Our engineering question is how to combine them in a longitudinal application that preserves provenance, separates photographic evidence from model scores and handles missing inference. This is a scoped integration question, without a claim of field-wide novelty.

## Data and experiment

The original 2,298 images include 26 quarantined conflicts and three redundant copies removed logically. Approved manifests preserve assignments. Patient grouping prevents a person appearing across development folds or across the outer split. Composite patient and lesion identifiers and duplicate hashes provide further leakage checks. The 1,929 development images represent 1,165 patients. MEL has 45 images from 31 patients and SCC has 157 images from 110 patients. SCC performance needs specific review because aggregate scores can conceal class-level errors. SCC development OOF F1 was 29.8851% and recall was 33.1210%. Single-region acquisition, limited darker phototype support and unequal biopsy coverage restrict generalization. The model uses images only.

EXIF orientation, RGB conversion, centered 224-pixel letterboxing and ImageNet normalization precede EfficientNet-B0. The head learns six labels using weighted cross-entropy. Both variants begin with six frozen-backbone epochs. Fine-tuning adds up to 24 epochs. Compare held-out logits from each fold by pooled macro-F1, balanced accuracy and NLL. Examine class support, confusion matrices and patient bootstrap intervals. The majority baseline provides a minimum comparison. The approved release identifies dg-v1, the fine-tuned five-member ensemble. Its development record reports 150 parity and 150 signed-gradient checks across 30 photographs, with maximum absolute logit error 1.4781951904296875e-05. These are implementation checks. The fine-tuned variant achieved 66.3892% macro F1 against 53.4483% for the frozen backbone and 8.9588% for majority. The [results appendix](../RESULTS.md) includes both confusion matrices, all class metrics and patient intervals.

## System architecture

```mermaid
flowchart LR
  Browser[React] --> API[Express session and ownership]
  API --> DB[(MongoDB)]
  API --> Store[Private files]
  API --> Service[FastAPI]
  Service --> CV[OpenCV]
  Service --> Graph[LangGraph]
  Graph --> Gemini[Optional Gemini]
  Service --> PDF[ReportLab]
  Service --> Model[Optional ONNX Runtime]
```

Express validates identity and the image digest before accessing records. FastAPI performs quality checks and experimental visual processing. The guided graph can request history, comparison and reporting tools. Its finalizer checks claims. A separate score graph accepts a ranking plan and renders local numeric values. When the model is absent, the application retains uploads, comparison and stored reports.

```mermaid
erDiagram
  users ||--o{ lesions : owns
  lesions ||--o{ lesion_records : contains
  lesions ||--o{ lesion_comparisons : tracks
  lesion_records ||--o{ lesion_comparisons : previous
  lesion_records ||--o{ lesion_comparisons : current
  lesion_records ||--o{ embedded_predictions : embeds
```

A prediction belongs to an image hash and model artifact. Comparisons require explicit same-lesion confirmation. OpenCV aligns features with ORB and RANSAC and reports unreliable registration. Score comparison requires matching version, digest and score basis. Photographic variation cannot establish biological progression.

## Independent evaluation

The locked model averages five logits vectors before softmax. Scores remain uncalibrated. The completed independent evaluation used 340 images from 206 patients. Accuracy was 72.9412% (95% CI 67.9409–78.0912%) and macro F1 was 66.4352% (55.6046–73.7857%). SCC recall was 8/27 and MEL recall was 4/7. The 15-bin ECE was 0.084858. Mean CPU latency was 216.6618 ms with a p95 of 413.5751 ms. The isolated synthetic-image integration test verified six displayed scores, an aligned overlay, persistent version history and PDF output. These checks provide no clinical validation.

## Attribution

For target logit c and feature map Aᵏ, Grad-CAM averages gradients over H × W positions. The weight is αᶜₖ = (1/HW) Σᵢⱼ ∂zᶜ/∂Aᵏᵢⱼ. The map is ReLU(Σₖ αᶜₖ Aᵏ). Global average pooling and a linear head yield αᶜₖ = Wᶜₖ/(HW). The runtime averages signed maps across members before rectification for the highest mean-logit class. It resizes and removes padding to align with the oriented image. Attribution describes model sensitivity and has no validated clinical localization meaning.

## Privacy, limitations and future work

Password hashes, HTTP-only cookies, ownership checks, private service networking and restricted file storage protect records. Private manifests remain outside Git. External analysis requires consent and controlled provider access. Guided text filters have limited semantic coverage. Future work includes independent calibration, representative external validation, attribution stability, recovery drills and usability testing. Clinical deployment would require separate evidence and governance.

[References](REFERENCES.md) · [Detailed workflows](../ARCHITECTURE.md) · [Release evidence](../FINAL_ACCEPTANCE.md)
