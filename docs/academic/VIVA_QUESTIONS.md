# Viva preparation

**Why SDG 3?** The project supports awareness through organized photographs and educational context. Health outcomes were outside the study.

**Why PAD-UFES-20?** Smartphone photographs and patient identifiers support the intended image workflow and grouped evaluation. Population coverage limits generalization.

**Why group by patient?** Different lesions or views can share patient-specific cues. Assigning all photographs from a patient together prevents this overlap across folds.

**Why two training arms?** The frozen backbone tests the pretrained representation. Fine-tuning tests whether adapting it improves development performance.

**Why macro-F1?** Each class contributes equally despite unequal counts. Inspect class-level errors and uncertainty alongside the average.

**Why avoid ensemble scores on development rows?** Four members may have trained on each held-out patient's data. Use the single held-out member for that row.

**Why can calibration look optimistic?** Temperature fitting and rescoring reuse the same logits. Independent evidence is needed before enabling calibration.

**How does Grad-CAM simplify here?** Global average pooling gives each spatial location a derivative of the class weight divided by the plane area. Combine signed contributions before rectification.

**What does a heatmap establish?** It depicts model attribution. Localization and biological interpretation need separate validation.

**How does checkpoint recovery work?** The trainer checks the last checkpoint fingerprint, restores training state and resumes at the next zero-based epoch. The best checkpoint serves evaluation.

**Can Gemini change a probability?** The score graph accepts a constrained ranking choice and formats stored values locally. Unsupported output is suppressed. Guided text has separate conservative filters.

**Why require confirmation for comparisons?** Ownership cannot establish that two photographs depict the same lesion. Alignment quality and acquisition differences also affect interpretation.

**What happens offline?** New predictions return an unavailable response. Saved scores, history and stored-record PDFs remain accessible.

**What evidence remains?** Genuine evaluation, parity, attribution, activation and recovery verification are PENDING. See the [acceptance checklist](../FINAL_ACCEPTANCE.md).
