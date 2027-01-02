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

**What evidence remains?** Independent held-out evaluation is complete. Activation approval and production recovery verification remain pending. The release records 150 parity and 150 attribution checks across 30 images. See the [acceptance checklist](../FINAL_ACCEPTANCE.md).

**Why report SCC separately?** Aggregate performance can obscure class-specific errors. SCC has 157 development images from 110 patients. Development recall was 33.1210%. Independent recall was 29.6296%, with nine SCC images classified as ACK and seven as BCC. MEL has only 45 development images from 31 patients. The independent test had seven images from five patients, with a 0–100% recall interval.

**What do the parity results show?** The reported comparison checks whether the exported models reproduce PyTorch outputs. It cannot estimate clinical accuracy. The raw ensemble scores have no validated calibration transfer.
