# Presentation outline

1. **Motivation** — Show two differently illuminated synthetic photographs. Explain the SDG 3 awareness objective and scope.
2. **Research question** — Compare frozen transfer learning with fine-tuning. Describe the integration gap and cite the [literature](REFERENCES.md).
3. **Population** — Show the patient grouping diagram. Explain quarantine, deduplication, low MEL support and the sealed partition.
4. **Training** — Trace the six-epoch warm-up and optional fine-tuning. Distinguish best weights from recovery state.
5. **Evaluation** — Explain pooled OOF predictions, majority comparison, patient bootstrap and calibration bias. Identify the selected fine-tuned dg-v1 ensemble. Report 150 parity and 150 signed-gradient checks across 30 probes. Show the [two confusion matrices](../RESULTS.md). Compare the 66.3892% fine-tuned development macro F1 with the independent ensemble’s 66.4352%. Explain the different inference procedures. Highlight SCC recall of 8/27 and MEL recall of 4/7.
6. **Architecture** — Use the [system and database diagrams](PROJECT_REPORT.md). Trace ownership and image hashes.
7. **Attribution** — Derive the gradient weight for global pooling. Explain why registration and attribution require separate checks.
8. **Agent and history** — Contrast the guided graph's tool calls with the score graph's constrained plan. Show the version compatibility rule.
9. **Demonstration** — Follow the [timed script](../DEMO_SCRIPT.md). Use the unavailable branch until approval.
10. **Limitations and next steps** — Discuss SCC performance concerns, MEL scarcity, dataset bias, uncalibrated scores, provider privacy and lack of clinical validation. End with the [acceptance gates](../FINAL_ACCEPTANCE.md).
