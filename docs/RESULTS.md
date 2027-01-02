# dg-v1 evaluation results

The locked fine-tuned EfficientNet-B0 model is an educational research prototype. The development study used 1,929 images from 1,165 patients. Each out-of-fold (OOF) prediction came from one member that held out that patient. The independent test used the five-member mean-logit ensemble on 340 images from 206 patients. Both partitions come from PAD-UFES-20. External validation remains outstanding.

## Aggregate performance

| Evaluation | Accuracy | Macro F1 | Balanced accuracy | Weighted F1 | NLL | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority OOF | 36.7548% | 8.9588% | 16.6667% | 19.7567% | 21.844120 | 1.264904 | 0.632452 |
| Frozen backbone OOF | 59.9793% | 53.4483% | 56.3338% | 61.0015% | 1.126269 | 0.566431 | 0.116611 |
| Fine-tuned OOF | 70.9176% | 66.3892% | 66.2234% | 71.3208% | 0.868809 | 0.428787 | 0.100636 |
| Independent ensemble | 72.9412% | 66.4352% | 66.9876% | 72.9996% | 0.774794 | 0.395745 | 0.084858 |

Development ranking used raw macro F1, balanced accuracy and lower NLL in that order. The full-precision and six-decimal rules agree. The independent test did not influence selection. Differences across partitions also reflect different prediction procedures.

## Patient-cluster bootstrap

The 95% percentile intervals use 2,000 resamples of whole patients with replacement.

| Measure | Fine-tuned OOF | Independent ensemble |
| --- | --- | --- |
| accuracy | 68.5437%–73.1183% | 67.9409%–78.0912% |
| macro f1 | 62.9644%–69.3330% | 55.6046%–73.7857% |
| balanced accuracy | 62.6077%–69.6169% | 57.1191%–76.2094% |
| weighted f1 | 68.8750%–73.5649% | 67.9428%–78.1989% |
| nll | 0.797659–0.945156 | 0.635530–0.915450 |
| brier | 0.398917–0.460561 | 0.328966–0.460686 |
| ece | 0.086488–0.124936 | 0.064169–0.141139 |
| MEL recall | 50.0000%–81.8227% | 0.0000%–100.0000% |

Only 1,985 independent-test resamples contained MEL. Its recall interval spans 0–100%. This estimate is particularly uncertain.

## Development fine-tuned OOF by class

| Class | Images | Patients | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ACK | 614 | 444 | 79.0083% | 77.8502% | 78.4249% | 0.9254 | 0.8765 |
| BCC | 709 | 431 | 76.1976% | 71.7913% | 73.9288% | 0.9039 | 0.8180 |
| MEL | 45 | 31 | 78.9474% | 66.6667% | 72.2892% | 0.9539 | 0.7302 |
| NEV | 206 | 157 | 71.1712% | 76.6990% | 73.8318% | 0.9517 | 0.7706 |
| SCC | 157 | 110 | 27.2251% | 33.1210% | 29.8851% | 0.7878 | 0.2623 |
| SEK | 198 | 150 | 68.7805% | 71.2121% | 69.9752% | 0.9410 | 0.7259 |

Confusion matrix with true classes in rows and predictions in columns.

| Actual | ACK | BCC | MEL | NEV | SCC | SEK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ACK | 478 | 69 | 1 | 9 | 44 | 13 |
| BCC | 85 | 509 | 0 | 15 | 89 | 11 |
| MEL | 0 | 1 | 30 | 5 | 0 | 9 |
| NEV | 5 | 12 | 3 | 158 | 1 | 27 |
| SCC | 29 | 71 | 0 | 1 | 52 | 4 |
| SEK | 8 | 6 | 4 | 34 | 5 | 141 |

## Independent ensemble by class

| Class | Images | Patients | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ACK | 109 | 78 | 76.1905% | 73.3945% | 74.7664% | 0.9112 | 0.8588 |
| BCC | 124 | 77 | 81.3559% | 77.4194% | 79.3388% | 0.9270 | 0.8656 |
| MEL | 7 | 5 | 66.6667% | 57.1429% | 61.5385% | 0.9665 | 0.6683 |
| NEV | 37 | 28 | 70.4545% | 83.7838% | 76.5432% | 0.9790 | 0.8658 |
| SCC | 27 | 19 | 28.5714% | 29.6296% | 29.0909% | 0.7914 | 0.2208 |
| SEK | 36 | 26 | 74.3590% | 80.5556% | 77.3333% | 0.9733 | 0.8577 |

Confusion matrix with true classes in rows and predictions in columns.

| Actual | ACK | BCC | MEL | NEV | SCC | SEK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ACK | 80 | 14 | 1 | 2 | 9 | 3 |
| BCC | 13 | 96 | 0 | 3 | 11 | 1 |
| MEL | 1 | 0 | 4 | 2 | 0 | 0 |
| NEV | 0 | 0 | 0 | 31 | 0 | 6 |
| SCC | 9 | 7 | 0 | 3 | 8 | 0 |
| SEK | 2 | 1 | 1 | 3 | 0 | 29 |

## Interpretation and limits

SCC recall was 29.6296% (8 of 27 images, 19 patients). Nine SCC images were classified as ACK, seven as BCC and three as NEV. SCC F1 was 29.0909%, close to the development OOF result of 29.8851%. MEL recall was 57.1429% (4 of 7 images, five patients). These errors preclude diagnostic use.

Scores are uncalibrated. The independent 15-bin expected calibration error was 0.084858. In the bin with 34 images, mean confidence was 82.89% and accuracy was 55.88%. Development temperature fitting reused the same OOF predictions and was excluded from the locked model. No calibration, threshold or weight changes were made from the independent results.

The dataset comes from a single region, with class imbalance, limited darker phototype coverage and uneven biopsy confirmation. The test is patient-independent within this dataset. It cannot establish transportability, clinical utility or heatmap localization validity.

## Runtime and provenance

CPU ONNX Runtime 1.32.0 with two logical CPUs and one thread per session recorded mean latency 216.6618 ms, median 181.2617 ms and p95 413.5751 ms. Timing covers preprocessing and five-member inference, excluding storage and CAM. Peak process RSS was 714.5 MiB. These measurements describe the evaluation environment.

The approved evaluation digest is `4bcdad05f2378ff755af4ea1aa16975c2e54ceacc7f58fe52f3cb5fb514c209e`. The independent heldout.json digest is `13ff8ec075765aa69fb98cf10efa34b72531407d1579195bcf84f82696f59a24`. The archive checksums, model lineage, class order and manifest digests matched. Confusion counts reproduced the per-class and aggregate classification metrics. NLL, AUC and intervals come from the original reports. No inference was repeated on the frozen partition.
