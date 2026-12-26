# Week 4 experiments — VSD class weights and thresholds

**The 3.57 weight at a 0.45 cutoff had the highest validation F1 (0.603).** Compared with the original model at 0.50, false positives fell from 477 to 98, while missed Q21.0 records rose from 30 to 69. If detecting at least as many positives as the original is the priority, most of the apparent precision gain disappears.

## Comparing the same 0.50 cutoff

| Positive weight | Selected epoch | Precision | Sensitivity | F1 | AUROC | AP | 95% interval for AP change vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12.75 (baseline) | 8 | 25.82% | 84.69% | 0.396 | 0.891 | 0.575 | Reference |
| 6.38 | 6 | 40.75% | 71.94% | 0.520 | 0.889 | 0.582 | −0.026 to +0.039 |
| 3.57 | 6 | 61.67% | 56.63% | 0.590 | 0.888 | 0.591 | −0.022 to +0.051 |
| 1.00 | 6 | 79.07% | 17.35% | 0.285 | 0.889 | 0.585 | −0.026 to +0.043 |

The unweighted CNN flagged only 43 ECGs, including 34 of 196 positives. High precision here comes with 162 misses. AUROC and average precision summarize ranking across thresholds. Every AP difference interval includes zero, so the evidence for improved ranking is inconclusive.

![Validation precision and sensitivity as the score cutoff changes](thresholds.png)

Precision is undefined when a model makes zero positive predictions. Those points are omitted. High cutoffs can leave very few predictions.

## Highest F1 on the threshold grid

| Weight | Cutoff | Precision | Sensitivity | F1 | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12.75 | 0.80 | 48.25% | 63.27% | 0.547 | 124 | 133 | 72 | 1,840 |
| 6.38 | 0.60 | 51.22% | 64.29% | 0.570 | 126 | 120 | 70 | 1,853 |
| 3.57 | 0.45 | 56.44% | 64.80% | 0.603 | 127 | 98 | 69 | 1,875 |
| 1.00 | 0.15 | 56.48% | 55.61% | 0.560 | 109 | 84 | 87 | 1,889 |

Tuning the original model alone raised F1 from 0.396 to 0.547. Compared with that tuned baseline, the 3.57 model detected three more positives and made 35 fewer false-positive predictions.

## Holding sensitivity at 84.69%

Every row detected 166 positives and missed 30. The cutoffs shown here are rounded for display. The [full results](comparison.json) retain exact values.

| Weight | Matched cutoff | Precision | False positives | FP from original 9 / 12 leads | FP with another selected code / without |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12.75 | 0.505196 | 25.90% | 475 | 121 / 354 | 153 / 322 |
| 6.38 | 0.331773 | 26.52% | 460 | 96 / 364 | 136 / 324 |
| 3.57 | 0.204095 | 26.77% | 454 | 95 / 359 | 139 / 315 |
| 1.00 | 0.043194 | 26.43% | 462 | 90 / 372 | 135 / 327 |

The slightly higher matched baseline cutoff removes two false positives while keeping 166 hits. The 3.57 model then saves 21 false positives overall. Its reduction comes from nine-lead recordings, where false positives fall by 26. Among twelve-lead recordings they increase by five. Records carrying another selected cardiac code still account for 139 of 454 false positives.

## Five-fold threshold check

| Weight | Precision | Sensitivity | False positives | Misses |
| --- | ---: | ---: | ---: | ---: |
| 12.75 | 32.37% | 80.10% | 328 | 39 |
| 6.38 | 30.98% | 80.61% | 352 | 38 |
| 3.57 | 30.40% | 81.12% | 364 | 37 |
| 1.00 | 31.26% | 79.59% | 343 | 40 |

The original model had the highest precision in this check near 80% sensitivity. Retain it as the reference. The 3.57 model is the strongest candidate for further evaluation if precision and recall receive equal weight through F1. The evidence does not establish a consistent high-sensitivity gain. No reserved-patient results were used.

## How the comparison works

All four models use the [Week 4 setup](../README.md) with 9,943 training ECGs and 2,169 validation ECGs. The 1,747 reserved patients stay outside this experiment. The original checkpoint supplies the baseline. Each new CNN starts from the same seed (42), initial architecture and batch order. All use nine common leads, five seconds at 500 Hz, per-lead centering, AdamW, eight epochs, and the checkpoint with the highest validation average precision (AP).

The positive weight multiplies the Q21.0 term in binary cross-entropy. The original ratio is 9,220 / 723. The alternatives are half that ratio, its square root, and 1.0 for equal loss weights. Identical thresholds can yield very different numbers of positive predictions because weighting changes the score scale. Training losses also change scale across weights.

The fixed grid contains 19 cutoffs from 0.05 to 0.95 in steps of 0.05. The matched comparison takes the highest score threshold that retains 166 of 196 positives, matching the original CNN at 0.50. This uses all validation labels and is descriptive. The five-fold check estimates a threshold from four folds to detect at least 80% of their positives, then evaluates it on patients in the remaining fold. Each patient contributes to one evaluation fold. The 80% target is an exploratory choice. Checkpoint selection already used the entire validation set.

The AP intervals use 1,000 paired resamples of validation patients with replacement, retaining each patient's ECGs together. These intervals reflect variation across validation patients. They exclude training-seed variation and selection bias. Each model has one training run.

## Reproduce

Use the [Week 4 environment and prepared cache](../README.md). From the repository root in PowerShell, run the following commands. The first command retrains the three alternatives. The last two evaluate saved checkpoints and rebuild the figure.

```powershell
$python = "$env:LOCALAPPDATA\ecg-week04\Scripts\python.exe"
$cache = "$env:TEMP\week4_vsd.npz"
& $python Week-by-Week/Week-04/experiments/run_weights.py $cache
& $python Week-by-Week/Week-04/experiments/compare.py $cache
& $python Week-by-Week/Week-04/experiments/plot_thresholds.py
```

Each experimental checkpoint contains its weights, training settings and per-epoch metrics. The default 0.50 cutoff is stored with the weights. See [all thresholds, folds and subgroup results](comparison.json) for exploratory alternatives.

[Original CNN](../vsd_cnn.pt) · [Unweighted CNN](unweighted.pt) · [Square-root weight](sqrt_ratio.pt) · [Half weight](half_ratio.pt)
