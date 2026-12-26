# Week 4 verification and precision analysis

The epoch 8 checkpoint reproduced the [saved results](results.json) on all 2,169 validation records from 1,746 patients. The baseline uses a 0.50 score threshold. Validation informed both checkpoint selection and the threshold comparisons below. The 1,747 reserved patients were excluded from scoring.

## Checks performed

- Verified patient separation, unique development ECG IDs, cache order and finite samples. Independently matched Q21.0 in the diagnosis fields across 12,112 development rows. All labels agreed.
- Compared 24 evenly spaced cached waveforms with their original WFDB records. All matched exactly.
- Reloaded the weights and confirmed the epoch with highest validation average precision. Independently counted outcomes and computed AUROC by ranks and average precision from tied score groups. All overall and original lead-format metrics agreed with the saved results to within 1e-10.
- At 0.50 the CNN flagged 166 of 196 positives and 477 of 1,973 negatives. Accuracy was 76.63%, specificity 75.82%, AUROC 0.891 and average precision 0.575.

## Fixed model, different thresholds

| Threshold | True positives | False positives | Missed positives | True negatives | Precision | Sensitivity | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 166 | 477 | 30 | 1,496 | 25.82% | 84.69% | 0.396 |
| 0.60 | 157 | 355 | 39 | 1,618 | 30.66% | 80.10% | 0.444 |
| 0.70 | 150 | 231 | 46 | 1,742 | 39.37% | 76.53% | 0.520 |
| 0.75 | 136 | 175 | 60 | 1,798 | 43.73% | 69.39% | 0.537 |
| 0.80 | 124 | 133 | 72 | 1,840 | 48.25% | 63.27% | 0.548 |
| 0.85 | 107 | 91 | 89 | 1,882 | 54.04% | 54.59% | 0.543 |
| 0.90 | 80 | 47 | 116 | 1,926 | 62.99% | 40.82% | 0.495 |
| 0.95 | 57 | 24 | 139 | 1,949 | 70.37% | 29.08% | 0.412 |

## Why precision is low

Only 9.04% of validation ECGs carry Q21.0. At 0.50 the false-positive rate is 24.18% across a negative group ten times the size of the positive group. This gives 166 / (166 + 477) = 25.82% precision. A positive training example received 12.75 times the negative weight in the loss, which favors sensitivity. A controlled retraining comparison would be needed to quantify the effect of that weight. [PyTorch loss documentation](https://docs.pytorch.org/docs/main/generated/torch.nn.BCEWithLogitsLoss.html)

Among records lacking Q21.0, 153 of 387 with another selected cardiovascular code were flagged (39.5%), compared with 324 of 1,586 without any selected code (20.4%). Age, original lead format and diagnosis mix may overlap. Specificity was 36.65% for original nine-lead records and 80.02% for twelve-lead records. These are descriptive differences. Errors here are defined against the recorded code.

## Improving the model

A 0.70 threshold removed 246 false positives at the cost of 16 additional misses. At 0.80, sensitivity differed by original lead format, with 71/90 detected in nine-lead records and 53/106 in twelve-lead records. Choose a minimum sensitivity before selecting a cutoff, and check it across groups. Compare reduced and unweighted losses on the same patient split at matched sensitivity. Review false positives with other cardiac codes and compare with records of similar age and lead format. Freeze the model and threshold before evaluating reserved patients.

## Reproduce

Use the [Week 4 setup and cache commands](README.md) from PowerShell in the repository root, then run the following checks.

```powershell
& $python Week-by-Week/Week-04/train.py $cache --verify
& $python Week-by-Week/Week-04/verify_precision.py $cache --waveforms "$env:USERPROFILE\Documents\ChatGPT\ECG\Child_ecg"
```
