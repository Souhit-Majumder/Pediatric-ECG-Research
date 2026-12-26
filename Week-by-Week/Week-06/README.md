# Week 6 — Age-wise model performance and explanations

On the Week 4 validation ECGs, **both models detected a smaller fraction of Q21.0-labelled records in the oldest age group at their fixed Week 5 thresholds**. The original model detected 47/49 under 365 days and 23/40 at 1,825 days or older; the experimental model detected 41/49 and 11/40, respectively. These are descriptive findings from a validation set used in model and threshold selection, not evidence that age itself causes the difference.

![Sensitivity, specificity and precision by age](figures/age_performance.png)

## Groups and data support

The boundaries below were specified before examining model results. Age is the recorded age in days; “year” labels use 365-day intervals and are approximate, not calendar birthdays. All available ages were valid whole days. Validation ages range from 1 to 5,473 days. Records, rather than patients, are the unit of prediction; a patient with repeated ECGs contributes more than once.

| Age at recording | ECGs | Patients | Q21.0-labelled ECGs | Patients with a labelled ECG | Original 9 / 12 leads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Under 365 days (<1 year) | 189 | 143 | 49 | 33 | 145 / 44 |
| 365–1,824 days (1–<5 years) | 454 | 355 | 107 | 64 | 116 / 338 |
| 1,825 days or older (≥5 years) | 1,526 | 1,249 | 40 | 31 | 20 / 1,506 |

One patient has ECGs in more than one age group, so group patient counts sum to 1,747 while the validation split contains 1,746 distinct patients. Positive-patient counts are within-group counts. The positive label means the linked inpatient diagnosis list contains the exact code Q21.0; the comparison group includes children with other diagnoses. Inpatient labels do not establish clinical status at the recording time.

![Numbers of ECGs by diagnosis label and recording format](figures/age_group_support.png)

Recording format and age are strongly imbalanced: 145/189 of the youngest group's ECGs were originally nine-lead; 1,506/1,526 of the oldest were originally twelve-lead. Every model input nevertheless uses the same nine common channels. These format distributions, differing case mix, prevalence, treatment status and acquisition conditions can affect the observed comparisons.

## Performance at fixed thresholds

| Age | Model; threshold | TP / FN | FP / TN | Sensitivity | Specificity | Precision | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| <1 year | Original; 0.50 | 47 / 2 | 104 / 36 | 95.9% | 25.7% | 31.1% | 0.470 |
| <1 year | Weight 3.57; 0.45 | 41 / 8 | 26 / 114 | 83.7% | 81.4% | 61.2% | 0.707 |
| 1–<5 years | Original; 0.50 | 96 / 11 | 171 / 176 | 89.7% | 50.7% | 36.0% | 0.513 |
| 1–<5 years | Weight 3.57; 0.45 | 75 / 32 | 43 / 304 | 70.1% | 87.6% | 63.6% | 0.667 |
| ≥5 years | Original; 0.50 | 23 / 17 | 202 / 1,284 | 57.5% | 86.4% | 10.2% | 0.174 |
| ≥5 years | Weight 3.57; 0.45 | 11 / 29 | 29 / 1,457 | 27.5% | 98.0% | 27.5% | 0.275 |

At these distinct fixed thresholds, the experimental model has fewer false positives and more missed positives in each group. This mixes a change of checkpoint and threshold; it does not isolate the effect of the training weight. Precision also depends on the observed Q21.0 label frequency, which falls from 49/189 in the youngest group to 40/1,526 in the oldest. Scores from weighted training are not calibrated probabilities.

The performance figure shows 95% percentile intervals from 1,000 within-group **patient-cluster bootstrap** samples, resampling each patient's ECGs together and using paired draws for both models. For sensitivity in the oldest group, these intervals are 40.0%–75.0% for the original and 13.3%–42.9% for the experimental model. They quantify sampling variability in these validation patients, not training variation, subgroup selection or checkpoint/threshold-selection bias. They are not tests of between-group or between-model differences. The one patient appearing in multiple age groups creates some cross-group dependence; groups are bootstrapped separately and no cross-group difference interval is claimed.

Within the original **12-lead format**, sensitivity was 12/12, 47/57 and 22/37 for the original model, and 11/12, 35/57 and 11/37 for the experimental model, from youngest to oldest. The youngest subgroup has only 12 labelled ECGs; this restricted description does not remove case-mix confounding. The oldest original nine-lead subgroup has just 20 ECGs, three labelled positive from two patients, so it is too sparse for a reliable comparison. Full format-specific counts, confusion matrices, AUROC and average precision are in [age_results.json](age_results.json); per-group metrics are also in [age_metrics.csv](age_metrics.csv).

## Explanation comparison

The figures show one joint true positive and one joint false positive per age group, always the same ECG for both models. Within each group and outcome, we select the ECG whose **original-model score is closest to that pool's median**, breaking ties by ECG ID. A patient is used at most once; joint-TP groups are selected first. Pool sizes are 41, 75 and 11 for the joint true positives and 26, 42 and 28 for the joint false positives, from youngest to oldest. Selection depends on predictions and scores, not on the appearance of the maps. These six cases illustrate the method; they are not representative morphology samples.

[Joint true-positive overlays](figures/age_gradcam_joint_tp.png) · [Joint false-positive overlays](figures/age_gradcam_joint_fp.png)

- **Under 365 days:** In P02195_E03, both models highlight intervals around repeated sharp deflections. The false-positive P08026_E01 also has highlighted beat-related intervals in both maps, so this visual pattern alone is not specific to a Q21.0 label.
- **365–1,824 days:** In the true-positive P01693_E11, both maps highlight multiple beats but differ in their relative emphasis. In false-positive P05556_E01, the original map emphasizes several repeated sharp deflections, while the experimental map peaks near the beginning of the window, where edge effects deserve caution.
- **1,825 days or older:** In true-positive P00912_E01, the experimental map highlights intervals around broad deflections after several sharp peaks, while the original also colors portions around sharp peaks and subsequent intervals. In false-positive P11280_E01, both maps highlight some repeated sharp deflections, with differing relative emphasis.

These are visual descriptions, not wave-boundary annotations or evidence of a disease mechanism. Cases differ in source lead format, morphology, age and scores; they cannot establish an age-related change in what the models learned. Further cases and clinical review are needed.

## Settings, limitations and reproduction

The models and thresholds are unchanged from [Week 5](../Week-05/README.md): the original epoch-8 checkpoint with threshold 0.50 and the epoch-6 weight-3.57 checkpoint with threshold 0.45. The input is the first 2,500 samples at 500 Hz, individually mean-centered in mV, in lead order I, II, III, aVR, aVL, aVF, V1, V3, V5. There is no input padding; the architecture uses convolutional padding. Only the validation split was read, and the reserved patients remain unevaluated.

The explanation is Week 5 temporal Grad-CAM for the positive Q21.0 **logit** at the last post-BN ReLU (`net[10]`): average the channel gradients over time, weight activations, sum channels, clip negative values, and interpolate to input length. The single map is shared across all input leads and overlaid on Lead II for orientation. Color is normalized independently per panel: equal colors do not mean equal absolute influence. Pooling, receptive fields, interpolation and boundary effects limit timing precision; a dark region is not proof of no influence. Grad-CAM omits negative evidence and does not prove causation, clinical relevance, or which lead drove a highlighted interval. The examples have not been clinically adjudicated, and map faithfulness and stability remain to be assessed.

The existing Week 6 notebooks were reviewed for their patient-cluster intervals and score-based case selection. They use different models and a pooled 19-code target; this analysis instead retains the Week 4/5 Q21.0 target and checkpoints. Checkpoints and the experimental threshold were selected using this same validation set; no new threshold was tuned here. Findings should be checked on independent data before any performance or fairness claim.

From the repository root, using the Python environment in [Week 4](../Week-04/README.md) plus `matplotlib`:

```powershell
& $python Week-by-Week/Week-06/age_analysis.py "$env:USERPROFILE\Documents\ChatGPT\ECG\Child_ecg"
```

The script overwrites the four figures, JSON and CSV. It checks both overall confusion matrices against Week 4 and checks each plotted case's score against batched inference. A separate verification reloaded the checkpoints and six selected waveforms, reproduced scores within 2e-6, checked finite nonzero maps and the analytical Grad-CAM formula, independently recounted group/lead supports, and confirmed subgroup confusion matrices sum to the overall counts. These checks establish computational consistency, not clinical validity. The run used PyTorch 2.8.0, wfdb 4.3.1, scikit-learn 1.7.2, NumPy 2.2.6 and matplotlib 3.11.2.
