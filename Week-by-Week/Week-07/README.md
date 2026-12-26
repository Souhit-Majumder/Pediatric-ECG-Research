# Week 7 — Error and failure analysis

Both models missed **30 of 196 Q21.0-labelled validation ECGs**, from 23 patients, at their Week 5 thresholds. Ten of those missed ECGs, from nine patients, carry the dataset's `A1` “Normal ECG” statement; 17 of the 30 are from recordings at 1,825 days of age or older. At the same thresholds, the models also jointly flagged 96 ECGs without a Q21.0 code. These are errors **against the linked inpatient labels**, not independently adjudicated diagnoses.

The case review below examines examples rather than asserting a definitive reason for each error. Clinical interpretation, signal quality, and the relationship between the ECG and hospitalization diagnoses require review by a pediatric cardiologist with the complete record.

## What was examined

The validation set contains 2,169 ECGs from 1,746 patients. The original model uses the Week 4 epoch-8 checkpoint and threshold 0.50; the experimental model uses the 3.57-weight epoch-6 checkpoint and threshold 0.45. The original missed 30 positives and produced 477 false positives; the experimental model missed 69 and produced 98 false positives. All 30 original misses were also missed by the experimental model; 39 additional labelled ECGs were detected by the original but missed by the experimental model. Both flagged 96 ECGs without Q21.0, of which 26 were recorded in the original nine-lead format and 70 in the twelve-lead format. Counts are per ECG; patients with repeated ECGs contribute more than once.

| Validation subset | ECGs | Patients |
| --- | ---: | ---: |
| Q21.0 label | 196 | 127 |
| Q21.0 label and `A1` normal statement | 34 | 32 |
| Both models miss Q21.0 | 30 | 23 |
| Both miss Q21.0 and `A1` statement is present | 10 | 9 |
| Original detects Q21.0; experimental misses it | 39 | 32 |
| Both flag a record without Q21.0 | 96 | 89 |

`A1` refers to an exact token in the source `AHA_code` field, which the supplied `ECGCode.csv` maps to “Normal ECG.” It is a **recorded ECG statement**, not our independent interpretation of the trace. `A2` means “Otherwise normal ECG” and is not counted as `A1`. Other statements and diagnoses may coexist. In general, a small VSD can have a normal ECG; that possibility does not establish the defect's size, current status, or reason for a model's error in a specific child. [Brazilian Guideline for Exercise Testing in Children and Adolescents, 2024](https://www.scielo.br/j/abc/a/xbWHHVKX8LtxkgVf8xFqmVN/?lang=en)

## Case selection and interpretation

Cases were selected from validation **before viewing their traces or maps**. In the order below, define each outcome pool, select the ECG with the original model score nearest that pool's median, break ties by ECG ID, and skip patients already selected. The extra older miss is restricted to age ≥1,825 days and no `A1` statement; the two false-positive pools are separated by original recording format. Pool counts and exact metadata are saved in [failure_cases.json](failure_cases.json). Selection by score and outcome does not make these morphology examples representative. Two false positives also appeared in Week 5 because the same median-score rule was used for those pools.

All plots show the **first 0–<5 seconds** after per-lead centering, with traces II, V1 and V5 followed by two Week 5 temporal Grad-CAM overlays on Lead II. Both models receive all nine shared leads, not only the three displayed. Scores are sigmoid outputs, not calibrated disease probabilities. TP, FN, FP and TN refer to the Q21.0 label, with thresholds original 0.50 / experimental 0.45.

| Case and selection pool | Age; format | Recorded inpatient ICD-10 tokens | Recorded AHA ECG statement | Original / experimental |
| --- | --- | --- | --- | --- |
| [P00203_E01](figures/joint_fn_normal_statement_P00203_E01.png) — joint FN with `A1`; 10 ECGs / 9 patients | 2,297 days; 12 leads | `Q21.0`, `Q21.1` | `A1`: Normal ECG | 0.246 FN / 0.118 FN |
| [P00784_E01](figures/joint_fn_older_non_normal_statement_P00784_E01.png) — older joint FN without `A1`; 7 / 6 | 4,759 days; 12 leads | `Q21.0` | `L146`: ST deviation with T-wave change | 0.374 FN / 0.118 FN |
| [P02051_E01](figures/original_tp_experimental_fn_P02051_E01.png) — original TP, experimental FN; 39 / 32 | 3,386 days; 12 leads | `I37.1`, `Q21.0`, `Q22.1` | `A2`: Otherwise normal ECG | 0.748 TP / 0.320 FN |
| [P01026_E01](figures/joint_fp_9lead_P01026_E01.png) — joint FP, original nine-lead; 26 / 25 | 35 days; 9 leads | `(OSD) Q21.1`, `I05.0`, `J18.9`, `Q63.9`, `R17` | `K141`: Right atrial enlargement; `K143`: Right ventricular hypertrophy; `L146`: ST deviation with T-wave change | 0.905 FP / 0.509 FP |
| [P03969_E01](figures/joint_fp_12lead_P03969_E01.png) — joint FP, original twelve-lead; 70 / 67 | 2,536 days; 12 leads | `H50.3`, `H52.7` | “Sinoatrial node to atrial internal migratory rhythm” as stored in AHA field; CHN `D24` | 0.863 FP / 0.688 FP |
| [P00195_E02](figures/joint_tp_normal_statement_P00195_E02.png) — joint TP with `A1` comparison; 13 / 13 | 1,024 days; 9 leads | `Q21.0`, `R51` | `A1`: Normal ECG | 0.907 TP / 0.690 TP |
| [P02294_E02](figures/joint_tn_normal_statement_P02294_E02.png) — joint TN with `A1` comparison; 204 / 190 | 5,050 days; 12 leads | `J32.9`, `J34.2`, `J35.2` | `A1`: Normal ECG | 0.141 TN / 0.061 TN |

**P00203_E01 — recorded normal statement and joint miss.** The displayed leads contain repeated sharp complexes and broader intervening deflections; some fine baseline irregularity is visible. The original map emphasizes intervals near 0.7 and 1.5 seconds, while the experimental map is concentrated near 1.5 seconds. Both scores are below threshold. The source statement and diagnosis code describe different things, so their coexistence is not by itself a contradiction. Whether the ECG actually contains subtle disease-related features requires clinical review; no causal explanation for the miss is established.

**P00784_E01 — joint miss despite a non-normal recorded statement.** The source records `L146`; the shown V1 trace has changing baseline and waveform shape. The original map colors several sharp complexes, and the experimental map has its largest positive region near 1.1 seconds. The plot does not verify the recorded ST/T interpretation or explain the miss. Possible differences in disease manifestation, label timing, signal quality or model sensitivity are hypotheses, not findings established for this patient.

**P02051_E01 — models disagree; conspicuous spike.** Both displayed V1 and V5 have a very large, abrupt negative excursion near 1.03 seconds, and both temporal maps peak near that interval. The experimental model misses the Q21.0 label while the original detects it. The waveform excursion is consistent with a possible signal artifact, but its origin is unknown. A post-hoc check replacing 1.00–<1.10 seconds in **all nine leads** with straight-line interpolation changed the original score from 0.748 to 0.595 and the experimental score from 0.320 to 0.244; neither thresholded decision changed. The intervention was chosen after seeing this case, modifies every input lead and changes mean-centering across the window. It is not a physiological counterfactual and does not prove that the spike caused either decision. [Zoomed replacement plot](figures/posthoc_spike_replacement_P02051_E01.png) · [Exact settings and scores](spike_check.json).

**P01026_E01 — nine-lead joint false positive.** The recorded diagnosis list contains other cardiac codes but not the exact Q21.0 token, and the source provides several non-normal ECG statements. Both maps color regions around repeated sharp deflections in Lead II. Co-diagnoses or shared ECG patterns could contribute, but the maps do not show which condition or lead drove the scores. This is not a healthy comparison child.

**P03969_E01 — twelve-lead joint false positive.** The source diagnosis list lacks Q21.0. Both maps emphasize intervals around several sharp Lead II deflections. V5 visibly contains intermittent high-frequency spikes; their origin and effect on either model are untested. The overlaid temporal map combines information from all nine inputs, so a highlighted time on Lead II cannot be attributed to Lead II alone.

**Comparison cases.** P00195_E02 has both Q21.0 and an `A1` statement and is detected by both models; its shown traces include substantial baseline variation around 2–3.5 seconds. P02294_E02 has `A1` and no Q21.0 code and is below both thresholds; its recorded diagnoses still contain other codes, so it is not a confirmed healthy control. Both cases have positive-logit heatmaps despite different scores and outcomes. This comparison shows why a bright normalized overlay is not sufficient to establish disease or a model error's cause.

## Limits and follow-up for clinical review

The label is an exact Q21.0 token in linked inpatient diagnoses; the ECG and diagnosis may not represent the same time point or current disease status. Co-diagnoses, treatment, defect severity, signal acquisition and data quality are not fully characterized. A normal ECG statement does not exclude disease, and the available information does not establish defect size or whether surgery or closure occurred. Week 6 showed age and acquisition-format imbalance, so the higher concentration of misses in older records cannot be attributed to age alone.

The Grad-CAM map targets the **positive Q21.0 logit** at `net[10]`, aggregates across input channels and is independently normalized per panel. It omits negative evidence, has approximate timing because of convolution, pooling and interpolation, and can emphasize edges or artifacts. Colors cannot be compared as absolute contribution across models or cases and are not proof of clinical causation. The replacement experiment probes one artificial edit, not explanation validity or a robust estimate.

For clinical review, prioritize the complete ECG and age-specific measurements for P00203_E01 and P00784_E01; confirm diagnosis timing, anatomy and treatment if records are available. Inspect the raw acquisition and electrode quality around 1.03 seconds for P02051_E01 and the V5 spikes in P03969_E01. Assess more cases, matched acquisition formats, multiple windows and model-randomization/perturbation checks before claiming an explanation is reliable. These steps are research follow-up, not conclusions about individual children.

## Reproduction and verification

Using the Week 4 Python environment plus `matplotlib`, run from the repository root:

```powershell
& $python Week-by-Week/Week-07/failure_review.py "$env:USERPROFILE\Documents\ChatGPT\ECG\Child_ecg"
& $python Week-by-Week/Week-07/spike_check.py "$env:USERPROFILE\Documents\ChatGPT\ECG\Child_ecg"
```

The first script overwrites the seven case figures and [failure_cases.json](failure_cases.json); the second overwrites the post-hoc figure and [spike_check.json](spike_check.json). Both use validation patients only, the same first-five-second window and nine leads as Weeks 4–6, and the Week 5 positive-logit Grad-CAM implementation. No reserved patient was evaluated. The selected checkpoints and experimental threshold were chosen on this same validation set, so all analyses remain exploratory.

The main script reproduced the Week 4 confusion matrices for both thresholds and checked case scores against batched inference. An independent pass reloaded both models and all seven cases, checked exact diagnosis and statement tokens, confirmed distinct patients, reproduced scores within 2e-6, verified finite nonzero maps and checked the analytic Grad-CAM identity in the reused Week 5 implementation. The `A1`/Q21.0 support was also independently recounted. The intervention script checks its original score against the saved case before editing. These are computational checks, not clinical adjudication. The run used PyTorch 2.8.0, wfdb 4.3.1, scikit-learn 1.7.2, NumPy 2.2.6 and matplotlib 3.11.2.
