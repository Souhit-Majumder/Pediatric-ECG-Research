# Week 5 — Explaining the Q21.0-label CNNs

The four validation examples below show that both CNNs assign positive Grad-CAM intensity around repeated sharp QRS-shaped deflections in Lead II, including in records without the Q21.0 label. In the example on which their classifications differ, both maps still highlight similar-looking sharp deflections. These examples do **not** establish that either model has learned a VSD-specific ECG pattern or that a highlighted feature caused disease.

## Paired visual interpretations

Each figure shows the same mean-centered Lead II trace twice. The color is a **single nine-lead temporal map**, not a Lead II-specific attribution: it is overlaid on Lead II for orientation. Yellow means relatively high positive Grad-CAM within that individual model and case; dark means low or no positive map value. Every panel is independently normalized, so equal colors across panels do not imply equal influence. Scores are sigmoid outputs, not calibrated probabilities.

| Validation example | Original score / outcome | Weight 3.57 score / outcome | Visual observation |
| --- | --- | --- | --- |
| [P06130_E01 — both true positive, original nine-lead format](figures/joint_tp_P06130_E01.png) | 0.934 / TP | 0.488 / TP | Both highlight several sharp beat-related deflections, but the relative emphasis differs between beats. The experimental map's maximum is near 0.13 s; the original maximum is near 2.20 s. The early highlight is close to the window edge and should be interpreted cautiously. |
| [P01026_E01 — both false positive, original nine-lead format](figures/joint_fp_9_P01026_E01.png) | 0.905 / FP | 0.509 / FP | Both maps emphasize regions around repeated sharp downward deflections, particularly near 1.0 and 2.3 s. A high positive map around a beat is therefore not specific evidence for the recorded Q21.0 label. |
| [P03969_E01 — both false positive, original twelve-lead format](figures/joint_fp_12_P03969_E01.png) | 0.863 / FP | 0.688 / FP | Both highlight intervals around repeated sharp deflections, including near 2.9 s. The exact colors and relative emphasis vary by beat and model. Fine baseline irregularity is visible, but the overlay alone cannot determine whether noise contributed. |
| [P01131_E01 — original false positive, experimental true negative](figures/original_fp_experiment_tn_P01131_E01.png) | 0.654 / FP | 0.226 / TN | Both maps retain bright regions around repeated sharp deflections, despite opposite thresholded decisions. A positive-logit map can exist even when the score is below threshold; the map alone does not explain the difference in classification. |

TP, FP and TN refer only to agreement with the linked inpatient Q21.0 code, not confirmed clinical disease status at the time of recording. The comparison group includes other diagnoses. These examples are illustrative and deliberately selected, not a representative estimate of model behavior.

## Method and case selection

The original checkpoint is [vsd_cnn.pt](../Week-04/vsd_cnn.pt) (epoch 8, positive weight 12.7524, decision threshold 0.50). The experimental checkpoint is [sqrt_ratio.pt](../Week-04/experiments/sqrt_ratio.pt) (epoch 6, positive weight 3.5711, threshold 0.45). Both receive I, II, III, aVR, aVL, aVF, V1, V3 and V5: the first 2,500 samples at 500 Hz, with the five-second mean subtracted separately from each lead in mV. There is no input padding; the CNN itself uses convolutional padding. Twelve-lead source recordings are reduced to the same nine shared leads. The target is the scalar **positive Q21.0 logit**, before sigmoid and independent of the classification threshold.

Grad-CAM uses the final post-batch-normalization ReLU activation (`net[10]`), immediately before global average pooling. Gradients of the logit are averaged over time per channel, multiplied by activations and summed across channels; negative values are clipped to zero. The resulting low-resolution map is linearly interpolated to the input length for display. Its temporal alignment is approximate: pooling, convolutional receptive fields, interpolation and edge padding prevent precise identification of wave boundaries. It reflects a local, model-dependent attribution and omits negative evidence. Colored segments do not establish causal importance, and relative normalization can make a weak map look vivid. No waveform-level causality, clinical diagnosis, or lead-specific claim can be inferred from these figures. At the first and last moments, boundary and interpolation effects deserve particular caution; no input zero padding was added.

Cases were chosen from the same patient-disjoint **validation partition** used in Week 4, never the reserved patients. Four predeclared outcome pools were formed at the respective thresholds: joint TP (127 ECGs), joint FP from original nine-lead recordings (26), joint FP from original twelve-lead recordings (70), and original FP/experimental TN (381). Within each pool the case with original-model score closest to that pool's median was selected, breaking ties by ECG ID and excluding a patient already selected in an earlier pool. The pools and selection order are implemented in [explain.py](explain.py). This rule provides typical scores within these chosen pools, not representative ECG morphology or generalizable explanations. [cases.json](cases.json) records IDs, selection pools, scores, approximate peak times and checkpoint hashes.

The Week 4 validation data were also used for checkpoint and experimental threshold selection, so this comparison remains exploratory. The reserved patient group has not been evaluated. The plots have not been clinically adjudicated, and the highlighted features and potential artifacts need review across additional leads, patients and conditions. Subsequent work should examine explanation stability and perform suitable perturbation and model-randomization checks before stronger claims.

## Reproduce and verification

Using the Python 3.12 environment described in [Week 4](../Week-04/README.md), add `matplotlib`, then run from the repository root:

```powershell
uv pip install --python $python matplotlib
& $python Week-by-Week/Week-05/explain.py "$env:USERPROFILE\Documents\ChatGPT\ECG\Child_ecg"
```

The script reads the validation waveform files directly, overwrites the figures and `cases.json`, and checks the original validation TP and FP counts against Week 4. Scores from individual explanation passes are checked against batched inference. A separate rerun reloaded both checkpoints and all four selected records, reproduced each saved score within 2e-6, checked finite nonzero maps, and verified gradient-based CAM against the analytical global-average-pooling/linear-head formula. These checks verify implementation consistency, not clinical validity or explanation faithfulness. Run with PyTorch 2.8.0, wfdb 4.3.1, scikit-learn 1.7.2, NumPy 2.2.6 and matplotlib 3.11.2.
