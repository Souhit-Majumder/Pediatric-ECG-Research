# Disease label audit and recommendations

## Recommendation

Start the next disease-specific analysis with **patent ductus arteriosus (`Q25.0`)** and a clearly defined **`Q21.1` code-family target**. They have the strongest usable development support beyond VSD among the dataset's 19 selected exact tokens. Treat Q21.1 as a *code-family* target until a clinical reviewer decides how to handle its foramen ovale and ostium secundum qualifiers. Do not call every positive a confirmed atrial septal defect.

Next, assess whether the deposited **`I40.0` myocarditis-related variants**, **`I51.4` myocarditis**, and **`M30.3` Kawasaki disease** are suitable separate exploratory targets. They have substantially less support, and age or recording-format analyses will be sparse. `I40.0` combines the dataset's `(F)` and `(V)` variants, labelled fulminant and viral myocarditis in the project dictionary; whether they should be combined clinically needs review. `I51.4` is a separate deposited code and should not automatically be merged with them. M30.3 records a Kawasaki diagnosis, not necessarily coronary involvement or an ECG-detectable complication.

A sufficiently large count does not establish a reliable model or clinical ground truth. For planning, this audit uses a transparent **heuristic**, not a statistical guarantee: at least 100 positive training patients and 20 positive validation patients is stronger support for a first exploratory single-label model; 50–99 training patients with at least 20 validation positives is a smaller exploratory target. Fewer patients, especially fewer than 10 validation positives or an empty age subgroup, are inadequate for stable disease-specific or age-specific claims in this split. These cutoffs were chosen for discussion after reviewing counts, not as a power calculation.

## What was counted

Counts below cover only the established seed-42 **training and validation** patient partitions: 8,150 / 1,746 patients and 9,943 / 2,169 ECGs. A positive is the presence on an ECG-linked inpatient diagnosis list of one of the **exact selected source tokens** from `DiseaseCode.csv`, mapped to the 16 base-code groups used by the earlier multilabel work. Patients are counted once per code within each split; ECGs are counted separately. One patient may have several ECGs and several codes. Training and validation labels were audited; no reserved-patient labels or waveforms were read by this audit.

| Selected diagnosis group | Source token(s) | Train positive patients / ECGs | Validation positive patients / ECGs | Suggested use |
| --- | --- | ---: | ---: | --- |
| Atrial septal defect / foramen ovale code family | `Q21.1`, `(FO) Q21.1`, `(OSD) Q21.1` | 845 / 1,158 | 167 / 226 | Strongest next candidate; clinical definition first |
| Ventricular septal defect (reference) | `Q21.0` | 525 / 723 | 127 / 196 | Existing pilot; retain as reference |
| Patent ductus arteriosus | `Q25.0` | 182 / 236 | 43 / 58 | Strong next candidate, still exploratory |
| Infective / septic myocarditis variants | `(F) I40.0`, `(V) I40.0` | 116 / 296 | 27 / 57 | Exploratory; review variant meanings and age skew |
| Kawasaki disease | `M30.3` | 116 / 134 | 23 / 25 | Exploratory; label meaning and age skew matter |
| Myocarditis, unspecified | `I51.4` | 82 / 106 | 22 / 35 | Smaller exploratory candidate |
| Pulmonary valve stenosis | `I37.0` | 51 / 62 | 6 / 8 | Too sparse in validation for dependable estimates |
| Tetralogy of Fallot | `Q21.3` | 38 / 72 | 9 / 10 | Too sparse in validation |
| Dilated cardiomyopathy | `I42.0` | 26 / 44 | 8 / 12 | Too sparse in validation |
| Atrioventricular septal defect | `Q21.2` | 21 / 35 | 8 / 10 | Too sparse in validation |
| Acute myocarditis, unspecified | `I40.9` | 17 / 39 | 6 / 21 | Too sparse in validation |
| Congenital pulmonary valve stenosis / right ventricular outflow tract label | `Q22.1` | 15 / 17 | 1 / 1 | Too sparse in validation |
| Hypertrophic cardiomyopathy | `I42.2` | 13 / 18 | 2 / 6 | Too sparse in validation |
| Cardiomyopathy, unspecified | `I42.9` | 11 / 17 | 0 / 0 | No validation positives; sensitivity and AP undefined |
| Other specified congenital malformations of heart | `Q24.8` | 10 / 14 | 3 / 6 | Sparse and code is broader than the dictionary's noncompaction category |
| Pulmonary artery stenosis | `Q25.6` | 11 / 14 | 0 / 0 | No validation positives; sensitivity and AP undefined |

The code descriptions follow the project dictionary; the descriptions are not independently verified diagnoses. `Q24.8` is described in the source ICD description as a broader group of other congenital cardiac malformations, so it cannot safely be treated as a specific noncompaction diagnosis solely from that token. `Q22.1` and `I37.0` are distinct source codes; do not pool them into a clinical endpoint without specifying and validating the rule. Absence of a code means **not recorded in the linked diagnosis field**, not confirmed absence of disease.

## Why the recommended targets need care

- **Q21.1:** In validation, 106 patients have the unqualified token, 54 `(FO)` and 11 `(OSD)`. These token-level patient counts can overlap; the union is 167 patients. Twenty-eight of those patients also have Q21.0 on at least one validation ECG. A pooled multi-label model or one-vs-rest analysis must allow co-diagnoses; mutually exclusive labels would discard this information. Report the variants separately as well as the union and obtain clinical agreement on whether and how to group them.
- **Q25.0:** Validation has 43 positive patients, with 17 / 16 / 10 patients in the Week 6 age groups (<365 / 365–1,824 / ≥1,825 days). Only 58 positive ECGs are available, with 29 each from original nine- and twelve-lead formats. These groups are useful for descriptive checks but too small to promise precise age-by-format estimates.
- **I40.0:** The pooled 27 positive validation patients comprise 25 with `(V)` and two with `(F)`. There are no positive validation patients under 365 days and all 57 positive validation ECGs were originally twelve-lead. The 57 ECGs come from just 27 patients, so record counts overstate independent support. Do not make a pediatric age-spanning or variant-specific performance claim from this split.
- **M30.3:** Validation positive patients are distributed 5 / 15 / 3 across the same three age groups. In particular, results for older children are very sparse. The code identifies a recorded systemic diagnosis, not confirmed cardiovascular involvement at ECG acquisition.
- **I51.4:** Only 82 / 22 positive patients are available for training / validation. It is a possible complementary myocarditis-related analysis, but uncertainty will be high and the two under-365-day validation patients cannot support an infant-specific conclusion.

`Q21.1` and `Q25.0` co-occur with VSD and other conditions; model outputs may reflect shared features, co-diagnoses, age, recording conditions or care pathways. A control without the selected code is not necessarily healthy. Model scores, explanations and hospital labels alone cannot establish which disease caused a waveform feature.

## Other diagnosis codes in the dataset

The project dictionary's 19 exact tokens are a selected vocabulary, not every cardiovascular-related code in the metadata. As a discovery aid, [support.json](support.json) also inventories **192 additional normalized codes** matching I00–I99 or Q20–Q28 in train or validation. This is a broad administrative-code screen: I00–I99 includes cerebrovascular and other circulatory categories, qualifiers may change meaning, and these codes have not been clinically curated as project targets. For example, `I50.9` has 404 training / 88 validation patients, `Q24.9` has 170 / 52, `I07.1` has 190 / 38, `I27.2` has 170 / 37, and `I49.9` has 133 / 30. They warrant a separate clinical label-definition and quality review rather than automatic inclusion. Counts are not additive across codes.

## What previous work contributes

The earlier [Week 7 multilabel notebook](../../../new%20work/Week7/week7_final.ipynb) trained and compared 16 code outputs, so earlier repository work did explore more than VSD. It used the same seed-42 patient partition but a different ResNet, ten-second input, 12 anatomical lead slots and per-lead normalization; its results cannot be directly compared with the later five-second VSD CNN. Its validation analysis reported that most positive predictions concentrated in a few common labels, with no validation positives for I42.9 and Q25.6. It is a useful baseline and a warning about imbalance, not proof of clinically valid disease detection.

**Important evaluation provenance:** Although the Week 4–7 VSD workflow did not evaluate reserved patients, the repository also contains [a saved held-out evaluation](../../../new%20work/Week7/experimental/multilabel_base16/heldout_test_results.json) of the earlier 16-code model on the same seed-42 reserved patient split. Therefore that split cannot be described as universally untouched across all previous project experiments. This audit did not use those results to select targets, but future work should document what has been inspected and secure an independent, preferably external or prospectively separated evaluation cohort for final disease-model claims; do not treat that prior held-out evaluation as a fresh test of the broader workflow.

## Next experimental design

1. Ask a clinician or dataset steward to confirm endpoint definitions, source token qualifiers, coding completeness, ECG/diagnosis timing, and whether diagnoses reflect current disease or history/treatment. Document the intended use and comparison group before training.
2. Begin with Q25.0 and the clinically agreed Q21.1 grouping; preserve VSD as reference. Allow multiple simultaneous labels. Compare against the earlier 16-output baseline under its own preprocessing, without assuming its scores match the Week 4 CNN.
3. Use patient-disjoint development, patient-level uncertainty intervals, per-disease confusion counts and precision/recall, label prevalence, and sufficient support for any age or format subgroup. Select thresholds on development data without making final performance claims from the selection set. Keep all per-code failures and non-detections visible.
4. Consider I40.0 variants, I51.4 and M30.3 as smaller exploratory targets only after reviewing whether their recorded labels define a defensible ECG task. Do not merge clinically different codes merely to increase sample size. Seek more data or an appropriately designed grouped endpoint for rarer labels.
5. Freeze a protocol and arrange genuinely independent evaluation. Use explanations and error review as research aids; neither Grad-CAM nor co-occurring labels establish clinical causation.

## Reproduce and verify

Run from the repository root with Python 3.12 or later:

```powershell
& $python Week-by-Week/Week-08/disease-label-audit/audit.py
```

The script requires only Python's standard library and rebuilds [support.json](support.json). It reads all patient IDs to reconstruct the existing split, then reports diagnosis-token counts only for training and validation. Code variants are mapped using [the earlier exact-token mapping](../../../new%20work/Week7/experimental/multilabel_base16/target_mapping.json); the broader I/Q inventory strips an optional parenthesized qualifier for discovery only. The audit independently checked patient and ECG counts for all 16 selected targets with a second counting approach. No model was trained, thresholds selected, or reserved-patient evaluation run for this audit.
