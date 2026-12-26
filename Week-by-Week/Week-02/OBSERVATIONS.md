# Week 2 — Visual comparison of two pediatric ECGs

The selected example is the same VSD-labelled ECG used in Week 1. Its comparison record is from a different inpatient of the same recorded sex and nine-lead configuration, with a 28-day age difference. The reference has a recorded “Normal ECG” statement and no code from the dataset’s 19 selected cardiovascular disease codes. Its inpatient diagnosis field still contains `Q35.9`, so the reference serves as an ECG comparison and cannot establish that the child was healthy.

| Item | VSD-labelled ECG | ECG with a normal statement |
| --- | --- | --- |
| ECG record | `P00001_E01` | `P02383_E02` |
| Age and recorded sex | 572 days, female | 544 days, female |
| Acquisition | 9 leads, 500 Hz, 18 s | 9 leads, 500 Hz, 30 s |
| Deposited ICD-10 field | `I34.0`, `Q21.0`, `Q24.9` | `Q35.9` |
| ECG statement | Left ventricular high voltage and T-wave abnormality (`L147`) | Normal ECG (`A1` in AHA and CHN fields) |

I ranked candidate records by absolute age difference and then ECG ID after requiring a different patient, the same recorded sex and lead count, `A1` in both ECG statement fields, a populated ICD-10 field with no exact match to a selected disease code, and enough samples for a five-second excerpt. The closest candidate was `P02383_E02`. I verified its waveform against the project metadata using the local supplemental copy of the dataset. The earlier Week 2 example compared a 572-day-old and a 4,072-day-old with different lead counts. The closer age and matching lead layout reduce two sources of variation in the new comparison. [Earlier Week 2 notebook](../../NoteBooks/Week2/Week2_Signal_Understanding.ipynb) · [Dataset paper, pp. 2–5](../../Docs/ECG_Paper1.pdf)

## What is visible in the traces

![Side-by-side five-second ECG excerpts in Leads II and V5](week02_ecg_overview.png)

**Five-second view.** There are nine prominent QRS complexes in the VSD-labelled Lead II excerpt and eleven in the comparison excerpt. The taller upward spikes and deeper following troughs in the VSD-labelled record recur in both leads, with a larger visual difference in V5. One early complex near 0.8 s in the VSD-labelled record is smaller in both leads than the other complexes in that same excerpt. These are observations from the displayed windows.

![Side-by-side Lead II beats with approximate P, QRS, and T labels](week02_lead_ii_beat_zoom.png)

**One-beat view.** Both excerpts show a small deflection before QRS. The VSD-labelled beat has a conspicuous broad upward T wave. The comparison beat has a much smaller post-QRS deflection, so its T marker is less distinct. The arrows are visual landmarks. Both panels use the same amplitude scale and show the same duration relative to a visually selected R peak. The original-time windows are about 2.244–2.724 s and 2.350–2.830 s, respectively. The signals are plotted in recorded mV without adding filtering or per-record normalization.

## How to interpret the differences

Dickinson’s pediatric ECG review describes how precordial voltages and T-wave patterns vary with age, lead, and individual development. I used it to justify comparing named leads on the same physical scale and to avoid calling a larger voltage pathological from the image alone. [Dickinson, *The normal ECG in childhood and adolescence*](https://pmc.ncbi.nlm.nih.gov/articles/PMC1769212/)

Tan et al. describe a dataset where inpatient diagnoses and ECG interpretations are stored separately. The VSD-labelled trace includes other diagnosis codes, and the comparison trace is from another inpatient. The differences seen here cannot be attributed to VSD from this pair. The recorded high-voltage and T-wave statements describe the ECG interpretation. The plotted segments do not independently validate those statements. [Tan et al., dataset paper, pp. 4–5 and 8](../../Docs/ECG_Paper1.pdf)

For Week 3, retain these record IDs and Lead II so the extracted heart rate, RR intervals, and QRS durations can be compared against the visible beats. Keep the measurement window and the number of successfully delineated beats with the feature table.
