# Reading notes

## Dataset paper

Tan et al. (2025), *A pediatric ECG database with disease diagnosis covering 11643 children*, is the dataset's primary reference and the only standalone research paper located in the project. The project deliverables PDF summarizes the assignment. The Week 2 bibliography cites the same Tan paper. [Local paper](../Docs/ECG_Paper1.pdf) · [Week 2 bibliography](../Docs/Week2/Week2_Signal_Understanding_Report.bib)

| Where to read | What it supports | How to use it |
| --- | --- | --- |
| pp. 1–2, Methods | 14,190 ECGs from 11,643 hospitalized children aged 0–14 at one center. The ECGs were recorded at 500 Hz, with 9- and 12-lead configurations. | In Weeks 1–2, read sampling rate, lead names, and units from each record. In Week 6, check how lead configuration varies by age before comparing age groups. |
| pp. 3–5, Tables 2–3 and Data Records | Hospital diagnosis codes and ECG interpretation statements are separate fields. Some diagnosis categories use qualified ICD-10 strings, and an ECG can have several labels. | Keep the source fields distinct from Week 1 onward. Define exact positive and comparison cohorts before modeling and document how missing or unmatched codes are handled. |
| pp. 5–8, Technical Validation and Tables 4–8 | Recording durations and signal quality vary, and some patients have multiple ECGs. | Carry record and patient IDs separately. Group later train, validation, and test splits by patient. Record window lengths, quality decisions, and both patient and record counts. |
| p. 8, Usage Notes | A hospital disease label can coexist with a normal ECG statement. The ECG is a snapshot within a hospital stay, and the disease stage at recording is uncertain. | In Weeks 2 and 7, separate waveform observations from the recorded diagnosis. Use the inpatient, single-center sampling and uncertain ECG-time disease state in the manuscript limitations. |

The abstract and an early Methods passage report 3,516 CVD-labelled records. Later Methods and Table 5 imply 3,716. The existing Week 4 notebook reports 3,716 from exact matching to its 19 selected codes. Carry the explicit cohort rule and an auditable count into later work, and identify the paper's discrepancy when citing it. [Dataset paper, pp. 1, 3–4, 7](../Docs/ECG_Paper1.pdf) · [Existing exact-code notebook](../new%20work/Week4/Week4_CVD_Binary_CNN.ipynb)

## Reading queue

The following papers are cited in Tan et al. (p. 9). They are reading leads from the supplied paper's bibliography and were outside this local review.

- Week 2. Start with Dickinson (2005), *The normal ECG in childhood and adolescence* (ref. 11). O’Connor et al. (2008), *The pediatric electrocardiogram: part I: age-related interpretation* (ref. 12), is the optional second paper. Use the reading to contextualize visible differences between the selected examples.
- Weeks 3 and 6. Bratincsák et al. (2020), *Electrocardiogram standards for children and young adults using Z-scores* (ref. 34), is a lead for age-specific interpretation. Makowski et al. (2021), *NeuroKit2* (ref. 38), is the method reference for the existing feature extraction.
- Weeks 5 and 10–12. Chen et al. (2024), *Congenital heart disease detection by pediatric electrocardiogram based deep learning integrated with human concepts* (ref. 31), is a lead for comparing the research question and interpretability approach.
