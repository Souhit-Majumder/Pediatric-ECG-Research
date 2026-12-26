# Week 3 — ECG feature extraction

[Feature table and measurement explanation](FEATURE_TABLE.md) · [Waveform check](week03_feature_check.png) · [Extraction script](extract_week03_features.py)

The two records are carried forward from Week 2. Both use Lead II in mV at 500 Hz. The script detects peaks and boundaries on the first 18 seconds of both recordings and summarizes the first 15 seconds. This gives the delineator the same amount of signal after the measurement window in both records. The waveform check draws detector results on the original signal for the five-second excerpt and the individual beat we looked at in Week 2. [Week 2 comparison and record labels](../Week-02/OBSERVATIONS.md)

## Measurement settings

- SciPy detects upright R peaks in the original Lead II signal using a minimum prominence of 0.75 mV and a separation of at least 0.30 s. These settings were checked against the visible peaks in the Week 2 excerpts. All adjacent detected peaks inside the measurement window contribute to RR and heart rate.
- NeuroKit2 cleans Lead II with its standard `neurokit` method and estimates QRS boundaries using its prominence method around each supplied R peak. The wavelet methods yielded missing or visibly early onsets in these records, so we used the same prominence method for both. These are estimates of QRS duration from a single lead. The script rejects pairs with a missing boundary, pairs that fail to bracket the R peak, boundaries that extend past the measurement window, and boundaries that cross into the neighboring beat’s region.
- The earlier notebook reported mean QRS duration from a small subset of the beats in its examples. This table uses the Week 2 pair and reports the median, full accepted range, and coverage alongside the waveforms used for a visual check. [Earlier notebook](../../NoteBooks/Week3/Week3_Feature_Awareness.ipynb) · [NeuroKit2 delineation documentation](https://neuropsychology.github.io/NeuroKit/examples/ecg_delineate/ecg_delineate.html)

The detector found nine and eleven R peaks in the original five-second excerpts, matching the Week 2 visual counts. In the 15-second window, the last VSD-labelled peak at 14.990 s contributes to RR and heart rate. Its QRS estimate is excluded because the detected offset is at 15.014 s, beyond the measurement window.

## Biomedical explanation for submission

Write one paragraph in your own words. The schedule permits AI assistance for coding only. Use the table to explain what RR and heart rate describe, what QRS duration measures, and which differences are visible in these two examples. Consider how the plotted QRS height relates to the separate question of QRS duration and how the automated boundaries limit the comparison. [Schedule](../../Docs/Rajshree_task_schedule_10thJan.docx) · [Pediatric ECG reading from Week 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC1769212/)

*Your biomedical explanation goes here.*

## Reproduce the outputs

Run from the repository root with Python, `wfdb==4.3.1`, `neurokit2==0.2.12`, SciPy, NumPy, and Matplotlib. The run used `scikit-learn==1.7.2` as a NeuroKit2 dependency. The comparison waveform is in the second local dataset copy in this checkout.

```powershell
python Week-by-Week/Week-03/extract_week03_features.py --waveform-root "C:/Users/mulla/Documents/ChatGPT/ECG/Child_ecg"
```
