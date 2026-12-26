# Week 3 verification

The extraction script regenerated the [feature table](FEATURE_TABLE.md) and [waveform overlay](week03_feature_check.png) in a temporary folder. Both files matched the saved outputs byte for byte.

| Lead II check, first 15 s | P00001_E01 | P02383_E02 |
| --- | ---: | ---: |
| Peaks in the Week 2 five-second excerpt | 9 | 11 |
| Peaks in the measurement window | 28 | 32 |
| First and last peak (s) | 0.236–14.990 | 0.196–14.790 |
| RR intervals | 27 | 31 |
| Mean RR (s) | 0.546444 | 0.470774 |
| Heart rate (bpm) | 109.8 | 127.4 |
| Accepted QRS boundaries (pairs) | 27 | 32 |
| Median QRS and range (ms) | 68 (66–76) | 68 (64–72) |

## Independent checks

The local WFDB headers agreed with the metadata sample counts and nine-lead layout. At 500 Hz each sample represents 2 ms. Taking the maximum of each continuous run above 0.85 mV reproduced all 60 Lead II peak locations. Varying the primary detector's prominence from 0.75 mV to 0.60, 0.90, and 1.00 mV also preserved every location. These thresholds apply to this pair.

WFDB XQRS matched all 28 peaks in the first record within 4 ms and 31 of 32 in the second within 6 ms. The unmatched first peak in the second record appeared at 0.196 s in II and V5 and at 0.192 s in I. The next Lead II peak followed 0.464 s later. The cross-lead agreement supports retaining it.

Dividing first-to-last peak time by interval count reproduced mean RR. Using the unrounded interval mean to calculate 60 / mean RR reproduced both heart rates. All 59 accepted QRS pairs bracketed their R peaks. The first record's last offset at 15.014 s fell outside the measurement window, so that beat contributed only to RR and heart rate.

## QRS sensitivity

With NeuroKit2 prominence search windows of 100, 120 and 160 ms, both median estimates were 68 ms. At 80 ms the medians were 66 and 67 ms, respectively. An exploratory check using the span of steep slopes gave 52 and 54 ms. That proxy measures a different part of the waveform and illustrates how the choice of endpoints affects width. It used a nine-sample quadratic Savitzky–Golay derivative and the first and last samples reaching 10% of the local maximum absolute slope within 39 samples on either side of each accepted R peak.

The checks establish reproducibility for this pair. The QRS boundaries are automated single-lead estimates. Independent expert boundary annotations were unavailable for this check.
