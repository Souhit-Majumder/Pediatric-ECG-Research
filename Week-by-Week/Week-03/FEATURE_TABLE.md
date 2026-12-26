# Week 3 — Lead II feature table

Measurements use the first 15 seconds of each Week 2 record. SciPy detects R peaks and NeuroKit2 estimates QRS boundaries with the first 18 seconds available for context.

| Record | Age (days) | ECG group | Heart rate (bpm) | Mean RR (s) | Median QRS (ms) | QRS range (ms) | RR intervals | Valid QRS / detected peaks |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `P00001_E01` | 572 | VSD-labelled ECG | 109.8 | 0.546 | 68 | 66–76 | 27 | 27/28 |
| `P02383_E02` | 544 | Normal ECG statement | 127.4 | 0.471 | 68 | 64–72 | 31 | 32/32 |

### How to read the measurements

- **RR interval** is the elapsed time between consecutive detected R peaks. The table reports the mean of those intervals when both peaks fall in the measurement window.
- **Heart rate** is 60 divided by mean RR in seconds. It summarizes the same intervals used for the RR column.
- **QRS duration** is the detected offset minus onset in samples, converted to milliseconds. The median and range use only beats with two usable boundaries that bracket the R peak. Peak counts and QRS coverage are reported separately.

[Measurement settings and interpretation prompt](README.md) · [Waveform check](week03_feature_check.png)
