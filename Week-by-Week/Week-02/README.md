# Week 2 — Signal understanding

Compare two pediatric ECGs side by side and document qualitative waveform observations. The detailed schedule calls for one or two readings and no machine learning this week.

- [Written observations and readings](OBSERVATIONS.md)
- [Five-second ECG comparison in Leads II and V5](week02_ecg_overview.png)
- [Lead II beat zoom with P, QRS, and T marked](week02_lead_ii_beat_zoom.png)
- [Plotting script](plot_week02.py)

The existing Week 2 notebook helped identify useful views. This deliverable uses a different comparison record, closer age and matched lead configuration, and common axes in physical units. [Existing notebook](../../NoteBooks/Week2/Week2_Signal_Understanding.ipynb)

## Reproduce the plots

Run from the repository root with Python, `wfdb==4.3.1`, NumPy, and Matplotlib. The script reads metadata from the project and first looks for both waveform pairs under `ECG-Dataset/Child_ecg`. In this checkout the comparison pair is in the second local dataset copy. Pass its `Child_ecg` directory as shown below.

```powershell
python Week-by-Week/Week-02/plot_week02.py --waveform-root "C:/Users/mulla/Documents/ChatGPT/ECG/Child_ecg"
```
