# Week 5 — Explainable AI

**Deliverable**

Saliency or Grad-CAM overlays aligned to ECG traces, with written interpretation of which time regions influenced the selected model score.

Use the Week 4 disease target and document the checkpoint, input window, preprocessing, explained output, and case selection rule. Show representative outcomes and check whether highlighted periods coincide with visible waveform features, noise, or padding. If the map is temporal and shared across leads, describe time localization only. Carry the model and plotting settings into the age comparison.

The existing notebook has disease-labelled CNN comparisons and temporal Grad-CAM examples for the pooled selected-code target. It supplies a workflow to adapt once the scheduled target is fixed. [Existing Grad-CAM notebook](../../new%20work/Week5/Week5_Disease_CNN_Comparison_GradCAM.ipynb) · [Example overlays](../../new%20work/Week5/disease_labelled/gradcam_outcomes.png)
