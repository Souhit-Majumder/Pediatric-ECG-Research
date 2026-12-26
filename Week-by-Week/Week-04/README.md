# Week 4 — First ML model

**Deliverable**

A simple binary CNN, metrics, a confusion matrix, and a short reflection on model behavior.

The detailed schedule calls for one disease versus a defined comparison group. The existing disease-labelled notebook groups all 19 selected exact codes into one positive class. It is a reference for architecture, exact-code matching, and patient-level splitting. Select a single disease and document how to handle co-diagnoses and comparison cases before adapting the baseline. Preserve patient separation, report class counts and majority-class performance alongside accuracy, and record the selected checkpoint, threshold, and preprocessing for Week 5.

The earlier starter uses a normal-ECG text rule and a record-level random split. Its scores answer a different question and the split does not enforce patient separation. [Exact-code CNN notebook](../../new%20work/Week4/Week4_CVD_Binary_CNN.ipynb) · [Earlier starter](../../NoteBooks/Week4/pytorch_starter.py) · [Earlier report](../../Docs/Week4/Week4_Summary_Report.md)
