# Week 4 — VSD vs non-VSD with a simple 1D CNN

The selected model detected **166 of 196 Q21.0-labelled ECGs** on validation. It flagged 643 ECGs in total, of which 477 lacked the code. This is a single training run. The same validation data selected the checkpoint, so these results are exploratory.

## Validation results

| Metric | CNN at epoch 8 | Always predict no Q21.0 |
| --- | ---: | ---: |
| Accuracy | 76.63% | 90.96% |
| Sensitivity | 84.69% | 0% |
| Specificity | 75.82% | 100% |
| Precision | 25.82% | Undefined, no positive predictions |
| F1 | 0.396 | 0 |
| AUROC | 0.891 | 0.500 |
| Average precision | 0.575 | 0.090 |

### Confusion matrix at threshold 0.5

| Recorded diagnosis | Predicted no Q21.0 | Predicted Q21.0 | Total |
| --- | ---: | ---: | ---: |
| No Q21.0 | 1,496 | 477 | 1,973 |
| Q21.0 present | 30 | 166 | 196 |
| Total | 1,526 | 643 | 2,169 |

### Reflection

The majority rule achieves higher accuracy by missing every positive. The CNN ranks the positive records above many comparison records, but at this threshold only about one in four positive predictions has a Q21.0 label. A second process reloaded the selected weights and reproduced all overall and subgroup validation metrics.

| Original lead format | Positive ECGs / total | Sensitivity | Specificity | AUROC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9 leads | 90 / 281 | 94.44% | 36.65% | 0.842 | 0.725 |
| 12 leads | 106 / 1,888 | 76.42% | 80.02% | 0.864 | 0.444 |

Even with identical input channels, the model flagged 121 of 191 comparison records from the nine-lead group. The two groups have different label frequencies, which affects precision. Age, case mix and recording conditions could all contribute to the gap. Week 5 should include false positives from both formats when examining what influenced predictions.

## Training design

The target is the presence of the exact ICD-10 token `Q21.0` in the linked inpatient diagnoses. A positive example can have co-diagnoses. The comparison class includes every record with populated codes and no Q21.0, including other cardiovascular conditions. These labels tell us what was recorded during hospitalization. They cannot establish the child's condition at ECG acquisition.

The [previous notebook](../../new%20work/Week4/Week4_CVD_Binary_CNN.ipynb) pooled 19 diagnoses. This run uses its patient allocation, shuffling sorted patient IDs with Python seed 42, assigning 70% to training, 15% to validation and the remainder to the reserved group. Each patient appears in one partition. The model uses only waveform samples. All reported scores are per ECG on the validation split, so patients with repeated ECGs have more influence. This run kept the 1,747 reserved patients out of training and validation.

| Split | Patients | Patients with Q21.0 | ECGs | Q21.0 | Other ECGs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 8,150 | 525 | 9,943 | 723 | 9,220 |
| Validation | 1,746 | 127 | 2,169 | 196 | 1,973 |

Each input contains the first five seconds at 500 Hz, the longest window that fits every development record without padding. The nine common leads are I, II, III, aVR, aVL, aVF, V1, V3 and V5. Subtracting each lead’s mean preserves voltage differences such as those seen in Week 2. Using shared leads prevents a pattern of zero-filled channels from directly identifying the recording format. The two formats still differ in age and diagnosis mix.

Three temporal convolutions with 16, 32 and 48 channels use batch normalization and ReLU. Max pooling follows the first two blocks. Global average pooling and one linear output replace the earlier flattened classifier. The training loss weights each positive by 9,220 / 723 to account for imbalance. AdamW uses a learning rate of 0.001, batch size 128, eight epochs and seed 42. The checkpoint has the highest validation average precision, with ties going to the earliest epoch. The fixed 0.5 threshold applies to the sigmoid score. Weighted training makes the score unsuitable as a direct estimate of individual disease probability.

## Reproduce from the repository root

Use Python 3.12 and the complete local copy of `Child_ecg`. The project supplies the metadata. The paths below use PowerShell. The temporary cache contains development ECGs and occupies about 1.1 GB. Training replaces the checkpoint and metrics. Use the final command alone to verify an existing run once the cache is prepared.

```powershell
uv venv --python 3.12 "$env:LOCALAPPDATA\ecg-week04"
$python = "$env:LOCALAPPDATA\ecg-week04\Scripts\python.exe"
uv pip install --python $python torch==2.8.0 wfdb==4.3.1 scikit-learn==1.7.2 numpy==2.5.5
$cache = "$env:TEMP\week4_vsd.npz"
& $python Week-by-Week/Week-04/prepare.py "$env:USERPROFILE\Documents\ChatGPT\ECG\Child_ecg" $cache
& $python Week-by-Week/Week-04/train.py $cache
& $python Week-by-Week/Week-04/train.py $cache --verify
```

## Week 5 handoff

Load [the checkpoint](vsd_cnn.pt) with `torch.load(path, map_location="cpu", weights_only=True)`, restore its `state_dict` into `train.model()` and call `eval()`. Use the same input order and centering as [the training script](train.py). For temporal Grad-CAM, the last convolution is `net[8]` and the scalar output is the positive-class logit. Record the window and case selection rule when comparing outcomes. [Waveform preparation](prepare.py) · [Validation metrics by epoch](results.json)
