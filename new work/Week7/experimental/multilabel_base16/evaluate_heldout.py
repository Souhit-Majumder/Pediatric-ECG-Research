"""Evaluate the frozen Week 7 model on its original held-out patient split."""
import csv
import importlib.util
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import wfdb
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
RECORDS = ROOT / "ECG-Dataset/Child_ecg"
METADATA = ROOT / "ECG-Dataset/AttributesDictionary.csv"
config = json.loads((OUT / "config.json").read_text())
mapping = json.loads((OUT / "target_mapping.json").read_text())
codes = mapping["base_codes_in_model_order"]
exact_to_base = mapping["exact_to_base"]
code_index = {code: i for i, code in enumerate(codes)}
FS = 500
N_SAMPLES = 5000
LEAD_INDEX = {lead: i for i, lead in enumerate(config["lead_order"])}
torch.set_num_threads(4)

# Recreate the original split using the same ordering, seed, and boundaries.
with METADATA.open(newline="", encoding="utf-8-sig") as file:
    count = Counter(row["Patient_ID"] for row in csv.DictReader(file))
patients = sorted(count)
random.Random(config["seed"]).shuffle(patients)
n_train = int(.70 * len(patients))
n_val = int(.15 * len(patients))
train_ids = set(patients[:n_train])
validation_ids = set(patients[n_train:n_train + n_val])
test_ids = set(patients[n_train + n_val:])
assert (len(train_ids), len(validation_ids), len(test_ids)) == (8150, 1746, 1747)
assert not (train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids)
assert sum(count[pid] for pid in train_ids) == config["train_records"]
assert sum(count[pid] for pid in validation_ids) == config["validation_records"]

test_rows = []
with METADATA.open(newline="", encoding="utf-8-sig") as file:
    for row in csv.DictReader(file):
        pid = row["Patient_ID"]
        if pid not in test_ids:
            continue
        assert row["Filename"].split("/")[-2] == pid
        tokens = {x.strip().strip("'\x22").strip() for x in row["ICD-10 code"].split(";") if x.strip()}
        target = np.zeros(len(codes), dtype=np.float32)
        for token in tokens & exact_to_base.keys():
            target[code_index[exact_to_base[token]]] = 1
        test_rows.append({
            "patient_id": pid, "filename": row["Filename"],
            "sampling_point": int(row["Sampling_point"]), "target": target,
        })
assert len(test_rows) == sum(count[pid] for pid in test_ids)
assert len({row["filename"] for row in test_rows}) == len(test_rows)

# Use a local copy for empty or missing record pairs without changing either dataset.
alternate = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
scoring_rows = []
alternate_count = 0
unavailable = 0

def has_record_pair(stem):
    return all(
        (file := stem.with_suffix(extension)).is_file() and file.stat().st_size > 0
        for extension in (".hea", ".dat")
    )

for row in test_rows:
    stem = RECORDS / row["filename"]
    if not has_record_pair(stem):
        stem = alternate / row["filename"] if alternate else None
        if stem is None or not has_record_pair(stem):
            unavailable += 1
            continue
        alternate_count += 1
    scoring_rows.append({**row, "filename": str(stem)})
print(f"Local alternate copy needed for {alternate_count} ECGs", flush=True)
if unavailable:
    raise RuntimeError(f"{unavailable} held-out ECGs lack a nonempty header or signal file")

# Use the exact preprocessing function from the training notebook.
notebook = json.loads((OUT / "Week7_Base16_Multilabel.ipynb").read_text(encoding="utf-8-sig"))
source = next("".join(cell["source"]) for cell in notebook["cells"]
              if cell["cell_type"] == "code" and "class Base16Dataset" in "".join(cell["source"]))
dataset_code = source[source.index("class Base16Dataset"):source.index("train_data=Base16Dataset")]
exec(compile(dataset_code, "Week7_Base16_Multilabel.ipynb", "exec"))

spec = importlib.util.spec_from_file_location("resnet_architecture", ROOT / "NoteBooks/Week5/models.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
checkpoint = "resnet1d_base16_best.pth"
saved = torch.load(OUT / checkpoint, map_location="cpu", weights_only=True)
assert saved["base_codes_in_model_order"] == codes
assert saved["exact_to_base"] == exact_to_base
model = module.ResNet1D(num_classes=len(codes))
model.load_state_dict(saved["model_state_dict"])
model.eval()

print(f"Evaluating {len(test_rows)} ECGs from {len(test_ids)} held-out patients", flush=True)
probabilities = []
labels = []
loader = DataLoader(Base16Dataset(scoring_rows), batch_size=config["batch_size"], shuffle=False)
with torch.inference_mode():
    for batch, (waveforms, targets) in enumerate(loader, start=1):
        probabilities.append(model(waveforms).sigmoid().numpy())
        labels.append(targets.numpy())
        if batch % 10 == 0:
            print(f"Processed {batch}/{len(loader)} batches", flush=True)
p = np.concatenate(probabilities)
y = np.concatenate(labels).astype(bool)
assert np.array_equal(y, np.stack([row["target"] for row in test_rows]))
assert np.isfinite(p).all()
threshold = config["decision_threshold"]
pred = p >= threshold

def metrics(truth, guess, score):
    tp = int(np.count_nonzero(truth & guess))
    tn = int(np.count_nonzero(~truth & ~guess))
    fp = int(np.count_nonzero(~truth & guess))
    fn = int(np.count_nonzero(truth & ~guess))
    pos, neg = tp + fn, tn + fp
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "positive_labels": pos,
        "sensitivity": tp / pos if pos else None,
        "specificity": tn / neg if neg else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if pos else None,
        "auroc": float(roc_auc_score(truth, score)) if pos and neg else None,
        "average_precision": float(average_precision_score(truth, score)) if pos and neg else None,
    }

by_code = []
for j, code in enumerate(codes):
    by_code.append({
        "code": code,
        "positive_patients": len({row["patient_id"] for row, label in zip(test_rows, y[:, j]) if label}),
        **metrics(y[:, j], pred[:, j], p[:, j]),
    })
summary = {
    "checkpoint": checkpoint,
    "threshold": threshold,
    "test_patients": len(test_ids),
    "test_records": len(test_rows),
    "records_read_from_local_alternate_copy": alternate_count,
    "records_with_positive_label": int(y.any(axis=1).sum()),
    "pooled": metrics(y.ravel(), pred.ravel(), p.ravel()),
    "per_code": by_code,
    "exact_match_rate": float(np.all(y == pred, axis=1).mean()),
}
(OUT / "heldout_test_results.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({k: v for k, v in summary.items() if k != "per_code"}, indent=2))
