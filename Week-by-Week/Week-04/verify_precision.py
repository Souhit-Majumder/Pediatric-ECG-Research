"""Verify the saved Week 4 classifier without fitting or using the test set."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from prepare import DATA, HERE, LEADS, partition, read_signal, target
from train import model


def counts(labels, scores, threshold):
    decisions = scores >= threshold
    tp = int(labels[decisions].sum())
    fp = int(decisions.sum()) - tp
    fn = int(labels.sum()) - tp
    tn = len(labels) - tp - fp - fn
    return tp, fp, fn, tn


def verify_group(labels, scores, saved):
    tp, fp, fn, tn = counts(labels, scores, 0.5)
    positives = tp + fn
    ranks = rankdata(scores.astype(np.float64)).astype(np.float64)
    auc = (ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * (tn + fp))
    order = np.argsort(-scores)
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    hits = np.cumsum(labels[order])[ends]
    ap = np.dot(np.diff(np.r_[0, hits]), hits / (ends + 1)) / positives
    actual = dict(records=len(labels), positives=positives, tp=tp, fp=fp, fn=fn, tn=tn,
                  accuracy=(tp + tn) / len(labels), precision=tp / (tp + fp),
                  sensitivity=tp / positives, specificity=tn / (tn + fp),
                  f1=2 * tp / (2 * tp + fp + fn), auroc=auc, average_precision=ap)
    for key, value in actual.items():
        np.testing.assert_allclose(value, saved[key], rtol=0, atol=1e-10, err_msg=key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--waveforms", type=Path, help="Complete Child_ecg directory for spot checks")
    args = parser.parse_args()
    train, val, reserved = partition()
    rows = train + val
    saved = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    summary = saved["summary"]
    assert reserved == summary["reserved_patients"]
    assert len({r["ECG_ID"] for r in rows}) == len(rows)
    assert not {r["Patient_ID"] for r in train}.intersection(r["Patient_ID"] for r in val)
    labels = np.array([bool(re.search(r"(?<![\w.])Q21\.0(?![\w.])", r["ICD-10 code"])) for r in rows])
    np.testing.assert_array_equal(labels, list(map(target, rows)))
    with np.load(args.cache) as data:
        np.testing.assert_array_equal(data["ids"], [r["ECG_ID"] for r in rows])
        signals = data["signals"]
    assert np.isfinite(signals).all()
    if args.waveforms:
        for i in np.linspace(0, len(rows) - 1, 24, dtype=int):
            np.testing.assert_array_equal(signals[i], read_signal(args.waveforms, rows[i]))
        print("24 source checks passed")
    torch.set_num_threads(4)
    checkpoint = torch.load(HERE / "vsd_cnn.pt", weights_only=True, map_location="cpu")
    assert checkpoint["leads"] == LEADS and checkpoint["target"] == "Q21.0"
    assert checkpoint["epoch"] == max(saved["epochs"], key=lambda e: e["average_precision"])["epoch"]
    np.testing.assert_allclose(checkpoint["positive_weight"], len(train) / labels[:len(train)].sum() - 1)
    net = model()
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()
    x = torch.from_numpy(signals[len(train):])
    x.sub_(x.mean(dim=2, keepdim=True))
    with torch.inference_mode():
        scores = torch.cat([net(batch).flatten().sigmoid() for batch in x.split(128)]).numpy()
    y = labels[len(train):]
    verify_group(y, scores, summary["overall"])
    with (DATA / "DiseaseCode.csv").open(encoding="utf-8-sig", newline="") as handle:
        other = {r["ICD-10 Code"] for r in csv.DictReader(handle)
                 if r["Disease Type"] != "Other diseases(OD)"} - {"Q21.0"}
    other_code = np.array([bool(other.intersection(t.strip(" '") for t in r["ICD-10 code"].split(";")))
                           for r in val])
    print("Verified metrics. Columns: threshold, TP, FP, FN, TN, precision, sensitivity, F1")
    for threshold in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
        tp, fp, fn, tn = counts(y, scores, threshold)
        print(threshold, tp, fp, fn, tn, round(tp/(tp+fp), 4), round(tp/(tp+fn), 4),
              round(2*tp/(2*tp+fp+fn), 4))
    for lead in ("9", "12"):
        mask = np.array([r["Lead"] == lead for r in val])
        verify_group(y[mask], scores[mask], summary[f"original_{lead}_lead"])
        print(lead, "leads at 0.8", counts(y[mask], scores[mask], 0.8))
    for mask in (other_code, ~other_code):
        print("Other selected code present" if mask is other_code else "No other selected code",
              counts(y[mask], scores[mask], 0.5))


if __name__ == "__main__":
    main()
