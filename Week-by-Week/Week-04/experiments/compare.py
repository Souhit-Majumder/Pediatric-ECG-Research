"""Evaluate frozen checkpoints on the shared Week 4 validation partition."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from run_weights import OUT, development_data, weights
from prepare import DATA, LEADS, SEED
from train import metrics, model, predict
from verify_precision import counts

GRID = [i / 100 for i in range(5, 100, 5)]


def outcome(y, scores, threshold):
    tp, fp, fn, tn = counts(y, scores, threshold)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp / (tp + fp) if tp + fp else None,
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                accuracy=(tp + tn) / len(y), f1=2 * tp / (2 * tp + fp + fn))


def cutoff(y, scores, required_hits):
    # The largest cutoff retaining the requested number of positive ECGs.
    return float(np.sort(scores[y])[-required_hits])


def compare(y, scores, masks, folds, required_hits):
    grid = {f"{t:.2f}": outcome(y, scores, t) for t in GRID}
    best = max(grid, key=lambda key: grid[key]["f1"])
    matched = cutoff(y, scores, required_hits)
    crossfit = np.zeros_like(y)
    thresholds = []
    for tune, evaluate in folds:
        # Estimate a separate cutoff targeting at least 80% sensitivity on four folds.
        t = cutoff(y[tune], scores[tune], int(np.ceil(0.80 * y[tune].sum())))
        thresholds.append(t)
        crossfit[evaluate] = scores[evaluate] >= t
    groups = {}
    for name, mask in masks.items():
        groups[name] = {"fixed": outcome(y[mask], scores[mask], 0.5),
                        "matched": outcome(y[mask], scores[mask], matched),
                        "crossfit": outcome(y[mask], crossfit[mask], 0.5)}
    return dict(grid=grid, best_grid_f1_threshold=best, matched_threshold=matched,
                matched=outcome(y, scores, matched), crossfit_thresholds=thresholds,
                crossfit=outcome(y, crossfit, 0.5), groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    x, labels, n, rows = development_data(args.cache)
    y = labels[n:].numpy().astype(bool)
    patients = np.array([row["Patient_ID"] for row in rows])
    with (DATA / "DiseaseCode.csv").open(encoding="utf-8-sig", newline="") as handle:
        other = {r["ICD-10 Code"] for r in csv.DictReader(handle)
                 if r["Disease Type"] != "Other diseases(OD)"} - {"Q21.0"}
    assert len(other) == 18
    additional = np.array([bool(other.intersection(token.strip(" '") for token in row["ICD-10 code"].split(";")))
                           for row in rows])
    nine = np.array([r["Lead"] == "9" for r in rows])
    masks = {"nine": nine, "twelve": ~nine, "other_code": additional, "no_other_code": ~additional}
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(np.zeros(len(y)), y, patients))
    for a, b in folds:
        assert not set(patients[a]).intersection(patients[b])
    saved = json.loads((OUT.parent / "results.json").read_text(encoding="utf-8"))
    required_hits = saved["summary"]["overall"]["tp"]
    reports = {}
    all_scores = {}
    for name, weight in {"baseline": 9220 / 723, **weights(labels, n)}.items():
        path = OUT.parent / "vsd_cnn.pt" if name == "baseline" else OUT / f"{name}.pt"
        ck = torch.load(path, weights_only=True, map_location="cpu")
        history = ck.get("history", saved["epochs"])
        assert ck["epoch"] == max(history, key=lambda row: row["average_precision"])["epoch"]
        assert ck["seed"] == SEED and ck["leads"] == LEADS and ck["target"] == "Q21.0"
        np.testing.assert_allclose(ck["positive_weight"], weight, rtol=1e-6)
        net = model()
        net.load_state_dict(ck["state_dict"])
        scores = predict(net, x[n:])
        actual = metrics(y, scores)
        for key, value in actual.items():
            np.testing.assert_allclose(value, history[ck["epoch"] - 1][key], atol=1e-8)
        if name == "baseline":
            assert actual == saved["summary"]["overall"]
        result = compare(y, scores, masks, folds, required_hits)
        reports[name] = dict(weight=ck["positive_weight"], epoch=ck["epoch"], fixed=actual, **result)
        all_scores[name] = scores
        print(name, "verified", actual["average_precision"], flush=True)

    # Sample patients with replacement, keeping the same draws across checkpoints.
    rng = np.random.default_rng(SEED)
    ids, inverse = np.unique(patients, return_inverse=True)
    samples = []
    for _ in range(1000):
        multiplicity = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
        samples.append([average_precision_score(y, s, sample_weight=multiplicity[inverse])
                        for s in all_scores.values()])
    draws = np.array(samples)
    for column, report in enumerate(reports.values()):
        report["ap_difference_vs_baseline_95pct"] = np.percentile(
            draws[:, column] - draws[:, 0], [2.5, 97.5]).tolist()
    (OUT / "comparison.json").write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
