"""Train or evaluate a single-disease baseline on the development split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from torch import nn

from prepare import HERE, LEADS, SEED, partition, target


def model():
    return nn.Sequential(
        nn.Conv1d(9, 16, 15, stride=3, padding=7, bias=False),
        nn.BatchNorm1d(16),
        nn.ReLU(),
        nn.MaxPool1d(3),
        nn.Conv1d(16, 32, 9, padding=4, bias=False),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.MaxPool1d(3),
        nn.Conv1d(32, 48, 5, padding=2, bias=False),
        nn.BatchNorm1d(48),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(48, 1),
    )


def metrics(y, scores):
    tn, fp, fn, tp = confusion_matrix(y, scores >= 0.5, labels=[0, 1]).ravel().tolist()
    return dict(
        records=len(y), positives=tp + fn, tn=tn, fp=fp, fn=fn, tp=tp,
        accuracy=(tn + tp) / len(y), specificity=tn / (tn + fp),
        sensitivity=tp / (tp + fn), precision=tp / max(tp + fp, 1),
        f1=2 * tp / (2 * tp + fp + fn), auroc=float(roc_auc_score(y, scores)),
        average_precision=float(average_precision_score(y, scores)),
    )


@torch.no_grad()
def predict(net, signals):
    net.eval()
    return torch.cat([net(batch).flatten().sigmoid() for batch in signals.split(128)]).numpy()


def fit(net, x, y, n, positive_weight=None):
    positives = y[:n].sum()
    weight = (n - positives) / positives if positive_weight is None else y.new_tensor(positive_weight)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    best_ap = -1
    history = []
    for epoch in range(1, 9):
        net.train()
        total = 0
        for indices in torch.randperm(n).split(128):
            optimizer.zero_grad()
            loss = loss_fn(net(x[indices]).flatten(), y[indices])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        scores = predict(net, x[n:])
        report = metrics(y[n:].numpy(), scores)
        history.append(dict(epoch=epoch, train_loss=total / n, **report))
        print(epoch, "loss", round(total / n, 4), "validation AP", round(report["average_precision"], 4), flush=True)
        if report["average_precision"] > best_ap:
            best_ap = report["average_precision"]
            checkpoint = dict(
                state_dict={k: v.detach().clone() for k, v in net.state_dict().items()},
                epoch=epoch, seed=SEED, leads=LEADS, sampling_hz=500, samples=2500,
                preprocessing="subtract each lead's five-second mean in mV",
                target="Q21.0", threshold=0.5, positive_weight=float(weight),
            )
    return checkpoint, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--verify", action="store_true", help="Reload the saved model and check validation statistics")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    train, val, reserved = partition()
    rows = train + val
    with np.load(args.cache) as data:
        np.testing.assert_array_equal(data["ids"], [row["ECG_ID"] for row in rows])
        x = torch.from_numpy(data["signals"])
    assert x.shape == (len(rows), len(LEADS), 2500)
    x.sub_(x.mean(dim=2, keepdim=True))
    y = torch.tensor([target(row) for row in rows], dtype=torch.float32)
    n = len(train)
    net = model()
    path = HERE / "vsd_cnn.pt"
    if args.verify:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    else:
        checkpoint, history = fit(net, x, y, n)
    net.load_state_dict(checkpoint["state_dict"])
    scores = predict(net, x[n:])
    truth = y[n:].numpy()
    groups = np.array([int(row["Lead"]) for row in val])
    summary = dict(epoch=checkpoint["epoch"], reserved_patients=reserved)
    for part, subset in (("train", train), ("validation", val)):
        summary[part] = dict(
            patients=len({r["Patient_ID"] for r in subset}),
            positive_patients=len({r["Patient_ID"] for r in subset if target(r)}),
            records=len(subset), positives=sum(map(target, subset)),
        )
    summary["overall"] = metrics(truth, scores)
    for leads in (9, 12):
        keep = groups == leads
        summary[f"original_{leads}_lead"] = metrics(truth[keep], scores[keep])
    print(json.dumps(summary, indent=2))
    results = HERE / "results.json"
    if args.verify:
        saved = json.loads(results.read_text(encoding="utf-8"))
        assert summary == saved["summary"]
        assert summary["epoch"] == max(saved["epochs"], key=lambda r: r["average_precision"])["epoch"]
        print("Checkpoint and validation metrics verified.")
    else:
        assert summary["overall"] == {k: v for k, v in history[summary["epoch"] - 1].items()
                                      if k not in ("epoch", "train_loss")}
        torch.save(checkpoint, path)
        results.write_text(json.dumps(dict(summary=summary, epochs=history), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
