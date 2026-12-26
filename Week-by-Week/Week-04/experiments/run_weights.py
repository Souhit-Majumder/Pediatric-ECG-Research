"""Controlled Week 4 reruns using the original architecture and training loop."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from prepare import LEADS, SEED, partition, target
from train import fit, model


def development_data(cache):
    train, val, _ = partition()
    rows = train + val
    with np.load(cache) as data:
        np.testing.assert_array_equal(data["ids"], [r["ECG_ID"] for r in rows])
        x = torch.from_numpy(data["signals"])
    assert x.shape == (len(rows), len(LEADS), 2500)
    x.sub_(x.mean(dim=2, keepdim=True))
    y = torch.tensor([target(r) for r in rows], dtype=torch.float32)
    return x, y, len(train), val


def weights(y, n):
    ratio = n / y[:n].sum().item() - 1
    return {"unweighted": 1.0, "sqrt_ratio": ratio**0.5, "half_ratio": ratio / 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    x, y, n, _ = development_data(args.cache)
    for name, weight in weights(y, n).items():
        print(name, weight, flush=True)
        torch.manual_seed(SEED)
        net = model()
        checkpoint, history = fit(net, x, y, n, positive_weight=weight)
        checkpoint["history"] = history
        temp = OUT / f"{name}.pt.tmp"
        torch.save(checkpoint, temp)
        temp.replace(OUT / f"{name}.pt")
        print("Selected epoch", checkpoint["epoch"], flush=True)


if __name__ == "__main__":
    main()
