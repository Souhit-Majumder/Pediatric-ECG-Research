"""Read exactly the development records from the Week 4 patient partition."""
import argparse
import csv
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import wfdb

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "ECG-Dataset"
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V3", "V5"]
SEED = 42


def partition():
    with (DATA / "AttributesDictionary.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    patients = sorted({row["Patient_ID"] for row in rows})
    random.Random(SEED).shuffle(patients)
    n = int(len(patients) * 0.70)
    m = n + int(len(patients) * 0.15)
    train, val, test = map(set, (patients[:n], patients[n:m], patients[m:]))
    assert not (train & val or train & test or val & test)
    return [row for row in rows if row["Patient_ID"] in train], [
        row for row in rows if row["Patient_ID"] in val
    ], len(test)


def target(row):
    codes = {token.strip().strip("'") for token in row["ICD-10 code"].split(";")}
    if not any(codes):
        raise ValueError(f"Missing diagnosis for {row['ECG_ID']}")
    return int("Q21.0" in codes)


def read_signal(root, row):
    record = wfdb.rdrecord(str(root / row["Filename"]), sampto=2500)
    if record.fs != 500 or record.record_name != row["ECG_ID"] or record.n_sig != int(row["Lead"]):
        raise ValueError(row["ECG_ID"])
    channels = [name.upper() for name in record.sig_name]
    indices = [channels.index(name) for name in LEADS]
    signal = record.p_signal[:, indices].T.astype(np.float32)
    if not np.isfinite(signal).all() or any(record.units[i] != "mV" for i in indices):
        raise ValueError(f"Check signal or units for {record.record_name}")
    return signal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("waveforms", type=Path, help="Complete Child_ecg folder")
    parser.add_argument("cache", type=Path, help="Temporary NPZ file for development data")
    args = parser.parse_args()
    train, val, heldout = partition()
    rows = train + val
    signals = np.empty((len(rows), len(LEADS), 2500), dtype=np.float32)
    print(len(train), len(val), heldout, flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, signal in enumerate(pool.map(lambda row: read_signal(args.waveforms, row), rows)):
            signals[index] = signal
            if index % 1000 == 0:
                print(index, rows[index]["ECG_ID"], flush=True)
    np.savez(args.cache, signals=signals, ids=[row["ECG_ID"] for row in rows])
    print("Prepared", signals.shape, flush=True)


if __name__ == "__main__":
    main()
