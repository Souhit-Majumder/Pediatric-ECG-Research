"""Generate the Week 2 figures from the two local WFDB records."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import wfdb


HERE = Path(__file__).resolve().parent
DATASET = HERE.parents[1] / "ECG-Dataset"
RECORD_IDS = ("P00001_E01", "P02383_E02")
PANEL_LABELS = ("VSD-labelled record", "Normal ECG statement")
COLORS = ("#214e70", "#087266")
LEADS = ("II", "V5")
OVERVIEW_END = 5.0
ZOOM = (-0.18, 0.30)
# P, R (within QRS), and T locations selected by visual inspection, in seconds.
LANDMARKS = ((2.316, 2.424, 2.642), (2.406, 2.530, 2.656))


def csv_rows(name):
    with (DATASET / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def code_tokens(field):
    return {token.strip().strip("'") for token in field.split(";") if token.strip()}


def load_record(row, waveform_roots):
    for root in waveform_roots:
        path = root / row["Filename"]
        if path.with_suffix(".hea").is_file() and path.with_suffix(".dat").is_file():
            record = wfdb.rdrecord(str(path))
            break
    else:
        raise FileNotFoundError(f"{row['ECG_ID']} requires its .hea and .dat pair. Supply --waveform-root.")

    if (record.record_name, record.n_sig, record.sig_len) != (
        row["ECG_ID"],
        int(row["Lead"]),
        int(row["Sampling_point"]),
    ):
        raise ValueError(f"WFDB header and metadata disagree for {row['ECG_ID']}.")
    if record.fs != 500 or record.sig_len < OVERVIEW_END * record.fs:
        raise ValueError(f"Unexpected sample rate or signal length for {row['ECG_ID']}.")
    return record


def format_axis(ax):
    ax.axhline(0, color="#a4acb7", linewidth=0.65, zorder=1)
    ax.grid(color="#e2e8ef", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def record_title(panel_label, row):
    return f"{panel_label}\n{row['ECG_ID']}  ·  {row['Age'].removesuffix('d')} days"


def crop(record, lead, start, stop):
    index = record.sig_name.index(lead)
    if record.units[index] != "mV":
        raise ValueError(f"Unexpected units for {record.record_name}, Lead {lead}.")
    first, last = round(start * record.fs), round(stop * record.fs)
    samples = record.p_signal[first:last, index]
    if not np.isfinite(samples).all():
        raise ValueError(f"Missing waveform samples in {record.record_name}, Lead {lead}.")
    return np.arange(first, last) / record.fs, samples


def save_overview(rows, records):
    fig, axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(12, 6.5), layout="constrained")
    fig.suptitle("Two pediatric ECGs on common scales", fontsize=16, fontweight="bold")
    for column, (row, record, color, landmarks) in enumerate(zip(rows, records, COLORS, LANDMARKS)):
        axes[0, column].set_title(record_title(PANEL_LABELS[column], row), loc="left", fontweight="bold")
        for row_number, lead in enumerate(LEADS):
            ax = axes[row_number, column]
            time, signal = crop(record, lead, 0, OVERVIEW_END)
            format_axis(ax)
            r_time = landmarks[1]
            ax.axvspan(r_time + ZOOM[0], r_time + ZOOM[1], color="#adbbcb", alpha=0.30, linewidth=0)
            ax.plot(time, signal, color=color, linewidth=1.1)
            ax.set_xlim(0, OVERVIEW_END)
            if column == 0:
                ax.set_ylabel(f"Lead {lead} (mV)")
    fig.supxlabel("Time from recording start (s)  ·  Shading marks the single-beat zoom")
    fig.savefig(HERE / "week02_ecg_overview.png", dpi=160)
    plt.close(fig)


def save_zoom(rows, records):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12, 4.5), layout="constrained")
    fig.suptitle("Lead II · One beat per record", fontsize=16, fontweight="bold")
    for column, (ax, row, record, color, landmarks) in enumerate(zip(axes, rows, records, COLORS, LANDMARKS)):
        r_time = landmarks[1]
        time, signal = crop(record, "II", r_time + ZOOM[0], r_time + ZOOM[1])
        format_axis(ax)
        ax.axvline(0, color="#a4acb7", linestyle="--", linewidth=0.85)
        ax.plot(time - r_time, signal, color=color, linewidth=1.5)
        ax.set_title(record_title(PANEL_LABELS[column], row), loc="left", fontweight="bold")
        ax.set(xlim=ZOOM, xticks=[-0.15, -0.05, 0.05, 0.15, 0.25])
        ax.margins(y=0.25)
        start_sample = round(time[0] * record.fs)
        for label, landmark in zip(("P", "QRS", "T"), landmarks):
            point = round(landmark * record.fs) - start_sample
            ax.annotate(
                label, (time[point] - r_time, signal[point]), xytext=(0, 23),
                textcoords="offset points", ha="center", fontweight="bold",
                color="#81382a", arrowprops={"arrowstyle": "->", "color": "#81382a", "lw": 1},
            )
    axes[0].set_ylabel("Lead II (mV)")
    fig.supxlabel("Time relative to the visually selected R peak (s)")
    fig.savefig(HERE / "week02_lead_ii_beat_zoom.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waveform-root", type=Path, help="Additional Child_ecg directory for the WFDB file pairs.")
    args = parser.parse_args()
    roots = [DATASET / "Child_ecg"]
    if args.waveform_root:
        roots.append(args.waveform_root)

    metadata = {row["ECG_ID"]: row for row in csv_rows("AttributesDictionary.csv")}
    case, reference = rows = [metadata[record_id] for record_id in RECORD_IDS]
    selected_codes = {
        row["ICD-10 Code"] for row in csv_rows("DiseaseCode.csv")
        if row["Disease Type"] != "Other diseases(OD)"
    }
    if (
        "Q21.0" not in code_tokens(case["ICD-10 code"])
        or code_tokens(reference["ICD-10 code"]) & selected_codes
        or any(code_tokens(reference[field]) != {"A1"} for field in ("AHA_code", "CHN_code"))
        or case["Patient_ID"] == reference["Patient_ID"]
        or (case["Gender"], case["Lead"]) != (reference["Gender"], reference["Lead"])
    ):
        raise ValueError("Record metadata do not satisfy the Week 2 comparison criteria.")
    records = [load_record(row, roots) for row in rows]
    if records[0].sig_name != records[1].sig_name:
        raise ValueError("The two records have different lead configurations.")
    save_overview(rows, records)
    save_zoom(rows, records)
    for row, record in zip(rows, records):
        print(f"{record.record_name}: {row['Age']}, {record.n_sig} leads, {record.fs:g} Hz, {record.sig_len / record.fs:g} s")


if __name__ == "__main__":
    main()
