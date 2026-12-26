"""Extract Lead II timing features for the two Week 2 WFDB recordings."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import wfdb
from scipy.signal import find_peaks


HERE = Path(__file__).resolve().parent
DATASET = HERE.parents[1] / "ECG-Dataset"
CONTEXT_SECONDS = 18
WINDOW_SECONDS = 15
PEAK_PROMINENCE_MV = 0.75
PEAK_SPACING_SECONDS = 0.30
DELINEATION = "prominence"
RECORDS = (
    ("P00001_E01", 2.424, "VSD-labelled ECG"),
    ("P02383_E02", 2.530, "Normal ECG statement"),
)


@dataclass
class Features:
    record_id: str
    age: str
    label: str
    fs: int
    raw: np.ndarray
    peaks: np.ndarray
    onsets: np.ndarray
    offsets: np.ndarray
    valid: np.ndarray

    @property
    def rr(self):
        return np.diff(self.peaks) / self.fs

    @property
    def qrs_ms(self):
        return (self.offsets[self.valid] - self.onsets[self.valid]) * 1000 / self.fs


def load_record(row, roots):
    for root in roots:
        path = root / row["Filename"]
        if path.with_suffix(".hea").is_file() and path.with_suffix(".dat").is_file():
            return wfdb.rdrecord(str(path))
    raise FileNotFoundError(f"Missing WFDB files for {row['ECG_ID']}. Supply --waveform-root.")


def measure(row, label, record):
    fs = int(record.fs)
    lead = record.sig_name.index("II")
    if record.record_name != row["ECG_ID"] or record.fs != 500 or record.units[lead] != "mV":
        raise ValueError(f"Unexpected header for {row['ECG_ID']}.")
    raw = record.p_signal[: CONTEXT_SECONDS * fs, lead]
    if raw.size != CONTEXT_SECONDS * fs or not np.isfinite(raw).all():
        raise ValueError(f"Lead II lacks {CONTEXT_SECONDS} seconds of finite data for {record.record_name}.")

    cleaned = nk.ecg_clean(raw, sampling_rate=fs, method="neurokit")
    # These two records have consistently upright, visibly separated Lead II R waves.
    peaks, _ = find_peaks(raw, prominence=PEAK_PROMINENCE_MV, distance=round(PEAK_SPACING_SECONDS * fs))
    _, waves = nk.ecg_delineate(cleaned, peaks, sampling_rate=fs, method=DELINEATION, check=False)
    onsets = np.asarray(waves["ECG_R_Onsets"], dtype=float)
    offsets = np.asarray(waves["ECG_R_Offsets"], dtype=float)
    if not (peaks.shape == onsets.shape == offsets.shape):
        raise ValueError(f"Peak and boundary arrays differ in size for {record.record_name}.")

    # Reject boundaries extending into the neighboring R peak's part of the trace.
    midpoints = (peaks[:-1] + peaks[1:]) / 2
    left = np.r_[0, midpoints]
    right = np.r_[midpoints, raw.size]
    end = WINDOW_SECONDS * fs
    in_window = peaks < end
    valid = (
        np.isfinite(onsets) & np.isfinite(offsets) &
        (onsets >= left) & (onsets < peaks) & (peaks < offsets) &
        (offsets < right) & (offsets < end)
    )
    result = Features(
        record.record_name, row["Age"].removesuffix("d"), label, fs, raw,
        peaks[in_window], onsets[in_window], offsets[in_window], valid[in_window],
    )
    if result.rr.size == 0 or np.any(result.rr <= 0) or np.any(result.qrs_ms <= 0):
        raise ValueError(f"Invalid timing results for {record.record_name}.")
    return result


def write_table(results):
    header = [
        "# Week 3 — Lead II feature table",
        "",
        "Measurements use the first 15 seconds of each Week 2 record. "
        "SciPy detects R peaks and NeuroKit2 estimates QRS boundaries with the first 18 seconds available for context.",
        "",
        "| Record | Age (days) | ECG group | Heart rate (bpm) | Mean RR (s) | Median QRS (ms) | QRS range (ms) | RR intervals | Valid QRS / detected peaks |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in results:
        mean_rr = item.rr.mean()
        qrs = item.qrs_ms
        qrs_median = f"{np.median(qrs):.0f}" if qrs.size else "—"
        qrs_range = f"{qrs.min():.0f}–{qrs.max():.0f}" if qrs.size else "—"
        header.append(
            f"| `{item.record_id}` | {item.age} | {item.label} | {60 / mean_rr:.1f} | "
            f"{mean_rr:.3f} | {qrs_median} | {qrs_range} | {item.rr.size} | "
            f"{qrs.size}/{item.peaks.size} |"
        )
    header += [
        "",
        "### How to read the measurements",
        "",
        "- **RR interval** is the elapsed time between consecutive detected R peaks. "
        "The table reports the mean of those intervals when both peaks fall in the measurement window.",
        "- **Heart rate** is 60 divided by mean RR in seconds. "
        "It summarizes the same intervals used for the RR column.",
        "- **QRS duration** is the detected offset minus onset in samples, converted to milliseconds. "
        "The median and range use only beats with two usable boundaries that bracket the R peak. "
        "Peak counts and QRS coverage are reported separately.",
        "",
        "[Measurement settings and interpretation prompt](README.md) · [Waveform check](week03_feature_check.png)",
    ]
    (HERE / "FEATURE_TABLE.md").write_text("\n".join(header) + "\n", encoding="utf-8")


def plot_check(results):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharey=True, layout="constrained")
    fig.suptitle("Lead II feature extraction check", fontsize=16, fontweight="bold")
    for index, (item, (_, beat_time, _)) in enumerate(zip(results, RECORDS)):
        color = ("#214e70", "#087266")[index]
        for column, (start, stop) in enumerate(((0, 5), (beat_time - 0.18, beat_time + 0.30))):
            ax = axes[index, column]
            first, last = round(start * item.fs), round(stop * item.fs)
            time = np.arange(first, last) / item.fs
            ax.plot(time, item.raw[first:last], color=color, linewidth=1.25)
            inside = (item.peaks >= first) & (item.peaks < last)
            peaks = item.peaks[inside]
            ax.scatter(peaks / item.fs, item.raw[peaks], color="#9c3b2f", s=18, zorder=4)
            for onset, offset in zip(item.onsets[inside & item.valid], item.offsets[inside & item.valid]):
                ax.axvspan(onset / item.fs, offset / item.fs, color="#d0a24b", alpha=0.28, linewidth=0)
            ax.set_xlim(start, stop)
            ax.set_title(f"{item.record_id} · {'Week 2 excerpt' if column == 0 else 'Week 2 beat zoom'}", loc="left")
            ax.grid(color="#e2e8ef", linewidth=0.65)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        axes[index, 0].set_ylabel("Amplitude (mV)")

    # Beat zooms use their original time axes because their R peaks occur at different times.
    axes[1, 0].set_xlabel("Time from recording start (s)")
    axes[1, 1].set_xlabel("Time from recording start (s)")
    fig.supxlabel("Dots mark detected R peaks. Shading marks accepted QRS boundaries.")
    fig.savefig(HERE / "week03_feature_check.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waveform-root", type=Path, help="Additional local Child_ecg directory.")
    args = parser.parse_args()
    roots = [DATASET / "Child_ecg"]
    if args.waveform_root:
        roots.append(args.waveform_root)

    with (DATASET / "AttributesDictionary.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = {row["ECG_ID"]: row for row in csv.DictReader(handle)}
    results = []
    for record_id, _, label in RECORDS:
        row = rows[record_id]
        results.append(measure(row, label, load_record(row, roots)))
    write_table(results)
    plot_check(results)


if __name__ == "__main__":
    main()
