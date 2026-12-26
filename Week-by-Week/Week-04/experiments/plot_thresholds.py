"""Draw selected validation trade-offs from the saved comparison."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

folder = Path(__file__).resolve().parent
results = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
fig.subplots_adjust(left=0.08, right=0.97, bottom=0.23, top=0.80, wspace=0.11)
fig.suptitle("VSD classification on 2,169 validation ECGs", fontsize=16, weight="bold", y=0.97)
for (name, run), color in zip(results.items(), ["#173f65", "#a74820", "#008278", "#7b54a6"]):
    label = f"Weight {run['weight']:.2f}"
    if name == "baseline":
        label += " (baseline)"
    for ax, measure in zip(axes, ("precision", "sensitivity")):
        grid = run["grid"]
        ax.plot([float(t) for t in grid], [row[measure] for row in grid.values()],
                color=color, marker=".", lw=2, label=label)
        ax.scatter(0.5, run["fixed"][measure], s=50, color=color, edgecolor="white", zorder=3)

for ax, title in zip(axes, ("Precision", "Sensitivity")):
    ax.set_title(title, loc="left", fontsize=13, weight="bold")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Score threshold")
    ax.set_xticks([0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95])
    ax.axvline(0.5, linestyle="--", linewidth=1, color="#778899", zorder=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color="#e0e5ea")
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
fig.savefig(folder / "thresholds.png", dpi=145)
plt.close(fig)
