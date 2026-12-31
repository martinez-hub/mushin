# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Draw the paper's figures from the files in results/ (needs matplotlib).

python figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("pdf")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parent.parent
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "pdf.fonttype": 42,  # TrueType, which arXiv takes; the default is Type 3
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "legend.frameon": False,
        # No date in the file, so drawing the same data gives the same bytes.
        "savefig.bbox": "tight",
    }
)
STYLES = [(BLUE, "o", "-"), (ORANGE, "s", "--"), (AQUA, "^", ":")]


def load(name: str) -> dict:
    return json.loads((PAPER / "results" / f"{name}.json").read_text(encoding="utf-8"))


def save(figure, name: str) -> None:
    (PAPER / "figures").mkdir(exist_ok=True)
    path = PAPER / "figures" / f"{name}.pdf"
    figure.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    print(f"wrote {path}")


def digits() -> None:
    data = load("digits")
    accuracy = np.array(data["accuracy"])
    x = data["n_train"]
    figure, axes = plt.subplots(figsize=(3.4, 2.2))
    for name, scores, (color, marker, line) in zip(
        data["method"], accuracy, STYLES, strict=True
    ):
        mean = scores.mean(1)
        n = scores.shape[1]
        half = stats.t.ppf(0.975, n - 1) * scores.std(1, ddof=1) / np.sqrt(n)
        axes.fill_between(x, mean - half, mean + half, color=color, alpha=0.15, lw=0)
        axes.plot(x, mean, color=color, marker=marker, linestyle=line, label=name)
    axes.set_xscale("log")
    axes.set_xticks(x, [str(v) for v in x])
    axes.minorticks_off()
    axes.set_xlabel("training images")
    axes.set_ylabel("test accuracy")
    axes.legend(loc="lower right")
    save(figure, "digits")


def calibration() -> None:
    data = load("calibration")
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.3))
    families = data["families"]
    x = [r["methods"] for r in families]
    for key, label, (color, marker, line) in zip(
        ("none", "holm"), ("no correction", "Holm (default)"), STYLES, strict=False
    ):
        y = [100 * r[key]["rate"] for r in families]
        left.plot(x, y, color=color, marker=marker, linestyle=line, label=label)
    left.axhline(5, color=MUTED, lw=1, linestyle=(0, (6, 4)), zorder=0)
    left.annotate("5%", (6.25, 5), (0, 3), textcoords="offset points", color=MUTED)
    left.set_xticks(x)
    left.set_xlim(1.8, 6.6)
    left.set_ylim(0)
    left.set_xlabel("methods compared (10 seeds)")
    left.set_ylabel("sweeps with a false positive (%)")
    left.legend(loc="upper left")
    left.set_title("(a) identical methods", loc="left", fontsize=8)

    power = [r for r in data["power"] if r["difference_in_sd"] == 2]
    x = [r["seeds"] for r in power]
    for key, label, (color, marker, line) in zip(
        ("wilcoxon", "welch"),
        ("Wilcoxon (default)", "Welch"),
        STYLES[1:],
        strict=True,
    ):
        y = [100 * r[key]["rate"] for r in power]
        right.plot(x, y, color=color, marker=marker, linestyle=line, label=label)
    right.set_ylim(0, 103)
    right.set_xticks([3, 5, 6, 8, 10, 15, 20])
    right.set_xlabel("seeds per method")
    right.set_ylabel("differences found (%)")
    right.legend(loc="lower right")
    right.set_title("(b) means two standard deviations apart", loc="left", fontsize=8)
    figure.tight_layout(w_pad=2)
    save(figure, "calibration")


if __name__ == "__main__":
    digits()
    calibration()
