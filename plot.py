"""Rebuild the README figure using only archived run records."""

from pathlib import Path
import csv
import json
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
INK, BLUE, ORANGE, GRAY = "#172B3C", "#116D79", "#B4501B", "#637488"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.edgecolor": "#C8D4DC",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
    }
)


def table(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def layout(title, subtitle, left, right):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.65))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.675, bottom=0.16, wspace=0.27)
    fig.text(0.035, 0.885, title, fontsize=18, weight="bold")
    fig.text(0.035, 0.813, subtitle, fontsize=10.5, color=GRAY)
    for ax, text in [(a, left), (b, right)]:
        ax.grid(axis="y", color="#E4EAEE")
        ax.set_title(text, loc="left", pad=11, fontsize=11.5, weight="bold")
        ax.tick_params(pad=6)
    return fig, a, b


fig, a, b = layout(
    "What happens when release probabilities change?",
    "Digits   /   5 seeds on one split   /   16 stochastic evaluations per seed and test condition",
    "A    Trained with probabilities 0.8, 0.1, 0.1",
    "B    Trained with equal probabilities",
)


def records(name):
    return json.loads((DATA / f"{name}_results.json").read_text())


for ax, rows in [
    (a, records("final") + records("final_budget")),
    (b, records("balanced")),
]:
    for m, label, color, marker in [
        ("nano", "Learn positions", BLUE, "o"),
        ("budget", "Reallocate mass", ORANGE, "s"),
        ("independent", "Independent sites", GRAY, "^"),
    ]:
        group = [r["release_scan"] for r in rows if r["method"] == m]
        levels = [r["rho"] for r in group[0]]
        values = [mean(g[i]["acc"] for g in group) for i in range(len(levels))]
        ax.plot(levels, values, marker=marker, color=color, lw=2, label=label)
    ax.set(
        xlabel="First-site probability at test",
        xticks=levels,
        ylim=(10, 104),
        yticks=[20, 40, 60, 80, 100],
    )
a.set_ylabel("Accuracy (%)")

for ax in (a, b):
    ax.legend(frameon=False, fontsize=9, loc="best", handlelength=2)
fig.savefig(ROOT / "overview.png", dpi=155, metadata={"Software": "Matplotlib"})
