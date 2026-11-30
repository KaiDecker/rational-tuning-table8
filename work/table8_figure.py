"""Plot the paper and seed-2026 estimates for the four designated benchmarks."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = json.loads(args.summary.read_text(encoding="utf-8"))
    benchmarks = ("MMLU", "MedMCQA", "XSum", "GSM8K")
    paper = [results["paper"][name.lower()][3] for name in benchmarks]
    replay = [results["benchmarks"][name.lower()]["rt_vs_bo"]["mean_percent_change"] for name in benchmarks]
    positions = np.arange(len(benchmarks))[::-1]
    colors = ("#313f59", "#a64329")
    figure, axis = plt.subplots(figsize=(8, 3.4))
    figure.subplots_adjust(left=.19, right=.95, top=.75, bottom=.26)
    figure.text(.19, .92, "Rational Tuning vs. Bayesian optimization", fontsize=16, weight="semibold")
    figure.text(.19, .84, "RT advantage at p < 0.01 on 4/4 benchmarks in Table 8 and 0/4 in the replay",
                color="#334155", fontsize=9)
    axis.axvline(0, color="#64748b", linewidth=.9, linestyle="--")
    axis.hlines(positions, paper, replay, color="#bdc5ce", linewidth=1.4)
    axis.scatter(paper, positions, color=colors[0], marker="D", s=36, zorder=3, label="Paper Table 8")
    axis.scatter(replay, positions, color=colors[1], s=43, zorder=3, label="Independent replay, seed 2026")
    for original, reproduced, row in zip(paper, replay, positions):
        axis.annotate(f"{original:+.2f}%", (original, row), xytext=(-8, 0), textcoords="offset points",
                      ha="right", va="center", color=colors[0], fontsize=9)
        axis.annotate(f"{reproduced:+.2f}%", (reproduced, row), xytext=(8, 0), textcoords="offset points",
                      ha="left", va="center", color=colors[1], fontsize=9)
    axis.set(yticks=positions, yticklabels=benchmarks, xlim=(-10, 4.7), ylim=(-.5, 3.5),
             xlabel="Mean per-cascade AUC change (negative favors Rational Tuning)")
    axis.xaxis.set_major_locator(ticker.MultipleLocator(2))
    axis.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=100, decimals=0))
    axis.spines[["left", "right", "top"]].set_visible(False)
    axis.spines["bottom"].set_color("#cbd5e1")
    axis.tick_params(axis="y", length=0, pad=10)
    axis.legend(loc="upper center", bbox_to_anchor=(.5, -.28), ncols=2, frameon=False, fontsize=9)
    figure.savefig(args.output, dpi=220, facecolor="white")


if __name__ == "__main__":
    main()
