"""Describe the spread and conditional uncertainty of the paired AUC effects."""

import argparse
import json
from pathlib import Path

import numpy as np

from table8_metrics import write_json


def intervals(rows):
    result = {}
    for metric in ("rt_vs_bo", "fixed_endpoints"):
        points = [row[metric]["auc"] for row in rows if metric in row]
        if not points:
            continue
        rt = np.array([row["rt"] for row in points])
        bo = np.array([row["bo"] for row in points])
        diffs = rt - bo
        pct = 100 * diffs / bo
        draws = np.random.default_rng(8147).integers(0, len(points), size=(20000, len(points)))
        result[metric] = {
            "n": len(points),
            "mean_auc_difference": float(diffs.mean()),
            "mean_auc_difference_ci95": np.quantile(diffs[draws].mean(axis=1), [.025, .975]).tolist(),
            "mean_percent_change": float(pct.mean()),
            "mean_percent_change_ci95": np.quantile(pct[draws].mean(axis=1), [.025, .975]).tolist(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = {"method": "paired percentile bootstrap over cascades",
              "interpretation": "Descriptive conditional intervals; cascades share models and test rows.",
              "replicates": 20000, "seed": 8147, "by_training_seed": {}}
    for seed in (2026, 2027, 2028, 2029):
        source = (args.work / "table8_replay_summary.json" if seed == 2026 else
                  args.work / "table8-robustness" / f"seed-{seed}" / "summary.json")
        report = json.loads(source.read_text(encoding="utf-8"))
        result["by_training_seed"][seed] = {
            benchmark: intervals([row for row in report["pairs"] if row["benchmark"] == benchmark])
            for benchmark in report["benchmarks"]
        }
    write_json(args.output, result)


if __name__ == "__main__":
    main()
