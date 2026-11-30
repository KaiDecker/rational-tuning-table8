"""Compute normalized error AUC and paired statistics for cached curves."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.stats import wilcoxon


BENCHMARKS = ("mmlu", "medmcqa", "triviaqa", "xsum", "gsm8k", "truthfulqa")
CASCADES = {cascade for size in range(2, 6) for cascade in combinations(range(5), size)}
PAPER = {
    "mmlu": [.293, .308, .316, -7.74, 1e-6],
    "medmcqa": [.399, .416, .419, -4.72, 5e-6],
    "triviaqa": [.197, .200, .203, -3.26, .0051],
    "xsum": [.422, .431, .442, -5.06, .00042],
    "gsm8k": [.187, .195, .197, -4.21, .00021],
    "truthfulqa": [.449, .442, .452, -.73, .12],
    "average": [.325, .332, .338, -4.29, None],
}


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def score_curves(curves, bounds=None, ties="best"):
    """Inputs are (cost, correctness) points. Integrate over shared test costs."""
    points = {}
    for name, curve in curves.items():
        grouped = defaultdict(list)
        for cost, correctness in curve:
            grouped[float(cost)].append(float(correctness))
        reducer = max if ties == "best" else np.mean
        points[name] = np.array([(cost, reducer(values)) for cost, values in sorted(grouped.items())])
        if not len(points[name]) or not np.isfinite(points[name]).all():
            raise ValueError(f"Invalid points in {name}")
    low, high = bounds or (
        max(rows[0, 0] for rows in points.values()),
        min(rows[-1, 0] for rows in points.values()),
    )
    if high <= low:
        raise ValueError(f"No positive shared cost interval: {low}, {high}")
    auc = {}
    for name, rows in points.items():
        x = rows[:, 0]
        if low < x[0] - 1e-9 or high > x[-1] + 1e-9:
            raise ValueError(f"{name} does not cover integration bounds")
        costs = np.r_[low, x[(low < x) & (x < high)], high]
        normalized = (costs - low) / (high - low)
        auc[name] = float(np.trapezoid(1 - np.interp(costs, x, rows[:, 1]), normalized))
    return {"bounds": [float(low), float(high)], "auc": auc,
            "distinct_costs": {name: len(rows) for name, rows in points.items()}}


def paired(rt, baseline):
    rt, baseline = np.asarray(rt), np.asarray(baseline)
    differences = np.round(baseline - rt, 12)
    result = {
        "pairs": len(rt),
        "rt_mean": float(rt.mean()),
        "baseline_mean": float(baseline.mean()),
        "mean_percent_change": float(np.mean(100 * (rt - baseline) / baseline)),
        "rt_wins": int(np.sum(differences > 0)),
        "ties": int(np.sum(differences == 0)),
    }
    for alternative in ("greater", "two-sided"):
        p = wilcoxon(differences, alternative=alternative, method="auto").pvalue if np.any(differences) else 1.0
        result[f"p_{alternative}"] = float(p)
    return result


def audit(cache):
    raw = cache.read_bytes()
    grouped = defaultdict(dict)
    for record in pickle.loads(raw):
        key = record["benchmark"], tuple(record["cascade"])
        method = record["method"]
        if method in grouped[key]:
            raise ValueError(f"Duplicate cached record: {key}, {method}")
        grouped[key][method] = record

    result = {"sha256": sha256(raw).hexdigest(), "source": str(cache), "benchmarks": {}, "pairs": []}
    methods = ["continuous_optimization", "gridsearch"]
    for benchmark in BENCHMARKS:
        cascades = {cascade for name, cascade in grouped if name == benchmark}
        if cascades != CASCADES:
            raise ValueError(f"Unexpected cascade coverage for {benchmark}")
        stored, linear = [], []
        for cascade in sorted(cascades):
            records = grouped[benchmark, cascade]
            if set(records) != set(methods):
                raise ValueError(f"Unexpected methods in {benchmark} {cascade}: {list(records)}")
            curves = {name: record["data"] for name, record in records.items()}
            recomputed = score_curves(curves)
            cached_aucs = []
            for method in methods:
                record = records[method]
                np.testing.assert_allclose(record["auc_bounds"], recomputed["bounds"], atol=1e-9)
                low, high = recomputed["bounds"]
                cached_auc = 1 - record["performance"] / (high - low)
                np.testing.assert_allclose(cached_auc, record["auc_norm"], atol=1e-12)
                cached_aucs.append(float(cached_auc))
            stored.append(cached_aucs)
            linear.append([recomputed["auc"][method] for method in methods])
            result["pairs"].append({"benchmark": benchmark, "cascade": cascade, "stored_auc": cached_aucs,
                                    "recomputed": recomputed})
        result["benchmarks"][benchmark] = {
            "from_cached_integrals": paired(*np.asarray(stored).T),
            "from_cached_curve_points": paired(*np.asarray(linear).T),
            "max_auc_difference": float(np.max(np.abs(np.asarray(stored) - linear))),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = audit(args.cache)
    print(json.dumps({key: value for key, value in report.items() if key != "pairs"}, indent=2))
    write_json(args.output, report)
