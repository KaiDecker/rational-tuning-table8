"""Aggregate completed Table 8 replay checkpoints and display coverage and effects."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from table8_metrics import BENCHMARKS, PAPER, paired, score_curves, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summary(rows, metric, baseline):
    values = [row[metric]["auc"] for row in rows if metric in row]
    if not values:
        return None
    return paired([value["rt"] for value in values], [value[baseline] for value in values])


def find_gp_fallbacks(log_directory):
    fallbacks = set()
    for path in log_directory.glob("table8-*-bo*.log"):
        fallback = False
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if "give up fitting GP" in line or "output random predictions" in line:
                fallback = True
            completed = re.match(r"^(\w+) ([\d-]+) HEBO ", line)
            if completed:
                if fallback:
                    fallbacks.add(completed.groups())
                fallback = False
    return fallbacks


def summarize(folder, benchmarks=BENCHMARKS, log_directory=None):
    result = {"paper": PAPER, "benchmarks": {}, "pairs": []}
    fallbacks = find_gp_fallbacks(log_directory or folder.parent)
    for benchmark in benchmarks:
        location = folder / benchmark
        setup = read_json(location / "setup.json")
        endpoints_file = location / "test_model_aggregates.json"
        if endpoints_file.exists():
            aggregates = read_json(endpoints_file)
            test_costs = np.asarray(aggregates["mean_cost"])
            test_accuracy = np.asarray(aggregates["mean_correctness"])
        else:
            with np.load(location / "arrays.npz", allow_pickle=False) as arrays:
                test_costs = arrays["test_cost"]
                test_accuracy = arrays["correct"].mean(axis=0)
        rows = []
        missing = {"rt": [], "bo": []}
        for name, cascade in setup["cascades"].items():
            paths = {method: location / f"{method}-{name}.json" for method in missing}
            for method, path in paths.items():
                if not path.exists():
                    missing[method].append(name)
            if not paths["rt"].exists():
                continue
            rt_file = read_json(paths["rt"])
            if rt_file["cascade"] != cascade:
                raise ValueError(f"Wrong cascade in {benchmark} {name}")
            curves = dict(rt_file["curves"])
            row = {"benchmark": benchmark, "cascade": cascade, "rt_gs_seconds": rt_file["seconds"]}
            comparisons = [("rt_vs_grid", ("rt", "grid"), "best")]
            if paths["bo"].exists():
                bo_file = read_json(paths["bo"])
                if bo_file["cascade"] != cascade:
                    raise ValueError(f"Wrong BO cascade in {benchmark} {name}")
                curves["bo"] = bo_file["curve"]
                row.update(bo_seconds=bo_file["seconds"], bo_weights=len(bo_file["profiles"]),
                           bo_iterations=sum(profile["iterations"] for profile in bo_file["profiles"]),
                           bo_gp_fallback=(benchmark, name) in fallbacks)
                comparisons.extend([
                    ("rt_vs_bo", ("rt", "bo"), "best"),
                    ("rt_vs_bo_mean_duplicate", ("rt", "bo"), "mean"),
                    ("all_three", ("rt", "grid", "bo"), "best"),
                ])
                # These two predefined policies are available to every method.
                endpoints = [(test_costs[cascade[0]], test_accuracy[cascade[0]]),
                             (sum(test_costs[cascade]), test_accuracy[cascade[-1]])]
                row["fixed_endpoints"] = score_curves(
                    {method: points + endpoints for method, points in curves.items()},
                    bounds=[point[0] for point in endpoints],
                )
            for key, methods, ties in comparisons:
                try:
                    row[key] = score_curves({method: curves[method] for method in methods}, ties=ties)
                except ValueError as error:
                    row[f"{key}_error"] = str(error)
            rows.append(row)
        result["benchmarks"][benchmark] = {
            "n_train": len(setup["train_rows"]), "n_test": setup["test_rows"],
            "missing": missing,
            "rt_vs_bo": summary(rows, "rt_vs_bo", "bo"),
            "rt_vs_bo_mean_duplicate": summary(rows, "rt_vs_bo_mean_duplicate", "bo"),
            "rt_vs_grid": summary(rows, "rt_vs_grid", "grid"),
            "all_three_rt_vs_bo": summary(rows, "all_three", "bo"),
            "all_three_rt_vs_grid": summary(rows, "all_three", "grid"),
            "fixed_endpoints_rt_vs_bo": summary(rows, "fixed_endpoints", "bo"),
            "fixed_endpoints_rt_vs_grid": summary(rows, "fixed_endpoints", "grid"),
        }
        if any(row.get("bo_gp_fallback") for row in rows):
            without_fallback = [row for row in rows if not row.get("bo_gp_fallback")]
            result["benchmarks"][benchmark]["rt_vs_bo_without_gp_fallback"] = summary(
                without_fallback, "rt_vs_bo", "bo",
            )
        result["pairs"].extend(rows)
    entries = list(result["benchmarks"].values())
    if all(entry["rt_vs_bo"] for entry in entries):
        result["benchmark_average_rt_vs_bo"] = {
            field: float(np.mean([entry["rt_vs_bo"][field] for entry in entries]))
            for field in ("rt_mean", "baseline_mean", "mean_percent_change")
        }
        common = [row["rt_vs_bo"]["auc"] for row in result["pairs"] if "rt_vs_bo" in row]
        result["pooled_rt_vs_bo"] = {
            "pairs": len(common),
            "rt_mean": float(np.mean([item["rt"] for item in common])),
            "bo_mean": float(np.mean([item["bo"] for item in common])),
            "mean_percent_change": float(np.mean([100 * (item["rt"] - item["bo"]) / item["bo"] for item in common])),
        }
    for comparison in ("rt_vs_bo", "rt_vs_grid", "all_three_rt_vs_bo", "rt_vs_bo_mean_duplicate",
                       "fixed_endpoints_rt_vs_bo", "fixed_endpoints_rt_vs_grid"):
        if all(entry[comparison] and entry[comparison]["pairs"] == 26 for entry in entries):
            result[f"average_{comparison}"] = {
                field: float(np.mean([entry[comparison][field] for entry in entries]))
                for field in ("rt_mean", "baseline_mean", "mean_percent_change")
            }
    for size in range(2, 6):
        rows = [row for row in result["pairs"] if len(row["cascade"]) == size]
        result.setdefault("by_length", {})[size] = {
            "rt_vs_bo": summary(rows, "rt_vs_bo", "bo"),
            "fixed_endpoints_rt_vs_bo": summary(rows, "fixed_endpoints", "bo"),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    parser.add_argument("--logs", type=Path)
    args = parser.parse_args()
    report = summarize(args.folder, args.benchmarks, args.logs)
    write_json(args.output, report)
    for benchmark, entry in report["benchmarks"].items():
        print(benchmark, entry["n_train"], entry["n_test"], entry["rt_vs_bo"],
              "missing RT/BO", len(entry["missing"]["rt"]), len(entry["missing"]["bo"]))
