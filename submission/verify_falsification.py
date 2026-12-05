"""Recompute the Table 8 contest evidence from published test-curve checkpoints."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work"))

from table8_alignment_audit import KEY_BENCHMARKS, exact_signed_rank
from table8_metrics import BENCHMARKS, CASCADES, PAPER
from table8_report import summarize


def verify(work, alpha):
    evidence = {"paper_table_8": PAPER, "alpha": alpha, "seeds": {}}
    for seed in range(2026, 2030):
        core = seed == 2026
        folder = work / "table8" if core else work / "table8-robustness" / f"seed-{seed}"
        benchmarks = BENCHMARKS if core else KEY_BENCHMARKS
        runs = summarize(folder, benchmarks, work if core else folder / "logs")
        for benchmark, stats in runs["benchmarks"].items():
            rows = [row for row in runs["pairs"] if row["benchmark"] == benchmark]
            if (len(rows) != len(CASCADES) or {tuple(row["cascade"]) for row in rows} != CASCADES
                or any(stats["missing"].values()) or not 20 <= stats["n_train"] <= 30):
                raise ValueError(f"Unexpected checkpoint coverage or training size for {seed} {benchmark}")
            for key, stats_key in (("rt_vs_bo", "rt_vs_bo"), ("fixed_endpoints", "fixed_endpoints_rt_vs_bo")):
                aucs = [row[key]["auc"] for row in rows if key in row]
                if not aucs or (key == "fixed_endpoints" and len(aucs) != len(rows)):
                    raise ValueError(f"Missing scoring inputs for {seed} {benchmark} {key}")
                stats[stats_key]["p_exact_one_sided"] = exact_signed_rank(
                    [auc["rt"] for auc in aucs], [auc["bo"] for auc in aucs]
                )
        evidence["seeds"][seed] = runs

    core = evidence["seeds"][2026]
    tests = {name: core["benchmarks"][name]["rt_vs_bo"] for name in KEY_BENCHMARKS}
    non_significant = [name for name, stats in tests.items() if stats["p_exact_one_sided"] >= alpha]
    evidence["criterion"] = {
        "rule_evaluated": "The designated-benchmark RT advantage is nonsignificant in a majority of tests.",
        "scope": "seed 2026, shared RT–BO cost interval, one-sided exact Wilcoxon",
        "nonsignificant_benchmarks": non_significant,
        "met_under_reconstructed_protocol": len(non_significant) > len(tests) / 2,
    }
    evidence["comparisons"] = sum(len(run["pairs"]) for run in evidence["seeds"].values())
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work", help="Directory with archived experiment outputs")
    parser.add_argument("--alpha", type=float, default=0.05, help="One-sided significance threshold")
    parser.add_argument("--json", type=Path, help="Write all recomputed benchmark and cascade results")
    args = parser.parse_args()
    if not 0 < args.alpha < 1:
        parser.error("--alpha must lie strictly between zero and one")
    result = verify(args.work, args.alpha)
    print(f"Recomputed {result['comparisons']} comparisons. Significance threshold: {args.alpha:g}.")
    for seed, run in result["seeds"].items():
        for benchmark, stats in run["benchmarks"].items():
            shared = stats["rt_vs_bo"]
            fixed = stats["fixed_endpoints_rt_vs_bo"]
            print(
                f"{seed} {benchmark:10} n={stats['n_train']}  "
                f"shared {shared['pairs']:2d} {shared['rt_mean']:.5f}/{shared['baseline_mean']:.5f} "
                f"{shared['mean_percent_change']:+.2f}% p={shared['p_exact_one_sided']:.6g}  "
                f"fixed {fixed['pairs']:2d} {fixed['mean_percent_change']:+.2f}% p={fixed['p_exact_one_sided']:.6g}"
            )
    for label, key in (("Shared", "rt_vs_bo"), ("Fixed", "fixed_endpoints_rt_vs_bo")):
        rows = [stats[key] for stats in result["seeds"][2026]["benchmarks"].values()]
        rt, bo, effect = (np.mean([row[metric] for row in rows])
                          for metric in ("rt_mean", "baseline_mean", "mean_percent_change"))
        print(f"{label} seed 2026: {sum(row['pairs'] for row in rows)} pairs, {rt:.5f}/{bo:.5f}, {effect:+.2f}%")
    print(json.dumps(result["criterion"], ensure_ascii=True))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
