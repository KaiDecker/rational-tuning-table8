"""Report every prespecified training draw from saved Table 8 checkpoints."""

import argparse
from pathlib import Path
import sys

from table8_alignment_audit import exact_signed_rank
from table8_report import summarize
from table8_robustness import BENCHMARKS, SEEDS


def report(work):
    table = [
        "| Training seed | Benchmark | n | Completed runs | Shared pairs | Shared RT / BO AUC | Shared %Δ | Shared p | Fixed pairs | Fixed %Δ | Fixed p |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    details = []
    tests = []
    for seed in (2026, *SEEDS):
        if seed == 2026:
            folder, logs = work / "table8", work
        else:
            folder = work / "table8-robustness" / f"seed-{seed}"
            logs = folder / "logs"
        ready = [benchmark for benchmark in BENCHMARKS
                 if any((folder / benchmark / name).exists()
                        for name in ("arrays.npz", "test_model_aggregates.json"))]
        summary = summarize(folder, ready, logs) if ready else {"benchmarks": {}, "pairs": []}
        for benchmark in BENCHMARKS:
            row = summary["benchmarks"].get(benchmark)
            subset = [entry for entry in summary["pairs"] if entry["benchmark"] == benchmark]
            completed = sum("bo_seconds" in entry for entry in subset)
            count = f"{row['n_train']}" if row else "—"
            shared = row["rt_vs_bo"] if row else None
            fixed = row["fixed_endpoints_rt_vs_bo"] if row else None
            data = []
            for key, comparison in (("rt_vs_bo", shared), ("fixed_endpoints", fixed)):
                points = [entry[key]["auc"] for entry in subset if key in entry]
                if comparison:
                    p = exact_signed_rank([item["rt"] for item in points], [item["bo"] for item in points])
                    cells = [f"{comparison['pairs']}", f"{comparison['mean_percent_change']:+.2f}%", f"{p:.4g}"]
                    if key == "rt_vs_bo":
                        cells.insert(1, f"{comparison['rt_mean']:.5f} / {comparison['baseline_mean']:.5f}")
                else:
                    p = None
                    cells = ["0", "—", "—"] if key == "fixed_endpoints" else ["0", "—", "—", "—"]
                data.extend(cells)
                if p is not None and completed == 26:
                    tests.append((seed, benchmark, key, p, comparison["mean_percent_change"]))
            table.append("| " + " | ".join([str(seed), benchmark, count, str(completed), *data]) + " |")
            for entry in subset:
                if "rt_vs_bo_error" in entry or entry.get("bo_gp_fallback"):
                    details.append(f"- Seed {seed}, {benchmark}, {' → '.join(map(str, entry['cascade']))}: "
                                   + "; ".join(message for message in [
                                       entry.get("rt_vs_bo_error"),
                                       "HEBO internal GP fallback" if entry.get("bo_gp_fallback") else None,
                                   ] if message))
    print("# Training-draw sensitivity on the four designated benchmarks\n")
    print("The seed-2026 rows are the official-scale reference. All four seeds use the same RT and BO random streams.")
    print("Cascade indices 0–4 refer to Llama 1B, 3B, 8B, 70B and 405B in order. Negative %Δ favors RT. "
          "P-values are exact one-sided signed-rank tests, paired by cascade. A partial row describes only its completed cascades.\n")
    print("\n".join(table))
    print("\n## Outcomes counted from complete benchmark runs\n")
    for key, title in (("rt_vs_bo", "Shared RT–BO cost range"), ("fixed_endpoints", "Fixed endpoints")):
        cases = [(seed, benchmark, p, effect) for seed, benchmark, metric, p, effect in tests if metric == key and seed != 2026]
        if cases:
            effects = [x[3] for x in cases]
            print(f"- {title}. Significant RT advantages at p < 0.05 in "
                  f"{sum(x[2] < .05 for x in cases)}/{len(cases)} seed–benchmark runs, and at p < 0.01 in "
                  f"{sum(x[2] < .01 for x in cases)}/{len(cases)}. Effect range {min(effects):+.2f}% to {max(effects):+.2f}%.")
    if details:
        print("\n## Missing cost overlap and HEBO fallbacks\n")
        print("\n".join(details))
    print("\n[Prespecified analysis and budget](table8_robustness_plan.md) · [Full report](table8_results.md)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    report(args.work)
