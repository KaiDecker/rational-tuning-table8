"""Reproduce the authors' Llama Table 8 cascades from cached predictions."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np


BENCHMARKS = ("mmlu", "gsm8k", "medmcqa", "triviaqa", "truthfulqa", "xsum")


def load_notebook_cells(experiments):
    notebook = json.loads((experiments / "compare_cascade_performance.ipynb").read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"]]


def export_records(records):
    exported = []
    for record in records:
        exported.append({
            "benchmark": record["benchmark"],
            "cascade": record["cascade"],
            "cascade_len": record["cascade_len"],
            "method": record["method"],
            "auc_norm": float(record["auc_norm"]),
            "auc_bounds": [float(value) for value in record["auc_bounds"]],
            "time": float(record["time"]),
            "n_grid": int(record["n_grid"]),
            "n_obs": int(record["n_obs"]),
            "data": [[float(cost), float(correctness)] for cost, correctness in record["data"]],
        })
    return exported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Path to the authors' rational-llm-cascades repository")
    parser.add_argument("niagara", type=Path, help="Path to the authors' Niagara checkout")
    parser.add_argument("output", type=Path, help="JSON output path")
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    args = parser.parse_args()

    repo = args.repo.resolve()
    niagara = args.niagara.resolve()
    output = args.output.resolve()
    experiments = repo / "experiments"
    if not experiments.is_dir():
        parser.error(f"No experiments directory found under {repo}")
    if not (niagara / "niagara").is_dir():
        parser.error(f"No Niagara package found under {niagara}")

    sys.path.insert(0, str(niagara))
    os.chdir(experiments)
    sys.path.insert(0, str(experiments))

    # The authors serialized these caches before renaming hcma to niagara.
    sys.modules["hcma"] = importlib.import_module("niagara")
    for module in ("chain", "probabilistic_modeling", "probabilistic_modeling.marginals"):
        sys.modules[f"hcma.{module}"] = importlib.import_module(f"niagara.{module}")

    cells = load_notebook_cells(experiments)
    all_records = []
    completed_benchmarks = []
    for benchmark in args.benchmarks:
        benchmark_cells = list(cells)
        benchmark_assignment = 'NAME = "mmlu"'
        if benchmark_assignment not in benchmark_cells[0]:
            raise RuntimeError("Could not set the benchmark name in the authors' notebook")
        benchmark_cells[0] = benchmark_cells[0].replace(benchmark_assignment, f'NAME = "{benchmark}"', 1)

        np.random.seed(2026)
        namespace = {"__name__": "__main__"}
        for index in range(5):
            exec(compile(benchmark_cells[index], f"{benchmark}-cell-{index}", "exec"), namespace)

        scoring_cell = benchmark_cells[5].split("    plt.figure()", 1)[0]
        scoring_cell = scoring_cell.replace("import matplotlib.pyplot as plt\n", "")
        exec(compile(scoring_cell, f"{benchmark}-scoring", "exec"), namespace)
        all_records.extend(export_records(namespace["ALL_RECORDS"]))
        completed_benchmarks.append(benchmark)

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({
            "source_commit": "0d9c8610de48960420ec2352855555a8c1e2c52f",
            "niagara_commit": "8f7299a5aa9e4af44feaf780356b24c304011abc",
            "seed": 2026,
            "benchmarks_completed": completed_benchmarks,
            "records": all_records,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Completed {benchmark}: {len(namespace['ALL_RECORDS'])} records", flush=True)


if __name__ == "__main__":
    main()
