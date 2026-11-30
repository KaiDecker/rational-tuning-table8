"""Refit RT and grid search on a single balanced subset of the pinned predictions."""

import argparse
from functools import partial
from importlib import import_module
from itertools import islice, product
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from run_table8 import load_notebook_cells
from table8_metrics import BENCHMARKS, CASCADES, write_json


SEED = 2026
START = (0, 1e-10, 1e-8, 1e-6)
MAX_STEPS = 24
COST_TOLERANCE = 1.25


def balanced_subset(results, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = set()
    for values in results["model_correctness"].values():
        correct = np.array([sum(row.values()) >= 20 if isinstance(row, dict) else row for row in values], dtype=bool)
        for outcome in (True, False):
            rows.update(rng.choice(np.flatnonzero(correct == outcome), size=3, replace=False).tolist())
    indices = sorted(rows)
    if not 20 <= len(indices) <= 30:
        raise ValueError(f"Unexpected balanced sample size: {len(indices)}")
    for key in ("model_correctness", "raw_confidences", "model_tokens"):
        results[key] = {model: [values[i] for i in indices] for model, values in results[key].items()}
    return indices


def route(confidence, thresholds):
    passes = confidence[:, :-1] > thresholds[..., None, :]
    return np.where(passes.any(axis=-1), passes.argmax(axis=-1), passes.shape[-1])


def curve(confidence, correctness, costs, thresholds):
    chosen = route(confidence, np.asarray(thresholds))
    correctness = correctness[np.arange(len(confidence)), chosen].mean(axis=-1)
    cost = costs[chosen].mean(axis=-1)
    return np.column_stack((cost, correctness)).tolist()


def grid_thresholds(confidence, costs, paretoset):
    quantiles = np.arange(.01, .99, .025)
    grids = []
    for col in confidence[:, :-1].T:
        grid = np.quantile(col, quantiles)
        # Equal training accept masks have equal objectives. Keep their first grid point.
        _, first = np.unique(col > grid[:, None], return_index=True, axis=0)
        grids.append(grid[np.sort(first)])
    candidates = product(*grids)
    fronts = []
    while batch := list(islice(candidates, 8192)):
        thresholds = np.asarray(batch)
        points = np.asarray(curve(confidence, confidence, costs, thresholds))
        efficient = paretoset(points, sense=["min", "max"])
        fronts.extend(zip(points[efficient], thresholds[efficient]))
    points, thresholds = map(np.asarray, zip(*fronts))
    return thresholds[paretoset(points, sense=["min", "max"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("niagara", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("--sample-seed", type=int, default=SEED)
    args = parser.parse_args()
    output = args.out.resolve() / args.benchmark
    output.mkdir(parents=True, exist_ok=True)
    metadata = output / "setup.json"
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8"))["seed"] != args.sample_seed:
        parser.error(f"{output} already contains a different training draw")
    if metadata.exists() and (output / "arrays.npz").exists():
        setup = json.loads(metadata.read_text(encoding="utf-8"))
        if all((output / f"rt-{name}.json").exists() for name in setup["cascades"]):
            return
    experiments = args.repo.resolve() / "experiments"
    sys.path[:0] = [str(args.niagara.resolve()), str(experiments)]
    os.chdir(experiments)
    sys.modules["hcma"] = import_module("niagara")
    for module in ("chain", "probabilistic_modeling", "probabilistic_modeling.marginals"):
        sys.modules[f"hcma.{module}"] = import_module(f"niagara.{module}")
    operations = import_module("optimize_cascade")

    cells = load_notebook_cells(experiments)
    cascade_order = {}
    namespace = {"__name__": "__main__", "balanced_subset": partial(balanced_subset, seed=args.sample_seed)}
    setup = cells[0].replace('NAME = "mmlu"', f'NAME = "{args.benchmark}"', 1)
    setup = setup.replace("# Get the train and test data", "selected_train_rows = balanced_subset(results_train)", 1)
    np.random.seed(SEED)
    for i, source in [(0, setup), (2, cells[2]), (4, cells[4])]:
        exec(compile(source, f"author-cell-{i}", "exec"), namespace)
    from paretoset import paretoset

    train = np.asarray(namespace["calibrated_conf_train"]).T
    test = np.asarray(namespace["calibrated_conf_test"]).T
    correct = np.asarray(namespace["corr_test"], dtype=bool).T
    train_cost = namespace["expected_uncumulated_costs_train"]
    test_cost = namespace["expected_uncumulated_costs_test"]
    cascades = namespace["ALL_MODEL_INDICES"]
    if {tuple(cascade) for cascade in cascades} != CASCADES:
        raise ValueError("The author notebook did not supply all 26 cascades")
    indices = namespace["selected_train_rows"]
    for cascade in cascades:
        cascade_order["-".join(map(str, cascade))] = cascade
    write_json(metadata, {"benchmark": args.benchmark, "seed": args.sample_seed, "train_rows": indices,
                                       "rt_seed": SEED,
                                       "test_rows": len(test), "cascades": cascade_order})
    np.savez(output / "arrays.npz", train=train, test=test, correct=correct,
             train_cost=train_cost, test_cost=test_cost)
    print(f"{args.benchmark} {len(train)} training, {len(test)} test", flush=True)
    pending = [(name, cascade) for name, cascade in cascade_order.items() if not (output / f"rt-{name}.json").exists()]
    if not pending:
        return
    began = perf_counter()
    model = operations.train_probability_model(full_data=train)
    print(f"Probability fit {perf_counter() - began:.2f} seconds", flush=True)
    for name, cascade in pending:
        began = perf_counter()
        profile = operations.profile_cascade_adaptively(
            cascade, train_cost, model, start_sensitivities=list(START), cost_threshold_multiplier=COST_TOLERANCE,
            stop_val=1000, max_iterations=MAX_STEPS, sensitivity_increase_factor=2,
        )
        rt = namespace["fill_parameter_gaps_adaptively"](profile["optimal_thresholds"], cascade, train.T)
        grid = grid_thresholds(train[:, cascade], np.cumsum(train_cost[cascade]), paretoset)
        cost = np.cumsum(test_cost[cascade])
        curves = {key: curve(test[:, cascade], correct[:, cascade], cost, thresholds)
                  for key, thresholds in (("rt", rt), ("grid", grid))}
        reference = operations.score_cascade(
            rt[0], cascade, test_cost, {"calib_conf": test, "corr": correct},
        )
        np.testing.assert_allclose(curves["rt"][0],
                                   [reference["expected_cost_test"], reference["expected_correctness_test"]])
        write_json(output / f"rt-{name}.json", {"cascade": cascade, "curves": curves,
                                               "seconds": perf_counter() - began,
                                               "rt_sensitivities": profile["cost_sensitivity"]})
        print(f"{args.benchmark} {name} RT/GS {perf_counter() - began:.2f}s", flush=True)


if __name__ == "__main__":
    main()
