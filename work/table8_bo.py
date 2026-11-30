"""Replay the paper's HEBO baseline on the same calibrated low-sample arrays."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from hebo.design_space.design_space import DesignSpace
from hebo.optimizers.hebo import HEBO
import numpy as np
import torch

from run_table8 import load_notebook_cells
from table8_metrics import BENCHMARKS, write_json
from table8_replay import COST_TOLERANCE, MAX_STEPS, SEED, START, curve, route


LOSS_TOLERANCE = 1e-5
ITERATION_LIMIT = 64


def optimize(confidence, costs, sensitivity, space):
    optimizer = HEBO(space, model_name="gp", rand_sample=4)
    best_loss = float("inf")
    rows = np.arange(len(confidence))
    for iteration in range(1, ITERATION_LIMIT + 1):
        candidates = optimizer.suggest(n_suggestions=4)
        thresholds = candidates.to_numpy()
        chosen = route(confidence, thresholds)
        expected_error = 1 - confidence[rows, chosen].mean(axis=1)
        expected_cost = costs[chosen].mean(axis=1)
        losses = expected_error + sensitivity * expected_cost
        optimizer.observe(candidates, losses[:, None])
        index = int(losses.argmin())
        improvement = best_loss - losses[index]
        if improvement > 0:
            best_loss = float(losses[index])
            best_threshold = thresholds[index]
            best_cost = float(expected_cost[index])
        if iteration >= 3 and improvement < LOSS_TOLERANCE:
            break
    return best_threshold, best_cost, iteration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("--cascade", action="append", help="Run only these cascade IDs")
    parser.add_argument("--shard", type=int, choices=(0, 1), help="Run even or odd positions from the author list")
    args = parser.parse_args()
    namespace = {}
    source = load_notebook_cells(args.repo / "experiments")[4]
    exec(compile(source, "author-gap-interpolation", "exec"), namespace)
    interpolate = namespace["fill_parameter_gaps_adaptively"]
    output = args.out / args.benchmark
    setup = json.loads((output / "setup.json").read_text(encoding="utf-8"))
    with np.load(output / "arrays.npz", allow_pickle=False) as arrays:
        train, test, correct = (arrays[name] for name in ("train", "test", "correct"))
        train_cost, test_cost = arrays["train_cost"], arrays["test_cost"]
    torch.set_num_threads(1)
    for i, (name, cascade) in enumerate(setup["cascades"].items()):
        if args.shard is not None and i % 2 != args.shard:
            continue
        destination = output / f"bo-{name}.json"
        if destination.exists() or (args.cascade and name not in args.cascade):
            continue
        began = perf_counter()
        seed = SEED + i
        np.random.seed(seed)
        torch.manual_seed(seed)
        confidence = train[:, cascade]
        costs = np.cumsum(train_cost[cascade])
        space = DesignSpace().parse([
            {"name": f"t{index}", "type": "num", "lb": 0., "ub": 1.}
            for index in range(len(cascade) - 1)
        ])
        sensitivities = list(START)
        profiles = []
        for sensitivity in sensitivities:
            threshold, cost, iterations = optimize(confidence, costs, sensitivity, space)
            profiles.append({"threshold": threshold.tolist(), "cost": cost, "iterations": iterations})
            if (len(profiles) == len(sensitivities)
                    and len(sensitivities) < len(START) + MAX_STEPS
                    and sensitivity < 1000
                    and cost > COST_TOLERANCE * costs[0]):
                sensitivities.append(2 * sensitivity)
        thresholds = interpolate([row["threshold"] for row in profiles], cascade, train.T)
        test_curve = curve(test[:, cascade], correct[:, cascade], np.cumsum(test_cost[cascade]), thresholds)
        seconds = perf_counter() - began
        write_json(destination, {"cascade": cascade, "curve": test_curve, "seed": seed, "seconds": seconds,
                                 "sensitivities": sensitivities, "profiles": profiles, "hebo": version("hebo")})
        print(f"{args.benchmark} {name} HEBO {seconds:.2f}s, {len(profiles)} weights", flush=True)


if __name__ == "__main__":
    main()
