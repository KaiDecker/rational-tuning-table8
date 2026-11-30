"""Local CPU optimizers for the CascadeLab sandbox."""

import csv
from functools import lru_cache
from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


MODEL_NAMES = ("Swift", "Core", "Expert")
OPTIMIZERS = ("Rational Tuning", "HEBO", "Grid Search")
AUTHOR_COMMIT = "0d9c8610de48960420ec2352855555a8c1e2c52f"
NIAGARA_COMMIT = "8f7299a5aa9e4af44feaf780356b24c304011abc"


def example_data():
    rng = np.random.default_rng(783)
    difficulty = rng.normal(0, 1, (320, 1))
    logits = difficulty + rng.normal(0, .7, (320, 3)) + np.array([-.25, .45, 1.2])
    confidence = 1 / (1 + np.exp(-logits))
    correct = rng.random(confidence.shape) < confidence
    return MODEL_NAMES, confidence[:120], confidence[120:], correct[120:]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        headers = rows.fieldnames or []
        if len(set(headers)) != len(headers):
            raise ValueError("CSV column names must be unique.")
        names = tuple(header.removeprefix("confidence_") for header in headers if header.startswith("confidence_"))
        fields = ["split", *[prefix + name for prefix in ("confidence_", "correct_") for name in names]]
        if not 2 <= len(names) <= 4 or any(not name or len(name) > 32 for name in names) or not set(fields) <= set(headers):
            raise ValueError("Provide split and matching confidence_MODEL and correct_MODEL columns for 2–4 models.")
        train, test, correct = [], [], []
        for i, row in enumerate(rows):
            if i >= 2000:
                raise ValueError("The CPU sandbox accepts at most 2,000 rows.")
            confidence = [float(row[f"confidence_{name}"]) for name in names]
            labels = [float(row[f"correct_{name}"]) for name in names]
            if not all(0 <= value <= 1 for value in confidence) or not all(label in (0, 1) for label in labels):
                raise ValueError("Confidences must be finite values from 0 to 1 and correctness must be 0 or 1.")
            if row["split"] == "train":
                train.append(confidence)
            elif row["split"] == "test":
                test.append(confidence)
                correct.append(labels)
            else:
                raise ValueError("Each split must be train or test.")
    if len(train) < 20 or len(test) < 10:
        raise ValueError("Provide at least 20 training rows and 10 test rows.")
    return names, np.asarray(train), np.asarray(test), np.asarray(correct)


@lru_cache(maxsize=1)
def rt_backend():
    paths = []
    for variable, directory, commit in [
        ("CASCADELAB_AUTHOR", "author-repo", AUTHOR_COMMIT),
        ("CASCADELAB_NIAGARA", "niagara", NIAGARA_COMMIT),
    ]:
        root = Path(os.environ.get(variable, Path(__file__).parent.parent / "work" / directory)).resolve()
        if not root.is_dir():
            raise RuntimeError("Rational Tuning needs the pinned runtime. Follow the CascadeLab setup instructions.")
        actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if actual != commit:
            raise RuntimeError(f"The {directory} checkout must be at its documented revision.")
        paths.append(root)
    sys.path[:0] = [str(paths[1]), str(paths[0] / "experiments")]
    return import_module("optimize_cascade")


def routing(confidence, thresholds):
    passes = confidence[:, :-1] > thresholds[:, None, :]
    return np.where(passes.any(axis=2), passes.argmax(axis=2), passes.shape[2])


def score(confidence, correctness, costs, thresholds):
    selected = routing(confidence, thresholds)
    return np.column_stack((costs[selected].mean(axis=1),
                            1 - correctness[np.arange(len(confidence)), selected].mean(axis=1)))


def run_optimizers(data, cascade, costs, n_train, seed, preference, methods, progress=lambda *_: None):
    names, train, test, correct = data
    if len(cascade) < 2 or len(set(cascade)) != len(cascade) or any(name not in names for name in cascade):
        raise ValueError("Select at least two distinct models in routing order.")
    costs = np.asarray(costs, dtype=float)
    if costs.shape != (len(cascade),) or not np.isfinite(costs).all() or np.any(costs < 1e-8) or np.any(costs > 100000):
        raise ValueError("Provide one cost between 0.00000001 and 100,000 for each selected model.")
    if int(n_train) != n_train or int(seed) != seed:
        raise ValueError("Training rows and seed must be integers.")
    n_train, seed = int(n_train), int(seed)
    if not 20 <= n_train <= len(train) or not 0 <= seed < 2**32:
        raise ValueError(f"Use 20–{len(train)} training rows and an integer seed from 0 to 4,294,967,295.")
    if not methods or any(method not in OPTIMIZERS for method in methods) or not 0 <= preference <= 4:
        raise ValueError("Select an optimizer and use a cost weight from 0 to 4.")
    positions = [names.index(name) for name in cascade]
    draw = np.random.default_rng(seed).choice(len(train), n_train, replace=False)
    train = train[draw][:, positions]
    test, correct = test[:, positions], correct[:, positions]
    cumulative = np.cumsum(costs)
    # The displayed weight applies to the increase from the cheapest policy.
    weights = sorted({0., .025, .1, .4, 1.6, float(preference)})
    cost_span = cumulative[-1] - cumulative[0]
    sensitivities = [weight / cost_span for weight in weights]
    dimension = len(cascade) - 1
    endpoints = [[-1.] * dimension, [1.] * dimension]
    methods_output = []
    outcomes = {}
    for number, method in enumerate(methods):
        progress(number / len(methods), method)
        np.random.seed(seed)
        if method == "Rational Tuning":
            if np.any(np.ptp(train, axis=0) < .003):
                raise ValueError("Rational Tuning needs varied calibrated confidences for each selected model.")
            author = rt_backend()
            model = author.train_probability_model(
                train, bivariate_n_grid=10, univariate_n_grid=50,
                bivariate_integral_n_grid=20, univariate_integral_n_grid=150,
            )
            fits = [author.optimize_cascade_thresholds(list(range(len(cascade))), weight, costs, model)
                    for weight in sensitivities]
            if any(not np.isfinite(fit.fun) or not np.isfinite(fit.x).all() for fit in fits):
                raise ValueError("Rational Tuning could not fit this confidence draw.")
            thresholds = np.asarray([fit.x for fit in fits])
            budget = f"{len(fits)} continuous optimizations, {sum(fit.success for fit in fits)} solver successes"
        elif method == "HEBO":
            import torch
            from hebo.design_space.design_space import DesignSpace
            from table8_bo import optimize

            torch.manual_seed(seed)
            torch.set_num_threads(1)
            space = DesignSpace().parse([{"name": f"t{i}", "type": "num", "lb": 0., "ub": 1.}
                                         for i in range(dimension)])
            fits = [optimize(train, cumulative, weight, space) for weight in sensitivities]
            thresholds = np.asarray([item[0] for item in fits])
            budget = f"{sum(item[2] for item in fits)} suggestion rounds × 4 candidates"
        else:
            from paretoset import paretoset
            from table8_replay import grid_thresholds

            thresholds = np.vstack((grid_thresholds(train, cumulative, paretoset), endpoints))
            budget = "2.5% quantile grid with Pareto filtering"
        if method != "Grid Search":
            points = np.asarray(endpoints + thresholds.tolist())
            target = weights.index(preference) + len(endpoints)
        else:
            points = thresholds
            training = score(train, train, cumulative, points)
            target = int(np.argmin(training[:, 1] + preference * (training[:, 0] - cumulative[0]) / cost_span))
        test_scores = score(test, correct, cumulative, points)
        cost, error = test_scores[target]
        by_cost = {}
        for point_cost, point_error in test_scores:
            by_cost[point_cost] = min(by_cost.get(point_cost, 1.), point_error)
        sorted_points = np.array(sorted(by_cost.items()))
        normalized = (sorted_points[:, 0] - cumulative[0]) / cost_span
        auc = float(np.dot(np.diff(normalized), (sorted_points[:-1, 1] + sorted_points[1:, 1]) / 2))
        outcomes[method] = (sorted_points, (cost, error))
        methods_output.append((method, round(cost, 4), round(100 * error, 2), round(auc, 5),
                               ", ".join(f"{value:.3f}" for value in points[target]), budget))
    progress(1, "Scored held-out test rows")
    return outcomes, methods_output, len(test)
