"""Audit the seed-2026 replay against pinned inputs and published method choices."""

import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
from scipy.stats import rankdata

from run_table8 import load_notebook_cells
from table8_metrics import BENCHMARKS, CASCADES, write_json
from table8_replay import balanced_subset, START, MAX_STEPS, COST_TOLERANCE
from table8_report import summarize


AUTHOR = "0d9c8610de48960420ec2352855555a8c1e2c52f"
NIAGARA = "8f7299a5aa9e4af44feaf780356b24c304011abc"
KEY_BENCHMARKS = ("mmlu", "medmcqa", "xsum", "gsm8k")


def confirm_commit(repo, expected):
    git = ["git", "-C", str(repo)]
    actual = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if actual != expected or changed:
        raise ValueError(f"Checkout {repo} does not match clean pinned commit {expected}")
    return actual


def check_manifest(root, manifest):
    lines = manifest.read_text(encoding="utf-8-sig").splitlines()
    for line in lines:
        expected, relative_path = line.split("  ", 1)
        actual = sha256((root / relative_path).read_bytes()).hexdigest()
        if actual != expected.lower():
            raise ValueError(f"Original artifact changed: {relative_path}")
    return len(lines)


def exact_signed_rank(rt, bo):
    differences = np.round(np.asarray(bo) - np.asarray(rt), 12)
    differences = differences[differences != 0]
    # Average ranks can be half-integers. Integer scaling keeps the exact sum distribution.
    ranks = np.rint(2 * rankdata(np.abs(differences))).astype(int)
    observed = ranks[differences > 0].sum()
    counts = Counter({0: 1})
    for rank in ranks:
        counts.update({total + rank: count for total, count in counts.items()})
    return sum(count for total, count in counts.items() if total >= observed) / 2 ** len(ranks)


def check_budget(path, cascade, index, train_cost, train_conf):
    run = json.loads(path.read_text(encoding="utf-8"))
    assert tuple(run["cascade"]) == cascade and run["seed"] == 2026 + index
    assert run["hebo"] == "0.3.6"
    weights, profiles = run["sensitivities"], run["profiles"]
    assert len(weights) == len(profiles) <= len(START) + MAX_STEPS
    assert tuple(weights[:len(START)]) == START
    costs = np.cumsum(train_cost[list(cascade)])
    for j, (weight, profile) in enumerate(zip(weights, profiles)):
        threshold = np.asarray(profile["threshold"])
        assert threshold.shape == (len(cascade) - 1,)
        assert ((0 <= threshold) & (threshold <= 1)).all()
        assert 3 <= profile["iterations"] <= 64
        if j >= len(START):
            assert weight == 2 * weights[j - 1]
            assert profiles[j - 1]["cost"] > COST_TOLERANCE * costs[0]
        passes = train_conf[:, list(cascade[:-1])] > threshold
        chosen = np.where(passes.any(axis=1), passes.argmax(axis=1), len(cascade) - 1)
        np.testing.assert_allclose(costs[chosen].mean(), profile["cost"], rtol=1e-12)
    if len(weights) < len(START) + MAX_STEPS and weights[-1] < 1000:
        assert profiles[-1]["cost"] <= COST_TOLERANCE * costs[0]
    return len(weights), sum(item["iterations"] for item in profiles)


def prompts(data):
    return [" ".join(prompt.split()).casefold() for prompt in data["user_prompts"]]


def check_predictions(repo, benchmark, setup, arrays, notebook):
    seed = setup["seed"]
    train_path, test_path = [
        repo / "benchmarks" / "data" / benchmark / "chain_results"
        / f"{benchmark}_full_llama_chain_results_{split}.pkl"
        for split in ("train", "test")
    ]
    train, test = (pickle.loads(path.read_bytes()) for path in (train_path, test_path))
    train_prompts, test_prompts = prompts(train), set(prompts(test))
    indices = setup["train_rows"]
    assert len(set(indices)) == len(indices) and 20 <= len(indices) <= 30
    selected_overlap = [i for i in indices if train_prompts[i] in test_prompts]
    subset = partial(balanced_subset, seed=seed)
    assert subset(train) == indices
    by_model = {}
    for name, outcomes in train["model_correctness"].items():
        correct = sum(sum(row.values()) >= 20 if isinstance(row, dict) else bool(row) for row in outcomes)
        assert correct >= 3 and len(indices) - correct >= 3
        by_model[name] = {"correct": correct, "incorrect": len(indices) - correct}

    source = notebook[0].replace('NAME = "mmlu"', f'NAME = "{benchmark}"', 1)
    source = source.replace("# Get the train and test data", "selected_train_rows = balanced_subset(results_train)", 1)
    namespace = {"__name__": "__main__", "balanced_subset": subset}
    np.random.seed(2026)
    exec(compile(source, "pinned-notebook-calibration", "exec"), namespace)
    exec(compile(notebook[2], "pinned-notebook-costs", "exec"), namespace)
    for actual, regenerated in [
        ("train", np.asarray(namespace["calibrated_conf_train"]).T),
        ("test", np.asarray(namespace["calibrated_conf_test"]).T),
        ("correct", np.asarray(namespace["corr_test"], dtype=bool).T),
        ("train_cost", namespace["expected_uncumulated_costs_train"]),
        ("test_cost", namespace["expected_uncumulated_costs_test"]),
    ]:
        np.testing.assert_allclose(arrays[actual], regenerated, atol=1e-12, rtol=1e-12)
    assert not selected_overlap
    return {
        "n_train": len(indices), "n_test": setup["test_rows"], "draw_seed": seed,
        "cached_train_prompt_overlap_indices": [i for i, text in enumerate(train_prompts) if text in test_prompts],
        "selected_train_prompt_overlap_indices": selected_overlap,
        "selected_class_counts": by_model,
        "train_cache_sha256": sha256(train_path.read_bytes()).hexdigest(),
        "test_cache_sha256": sha256(test_path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--sample-seed", type=int, choices=(2026, 2027, 2028, 2029), default=2026)
    parser.add_argument("--regenerated", action="store_true",
                        help="Audit locally regenerated arrays from the public artifact")
    args = parser.parse_args()
    work = args.work.resolve()
    author, niagara = work / "author-repo", work / "niagara"
    evidence = {"author_commit": confirm_commit(author, AUTHOR), "niagara_commit": confirm_commit(niagara, NIAGARA)}
    if not args.regenerated:
        evidence["original_manifest_files_verified"] = check_manifest(work.parent, work / "table8_pre_robustness.sha256")
    original_run = args.sample_seed == 2026
    folder = work / "table8" if original_run else work / "table8-robustness" / f"seed-{args.sample_seed}"
    benchmarks = BENCHMARKS if original_run else KEY_BENCHMARKS
    report = summarize(folder, benchmarks, None if original_run else folder / "logs")
    summary_file = work / "table8_replay_summary.json" if original_run else folder / "summary.json"
    stored = json.loads(summary_file.read_text(encoding="utf-8"))
    assert stored == json.loads(json.dumps(report))
    experiments = author / "experiments"
    sys.path[:0] = [str(niagara), str(experiments)]
    os.chdir(experiments)
    sys.modules["hcma"] = import_module("niagara")
    sys.modules["hcma.chain"] = import_module("niagara.chain")
    notebook = load_notebook_cells(experiments)
    audit = {}
    counts = Counter()
    for benchmark in benchmarks:
        directory = folder / benchmark
        setup = json.loads((directory / "setup.json").read_text(encoding="utf-8"))
        assert setup["seed"] == args.sample_seed
        assert len(setup["cascades"]) == 26 and {tuple(c) for c in setup["cascades"].values()} == CASCADES
        with np.load(directory / "arrays.npz", allow_pickle=False) as arrays:
            audit[benchmark] = check_predictions(author, benchmark, setup, arrays, notebook)
            for index, (name, cascade) in enumerate(setup["cascades"].items()):
                rt_record = json.loads((directory / f"rt-{name}.json").read_text(encoding="utf-8"))
                rt_weights = rt_record["rt_sensitivities"]
                assert tuple(rt_weights[:len(START)]) == START and len(rt_weights) <= len(START) + MAX_STEPS
                assert all(right == 2 * left for left, right in zip(rt_weights[3:], rt_weights[4:]))
                weights, rounds = check_budget(directory / f"bo-{name}.json", tuple(cascade), index,
                                               arrays["train_cost"], arrays["train"])
                counts.update({"rt_weight_searches": len(rt_weights), "bo_weight_searches": weights,
                               "bo_rounds": rounds, "bo_candidate_evaluations": 4 * rounds})
        rows = [row for row in report["pairs"] if row["benchmark"] == benchmark]
        for metric in ("rt_vs_bo", "fixed_endpoints"):
            points = [row[metric]["auc"] for row in rows if metric in row]
            audit[benchmark][metric] = {
                "pairs": len(points),
                "exact_one_sided_p": exact_signed_rank([row["rt"] for row in points], [row["bo"] for row in points]),
                "excluded_cascades": [row["cascade"] for row in rows if metric not in row],
            }
    evidence["optimization_budget"] = dict(counts)
    evidence["benchmarks"] = audit
    assert sum(row["fixed_endpoints"]["pairs"] for row in audit.values()) == 26 * len(benchmarks)
    if original_run:
        assert sum(row["rt_vs_bo"]["pairs"] for row in audit.values()) == 154
        assert all(audit[name][metric]["exact_one_sided_p"] > .05
                   for name in KEY_BENCHMARKS for metric in ("rt_vs_bo", "fixed_endpoints"))
    destination = work / "table8_alignment_audit.json" if original_run else folder / "audit.json"
    write_json(destination, evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
