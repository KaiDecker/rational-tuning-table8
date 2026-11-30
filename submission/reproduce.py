"""Run the archived Table 8 protocol or verify the public aggregate evidence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
sys.path.insert(0, str(WORK))

from table8_metrics import BENCHMARKS, write_json
from table8_report import summarize


FOCUS = ("mmlu", "medmcqa", "xsum", "gsm8k")


def verify():
    original = summarize(WORK / "table8")
    assert json.loads(json.dumps(original)) == json.loads((WORK / "table8_replay_summary.json").read_text(encoding="utf-8"))
    assert len(original["pairs"]) == 156 and original["pooled_rt_vs_bo"]["pairs"] == 154
    assert sum("fixed_endpoints" in pair for pair in original["pairs"]) == 156
    assert sum(original["benchmarks"][name]["rt_vs_bo"]["p_greater"] < .05 for name in FOCUS) == 0
    followups = []
    for seed in (2027, 2028, 2029):
        folder = WORK / "table8-robustness" / f"seed-{seed}"
        report = summarize(folder, FOCUS, folder / "logs")
        assert json.loads(json.dumps(report)) == json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        assert len(report["pairs"]) == sum("fixed_endpoints" in pair for pair in report["pairs"]) == 104
        followups.extend(data["rt_vs_bo"]["p_greater"] for data in report["benchmarks"].values())
    assert sum(p < .01 for p in followups) == 0 and sum(p < .05 for p in followups) == 1
    return original["benchmark_average_rt_vs_bo"]


def checkout(path, remote, commit):
    if not path.exists():
        subprocess.run(["git", "clone", "--no-checkout", remote, str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", commit], check=True)
    git = ["git", "-C", str(path)]
    actual = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if actual != commit or dirty:
        raise SystemExit(f"Expected a clean checkout at {commit}: {path}")


def replay(folder, bo_python, workers):
    folder.mkdir(parents=True, exist_ok=True)
    author, niagara = folder / "author", folder / "niagara"
    checkout(author, "https://github.com/mzelling/rational-llm-cascades.git",
             "0d9c8610de48960420ec2352855555a8c1e2c52f")
    checkout(niagara, "https://github.com/mzelling/niagara.git",
             "8f7299a5aa9e4af44feaf780356b24c304011abc")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")

    def run(command, log):
        with log.open("ab") as out:
            subprocess.run([str(arg) for arg in command], env=env, stdout=out, stderr=subprocess.STDOUT, check=True)

    for seed in range(2026, 2030):
        results = folder / f"seed-{seed}"
        logs = results / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        benchmarks = BENCHMARKS if seed == 2026 else FOCUS
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fits = [pool.submit(run, [sys.executable, "-u", WORK / "table8_replay.py", author, niagara, results,
                                     benchmark, "--sample-seed", seed], logs / f"table8-{benchmark}-rt.log")
                    for benchmark in benchmarks]
            for fit in fits:
                fit.result()
            searches = [pool.submit(run, [bo_python, "-u", WORK / "table8_bo.py", author, results,
                                         benchmark, "--shard", shard], logs / f"table8-{benchmark}-bo-{shard}.log")
                        for benchmark in benchmarks for shard in (0, 1)]
            for search in searches:
                search.result()
        write_json(results / "summary.json", summarize(results, benchmarks, logs))
        print(f"Seed {seed} complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, metavar="OUTPUT",
                        help="Run all four seeds to a separate output directory")
    parser.add_argument("--bo-python", type=Path, help="HEBO environment interpreter")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    if args.replay:
        if not args.bo_python:
            parser.error("--replay requires --bo-python")
        output = args.replay.resolve()
        if output.is_relative_to(WORK):
            parser.error("Use a separate replay directory outside the archived work directory")
        replay(output, args.bo_python.resolve(), args.workers)
    else:
        print(json.dumps(verify(), indent=2))
