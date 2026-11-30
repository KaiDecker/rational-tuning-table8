"""Run and summarize the three prespecified Table 8 sensitivity draws."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

from table8_metrics import write_json
from table8_report import summarize


SEEDS = (2027, 2028, 2029)
BENCHMARKS = ("mmlu", "medmcqa", "xsum", "gsm8k")


def run(command, log):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    with log.open("a", encoding="utf-8") as output:
        print(f"\nProcess started {datetime.now().astimezone().isoformat()}", file=output, flush=True)
        subprocess.run([str(arg) for arg in command], stdout=output, stderr=subprocess.STDOUT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 13))
    args = parser.parse_args()
    work = Path(__file__).resolve().parent
    root = work / "table8-robustness"
    author = work / "author-repo"
    niagara = work / "niagara"
    bo_python = work / ".venv-hebo" / "Scripts" / "python.exe"
    for checkout, commit in [
        (author, "0d9c8610de48960420ec2352855555a8c1e2c52f"),
        (niagara, "8f7299a5aa9e4af44feaf780356b24c304011abc"),
    ]:
        git = ["git", "-C", str(checkout)]
        if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != commit:
            raise ValueError(f"Wrong source revision: {checkout}")
        if subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"], text=True).strip():
            raise ValueError(f"Modified source checkout: {checkout}")
    root.mkdir(exist_ok=True)
    failures = []
    for seed in SEEDS:
        folder = root / f"seed-{seed}"
        logs = folder / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rt = {
                pool.submit(run, [sys.executable, "-u", work / "table8_replay.py", author, niagara,
                                  folder, benchmark, "--sample-seed", seed],
                            logs / f"table8-{benchmark}-rt.log"): benchmark
                for benchmark in BENCHMARKS
            }
            bo = {}
            for future in as_completed(rt):
                benchmark = rt[future]
                try:
                    future.result()
                except subprocess.CalledProcessError as error:
                    failures.append((seed, benchmark, "rt", error.returncode))
                    continue
                for shard in (0, 1):
                    future = pool.submit(run, [bo_python, "-u", work / "table8_bo.py", author, folder,
                                               benchmark, "--shard", shard],
                                         logs / f"table8-{benchmark}-bo-{shard}.log")
                    bo[future] = (benchmark, shard)
            for future in as_completed(bo):
                try:
                    future.result()
                except subprocess.CalledProcessError as error:
                    benchmark, shard = bo[future]
                    failures.append((seed, benchmark, f"bo-{shard}", error.returncode))
        available = [benchmark for benchmark in BENCHMARKS
                     if (folder / benchmark / "setup.json").exists() and (folder / benchmark / "arrays.npz").exists()]
        if available:
            write_json(folder / "summary.json", summarize(folder, available, logs))
        write_json(root / "failures.json", failures)
        print(f"Seed {seed}: {len(available)} benchmark inputs and {len(failures)} cumulative failures", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
