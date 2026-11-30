# Rational Tuning Table 8 replication artifact

The English report compares the paper with the full seed-2026 replay and explains the official verdict. The protocol links the per-benchmark logs and lists deviations. The sensitivity plan records the three follow-up seeds and analysis rules before their jobs started. [English report](table8_results.md) · [Protocol](table8_protocol.md) · [Sensitivity plan](table8_robustness_plan.md)

## Artifact contents

- `table8/` contains the original 2026 run. Each benchmark directory has the selected row indices, aggregate per-model test endpoints and one checkpoint per cascade per method group. The calibrated per-example arrays are generated locally from the upstream caches.
- `table8-robustness/` contains the additional seed runs, their logs and per-seed summaries.
- `table8_replay_summary.json` contains the primary result. `table8_alignment_audit.json` independently verifies the inputs, budgets and inference calculations.
- `table8_replay.py`, `table8_bo.py` and `table8_report.py` run and recompute the study. `table8_robustness.py` launches the three-seed follow-up. `table8_seed_report.py` builds the combined sensitivity table.

## Recompute archived results

Extract the archive and open its `work/` folder. Run the following commands there. Python 3.11.6 with NumPy 2.4.2 and SciPy 1.17.0 reproduces the scoring and signed-rank calculations.

```powershell
python table8_report.py table8 derived-summary.json
python table8_seed_report.py . > seed-results.md
```

After cloning the pinned sources, regenerate the arrays by running the RT command below against the downloaded checkpoint folder for each benchmark. Once its arrays exist, run `python table8_alignment_audit.py . --regenerated`. To audit a follow-up seed, use its checkpoint folder when regenerating and add `--sample-seed 2027`, `2028` or `2029` to the audit. The audit compares regenerated arrays and independently enumerates the signed-rank distribution.

## Rerun threshold tuning

The run reads the authors' published prediction caches locally. Get the two source checkouts at the pinned commits.

```powershell
git clone https://github.com/mzelling/rational-llm-cascades.git author-repo
git -C author-repo checkout 0d9c8610de48960420ec2352855555a8c1e2c52f
git clone https://github.com/mzelling/niagara.git niagara
git -C niagara checkout 8f7299a5aa9e4af44feaf780356b24c304011abc
```

On Windows, the original environments can be reconstructed with Python 3.11.6 and uv. Install Torch separately from its CPU index. Install the recorded dependency lists without resolution to preserve the NumPy version used with HEBO 0.3.6. The RT environment also needs the numeric packages shared from the host. [RT core versions](table8/environment-rt-core.txt) · [RT locally installed dependencies](table8/environment-rt-local.txt) · [BO freeze](table8/environment-bo.txt)

```powershell
uv venv --python 3.11.6 .venv-rt
uv venv --python 3.11.6 .venv-hebo
$rtPython = ".venv-rt/Scripts/python.exe"
$boPython = ".venv-hebo/Scripts/python.exe"
uv pip install --python $rtPython numpy==2.4.2 scipy==1.17.0 pandas==3.0.5 matplotlib==3.10.8 pydantic==2.13.4
uv pip install --python $rtPython --no-deps -r table8/environment-rt-local.txt
uv pip install --python $boPython --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
uv pip install --python $boPython --no-deps -r table8/environment-bo.txt
```

The benchmark name selects one of the six pinned splits.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& $rtPython -u table8_replay.py author-repo niagara rerun mmlu --sample-seed 2026
& $boPython -u table8_bo.py author-repo rerun mmlu
& $rtPython table8_report.py rerun rerun-mmlu-summary.json --benchmarks mmlu
```

Set `$rtPython` and `$boPython` to the paths of the corresponding Python interpreters. On Windows, the follow-up runner expects its BO Python at `.venv-hebo/Scripts/python.exe` beside the scripts. To regenerate the full seed sensitivity runs, use a fresh working copy of the scripts and pinned checkouts.

```powershell
& $rtPython -u table8_robustness.py --workers 12
& $rtPython table8_seed_report.py . > seed-results.md
```
