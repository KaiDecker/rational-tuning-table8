# Interactive LLM Cascade Optimization

Select 2–4 available models, enter their costs and choose a cost budget, target error rate or weighted trade-off. The optional order search compares permutations with a coarse training-only grid. Each selected optimizer then searches thresholds for the recommended order on the same training draw. The app reports training estimates, held-out measurements and optimizer wall time. Download the chosen order, thresholds and optional logistic calibration parameters as JSON. Apply `sigmoid(slope × score + intercept)` when calibration parameters are present.

The built-in example uses synthetic confidences. To evaluate your own models, upload a CSV with `split`, `confidence_MODEL` and `correct_MODEL` columns. Use `train` and `test` for the split, scores in [0,1] and binary correctness. Use calibrated scores directly or fit calibration on the training draw.

Reproduction, Statistical Analysis and Evidence Explorer use the archived study and include the four training seeds where available. The interactive optimizer uses smaller RT integration grids and a short shared cost-weight sweep for CPU use. Diamonds identify the policies selected from training estimates. The displayed constraint line lets you compare those policies with the held-out target.

## Run locally without Docker

Use a fresh Python 3.11 environment and run from the repository root.

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
python -m pip install -r cascadelab/requirements.txt
python -m pip install --no-deps hebo==0.3.6
python cascadelab/bootstrap.py
```

On Windows, set `$env:CASCADELAB_RUNTIME = Join-Path $env:TEMP "cascadelab-runtime"` before starting. With existing pinned checkouts, set `CASCADELAB_AUTHOR` and `CASCADELAB_NIAGARA` to their paths and run `python cascadelab/app.py`.

## Run in Docker

From the repository root, build and run the CPU image. At startup, the app fetches the pinned RT source files from GitHub. The image uses the public aggregate evidence and package dependencies.

```sh
docker build -t cascadelab . && docker run --rm -p 7860:7860 cascadelab
```

Open http://localhost:7860.

## Hugging Face Spaces

The evidence runs on a free Static Space. The interactive app runs locally with Docker. On December 1, 2026, Hugging Face returned HTTP 402 when the participant account requested a CPU Basic Gradio Space. Best Workflow App eligibility for the Docker handoff awaits organizer confirmation. [Evidence Space](https://huggingface.co/spaces/KaiDecker/rational-tuning-reproduction) · [Docker cold-start verification](https://github.com/KaiDecker/rational-tuning-table8/actions/runs/46405806701)

![Optimizer results from a live local Gradio session using synthetic data](../submission/interactive-optimization.png)

[Table 8 report](../work/table8_results.md) · [Data and third-party materials](../DATA.md)
