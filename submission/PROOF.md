# Verify the Table 8 falsification evidence

Clone the public Space or the GitHub repository. From the checkout root, use Python 3.11 or later.

```sh
git clone https://huggingface.co/spaces/KaiDecker/rational-tuning-reproduction
cd rational-tuning-reproduction
python -m venv .venv
# Activate the environment, or use its Python executable below.
python -m pip install -r submission/requirements-proof.txt
python submission/verify_falsification.py --json table8-verification.json
```

The script reads the archived RT, HEBO and grid test curves and aggregate endpoint policies. It checks seed and cascade coverage, integrates test error over normalized costs, and recalculates paired percent changes and one-sided exact Wilcoxon tests. Each test pairs AUCs by cascade. Positive-width shared intervals and fixed endpoints are scored separately. All four seeds and all 468 comparisons are available in the optional JSON output.

The script evaluates the nonsignificance branch of the official criterion on the four named seed-2026 benchmarks. It reports whether a majority fails to show a significant RT advantage with `--alpha 0.05`. Use `--alpha 0.01` to check the reported headline threshold. Statistical nonsignificance leaves uncertainty about effects of either sign, and the cascades share models and test examples. The identified issue is sensitivity of the claimed advantage to the reconstructed small-sample protocol. [Official criterion](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/raw/main/site/p/2501.09345.json)

This verification starts from archived checkpoints. A full rerun starts from pinned upstream prediction caches. It needs two Python environments and uses `python submission/reproduce.py --replay NEW_DIRECTORY --bo-python PATH_TO_HEBO_PYTHON`. The original Table 8 training indices and complete HEBO configuration were unavailable. [Replay documentation](README.md) · [Protocol and environment files](../work/table8_protocol.md)
