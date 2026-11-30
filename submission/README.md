# Hackathon submission materials

Paper 2501.09345, Table 8. The entry requests consideration for Best Falsification. CascadeLab is the existing Best Workflow App candidate. [Best Falsification evidence](BEST_FALSIFICATION.md) · [CascadeLab and Docker instructions](../cascadelab/README.md)

| Requirement | Artifact |
|---|---|
| End-to-end experiment | [Reproduction entry point](reproduce.py) |
| Recorded environments and pinned sources | [Setup instructions](../work/table8_release.md) · [RT versions](../work/table8/environment-rt-core.txt) · [HEBO versions](../work/table8/environment-bo.txt) |
| Paper and measured results | [English report](../work/table8_results.md) · [Core summary](../work/table8_replay_summary.json) · [Sensitivity by seed](../work/table8_seed_results.md) |
| Run output | [Run log index](../work/table8_protocol.md) · [Additional seed logs](../work/table8-robustness) |
| Verdict | [Best Falsification evidence](BEST_FALSIFICATION.md) |
| Agent trace | [Redacted export and provenance](trace/README.md) |

Use the RT Python environment described in the setup instructions. With the public aggregates present, the first command verifies the released numbers and all four training draws. The second starts the full CPU-only replay from the pinned sources and saves the outputs and logs in a fresh directory. It requires the separate HEBO interpreter.

```powershell
& $rtPython submission/reproduce.py
& $rtPython submission/reproduce.py --replay ./rerun --bo-python $boPython --workers 4
```

The published archive contains the core and follow-up run outputs, including numerical warnings and the HEBO fallback. A complete terminal log is unavailable for an interrupted preliminary full-sample pilot. The trace covers the four subsequent reproduction, audit, publication and app verification turns. [Reproduction release](https://github.com/KaiDecker/rational-tuning-table8/releases/tag/v1.0.0-reproduction)

The competition requires a public Space per paper and a separate form submission. The official page checked on 2026-11-30 leaves the form URL, folder layout, starter template and detailed judging criteria TBD. The submission deadline is December 13, 2026. The public page supplies no cutoff time. [Official rules snapshot](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/README/blob/c154524b7314b0fdcb11eb6c08d01911e83664f0/README.md)

The Static Space package serves a self-contained evidence page and links to the archived code, environments, logs and runnable CascadeLab. Hosting uses the free Static SDK and starts no Python service. Acceptance by the submission checker and use of the separate Docker app link for Best Workflow App remain to be confirmed. [Static Space files](static-space/) · [Hugging Face Static SDK](https://huggingface.co/docs/hub/spaces-sdks-static)
