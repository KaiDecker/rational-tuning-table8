# Hackathon submission materials

Paper 2501.09345, Table 8. The entry requests consideration for Best Falsification and lists Interactive LLM Cascade Optimization as a Best Workflow App candidate. [Best Falsification evidence](BEST_FALSIFICATION.md) · [Workflow app and Docker instructions](../cascadelab/README.md) · [Submission worksheet](../SUBMISSION.md)

| Requirement | Artifact |
|---|---|
| End-to-end experiment | [Reproduction entry point](reproduce.py) |
| Recorded environments and pinned sources | [Setup instructions](../work/table8_release.md) · [RT versions](../work/table8/environment-rt-core.txt) · [HEBO versions](../work/table8/environment-bo.txt) |
| Paper and measured results | [English report](../work/table8_results.md) · [Core summary](../work/table8_replay_summary.json) · [Sensitivity by seed](../work/table8_seed_results.md) |
| Run output | [Run log index](../work/table8_protocol.md) · [Additional seed logs](../work/table8-robustness) |
| Verdict | [Best Falsification evidence](BEST_FALSIFICATION.md) |
| Agent trace | [Public Hub dataset](https://huggingface.co/datasets/KaiDecker/rational-tuning-reproduction-agent-trace) · [Redacted export and provenance](trace/README.md) |

Use the RT Python environment described in the setup instructions. With the public aggregates present, the first command verifies the released numbers and all four training draws. The second starts the full CPU-only replay from the pinned sources and saves the outputs and logs in a fresh directory. It requires the separate HEBO interpreter.

```powershell
& $rtPython submission/reproduce.py
& $rtPython submission/reproduce.py --replay ./rerun --bo-python $boPython --workers 4
```

The published archive contains the core and follow-up run outputs, including numerical warnings and the HEBO fallback. A complete terminal log is unavailable for an interrupted preliminary full-sample pilot. The trace covers the four subsequent reproduction, audit, publication and app verification turns. [Reproduction release](https://github.com/KaiDecker/rational-tuning-table8/releases/tag/v1.0.0-reproduction)

The competition requires a public Space per paper and a separate form submission. The official page checked on December 1, 2026 leaves the form URL, folder layout, starter template and detailed judging criteria TBD. The submission deadline is December 13, 2026. The exact cutoff time remains pending. [Official rules snapshot](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/README/blob/e05056b2bf91492bbbb6942270a394464cd28f70/README.md)

The free Static Space serves the evidence page and links to the archived code, environments, logs and Docker app. Acceptance by the submission checker and use of the separate Docker app for Best Workflow App remain to be confirmed. [Public evidence Space](https://huggingface.co/spaces/KaiDecker/rational-tuning-reproduction) · [Static Space files](static-space/) · [Hugging Face Static SDK](https://huggingface.co/docs/hub/spaces-sdks-static)
