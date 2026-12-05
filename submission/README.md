# Hackathon submission materials

Paper 2501.09345, Table 8. The Build entries are Best Falsification and Open Artifact. [Best Falsification evidence](BEST_FALSIFICATION.md) · [Open Artifact data](https://huggingface.co/datasets/KaiDecker/rational-tuning-cascade-comparisons) · [Workflow app and Docker instructions](https://github.com/KaiDecker/rational-tuning-table8/tree/main/cascadelab) · [Submission worksheet](../SUBMISSION.md)

| Requirement | Artifact |
|---|---|
| End-to-end experiment | [Reproduction entry point](reproduce.py) |
| Falsification proof | [Verification instructions](PROOF.md) · [Executable proof](verify_falsification.py) |
| Recorded environments and pinned sources | [Setup instructions](../work/table8_release.md) · [RT versions](../work/table8/environment-rt-core.txt) · [HEBO versions](../work/table8/environment-bo.txt) |
| Paper and measured results | [English report](../work/table8_results.md) · [Core summary](../work/table8_replay_summary.json) · [Sensitivity by seed](../work/table8_seed_results.md) |
| Run output | [Run log index](LOGS.md) |
| Verdict | [Best Falsification evidence](BEST_FALSIFICATION.md) |
| Agent trace | [Public Hub dataset](https://huggingface.co/datasets/KaiDecker/rational-tuning-reproduction-agent-trace) · [Redacted export and provenance](trace/README.md) |

Use the RT Python environment described in the setup instructions. With the public aggregates present, the first command verifies the released numbers and all four training draws. The second starts the full CPU-only replay from the pinned sources and saves the outputs and logs in a fresh directory. It requires the separate HEBO interpreter.

```powershell
& $rtPython submission/reproduce.py
& $rtPython submission/reproduce.py --replay ./rerun --bo-python $boPython --workers 4
```

The published archive contains the core and follow-up run outputs, including numerical warnings and the HEBO fallback. A complete terminal log is unavailable for an interrupted preliminary full-sample pilot. The trace covers the four subsequent reproduction, audit, publication and app verification turns. [Reproduction release](https://github.com/KaiDecker/rational-tuning-table8/releases/tag/v1.0.0-reproduction)

The competition requires a public Space per paper and a separate form submission with at least one Build entry. The December 5 rules snapshot announces a December 5 form opening. The deadline is December 13, 2026 at 23:59 Anywhere on Earth (UTC−12). [Official rules snapshot](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/README/blob/95d3fccbc71306ccdd57d1a5ba09860ca81e8a9e/README.md)

The free Static Space serves the evidence page and contains the archived code, environments, results and available logs. The Docker app is a separate research deliverable. [Public evidence Space](https://huggingface.co/spaces/KaiDecker/rational-tuning-reproduction) · [Hugging Face Static SDK](https://huggingface.co/docs/hub/spaces-sdks-static)
