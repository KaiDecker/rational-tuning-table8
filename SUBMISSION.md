# NeurIPS 2026 ML Intern Reproductions

The public materials have been prepared for organizer review. The official rules snapshot checked on December 5 advertised a December 5 opening. The form URL and acceptance checks were pending at that review. The deadline is December 13, 2026 at 23:59 Anywhere on Earth (UTC−12). [Official rules](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/README)

| Field | Value |
|---|---|
| Paper | Rational Tuning of LLM Cascades via Probabilistic Modeling |
| arXiv | 2501.09345, v4; Table 8, page 18 |
| Official form verdict | falsified |
| Research verdict | Falsified under the reconstructed protocol and the official hackathon criterion. |
| Scale | 468 cascade comparisons across four training seeds (2026–2029) |
| Reproduction Space | [Evidence page](https://huggingface.co/spaces/KaiDecker/rational-tuning-reproduction) |
| Code and environments | [Full replay and setup](submission/README.md) · [GitHub](https://github.com/KaiDecker/rational-tuning-table8) |
| Best Falsification | [English evidence report](submission/BEST_FALSIFICATION.md) · [Runnable proof in the Space](https://huggingface.co/spaces/KaiDecker/rational-tuning-reproduction/blob/main/submission/verify_falsification.py) · [Proof instructions](submission/PROOF.md) |
| Open Artifact | [Four-seed aggregate cascade comparisons and dataset card](https://huggingface.co/datasets/KaiDecker/rational-tuning-cascade-comparisons) |
| Results and logs | [Archive index](submission/LOGS.md) · [Frozen Release](https://github.com/KaiDecker/rational-tuning-table8/releases/tag/v1.0.0-reproduction) |
| Agent and model | OpenAI Codex with GPT-6.2 Sol (`gpt-6.2-sol`), high reasoning effort, as recorded for the reproduction session |
| Agent Trace | [Public redacted JSONL dataset and coverage statement](https://huggingface.co/datasets/KaiDecker/rational-tuning-reproduction-agent-trace) |
| Modal | No. The reported experiments ran locally using cached predictions. |
| Human involvement | The participant selected the paper, supplied the contest claim, directed the scope and authorized publication. Codex implemented, ran and audited the replay and prepared the public materials. |
| Main Takeaway | HUMAN INPUT REQUIRED. Must be written by the participant. |
| Prior reproductions consulted | HUMAN INPUT REQUIRED if requested by the form. |
| Teammates | HUMAN INPUT REQUIRED if applicable. |

Best Falsification and Open Artifact are the Build entries. Community Choice depends on an accepted reproduction and Build entry. The Gradio app remains a public research tool with a verified Docker implementation. The current `gr.Blocks` and Docker delivery falls outside the published Workflow App requirement for a public `gr.Workflow` Space. [App and Docker instructions](https://github.com/KaiDecker/rational-tuning-table8/tree/main/cascadelab) · [Docker validation](https://github.com/KaiDecker/rational-tuning-table8/actions/runs/46560826223)

The paper reported −4.29% mean per-cascade AUC change against BO. The seed-2026 replay found −0.26% and zero significant RT advantages on the four designated benchmarks. The exact Table 8 sample indices and complete HEBO configuration were unavailable. The follow-up evidence includes the MedMCQA 2029 result favoring RT. [Official claim](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/raw/main/site/p/2501.09345.json) · [All seeds](work/table8_seed_results.md)
