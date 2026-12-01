# NeurIPS 2026 ML Intern Reproduction Hackathon

**Ready for Submission**

| Field | Value |
|---|---|
| Paper | Rational Tuning of LLM Cascades via Probabilistic Modeling |
| Claim | arXiv 2501.09345v4, Table 8, low-sample error–cost AUC |
| Verdict | Falsified under the reconstructed protocol and the official hackathon criterion. |
| Scale | Four training seeds (2026–2029), 468 benchmark–cascade comparisons |
| Public evidence | [Static Space](https://huggingface.co/spaces/KaiDecker/rational-tuning-reproduction) |
| Agent Trace | [Public dataset](https://huggingface.co/datasets/KaiDecker/rational-tuning-reproduction-agent-trace) |
| Code and frozen results | [GitHub](https://github.com/KaiDecker/rational-tuning-table8) · [Reproduction release](https://github.com/KaiDecker/rational-tuning-table8/releases/tag/v1.0.0-reproduction) |
| Agent and model | OpenAI Codex with GPT-6.2 Sol (`gpt-6.2-sol`), high reasoning effort, as recorded in the session metadata |
| Human involvement | The participant selected the paper, supplied the competition claim, directed the audit and follow-up scope, and authorized publication. Codex implemented, ran and audited the replay and prepared the public materials. |
| Prior reproductions consulted | Participant confirmation pending for the official form |
| Award candidates | Best Falsification and Best Workflow App |
| Workflow app | Interactive LLM Cascade Optimization. [Gradio source, screenshot and Docker launch](https://github.com/KaiDecker/rational-tuning-table8/tree/main/cascadelab) · [Docker verification](https://github.com/KaiDecker/rational-tuning-table8/actions/runs/46405806701) |

The paper reported −4.29% mean per-cascade AUC change against BO. The core replay found −0.26% and zero significant RT advantages on the four designated benchmarks. The original training indices and full HEBO configuration are unavailable. The evidence addresses the low-sample claim under the reconstructed protocol. [Best Falsification evidence](https://github.com/KaiDecker/rational-tuning-table8/blob/main/submission/BEST_FALSIFICATION.md)

On December 1, 2026, the official form URL, exact cutoff time, required folder layout and detailed award criteria were pending. The published deadline is December 13, 2026. Hugging Face returned HTTP 402 for this account's CPU Basic Gradio Space request. Organizer acceptance of the Docker handoff for Best Workflow App remains pending. [Official rules](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/README/blob/e05056b2bf91492bbbb6942270a394464cd28f70/README.md)
