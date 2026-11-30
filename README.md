---
title: CascadeLab
emoji: 🔬
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
---

# Rational Tuning Table 8 reproduction

**Falsified under the reconstructed protocol and the official hackathon criterion.** The independent replay found a significant RT advantage on zero of the four designated benchmarks. The mean per-cascade AUC change across six benchmarks was −0.26%, compared with −4.29% in the paper. Across three prespecified additional training draws, one of 12 benchmark comparisons favored RT at one-sided p < 0.05 on the shared test cost interval. [English report](work/table8_results.md) · [Paper v4](https://arxiv.org/abs/2501.09345v4)

![Paper and replay estimates for the four designated benchmarks](work/table8_core_comparison.png)

- Recompute archived outcomes, inspect the fixed commits, or rerun the methods with the recorded dependencies and seeds. [Reproduction commands](work/table8_release.md)
- Inspect all six benchmarks and all three methods, 312 follow-up comparisons, bootstrap intervals and the independent audit. [Main summary](work/table8_replay_summary.json) · [Follow-up outcomes](work/table8_seed_results.md) · [Paired intervals](work/table8_intervals.json) · [Audit](work/table8_alignment_audit.json)
- Find the data provenance, included files and reproducibility limits. [Data manifest](DATA.md) · [Protocol and log index](work/table8_protocol.md)
- Run CascadeLab to tune a cascade, compare held-out policies and explore the archived experiments. [CascadeLab setup](cascadelab/README.md)
