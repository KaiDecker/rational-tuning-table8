# Rational Tuning of LLM Cascades via Probabilistic Modeling

Best Falsification evidence for Table 8. Four training seeds (2026–2029) cover 468 benchmark–cascade comparisons. The executable evidence recomputes the reported statistics from the archived test curves. [Verification instructions](PROOF.md)

The official falsification criterion reads:

> With the same Llama cascades and a balanced 20-30-example training subsample, Rational Tuning's mean per-cascade AUC reduction vs. Bayesian optimization is near zero or positive on most of MMLU, MedMCQA, XSum and GSM8K, or is not significant under a paired Wilcoxon test.

**Falsified under the reconstructed protocol and the official hackathon criterion.** With 28–29 balanced training examples per benchmark, our replay found a significant Rational Tuning advantage over Bayesian optimization on zero of the four benchmarks named by the organizers. The paper reported four of four at (p<0.01). The mean per-cascade effect across six benchmarks fell from −4.29% in Table 8 to −0.26% in our replay. [Official claim](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/raw/main/site/p/2501.09345.json) · [Paper v4](https://arxiv.org/abs/2501.09345v4)

| Designated benchmark | Paper %Δ | Replay %Δ | Replay one-sided paired p |
|---|---:|---:|---:|
| MMLU | −7.74% | −1.49% | 0.599 |
| MedMCQA | −4.72% | −0.89% | 0.100 |
| XSum | −5.06% | −1.95% | 0.087 |
| GSM8K | −4.21% | +3.00% | 0.926 |

Negative values favor Rational Tuning. The one-sided Wilcoxon signed-rank test pairs methods by cascade. The core replay evaluated 26 cascades on each of six benchmarks. RT and BO had positive shared test cost intervals for 154 of 156 pairs. Common fixed endpoints restored all 156, gave a mean change of +1.05% and yielded zero significant RT advantages. [Core results and paired evidence](../work/table8_replay_summary.json) · [Audit](../work/table8_alignment_audit.json)

Three additional training draws yielded 312 comparisons. In the 12 benchmark-by-seed tests, zero favored RT at (p<0.01) on shared cost intervals. MedMCQA at seed 2029 favored RT by 1.67% at (p=0.0211). With fixed endpoints the same comparison gave (p=0.00133). Descriptive bootstrap intervals include uncertainty from differences across the observed cascade pairs. XSum's seed-2026 interval for the mean effect favored RT, and GSM8K's favored BO. Both sets of evidence are retained. [Training-draw sensitivity](../work/table8_seed_results.md) · [Paired intervals](../work/table8_intervals.json)

The identified problem is sensitivity of the reported advantage to a reconstructed small-sample run. Statistical nonsignificance leaves smaller RT advantages compatible with the data. Cascades share models and test examples, so their paired p-values are nominal. The pinned author release supplies predictions and aggregate RT–grid search curves. The original Table 8 training draw, BO curves and complete HEBO settings remain unavailable, so whether the authors' exact settings reproduce their numbers remains unresolved. The independent test uses the pinned Llama prediction splits and records all reconstruction choices. [Protocol and run logs](../work/table8_protocol.md) · [Reproduction release](https://github.com/KaiDecker/rational-tuning-table8/releases/tag/v1.0.0-reproduction)
