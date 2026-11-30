# Reproduction of Table 8 in Rational Tuning of LLM Cascades

**Falsified under the reconstructed protocol and the official hackathon criterion.** Table 8 reports a significant RT advantage over BO on all four benchmarks named in the criterion. The seed-2026 replay finds a significant advantage on zero of four. Across six benchmarks, the mean per-cascade AUC change is −0.26% in the replay and −4.29% in Table 8. This verdict applies to the reconstructed small-sample protocol. Exact replication of the authors' result and generalization across different BO implementations remain open.

## Official claim alignment

The competition specifies the following criterion.

> The claim is falsified if: With the same Llama cascades and a balanced 20-30-example training subsample, Rational Tuning's mean per-cascade AUC reduction vs. Bayesian optimization is near zero or positive on most of MMLU, MedMCQA, XSum and GSM8K, or is not significant under a paired Wilcoxon test.

| Component | Table 8 | Independent replay |
|---|---|---|
| Training and test data | Balanced 20–30 training rows per benchmark | 28–29 selected rows per benchmark. All three methods share the calibrated training rows and pinned test splits. |
| Evaluation coverage | Six benchmarks, 26 ordered Llama cascades per benchmark | All 156 combinations run. Two RT–BO pairs lack a positive-width cost intersection. The fixed-endpoint analysis includes all 156. |
| Mean RT / BO AUC and mean %Δ | 0.325 / 0.338, −4.29% | 0.33129 / 0.33366, −0.26% over shared test cost intervals |
| RT advantage | Lower mean AUC on 6 of 6 benchmarks. Five pass the 0.01 threshold. | Lower mean AUC on 4 of 6. Zero pass 0.05 or 0.01. |
| Four benchmarks named in the falsification criterion | 4 of 4 pass the 0.01 threshold. | 0 of 4 pass even 0.05, including under the independent exact signed-rank calculation. |
| TruthfulQA | −0.73%, p = 0.12 | +0.40%, p = 0.421 |

The audit verified both Git revisions and regenerated the training indices, training and test calibration arrays, labels and costs from the pinned predictions. Each retained sample includes at least three correct and three incorrect answers per model. A normalized prompt match links one record in the original MMLU training pool to the test split. Seed 2026 excludes that record. A direct signed-rank distribution calculation reproduces the reported one-sided p-values. [Audit data](table8_alignment_audit.json) · [Audit code](table8_alignment_audit.py) · [Audit log](table8_alignment_audit.log)

![Table 8 and the independent seed-2026 replay on the four designated benchmarks](table8_core_comparison.png)

## Evidence and experimental design

The pinned release at `0d9c8610de48960420ec2352855555a8c1e2c52f` contains 312 paired RT and grid-search records, which are consistent with the full-sample Table 7. It supplies prediction caches for all six benchmarks. The release omits HEBO results, the low-sample indices and the BO runner. An exact replay of the authors' low-sample configuration is therefore unavailable from the release. [Paper v4](https://arxiv.org/html/2501.09345v4) · [Pinned source](https://github.com/mzelling/rational-llm-cascades/tree/0d9c8610de48960420ec2352855555a8c1e2c52f) · [Cache audit](table8_cache_audit.json)

The independent replay uses all 26 cascades on each of the six benchmarks, with one balanced sample of 28 or 29 training rows per benchmark. A single seed (2026) determines the training subsets. RT, HEBO and grid search receive the same calibrated training arrays and use the same full test split within each benchmark. RT refits the pinned Markov-copula implementation. HEBO uses a GP surrogate, four suggestions per iteration and 10⁻⁵ stopping tolerance for improvement, with the author's adaptive threshold interpolation. We adapted the public RT cost-weight schedule to BO and used mean routed calibrated confidence as BO's estimate of expected training accuracy, matching the public grid-search objective. The unreleased BO configuration leaves uncertainty about these choices. No response generation or model API was required. [Exact choices, environment, indices and logs](table8_protocol.md)

## Cost and statistics

The cache stores expected test dollars per million queries, computed from average token costs and the proportion of examples routed to each stage. For every cached RT–GS pair, the analysis notebook uses the intersection of the two methods' observed test cost ranges. The cached value can be recovered as 1 minus the integrated accuracy divided by the shared cost range. Reintegrating the raw points by piecewise-linear interpolation changes the cached AUC by at most 2.51×10⁻⁵.

The independent replay uses the same intersection rule for RT and BO. It keeps the lowest observed test error at any repeated cost, applies an affine cost map to [0,1], and integrates by trapezoids. The sensitivity analysis uses mean error at duplicate costs, the intersection across all three methods, and common fixed endpoints from the first-model and full-cascade policies. These policies are applied equally across methods. An intersection of zero or negative width has no defined normalized AUC.

%Δ is the mean of 100×(RT−BO)/BO across the paired cascades. The pinned RT–GS analysis invokes a one-sided Wilcoxon **signed-rank** test by cascade with alternative GS AUC > RT AUC. The paper calls this a paired rank-sum test. The replay adopts the notebook's direction for the RT–BO comparison and reports both one-sided and two-sided p-values on AUC differences. The cascades share models and test examples, so significance is nominal under the paper's unit of analysis. There is one training subset per benchmark and no across-seed uncertainty estimate. [Analysis source](https://github.com/mzelling/rational-llm-cascades/blob/0d9c8610de48960420ec2352855555a8c1e2c52f/experiments/compare_cascade_performance_analysis.ipynb) · [Local metrics code](table8_metrics.py) · [Focused checks](table8_checks.log)

## Results

All three methods ran on all 156 benchmark–cascade combinations. The table below compares RT and BO over their shared observed test cost interval. The averages give each benchmark equal weight. Negative %Δ favors RT. The p-values are one-sided.

| Benchmark | Training rows | Valid pairs | Paper RT / BO AUC | Replay RT / BO AUC | Paper %Δ | Replay %Δ | Paper p | Replay p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MMLU | 29 | 26 | 0.293 / 0.316 | 0.31054 / 0.31512 | −7.74% | −1.49% | 1.0e−6 | 0.5986 |
| MedMCQA | 28 | 25 | 0.399 / 0.419 | 0.39050 / 0.39435 | −4.72% | −0.89% | 5.0e−6 | 0.1001 |
| TriviaQA | 29 | 26 | 0.197 / 0.203 | 0.19729 / 0.19920 | −3.26% | −0.65% | 0.0051 | 0.6178 |
| XSum | 29 | 26 | 0.422 / 0.442 | 0.44486 / 0.45350 | −5.06% | −1.95% | 0.00042 | 0.0865 |
| GSM8K | 28 | 25 | 0.187 / 0.197 | 0.17327 / 0.16921 | −4.21% | +3.00% | 0.00021 | 0.9258 |
| TruthfulQA | 29 | 26 | 0.449 / 0.452 | 0.47128 / 0.47060 | −0.73% | +0.40% | 0.12 | 0.4208 |
| Average | | 154 total | 0.325 / 0.338 | 0.33129 / 0.33366 | −4.29% | −0.26% | | |

The Llama 3B → 8B cascade in MedMCQA and GSM8K had no positive RT–BO cost overlap. Pooling all 154 valid pairs gives 0.33193 for RT, 0.33434 for BO and −0.28% mean change. Using identical fixed endpoints restores all 156 pairs and gives 0.30125 for RT, 0.30070 for BO and +1.05% mean change. XSum has the smallest one-sided p-value under the shared RT–BO interval (0.0865). Across all 26 pairs per benchmark with fixed endpoints, the smallest one-sided p-value is also on XSum (0.3264). None of the core benchmarks shows a significant RT advantage under either interval rule.

The three-way shared cost intersection covers 153 pairs and gives mean AUCs of 0.33904 for RT, 0.34228 for BO and 0.34098 for GS. The mean per-cascade changes are −0.54% versus BO and −0.51% versus GS in this comparison. Substituting mean error for minimum error at duplicate cost points leaves the RT–BO results unchanged at the reported precision. The HEBO GP triggered its internal random-prediction fallback in the GSM8K 3B → 8B → 405B cascade. Excluding that cascade leaves a +2.84% change, with one-sided p = 0.8854. [Paired data, GS comparisons and both sets of p-values](table8_replay_summary.json)

## Compute and verification

Failure to reach statistical significance leaves uncertainty about smaller RT advantages. Descriptive paired 95% bootstrap intervals for mean per-cascade percentage change were [−4.08%, +0.85%] for MMLU, [−2.55%, +0.67%] for MedMCQA, [−3.67%, −0.48%] for XSum and [+0.71%, +5.55%] for GSM8K. The XSum interval and its signed-rank p-value address different statistics. Resampling treats overlapping cascades as units, so these intervals describe the observed comparisons and do not support independent-population inference. The verdict combines these effect estimates, the prespecified training draws and the competition rule. [Paired AUC difference and percentage-change intervals](table8_intervals.json) · [Bootstrap code](table8_intervals.py)

The contemporaneous chat estimate, recorded after checking the cache for BO and before launching the low-sample fitting jobs, was 10–25 CPU minutes for RT and GS and 1–4 CPU hours for HEBO. The RT probability fits took 9.1 minutes combined across six concurrent processes, and RT plus GS tuning took a further 6.3 minutes combined across individual jobs. The audit counted 3,338 RT cost-weight searches and 2,380 HEBO cost-weight searches. HEBO ran 8,357 suggestion rounds and evaluated 33,428 candidates. RT and BO used the recorded method-specific stopping rules, so their realized budgets differ. The HEBO batch took about an hour of wall time across 12 processes. The summed per-cascade elapsed time was 10.6 hours and includes parallel scheduling contention. The run did not instrument CPU time or peak memory. All methods used cached model outputs and incurred zero model API calls. [Budget and configuration](table8_protocol.md)

Checks confirmed all cascade IDs, threshold dimensions and bounds, 156 fixed-endpoint AUCs, no HEBO optimization reaching the 64-iteration limit, and agreement of the vectorized scorer with the pinned scoring function on the first RT threshold for every cascade. [Validation log](table8_final_checks.log) · [Run commands and per-benchmark logs](table8_protocol.md) · [Summary log](table8_replay_summary.log)

## Prespecified training-draw sensitivity

The follow-up completed all 312 planned comparisons across seeds 2027, 2028 and 2029. The RT and HEBO algorithm seeds stayed fixed, and the training draws contained 26–29 examples. The shared cost ranges yielded 309 valid RT–BO pairs. Fixed endpoints yielded all 312. Each retained draw excluded the MMLU prompt match found in the original training pool.

Across the 12 additional seed–benchmark runs, RT showed a significant advantage in **zero at p < 0.01** and **one at p < 0.05** on the shared cost intervals. The exception was MedMCQA at seed 2029 (−1.67%, p = 0.0211). It also favored RT under fixed endpoints (−1.56%, p = 0.00133), the sole fixed-endpoint result below 0.05. Across additional runs, mean per-cascade changes ranged from −1.67% to +7.22% on shared intervals and from −1.56% to +12.15% with fixed endpoints. All results, including those favoring RT, are retained in the per-seed table. These draws test sensitivity to training-example selection under the reconstructed HEBO configuration. [Per-seed results](table8_seed_results.md)

The follow-up took about 1 hour 51 minutes of wall time from the first RT job to the last HEBO checkpoint. The summed per-cascade HEBO elapsed time was 14.0 hours. Some independent fits and HEBO shards began early to use available CPU capacity. The three seed-specific audits passed. [Prespecified seeds and estimate](table8_robustness_plan.md) · [Run log](table8_robustness_run.log) · [2027 audit](table8-robustness/seed-2027/audit.json) · [2028 audit](table8-robustness/seed-2028/audit.json) · [2029 audit](table8-robustness/seed-2029/audit.json)
