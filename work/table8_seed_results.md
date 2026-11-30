# Training-draw sensitivity on the four designated benchmarks

The seed-2026 rows are the official-scale reference. All four seeds use the same RT and BO random streams.
Cascade indices 0–4 refer to Llama 1B, 3B, 8B, 70B and 405B in order. Negative %Δ favors RT. P-values are exact one-sided signed-rank tests, paired by cascade. A partial row describes only its completed cascades.

| Training seed | Benchmark | n | Completed runs | Shared pairs | Shared RT / BO AUC | Shared %Δ | Shared p | Fixed pairs | Fixed %Δ | Fixed p |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026 | mmlu | 29 | 26 | 26 | 0.31054 / 0.31512 | -1.49% | 0.5986 | 26 | +0.32% | 0.8764 |
| 2026 | medmcqa | 28 | 26 | 25 | 0.39050 / 0.39435 | -0.89% | 0.1001 | 26 | -0.58% | 0.4014 |
| 2026 | xsum | 29 | 26 | 26 | 0.44486 / 0.45350 | -1.95% | 0.08654 | 26 | -0.98% | 0.3264 |
| 2026 | gsm8k | 28 | 26 | 25 | 0.17327 / 0.16921 | +3.00% | 0.9258 | 26 | +5.55% | 0.9912 |
| 2027 | mmlu | 26 | 26 | 26 | 0.30764 / 0.30994 | -0.52% | 0.3447 | 26 | -0.58% | 0.2826 |
| 2027 | medmcqa | 26 | 26 | 26 | 0.40346 / 0.40667 | -0.63% | 0.1457 | 26 | -0.93% | 0.1516 |
| 2027 | xsum | 29 | 26 | 26 | 0.41343 / 0.41942 | -1.26% | 0.3085 | 26 | -0.26% | 0.5986 |
| 2027 | gsm8k | 28 | 26 | 25 | 0.17155 / 0.16592 | +4.27% | 0.9994 | 26 | +4.10% | 0.992 |
| 2028 | mmlu | 29 | 26 | 25 | 0.28168 / 0.28386 | -0.31% | 0.1436 | 26 | -0.17% | 0.1702 |
| 2028 | medmcqa | 29 | 26 | 26 | 0.41257 / 0.41322 | -0.33% | 0.2262 | 26 | -0.16% | 0.4801 |
| 2028 | xsum | 28 | 26 | 26 | 0.45751 / 0.45232 | +1.61% | 0.9685 | 26 | +3.06% | 0.9945 |
| 2028 | gsm8k | 27 | 26 | 26 | 0.20460 / 0.19231 | +7.22% | 1 | 26 | +12.15% | 1 |
| 2029 | mmlu | 27 | 26 | 26 | 0.29505 / 0.28950 | +2.12% | 0.9964 | 26 | +1.88% | 0.9949 |
| 2029 | medmcqa | 28 | 26 | 25 | 0.38497 / 0.39147 | -1.67% | 0.02108 | 26 | -1.56% | 0.00133 |
| 2029 | xsum | 29 | 26 | 26 | 0.42928 / 0.43212 | -0.69% | 0.2262 | 26 | -0.05% | 0.2741 |
| 2029 | gsm8k | 29 | 26 | 26 | 0.15823 / 0.16003 | -0.56% | 0.9503 | 26 | +0.65% | 0.9945 |

## Outcomes counted from complete benchmark runs

- Shared RT–BO cost range. Significant RT advantages at p < 0.05 in 1/12 seed–benchmark runs, and at p < 0.01 in 0/12. Effect range -1.67% to +7.22%.
- Fixed endpoints. Significant RT advantages at p < 0.05 in 1/12 seed–benchmark runs, and at p < 0.01 in 1/12. Effect range -1.56% to +12.15%.

## Missing cost overlap and HEBO fallbacks

- Seed 2026, medmcqa, 1 → 2: No positive shared cost interval: 17.552028, 16.8732
- Seed 2026, gsm8k, 1 → 2: No positive shared cost interval: 39.8368214, 36.0806
- Seed 2026, gsm8k, 1 → 2 → 4: HEBO internal GP fallback
- Seed 2027, gsm8k, 3 → 4: No positive shared cost interval: 392.8852980000001, 354.372021
- Seed 2028, mmlu, 1 → 2: No positive shared cost interval: 19.394290178036247, 19.142913128674074
- Seed 2029, medmcqa, 1 → 2: No positive shared cost interval: 17.653852200000003, 17.653852200000003

[Prespecified analysis and budget](table8_robustness_plan.md) · [Full report](table8_results.md)
