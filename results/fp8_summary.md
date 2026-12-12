## Main table: cumulative ablation (paired with A in the same round, mean of 2 rounds; 20 timed steps after 3 warm-up steps)

| Config | 20-step total (s) | ms/step | Speed-up vs A | vs previous row | Peak memory (GiB) | Memory vs A | Train loss | Val loss | Val loss change |
|---|---|---|---|---|---|---|---|---|---|
| A (BF16 baseline) | 0.889 | 44.45 | +0.0% | +0.0% | 7.28 | +0.0% | 3.2045 | 3.00343 | +0.000% |
| A+B (FFN forward FP8) | 0.905 | 45.23 | -1.7% | -1.7% | 7.29 | +0.1% | 3.2207 | 3.00358 | +0.005% |
| A+B+C (+FFN dX FP8) | 0.979 | 48.95 | -9.2% | -7.6% | 7.30 | +0.3% | 3.2228 | 3.00323 | -0.006% |
| A+…+D (+FFN dW FP8 fused into AdamW) | 0.981 | 49.05 | -9.4% | -0.2% | 7.16 | -1.6% | 3.2212 | 3.00351 | +0.003% |
| A+…+E (+weight cache / delayed scaling / fused quantization) | 0.804 | 40.22 | +10.5% | +21.9% | 8.96 | +23.1% | 3.2201 | 3.00270 | -0.024% |
| A+…+F (+attention projections FP8) | 0.794 | 39.69 | +12.0% | +1.4% | 9.18 | +26.2% | 3.2270 | 3.00275 | -0.023% |
| A+…+G (+LM head FP8) | 0.777 | 38.87 | +14.3% | +2.1% | 9.40 | +29.1% | 3.2365 | 3.00432 | +0.030% |
| A+…+H (+autotuning) | 0.738 | 36.89 | +20.5% | +5.4% | 9.40 | +29.1% | 3.2379 | 3.00491 | +0.049% |

## Phase times (CUDA events inside the graph, median)

| Config | Forward+loss (ms) | Backward+update (ms) | FP8 conversion overhead (ms, profiler) | Saturated elements (per round) |
|---|---|---|---|---|
| A | 12.95 | 31.46 | 0.00 | [None, None] |
| B | 14.08 | 31.12 | 4.62 | [0, 0] |
| C | 13.91 | 34.97 | 10.47 | [0, 0] |
| D | 14.26 | 34.68 | 11.16 | [0, 0] |
| E | 9.50 | 30.65 | 0.52 | [0, 0] |
| F | 8.96 | 30.65 | 0.84 | [1, 1] |
| G | 8.24 | 30.56 | 0.86 | [1, 1] |
| H | 8.25 | 28.60 | 0.96 | [1, 1] |

## Side experiments (paired with the reference in brackets, same round)

| Experiment | Description | ms/step | vs reference | Peak memory (GiB) | Train loss | Val loss | Val loss change vs A |
|---|---|---|---|---|---|---|---|
| C4 (vs C) | C with E4M3 gradients (instead of E5M2) | 48.92 | +0.1% | 7.30 | 3.2213 | 3.00253 | -0.030% |
| E1post (vs D) | D + weight cache (separate quantization after AdamW) | 46.00 | +6.6% | 8.23 | 3.2204 | 3.00366 | +0.008% |
| E1 (vs D) | D + weight cache (written inside the AdamW kernel) | 40.78 | +20.3% | 8.95 | 3.2214 | 3.00214 | -0.043% |
| E2 (vs E1) | E1 + delayed scaling (16-step history, 2x/8x margin) | 40.82 | -0.1% | 8.95 | 3.2219 | 3.00178 | -0.055% |
| E3row (vs E) | E with row-major cache only (all dX in Triton) | 40.97 | -1.8% | 8.24 | 3.2229 | 3.00161 | -0.060% |
| E3norm (vs E) | E + fused RMSNorm + quantization | 40.41 | -0.5% | 8.96 | 3.2198 | 3.00217 | -0.042% |

## Confirmation: other training orders (seeds) + 32 other validation batches, paired with A of the same seed

| Seed | A ms/step | Best ms/step | Speed-up | A val loss | Best val loss | Val loss change |
|---|---|---|---|---|---|---|
| 101 | 44.42 | 36.82 | +20.6% | 3.13940 | 3.14093 | +0.049% |
| 102 | 44.34 | 36.81 | +20.5% | 3.13733 | 3.13799 | +0.021% |
| 103 | 44.39 | 36.79 | +20.7% | 3.13755 | 3.13937 | +0.058% |

## GPU kernel time breakdown (one CUDA Graph replay, ms; kernel times of both streams are added, so the total can exceed wall time)

| Config | bf16_gemm | bf16_swiglu | dw_adam | fp8_dx_triton | fp8_fused_swiglu | fp8_gemm_cublas | fp8_quant | other | Total |
|---|---|---|---|---|---|---|---|---|---|
| A | 23.98 | 1.12 | 17.70 | 0.00 | 0.00 | 0.00 | 0.00 | 3.41 | 46.21 |
| B | 15.99 | 1.14 | 17.66 | 0.00 | 0.00 | 4.62 | 4.62 | 3.45 | 47.49 |
| C | 7.85 | 1.06 | 18.40 | 6.71 | 0.00 | 4.61 | 10.47 | 3.48 | 52.58 |
| D | 7.85 | 1.08 | 17.19 | 6.72 | 0.00 | 4.62 | 11.16 | 3.43 | 52.04 |
| E | 7.86 | 0.00 | 19.94 | 1.70 | 1.47 | 8.08 | 0.16 | 3.81 | 43.02 |
| F | 4.99 | 0.00 | 19.88 | 2.35 | 1.47 | 9.24 | 0.50 | 3.86 | 42.28 |
| G | 2.09 | 0.00 | 20.16 | 3.48 | 1.47 | 9.95 | 0.51 | 3.88 | 41.53 |
| H | 2.06 | 0.00 | 18.10 | 3.42 | 1.57 | 9.92 | 0.51 | 3.75 | 39.34 |

**Targets**: fastest config H = 36.89 ms/step (target <= 29.51 ms): speed not met; val loss change +0.049% (limit +0.1%): quality met.
