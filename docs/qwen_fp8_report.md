# Qwen2.5-1.5B full-parameter training with FP8: results

One RTX 4090, 2026-12-12. Batch 1, sequence length 512, same data and order as the baseline, lr 1e-5, 8-bit FlashAdamW unchanged, every parameter updated at every step.

## Summary

- **Speed**: the fastest FP8 configuration, A+…+H, takes 36.89 ms per step against 44.45 ms for baseline A: **20.5% faster**. The 20-step total drops from 0.889 s to 0.738 s. A later follow-up with main-stream priority (HS) reaches **34.05 ms, 30.3% faster than A** (see "Follow-up").
- **Quality**: the validation loss changes by **+0.049%**, within the +0.1% limit. It was rechecked with 3 other training orders (seeds 101/102/103) on 32 validation batches never used before. Speed-ups were +20.5% / +20.5% / +20.7%, validation-loss changes +0.049% / +0.021% / +0.058% (mean +0.043%), all within the limit.
- **The 50% target was not reached.** The target was ≤29.51 ms/step. The main obstacle is the memory bandwidth used by 8-bit AdamW to read and write its optimizer states in the backward pass, which FP8 cannot change (see "Bottleneck analysis").

## Main table: cumulative ablation (each row adds one technique to the previous row)

Each configuration is paired with A from the same round, and results are the mean of 2 rounds. The two rounds run in opposite orders: A→H first, then H→A. Each round warms up for 3 steps and times 20 steps. Validation uses the plain BF16 Qwen forward pass and FP32 cross-entropy on 8 fixed batches.

| Config | 20-step total (s) | ms/step | Speed-up vs A | vs previous row | Peak memory (GiB) | Memory vs A | Train loss | Val loss | Val loss change |
|---|---|---|---|---|---|---|---|---|---|
| A (BF16 baseline) | 0.889 | 44.45 | +0.0% | +0.0% | 7.28 | +0.0% | 3.2045 | 3.00343 | +0.000% |
| A+B (FFN forward FP8) | 0.905 | 45.23 | −1.7% | −1.7% | 7.29 | +0.1% | 3.2207 | 3.00358 | +0.005% |
| A+B+C (+FFN dX FP8) | 0.979 | 48.95 | −9.2% | −7.6% | 7.30 | +0.3% | 3.2228 | 3.00323 | −0.006% |
| A+…+D (+FFN dW FP8, fused into AdamW) | 0.981 | 49.05 | −9.4% | −0.2% | 7.16 | −1.6% | 3.2212 | 3.00351 | +0.003% |
| A+…+E (+FP8 weight cache / delayed scaling / fused quantization) | 0.804 | 40.22 | +10.5% | **+21.9%** | 8.96 | +23.1% | 3.2201 | 3.00270 | −0.024% |
| A+…+F (+attention projections FP8) | 0.794 | 39.69 | +12.0% | +1.4% | 9.18 | +26.2% | 3.2270 | 3.00275 | −0.023% |
| A+…+G (+LM head FP8) | 0.777 | 38.87 | +14.3% | +2.1% | 9.40 | +29.1% | 3.2365 | 3.00432 | +0.030% |
| **A+…+H (+autotuning)** | **0.738** | **36.89** | **+20.5%** | +5.4% | 9.40 | +29.1% | 3.2379 | 3.00491 | +0.049% |

The two rounds agree closely: A took 44.48 / 44.42 ms and H 36.89 / 36.89 ms.

**Why does the training loss rise by about 1% while the validation loss does not?** The training loss comes from the FP8 forward pass. Quantization noise blurs the logits slightly, so each FP8 component adds a little to the training loss: +0.5% for B, +0.2% for attention, +0.3% for the LM head. The validation loss evaluates the trained weights with the plain BF16 forward pass, so it measures the weights themselves, and it matches the baseline (within ±0.06%). The rise in training loss is measurement noise; the weights did not get worse.

## Phase times

| Config | Forward+loss (ms) | Backward+update (ms) | FP8 conversion overhead (ms, profiler) | Saturated elements (per round) |
|---|---|---|---|---|
| A | 12.95 | 31.46 | 0.00 | — |
| B | 14.08 | 31.12 | 4.62 | 0, 0 |
| C | 13.91 | 34.97 | 10.47 | 0, 0 |
| D | 14.26 | 34.68 | 11.16 | 0, 0 |
| E | 9.50 | 30.65 | 0.52 | 0, 0 |
| F | 8.96 | 30.65 | 0.84 | 1, 1 |
| G | 8.24 | 30.56 | 0.86 | 1, 1 |
| H | 8.25 | 28.60 | 0.96 | 1, 1 |

- **Forward** is 36% faster: 12.95 → 8.25 ms.
- **Backward+update** is only 9% faster: 31.46 → 28.60 ms.
- **FP8 conversion overhead** is the time of the pure quantization kernels, plus the extra time the fused SwiGLU quantization kernel takes over the BF16 SwiGLU it replaces. B/C/D re-quantize every weight at every step, so their overhead is 4.6–11 ms, which is why they are slower than the baseline. E writes the FP8 weights during the AdamW update instead, and the overhead drops to 0.5–1 ms.
- **Saturation**: F/G/H clip only 1 element per round (the layer-12 SwiGLU output), which is negligible.

## Side experiments (paired with the reference in brackets)

| Experiment | Description | ms/step | vs reference | Peak memory (GiB) | Train loss | Val loss | Val loss change vs A |
|---|---|---|---|---|---|---|---|
| C4 (vs C) | E4M3 gradients instead of E5M2 | 48.92 | +0.1% | 7.30 | 3.2213 | 3.00253 | −0.030% |
| E1post (vs D) | Weight cache: a separate quantization pass after AdamW | 46.00 | +6.6% | 8.23 | 3.2204 | 3.00366 | +0.008% |
| E1 (vs D) | Weight cache: written inside the AdamW kernel | 40.78 | **+20.3%** | 8.95 | 3.2214 | 3.00214 | −0.043% |
| E2 (vs E1) | + delayed scaling (16-step history; 2x margin for E4M3, 8x for E5M2) | 40.82 | −0.1% | 8.95 | 3.2219 | 3.00178 | −0.055% |
| E3row (vs E) | No transposed cache; all dX in Triton | 40.97 | −1.8% | 8.24 | 3.2229 | 3.00161 | −0.060% |
| E3norm (vs E) | + fused RMSNorm and quantization | 40.41 | −0.5% | 8.96 | 3.2198 | 3.00217 | −0.042% |

E differs from E2 by the fused SwiGLU quantization (one kernel in the forward pass and one in the backward pass). E is 1.5% faster than E2 (40.22 vs 40.82 ms).

## What worked and what did not

**Worked:**
1. **Writing the FP8 weight cache inside the AdamW update** is the key step: D→E1 is 20.3% faster. The FP8 GEMM itself is about 1.9x faster (gate_up forward 0.185 → 0.097 ms, 291 TFLOPS). But quantizing the weights separately every step costs 0.25 ms, more than the BF16 GEMM itself, and eats the whole gain. The AdamW kernel already reads and writes the weights, so writing an FP8 copy at its end costs almost nothing. For comparison, a separate quantization pass after AdamW (E1post) is only 6.6% faster.
2. **Autotuning** (H vs G) is 5.4% faster. Most of it comes from an 8-warp configuration of the FP8 dW+Adam kernel, which cuts dW kernel time by 2.06 ms.
3. **FP8 LM head** (G vs F) is 2.1% faster. Forward 1.45 → 0.74 ms. dX uses split-K and quantizes the BF16 gradient to E5M2 in registers: 1.51 → 1.07 ms.
4. **Transposed FP8 cache** (E vs E3row) is 1.8% faster, at a cost of 0.72 GiB of extra memory. It lets the dX of gate_up and o use cuBLAS: gate_up dX drops from 0.189 ms to 0.120 ms.
5. **Fused SwiGLU quantization** is 1.5% faster. **FP8 attention projections** (F vs E) are 1.4% faster.

**Did not work or gave no gain:**
1. **B, C, D alone** (dynamic weight quantization every step) are slower: B −1.7%, C −7.6%, D −0.2%.
2. **FP8 for the FFN dW alone gives no speed-up**: gate 0.291 vs 0.279 ms, down 0.126 vs 0.127 ms. This part is limited by the bandwidth of the 8-bit optimizer states. However, once the cache has to be written, FP8 dW + cache beats BF16 dW + cache (gate 0.291 vs 0.310 ms, down 0.121 vs 0.176 ms), so FP8 dW was kept.
3. **Delayed scaling** gave no speed gain (−0.1%). It was kept because the fused SwiGLU kernel needs to know the scale in advance.
4. **Fused RMSNorm quantization** is slower (−0.5%): 10.3 µs vs 6.3 µs in the microbenchmark, because it must write a transposed copy. Not used.
5. **E4M3 vs E5M2 gradients**: no difference in speed or quality (+0.1%). E5M2 was kept for its wider range.

## Bottleneck analysis (why 50% is out of reach)

GPU kernel time of H (one CUDA Graph replay, both streams added):

| Config | BF16 GEMM | BF16 SwiGLU | dW+AdamW | FP8 dX (Triton) | FP8 fused SwiGLU | FP8 GEMM (cuBLAS) | FP8 quantization | Other | Total |
|---|---|---|---|---|---|---|---|---|---|
| A | 23.98 | 1.12 | 17.70 | 0 | 0 | 0 | 0 | 3.41 | 46.21 |
| H | 2.06 | 0 | 18.10 | 3.42 | 1.57 | 9.92 | 0.51 | 3.75 | 39.34 |

1. **The GEMMs already get most of the FP8 gain**: total matmul time drops from 23.98 ms to 15.4 ms (remaining BF16 GEMMs, FP8 GEMMs and FP8 dX).
2. **dW+AdamW takes 18.1 ms, 46% of all kernel time, and FP8 cannot change it.** Each step reads and writes the 8-bit m/v, their scales, the BF16 weights and the FP8 cache: about 12.7 GB in total, so at about 1 TB/s the lower bound is about 13 ms. FP8 only shortens the matmul part: qkv/o more than 1.4x faster, FFN about the same.
3. **The two streams barely overlap**: kernel time adds up to 39.3 ms against 36.9 ms of wall time, so only 2.4 ms overlap. The dW kernels on the update stream fill every SM, and the dX GEMMs on the main stream have to wait.
4. **Getting from 36.9 ms to 29.5 ms** requires the bandwidth-bound update kernels and the compute-bound GEMMs to truly run at the same time, for example by making dW+Adam a persistent kernel that occupies only some of the SMs. This is scheduling work beyond FP8 mixed precision (see "Follow-up": it did not help). The task rules did not allow reducing optimizer traffic, so that route was closed too.
5. **Remaining FP8 inefficiencies**: SM89 has no transposing load instruction for 8-bit data, so Triton pays heavily when it reads row-major FP8 weights for dX (head dX is only 1.42x faster). cuBLAS needs a transposed copy, which costs epilogue bandwidth and memory, so it pays off only for gate_up and o.

## Numerical correctness (Levels 1–3)

- **Finding 1: Triton's built-in FP32→FP8 conversion rounds twice.** On SM89, E4M3 goes through FP16 and E5M2 through BF16. About 0.4–0.7% of elements end up one FP8 step away from correct round-to-nearest-even. Example: 208.08 should become 224 but becomes 192. With the PTX instruction `cvt.rn.satfinite`, the result matches PyTorch's `.to(float8)` **bit for bit** (0 differences).
- **Finding 2: Ada's FP8 tensor-core accumulation loses precision as the sum gets longer.** The relative error is 5.9e-4 at K=1536, 2.9e-3 at K=17920 and 1.05e-2 at K=151936; `max_num_imprecise_acc` has no effect on SM89. Adding each K chunk back into an FP32 accumulator gives 7.3e-5 at every length, better than cuBLAS `scaled_mm` (1.1e-4). LM head dX error drops from 1.06% to 0.17%, the rounding level of the BF16 output itself.
- **Level 1 (one real-size matrix)**: the following match the reference implementation **bit for bit**: quantization (row-major and transposed layouts, dynamic and delayed scaling, saturation count, amax), fused RMSNorm/SwiGLU/SwiGLU-backward quantization, and the FP8 cache and transposed cache written at the end of AdamW. The fused dW has cos = 0.9999998 against an FP32 reference computed from the same FP8 data, and cos 0.998 against the exact BF16 gradient (the quantization error of E5M2 itself). In the gate/down Adam updates, tens to hundreds of elements differ from the FlashAdamW reference by one BF16 step; **the original BF16 baseline kernel shows the same differences** (71 vs 69 at step 1), so FP8 did not introduce them.
- **Level 2 (2-layer, full-width Qwen, 5 steps, CUDA Graph)**: every mode runs, every loss is finite, and every parameter is updated once per step.
- **Level 3 (full 1.5B, 23 steps)**: every loss is finite and every validation loss is within ±0.06%.

## Follow-up (2026-12-13): persistent kernel and stream priority

Paired runs against H (2 rounds, same protocol):

| Variant | ms/step | vs H |
|---|---|---|
| H | 36.96 | — |
| Persistent dW+AdamW kernel for FFN + attention, 96 / 128 / 256 programs | 39.37 / 38.01 / 40.38 | −6.1% / −2.8% / −8.5% |
| Persistent kernel for FFN only (128 programs) | 37.89 | −2.5% |
| Persistent kernel for attention projections only (256) | 36.89 | ±0% |
| Persistent kernel for FFN + attention + LM head (256) | 40.83 | −9.5% |
| **HS: H + highest priority for the main stream** | **34.05** | **+8.3%** (+30.3% vs A) |

- Limiting the update kernel to some SMs did not help: it is bandwidth-bound, so fewer SMs make it slower, and it is already the longer stream. A version that prefetches the next tile was slower again in kernel tests and changed rounding in the update, so it was dropped (its timings were not saved).
- Stream priority (`torch.cuda.Stream(priority=torch.cuda.Stream.priority_range()[1])` for the capture stream) lets main-stream kernels take SMs first whenever update kernels release them. PyTorch 2.11 keeps the node priority in CUDA Graph replay.
- In deterministic mode, H and HS produce bit-identical final weights (same SHA-256 over all weights), so HS changes only the schedule, not the math. Across 11 H/HS runs, the median validation-loss change was +0.06%; one H run reached +0.31%, which shows the run-to-run noise of FP8.

Files: `results/fp8_persist_insitu.json`, `results/fp8_priority_formal.json`, `results/fp8_priority_determinism.json`.

## Reproduction

`fp8_reproduce.sh` runs, in order: checks, smoke test, microbenchmarks and tuning, the formal ablation, the seed confirmation, the kernel breakdown, the summary tables and SHA-256. Key commands:

```bash
source fp8_env.sh   # needs WORK_DIR, VENV and DATA_DIR set
```

```bash
CUDA_VISIBLE_DEVICES=0 $py -B fp8_study.py --quality-dir "$DATA" --modes A B C C4 D E1post E1 E2 E3row E3norm E F G H --rounds 2 --out results/fp8_cumulative.json
```

```bash
CUDA_VISIBLE_DEVICES=1 $py -B fp8_study.py --quality-dir "$DATA" --confirm-best H --seeds 101 102 103 --out results/fp8_confirm.json
```

Mode H reads `results/fp8_tuned.json`, which `fp8_tune.py dw dx overheads variants` produces.

## Files

- Code: `fp8_training.py` (the modes), `fp8_quant.py` (ScaleBank, quantization, dX kernel, fused producers), `fp8_cvt.py` (exact FP8 conversion and FP32 chunked accumulation), `fused_grad_adam.py` (FP8 dW and cache epilogue), `fp8_study.py`, `fp8_check.py`, `fp8_tune.py`, `fp8_breakdown.py`, `fp8_summary.py`, `fp8_reproduce.sh`.
- Raw results are in `results/`:
  - main result: `fp8_cumulative.json`
  - confirmation: `fp8_confirm_seed10{1,2,3}.json`
  - summary: `fp8_summary.{md,json}`
  - kernel breakdown: `fp8_kernel_breakdown.json` (traces not included)
  - checks: `fp8_check.json`, `fp8_smoke*.json`
  - microbenchmarks and tuning: `fp8_micro.jsonl`, `fp8_layout.jsonl`, `fp8_kernels.jsonl`, `fp8_tuned.json`
  - pilot: `fp8_pilot.json`. In the pilot, the E5M2 margin was still 2x and 58–160 elements saturated; with 8x this fell to 0–1.

## Notes

- Formal timing ran alone on GPU 0. nvidia-smi showed no other process on GPU 0 before each run (recorded in `gpu_state_before` in the JSON). A is re-measured in every round, so all comparisons are paired on the same card. The seed confirmation and checks ran on GPU 1.
- The static scale of the LM head gradient is 2^-24, based on the fact that the cross-entropy gradient with respect to the logits never exceeds 1/511 in absolute value. This requires a mean loss and a direct `loss.backward()` call (upstream = 1), which is the case in this trainer.
