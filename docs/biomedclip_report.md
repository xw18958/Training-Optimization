# BiomedCLIP training speed-up: applying the Qwen methods

One RTX 4090, 2026-12-13. The model is BiomedCLIP (image ViT-B/16 + text PubMedBERT, 196M parameters in total), with every parameter trained. Data: ARCH PubMed image–text pairs, batch 8, text length 128, BF16, lr 1e-5. The starting point is the best configuration from the earlier BF16 study, F (17.3 ms per step).

## Summary

**FP8 compute with E4M3 gradients cuts a step from 17.18 ms to 13.80 ms: 24.5% faster than the previous best configuration.** It has two costs:

- After 1,000 training steps, the loss on unseen data is 0.8% worse. Retrieval accuracy is the same or slightly better.
- Peak memory grows by 0.56 GiB.

## Main table: adding one method at a time

Each row adds one method to the row above. Speed is the mean of two rounds (one in forward order, one in reverse; each round warms up for 3 steps and times 30). Quality is measured on 256 image–text pairs not used in training; lower is better.

| Config | ms/step | vs A | vs previous row | Train loss | Unseen-data loss | vs A |
|---|---|---|---|---|---|---|
| A plain PyTorch | 54.77 ms | — | — | 0.3081 | 1.4467 | — |
| A+B CUDA Graph | 19.01 ms | +188% | +188% | 0.3081 | 1.4467 | 0.00% |
| A+…+C 8-bit AdamW | 18.41 ms | +197% | +3.3% | 0.3150 | 1.4516 | +0.34% |
| A+…+D update and free gradients immediately | 17.91 ms | +206% | +2.8% | 0.3150 | 1.4516 | +0.34% |
| A+…+E separate update stream | 17.76 ms | +208% | +0.8% | 0.3150 | 1.4516 | +0.34% |
| A+…+F fused FFN gradient + update (previous best) | 17.30 ms | +217% | +2.7% | 0.3135 | 1.4538 | +0.49% |
| **A+…+G main-stream priority (new)** | 17.12 ms | +220% | **+1.0%** | 0.3135 | 1.4538 | +0.49% |
| A+…+H FP8 with E5M2 gradients (new) | 14.02 ms | +291% | **+22.1%** | 0.3171 | 1.4590 | +0.85% |
| A+…+I plus autotuning (new) | 14.77 ms | +271% | **−5.1%** | 0.3171 | 1.4590 | +0.85% |
| **A+…+G+H with E4M3 gradients (new, recommended)** | **13.80 ms** | — | **24.5% faster than G** | 0.3200 | 1.4514 | +0.33% |

- The last row was measured in a separate round, on the same card with the same settings. In that round F measured 17.28 ms and G 17.18 ms, in line with the rows above, so the numbers can be compared directly.
- Plain A is limited by how fast the CPU can launch kernels, and it varies a lot: 47.9–55.9 ms across rounds. The "vs A" column is therefore only approximate.
- 30 steps are too short: all configurations are within 1% of each other on unseen data. The 1,000-step test below is what shows real quality differences.

**Memory:** measured in separate processes, G uses 1.74 GiB and the E4M3 version 2.30 GiB, 0.56 GiB (+32%) more. The extra memory holds the FP8 weight copies (216 MiB) and the FP8 activations kept for the backward pass. The main table has no memory column because peak memory creeps up when several configurations run one after another in the same process (about 0.06 GiB per run), so those numbers are not reliable.

## 1,000-step quality test (the original long-test protocol)

Train for 1,000 steps on the full training split and measure on 256 unseen pairs every 250 steps.

| Config | Train loss (last 100 steps) | Unseen-data loss | vs A | vs G | Image→text / text→image top-1 accuracy |
|---|---|---|---|---|---|
| A plain | 0.1171 | 1.5590 | — | — | 0.566 / 0.590 |
| A+…+G | 0.1004 | 1.5626 | +0.23% | — | 0.551 / 0.594 |
| A+…+H, E5M2 gradients | 0.1074 | 1.6377 | +5.05% | **+4.8%** | 0.543 / 0.566 |
| **A+…+H, E4M3 gradients** | 0.1108 | 1.5752 | +1.04% | **+0.8%** | **0.574 / 0.598** |

**Where the problem was:** the first attempt switched every linear layer to FP8 with E5M2 gradients, and after 1,000 steps the model was 4.8% worse. Several partial variants were then tried, all with E5M2 gradients:

| FP8 only in | Unseen-data loss | vs G |
|---|---|---|
| text model (BERT) | 1.6301 | +4.3% |
| image model (ViT) | 1.6152 | +3.4% |
| attention layers | 1.5908 | +1.8% |
| FFN layers | the run hung; no result | — |

The more layers use FP8, the worse the result, regardless of which model they are in. Switching the gradient format from E5M2 (2 mantissa bits) to E4M3 (3 mantissa bits) shrinks the gap from 4.8% to 0.8%. The root cause is the low precision of E5M2: CLIP's contrastive loss is more sensitive to gradient precision than Qwen's language-model loss.

**Why it did not show at 30 steps:** at 30 steps the gap was only 0.36%, which looks like noise. The 1,000-step curve shows the gap building up slowly: 0.5% at step 250, 2.7% at step 500, 4.8% at step 1,000.

## What worked and what did not

**Worked:**
1. **FP8 with E4M3 gradients: 24.5% faster than G.** Half of CLIP's compute is matrix multiplication (9.2 ms in G, half of GPU time), and FP8 cuts it to 6.2 ms. At CLIP's shapes, FP8 matmuls are 1.4–1.9x faster, and quantization itself costs only about 10% of the time. As for Qwen, the FFN FP8 weight copies are written during the AdamW update.
2. **Main-stream priority: about 1% faster.** The results are bit-identical to F. The gain is much smaller than for Qwen (+8.3%) because CLIP's update work is small: about 17% of GPU time, against 46% for Qwen.

**Did not work:**
1. **FP8 with E5M2 gradients:** same speed as E4M3, but the model is 4.8% worse. Not usable.
2. **Autotuning: 5.1% slower.** In isolation the FP8 update kernels got 14–23% faster (3.97 → 2.82 ms), but the full step got slower. After FP8 the main stream is the bottleneck, and the "greedier" update kernels took compute units away from it.
3. **Not tried:**
   - limiting the update kernel's compute units (persistent kernel): already shown not to help on Qwen.
   - FP8 LM head: CLIP has no such layer.
   - fused SwiGLU quantization: CLIP uses GELU.
   - fused RMSNorm quantization: did not help on Qwen.

## Correctness checks

- **Refactored FP8 update kernel:** bit-identical to the version before the change (CLIP and Qwen shapes, BF16 and FP8 paths; 0 differences in all 9 cases). See `results/fga_refactor_check.json`.
- **FP8 linear layers (real CLIP sizes):**
  - against "the same FP8 data computed in FP32": cosine similarity 0.9999986 (only the rounding of the BF16 output differs).
  - against BF16: 0.9993 in the forward pass and 0.998 in the backward pass, the same FP8 error as on Qwen.
  - the ViT padding rows really are zero; q/k/v share one input quantization; bias gradients match exactly.
  - see `results/clip_fp8_check.json`.
- **Training checks:** every parameter is updated exactly once per step and every loss is finite. The BF16 configurations give exactly the same result on every run (reproducible).
- **Overflow:** with E4M3 gradients about 174 values are clipped per 30 steps, 1,647 over 1,000 steps. Each step has tens of millions of gradient values, so this share is negligible.

## Notes

- **Quality limit:** the Qwen study used a +0.1% limit, and the E4M3 version's +0.8% (1,000 steps, vs G) does not meet it. This was accepted for this study. For reference, 8-bit AdamW alone moved the same metric by about +0.6% in the earlier 1,000-step results.
- **The FFN-only diagnostic hung:** it stopped at step 500 (CPU at 100%, GPU at 0%) and was killed; the cause was not investigated. The other 4 diagnostics and all formal runs finished normally.
- **During the 1,000-step tests and diagnostics, several jobs shared the GPUs,** so their timings do not count. For speed, use only the main table, which was measured on an idle card.

## Reproduction

On the GPU server:

```bash
source clip_env.sh   # needs WORK_DIR, VENV, DATA_DIR, HF_HOME and DATA_ROOT set
```

Main table (about 10 minutes):

```bash
CUDA_VISIBLE_DEVICES=0 $py -B clip_study.py --snapshot $SNAP --archive $ARCH --modes native native_graph int8_deferred_graph int8_release_graph int8_graph int8_fused_graph int8_fused_prio_graph int8_fused_prio_fp8_graph int8_fused_prio_fp8_tuned_graph int8_fused_prio_fp8e4_graph --rounds 2 --steps 30 --heldout 256 --out results/clip_formal.json
```

1,000-step quality test (recommended configuration, about 2 minutes):

```bash
CUDA_VISIBLE_DEVICES=1 $py -B clip_study.py --snapshot $SNAP --archive $ARCH --modes int8_fused_prio_fp8e4_graph --rounds 1 --iterations 1000 --out results/clip_1000_e4.json
```

Check scripts: `fga_refactor_check.py` (kernel bit-identity), `clip_fp8_check.py` (FP8 linear layers), `clip_fp8_bench.py` (FP8 vs BF16 matmuls), `clip_fp8_tune.py` (autotuning). The summary script is `clip_summary.py`.

## Files

- **Code:**
  - `clip_fp8.py`: FP8 linear layers (new).
  - `clip_training.py`: four new configurations, G/H/I/E4M3. The original 6 configurations are unchanged.
  - `clip_study.py`: entry point for multi-round comparisons.
  - `clip_breakdown.py`: GPU time breakdown.
  - `fused_grad_adam.py`: adds a persistent option; the default path is bit-identical to before.
- **Results:** all in `results/`.
  - main table: `clip_formal.json`, `clip_e4_timing.json`
  - 1,000 steps: `clip_1000_fp8.json`, `clip_diag/`
  - GPU time breakdown: `clip_kernel_breakdown*.json` (traces not included)
  - memory: `clip_mem_*.json`
