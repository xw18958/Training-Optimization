# Training Optimization: full-parameter training speed-ups on one RTX 4090

This repository holds the code, results and write-ups for speeding up **full-parameter** training on a single RTX 4090. Every parameter is updated at every step: no frozen layers and no LoRA. Two models were optimized:

- **Qwen2.5-1.5B** (language model; batch 1, sequence length 512)
- **BiomedCLIP** (image ViT-B/16 + text PubMedBERT, 196M parameters; batch 8, text length 128)

## Overall result

| Model | Plain PyTorch | Final | Speed-up | Quality (loss on held-out data) |
|---|---|---|---|---|
| Qwen2.5-1.5B | 107.14 ms/step | 34.05 ms/step | **about 3.1x** | typically +0.06% (one run up to +0.31%) |
| BiomedCLIP | about 54.8 ms/step | 13.80 ms/step | **about 4.0x** | +1.0% after 1,000 steps |

The start and end points were not measured in the same round, but they use the same card and the same settings. Speed is the median step time, averaged over two rounds (one in forward order, one in reverse order).

## Methods that worked

"Speed-up" means how much faster a step is than the previous step of the ladder: old time ÷ new time − 1.

### 1. Methods that keep BF16 precision

| # | Method | What it does | Qwen | BiomedCLIP |
|---|---|---|---|---|
| 1 | **CUDA Graph** | Capture the whole training step (forward, backward, update) once and replay it, so the CPU no longer launches GPU kernels one by one | part of the 2.26x below | **+188%** |
| 2 | **8-bit optimizer** | Large parameters use FlashAdamW with 8-bit states; small parameters use PyTorch fused AdamW | part of the 2.26x | +3.3%, less memory |
| 3 | **Update and free each gradient as soon as it is ready** | Do not wait for the whole backward pass: update each parameter as soon as its gradient exists, then free the gradient | part of the 2.26x | +2.8% |
| 4 | **Separate update stream** | Run parameter updates on a second GPU stream, in parallel with the rest of the backward pass | part of the 2.26x | +0.8% |
| 5 | **Fuse the FFN weight gradient with AdamW in one kernel** | A Triton kernel computes one 64×64 tile of the weight gradient and immediately uses it to update the weights and 8-bit states, so the gradient is never written to memory | one of the core methods | +2.7% |
| 6 | **Highest priority for the main stream** | Whenever the update kernels free a compute unit, the main stream (forward and backward) gets it first. The math is bit-identical | **+8.3%** | +1.0% |

Qwen-only BF16 methods (from the earlier BF16 stage):

- Merge the Q, K, V projections into one linear layer, and merge the gate and up projections
- Use Liger's Qwen2 kernels
- Force the FlashAttention backend for attention
- Compute cross-entropy in FP32 chunk by chunk, and reuse the logits buffer for its gradient
- The output head and the input embedding share one weight: merge their two gradients row by row and update the weight once

Methods 1–5 plus these took Qwen from 107.14 ms to 47.30 ms (2.26x) and memory from 12.44 GiB to 7.83 GiB. Fusing the attention-projection gradients with their updates as well brought it to 44.45 ms.

### 2. FP8 methods

On paper, FP8 matrix multiplication on the 4090 is twice as fast as BF16. The hard part is that data must be converted to FP8 at every step, and this conversion can easily eat the whole gain.

| # | Method | What it does | Qwen | BiomedCLIP |
|---|---|---|---|---|
| 7 | **Write the FP8 weight copy inside the AdamW update** (the key step) | The fused gradient + update kernel already reads and writes the weights; at its end it also writes the FP8 weights for the next step | **+21.9%** | FP8 overall **+24.5%** |
| 8 | Also write a transposed FP8 weight copy | Lets the input-gradient matmul of the backward pass use cuBLAS FP8 directly | +1.8% | included |
| 9 | Fuse quantization into the activation kernel | SwiGLU writes FP8 output directly; no separate conversion pass | +1.5% | not tried (CLIP uses GELU) |
| 10 | FP8 for the attention projections too | QKV and output projections | +1.4% | included |
| 11 | FP8 output head (LM head) | FP8 forward; the backward pass is split into chunks and quantizes the gradient in registers | +2.1% | no such layer |
| 12 | Autotuning | Search tile sizes, pipeline stages and warp counts for the real matrix shapes | +5.4% | **−5.1%** (see below) |
| 13 | E4M3 format for gradients | E4M3 has 3 mantissa bits, more precise than the 2 bits of E5M2 | same either way | **required**: with E5M2 the model is 4.8% worse |

## Details you must get right (or the results are wrong)

1. **Triton's built-in FP32→FP8 conversion rounds twice.** On the 4090, about 0.4–0.7% of values end up one FP8 step off. Use the PTX instruction `cvt.rn.satfinite` instead; the result then matches PyTorch bit for bit. See `fp8_cvt.py`.
2. **The 4090's FP8 tensor cores lose precision over long sums.** At a sum length of 150,000 the error is about 1%. Adding each short chunk back into an FP32 accumulator brings it down to 0.007%.
3. **Use delayed scaling.** Each quantization point keeps the maximum of its last 16 steps to choose its scale, so the whole step can be captured in a CUDA Graph. Keep a 2x margin for E4M3 and 8x for E5M2; values almost never overflow.
4. **cuBLAS FP8 needs matrix dimensions that are multiples of 16.** For example, ViT's 1,576 tokens must be padded to 1,584. Quantize straight into a pre-zeroed buffer, so the padding needs no extra copy.
5. **Judge quality with the plain BF16 model.** The training loss from an FP8 forward pass reads about 1% high, but that does not mean the weights got worse.
6. **Always run a long quality test.** With E5M2 gradients, BiomedCLIP was only 0.36% worse after 30 steps, which looks like noise; the 4.8% gap only showed up after 1,000 steps.

## What did not work

| Method | Result | Why |
|---|---|---|
| FP8 but re-quantize the weights every step | up to 9.4% slower | The quantization costs more than FP8 saves |
| Limit the update kernel to some of the compute units (persistent kernel, including a prefetch version) | no change to 9.5% slower | The update kernel is limited by memory bandwidth, so fewer compute units make it slower, and it was already the longer stream. The prefetch version also changed rounding |
| Fuse RMSNorm with quantization | 0.5% slower | It has to write an extra transposed copy |
| Autotune single kernels in isolation (BiomedCLIP) | 5.1% slower | After FP8 the main stream is the bottleneck; the "faster" update kernels took compute units away from it. Tune inside the full training step |

## Remaining bottleneck

The Qwen target was a 50% speed-up and it was not reached: the FP8 stage gave 20.5%, and 30.3% with stream priority. The largest remaining cost is the 8-bit AdamW reading and writing the optimizer states, about 18 ms per step. It is limited by memory bandwidth, so FP8 cannot help it.

## Code

| File | Contents |
|---|---|
| `fused_grad_adam.py` | Fused weight gradient + 8-bit AdamW kernel; BF16 and FP8, with the FP8 weight-copy epilogue |
| `fp8_cvt.py` | Exact FP8 conversion; FP32 chunked accumulation |
| `fp8_quant.py` | Delayed scaling (ScaleBank), quantization kernels, FP8 input-gradient kernel, fused SwiGLU quantization |
| `fp8_training.py` | Qwen FP8 configurations |
| `combined_training.py` | Qwen training driver (hybrid optimizer, CUDA Graph, stream priority) |
| `clip_training.py` | BiomedCLIP training driver (A–F are the original configurations; G/H/I/E4M3 were added) |
| `clip_fp8.py` | FP8 linear layers for BiomedCLIP |
| `fp8_study.py` / `clip_study.py` | Paired multi-round comparisons |
| `fp8_tune.py` / `clip_fp8_tune.py` | Autotuning |
| `fp8_check.py` / `clip_fp8_check.py` / `fga_refactor_check.py` | Numerical correctness checks |

Detailed reports:

- [docs/qwen_fp8_report.md](docs/qwen_fp8_report.md): Qwen FP8 study
- [docs/biomedclip_report.md](docs/biomedclip_report.md): BiomedCLIP study
- [docs/qwen_bf16_optimization.md](docs/qwen_bf16_optimization.md): Qwen BF16 stage
- [docs/qwen_short_fusion_run.md](docs/qwen_short_fusion_run.md): Qwen attention-fusion short test
- [docs/early_megatrain_experiments.md](docs/early_megatrain_experiments.md): earlier CPU-offload (MegaTrain) experiments

Raw results are in `results/` (this work) and `codex_results/` (the earlier BF16 and offload stages). Chrome traces are not included because they are large.

## Environment and reproduction

Measured on an RTX 4090 with Python 3.12, PyTorch 2.11, CUDA 12.8, Triton, Transformers, open_clip, Liger Kernel and FlashOptim. FlashOptim needs `flashoptim_cuda_graph.patch` to work under CUDA Graph. The early offload experiments use [MegaTrain 9d88c68](https://github.com/DLYuanGod/MegaTrain/tree/9d88c6898d83da6a92705ebe1a16872a4bea0d3b) under `upstream/`.

Machine-specific paths were replaced with placeholders. The shell scripts read them from environment variables:

```bash
export WORK_DIR=/path/to/this/repo VENV=/path/to/python/env DATA_DIR=/path/to/qwen/data
export HF_HOME=/path/to/hf/cache DATA_ROOT=/path/to/datasets   # BiomedCLIP only
source clip_env.sh   # also sources fp8_env.sh
```

`fp8_reproduce.sh` reruns the whole Qwen FP8 study. The reports list the exact commands.

The same placeholders (`<WORK_DIR>`, `<VENV>`, `<DATA_DIR>`, `<HF_HOME>`, `<DATA_ROOT>`, `<SSD_DIR>`, `<HOME>`, `<user>`, `<gpu-server>`) were written into the result files and logs, and the Qwen FP8 summary table was regenerated with English labels. These files therefore differ byte for byte from the original runs. `SHA256SUMS` lists the hashes of the published files.
