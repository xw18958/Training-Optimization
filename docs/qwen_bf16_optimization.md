# Qwen2.5-1.5B single-GPU full-parameter training: BF16 stage

On one RTX 4090, the optimizations cut the median step time from **107.14 ms to 47.30 ms**, so training-step throughput is **2.26x** the original. Peak PyTorch allocated memory drops from **12.44 GiB to 7.83 GiB**, **37.1%** less. Every run starts from the official Qwen2.5-1.5B weights and uses the same Tiny Shakespeare batches, BF16 weights and full-parameter updates. The fastest configuration also uses BF16 matrix multiplication. [Raw results](../codex_results/target50_common_validation_results.json)

## Methods

1. **Compute the FFN weight gradient and the update in the same GPU kernel.** Plain PyTorch finishes the whole backward pass and then lets fused AdamW read the stored gradients. The optimized version first uses the current weights to compute the gradient passed to the layer below. Then one Triton kernel computes the weight gradients of `gate_up_proj` and `down_proj` tile by tile. Each tile is used right away to update the BF16 weights and the 8-bit optimizer states, so the full weight gradient is never written to memory and read back by the optimizer. For one layer's `down_proj`, for example, the kernel computes a 64 × 64 tile of the weight gradient at a time and immediately updates the matching weights and states with it. [FFN fused kernel](../fused_grad_adam.py)
2. **Choose the update method by tensor size.** Large tensors use FlashAdamW's 8-bit first and second moments and are updated during the backward pass as soon as their gradients are ready; their gradients are freed once the update is queued. The update stream overlaps with the backward work that can still run. Small tensors keep PyTorch fused AdamW and are updated together after the backward pass. Each backward pass is followed by one parameter update, and weight decay is 0. [Hybrid optimizer and gradient release](../combined_training.py)
3. **Cut forward and loss overhead.** Merge the Q, K, V projections into one linear layer and merge the FFN gate and up projections, keeping the parameter count. The model uses Liger's Qwen2 kernels, with a SwiGLU that matches the merged projection. For causal attention without padding, PyTorch SDPA is forced onto the FlashAttention backend. Cross-entropy converts the BF16 logits to FP32 chunk by chunk and reuses the logits buffer for the gradient. [Projections and attention](../packed_qwen.py) · [Model kernel setup](../combined_training.py) · [Cross-entropy kernel](../graph_cross_entropy.py)
4. **Merge the two gradient paths of the shared embedding.** The input embedding and the output head share one weight. The full weight gradient of the output head is computed on another CUDA stream; the input embedding only adds the gradients of the tokens in the current batch to the matching rows of that full gradient. The shared weight is then updated once. [Shared-weight gradient](../packed_qwen.py)
5. **Replay the fixed-shape training step with CUDA Graph.** Capture forward, backward and parameter update once; afterwards copy each new batch into fixed input buffers and replay, which removes the CPU overhead of launching GPU kernels one by one. [Capture and timing code](../combined_training.py)

## Measured example: one RTX 4090

Batch size 1, sequence length 512, 3 warm-up steps and 20 timed steps. Timing covers, for each step, copying the data buffer, forward, backward and parameter update. The data are already on the GPU, and CUDA Graph capture time is recorded separately. After training, the weights are restored to the plain model structure and the same PyTorch inference path computes the mean loss over 8 held-out batches. [Training and validation code](../combined_training.py)

| Method | Median step time | Peak allocated memory | Mean held-out loss |
| --- | ---: | ---: | ---: |
| Plain PyTorch fused AdamW | 107.14 ms | 12.44 GiB | 3.00285 |
| Optimized, keeping the plain shared-embedding gradient path | 49.31 ms | 7.73 GiB | 3.00289 |
| Optimized, separate output-head gradient merged row by row with the embedding gradient | **47.30 ms** | 7.83 GiB | 3.00250 |

All 20 timed steps of the fastest configuration are under 50 ms; the slowest is 48.37 ms. Against plain PyTorch, the mean loss over the 8 held-out batches differs by **0.00035**, and the largest per-batch absolute difference is **0.00405**. The largest absolute difference in per-step training loss is **0.00475**. [Per-step timing and loss](../codex_results/target50_common_validation_results.json)

The median forward+loss time drops from 36.14 ms to 12.78 ms, backward from 46.23 ms to 31.84 ms, and the time from the end of backward to the end of all updates from 24.70 ms to 2.66 ms. The last item includes the effect of moving part of the updates into the backward pass and overlapping them. 2.26x is the measured speed-up of the whole set of optimizations.

## Projected example: A40 and RTX 5090

The RTX 5090 has a dense BF16 Tensor Core peak of 209.5 TFLOPS and the A40 149.7 TFLOPS. Their memory bandwidths are 1,792 and 696 GB/s. Starting from the 4090's median phase times, forward and backward are scaled by BF16 compute and the time after backward by memory bandwidth. This estimate treats each phase as purely compute-bound or purely bandwidth-bound. [RTX 5090 and 4090 specifications](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47) · [A40 specifications](https://images.nvidia.com/content/Solutions/data-center/a40/nvidia-a40-datasheet.pdf)

| Step time extrapolated from the 4090 | A40 optimized | A40 original | RTX 5090 original |
| --- | ---: | ---: | ---: |
| Forward/backward by compute, update tail by bandwidth | **53 ms** | **127 ms** | **79 ms** |
| Whole step by BF16 compute | 52 ms | 118 ms | 84 ms |
| Whole step by memory bandwidth | 69 ms | 155 ms | 60 ms |

By the phase-wise estimate, the original code runs about 61% more training steps per second on the 5090, while the optimized code on the A40 takes about 33% less time per step than the original code on the 5090. The two whole-step rows show how the choice of bottleneck changes the result.

The real pass/fail line is **the step time of the original code on the 5090**. For example, if the original code measures 80 ms/step on the 5090, the optimized A40 only needs to beat 80 ms/step. Against the 4090's optimized 47.30 ms, the A40 has about 1.69x headroom in step time. As another example, if the original code measures 300 ms/step on the A40 and 120 ms/step on the 5090, the A40 needs to cut its original step time by more than 60% to win.
