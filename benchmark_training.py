"""Time complete Qwen full-parameter updates on one GPU."""

import argparse
import copy
import gc
import json
import math
import statistics
import sys
import time

from experiment import MIB, causal_mask, native_loss
from infinity import CPUMasterConfig, CPUMasterModel
from qwen_step import CHECKPOINT_SHA256, LEARNING_RATE, MODEL_ID, REVISION, make_qwen
from cached_layer_weights import CachedLayerWeightsModel

import torch


WARMUP_STEPS = 1
TIMED_STEPS = 5
SEQUENCE_LENGTH = 128


def benchmark(
    model, tokens, *, offload, fused_cpu_adam=False, cache_layer_weights=False,
    timed_steps=TIMED_STEPS,
):
    dtype = next(model.parameters()).dtype
    engine = None
    if offload:
        engine_type = CachedLayerWeightsModel if cache_layer_weights else CPUMasterModel
        engine = engine_type(
            model,
            CPUMasterConfig(
                dataset_name="timing",
                dtype=dtype,
                attn_implementation="sdpa",
                checkpoint_interval=2,
                num_grad_slabs=4,
            ),
        )
    else:
        model.cuda()
        tokens = tokens.cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, fused=not offload or fused_cpu_adam, foreach=False
    )
    keep = torch.ones_like(tokens)
    mask = causal_mask(keep).to(dtype) if offload else None
    losses, step_times = [], []
    forward_backward_times, optimizer_times, sync_times = [], [], []
    torch.cuda.reset_peak_memory_stats()
    try:
        for index in range(WARMUP_STEPS + timed_steps):
            torch.cuda.synchronize()
            start = time.perf_counter()
            if engine is None:
                loss_tensor = native_loss(model, (tokens, keep, tokens))
                loss_tensor.backward()
                loss = loss_tensor.item()
            else:
                loss, _, _ = engine.forward_and_backward(tokens, mask, tokens)
            after_backward = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            after_optimizer = time.perf_counter()
            if engine is not None:
                engine._sync_params_to_gpu()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            done = time.perf_counter()
            elapsed = done - start
            if not math.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at step {index + 1}")
            losses.append(loss)
            print(f"Step {index + 1}: {elapsed:.3f} s (loss {loss:.5f})", file=sys.stderr)
            if index >= WARMUP_STEPS:
                step_times.append(elapsed)
                if offload:
                    forward_backward_times.append(after_backward - start)
                    optimizer_times.append(after_optimizer - after_backward)
                    sync_times.append(done - after_optimizer)
    finally:
        if engine is not None:
            engine.cleanup()
    result = {
        "step_seconds": step_times,
        "total_seconds": sum(step_times),
        "mean_step_seconds": statistics.mean(step_times),
        "training_losses_including_warmup": losses,
        "peak_pytorch_cuda_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
        "peak_pytorch_cuda_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
    }
    if offload:
        result["mean_phase_seconds"] = {
            "forward_backward_and_weight_gradient_transfers": statistics.mean(forward_backward_times),
            "cpu_gradient_clipping_and_adamw": statistics.mean(optimizer_times),
            "refresh_weight_buffers_and_zero_gradients": statistics.mean(sync_times),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Local copy of the pinned, official safetensors file")
    parser.add_argument("--offload-fused-adam", action="store_true", help="Use fused CPU AdamW in MegaTrain")
    parser.add_argument("--offload-cache-weights", action="store_true", help="Cache layer weights on the GPU")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model, tokens = make_qwen(args.checkpoint)
    count = sum(parameter.numel() for parameter in model.parameters())
    if count != 1_543_714_304:
        raise AssertionError(f"Unexpected parameter count: {count}")
    repeats = (SEQUENCE_LENGTH + tokens.size(1) - 1) // tokens.size(1)
    tokens = tokens.repeat(1, repeats)[:, :SEQUENCE_LENGTH].contiguous()
    native_oom = None
    for dtype in (torch.float32, torch.bfloat16):
        model.to(dtype=dtype)
        print(f"Native PyTorch {dtype}: one warmup step, then five timed steps", file=sys.stderr)
        try:
            native = benchmark(copy.deepcopy(model), tokens, offload=False)
        except torch.OutOfMemoryError as error:
            if dtype != torch.float32:
                raise
            native_oom = str(error)
            print("Native FP32 did not fit. Retrying both methods with BF16.", file=sys.stderr)
        else:
            gc.collect()
            torch.cuda.empty_cache()
            break
        gc.collect()
        torch.cuda.empty_cache()

    print(f"MegaTrain {dtype}: one warmup step, then five timed steps", file=sys.stderr)
    offload = benchmark(
        model, tokens, offload=True, fused_cpu_adam=args.offload_fused_adam,
        cache_layer_weights=args.offload_cache_weights,
    )
    print(json.dumps({
        "model": MODEL_ID,
        "revision": REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "parameters": count,
        "gpu": torch.cuda.get_device_name(),
        "dtype": str(dtype).removeprefix("torch."),
        "batch_size": 1,
        "sequence_length": SEQUENCE_LENGTH,
        "warmup_steps": WARMUP_STEPS,
        "timed_steps": TIMED_STEPS,
        "adamw_native_fused": True,
        "adamw_offload_fused": args.offload_fused_adam,
        "offload_cached_weights": args.offload_cache_weights,
        "native_fp32_oom": native_oom,
        "native": native,
        "megatrain": offload,
        "megatrain_to_native_time_ratio": offload["total_seconds"] / native["total_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
