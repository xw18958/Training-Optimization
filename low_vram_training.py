"""Compare host-RAM training paths under a common GPU memory cap."""

import copy
import gc
import json
import sys

import torch
from benchmark_training import SEQUENCE_LENGTH, TIMED_STEPS, WARMUP_STEPS, benchmark
from experiment import MIB
from qwen_step import MODEL_ID, REVISION, make_qwen_model


BUDGET_MIB = 2560


def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    physical_vram = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(BUDGET_MIB * MIB / physical_vram, 0)

    model = make_qwen_model().to(dtype=torch.bfloat16)
    parameter_count = sum(p.numel() for p in model.parameters())
    if parameter_count != 1_543_714_304:
        raise AssertionError(f"Unexpected parameter count: {parameter_count}")
    tokens = torch.randint(0, model.config.vocab_size, (1, SEQUENCE_LENGTH))
    tries = {}

    print("Native PyTorch under the same 2.5 GiB cap", file=sys.stderr)
    torch.cuda.reset_peak_memory_stats()
    try:
        copy.deepcopy(model).cuda()
    except torch.cuda.OutOfMemoryError as error:
        tries["native"] = {
            "status": "cuda_oom_loading_weights",
            "steps_completed": 0,
            "peak_pytorch_cuda_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
            "error": str(error),
        }
    else:
        raise AssertionError("Native BF16 weights unexpectedly fit below their allocated size")
    gc.collect()
    torch.cuda.empty_cache()

    for name, fused in (("megatrain_original", False), ("megatrain_fused_cpu", True)):
        print(name, file=sys.stderr)
        trials = benchmark(copy.deepcopy(model), tokens, offload=True, fused_cpu_adam=fused)
        trials["status"] = "passed"
        trials["steps_completed"] = len(trials["step_seconds"])
        if trials["peak_pytorch_cuda_reserved_mib"] > BUDGET_MIB:
            raise AssertionError(f"{name} exceeded the GPU memory limit")
        tries[name] = trials
        gc.collect()
        torch.cuda.empty_cache()

    original, fused = tries["megatrain_original"], tries["megatrain_fused_cpu"]
    for a, b in zip(
        original["training_losses_including_warmup"], fused["training_losses_including_warmup"],
        strict=True,
    ):
        if abs(a - b) > 0.01:
            raise AssertionError(f"Loss trajectories diverged: {a} vs {b}")
    print(json.dumps({
        "model_architecture": MODEL_ID,
        "config_revision": REVISION,
        "weights": "random_init_seed_42",
        "parameters": parameter_count,
        "gpu": torch.cuda.get_device_name(),
        "dtype": "bfloat16",
        "batch_size": 1,
        "sequence_length": SEQUENCE_LENGTH,
        "budget_mib": BUDGET_MIB,
        "warmup_steps": WARMUP_STEPS,
        "timed_steps": TIMED_STEPS,
        "runs": tries,
        "speedup": original["total_seconds"] / fused["total_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
