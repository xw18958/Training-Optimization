"""Train Qwen3-4B on one RTX 4090 with its full physical VRAM available."""

import argparse
import copy
import gc
import json
import sys
from urllib.request import urlopen

import torch
from benchmark_training import SEQUENCE_LENGTH, WARMUP_STEPS, benchmark
from experiment import MIB, native_loss
from qwen_step import LEARNING_RATE
from transformers import Qwen3Config, Qwen3ForCausalLM


MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
PARAMETERS = 4_022_468_096
TIMED_STEPS = 3


def make_model(smoke):
    if smoke:
        config = Qwen3Config(
            vocab_size=256, hidden_size=96, intermediate_size=256, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32, tie_word_embeddings=True,
        )
    else:
        with urlopen(
            f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/config.json", timeout=20
        ) as response:
            config = Qwen3Config(**json.load(response))
    config._attn_implementation = "sdpa"
    config.use_cache = False
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        return Qwen3ForCausalLM(config)
    finally:
        torch.set_default_dtype(previous_dtype)


def test_native(model, tokens):
    stage = "load_weights"
    torch.cuda.reset_peak_memory_stats()
    try:
        model.cuda()
        batch = tokens.cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, fused=True)
        stage = "forward_backward"
        loss = native_loss(model, (batch, torch.ones_like(batch), batch))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        stage = "adamw_update"
        optimizer.step()
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as error:
        return {
            "status": "cuda_oom",
            "stage": stage,
            "completed_steps": 0,
            "error": str(error),
            "peak_pytorch_cuda_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
            "peak_pytorch_cuda_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
        }
    raise AssertionError("Native GPU training unexpectedly completed the step")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model = make_model(args.smoke)
    tokens = torch.randint(0, model.config.vocab_size, (1, SEQUENCE_LENGTH))
    if args.smoke:
        native = benchmark(copy.deepcopy(model), tokens, offload=False, timed_steps=2)
        hosted = benchmark(model, tokens, offload=True, fused_cpu_adam=True, timed_steps=2)
        for a, b in zip(
            native["training_losses_including_warmup"],
            hosted["training_losses_including_warmup"],
            strict=True,
        ):
            if abs(a - b) > 0.04:
                raise AssertionError(f"Qwen3 smoke losses differ: {a} vs {b}")
        print(json.dumps({"status": "passed", "native": native, "offloaded": hosted}, indent=2))
        return

    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != PARAMETERS:
        raise AssertionError(f"Unexpected parameter count: {parameters}")
    print(f"Native PyTorch, {parameters:,} parameters, unrestricted RTX 4090", file=sys.stderr)
    native = test_native(copy.deepcopy(model), tokens)
    print(f"Native GPU ran out of memory during {native['stage']}", file=sys.stderr)
    gc.collect()
    torch.cuda.empty_cache()

    runs = {}
    for name, fused in (("megatrain_original", False), ("megatrain_fused_cpu", True)):
        print(name, file=sys.stderr)
        runs[name] = benchmark(
            copy.deepcopy(model), tokens, offload=True, fused_cpu_adam=fused, timed_steps=TIMED_STEPS,
        )
        gc.collect()
        torch.cuda.empty_cache()
    original, fused = runs["megatrain_original"], runs["megatrain_fused_cpu"]
    loss_pairs = zip(
        original["training_losses_including_warmup"],
        fused["training_losses_including_warmup"],
        strict=True,
    )
    max_loss_difference = max(abs(a - b) for a, b in loss_pairs)
    if max_loss_difference > 0.03:
        raise AssertionError(f"CPU optimizers give different loss trajectories: {max_loss_difference}")
    print(json.dumps({
        "model_architecture": MODEL_ID,
        "config_revision": REVISION,
        "weights": "random_init_seed_42",
        "parameters": parameters,
        "gpu": torch.cuda.get_device_name(),
        "physical_vram_mib": torch.cuda.get_device_properties(0).total_memory / MIB,
        "allocator_cap_set": False,
        "dtype": "bfloat16",
        "batch_size": 1,
        "sequence_length": SEQUENCE_LENGTH,
        "warmup_steps": WARMUP_STEPS,
        "timed_steps": TIMED_STEPS,
        "native": native,
        "offloaded": runs,
        "max_loss_difference": max_loss_difference,
        "offloaded_speedup": original["total_seconds"] / fused["total_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
